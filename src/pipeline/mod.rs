pub mod blocks;
pub mod docpost;
pub mod layout_post;
pub mod markdown;
pub mod pdf;
pub mod restructure;
pub mod table;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::Result;
use image::DynamicImage;

use crate::models::layout_v4::LayoutV4Model;
use crate::models::paddleocr_vl::{
    load_config, load_tokenizer, smart_resize, spawn_ane_vision_pipeline, AneFeedQueue,
    AneStreamTask, PaddleOcrVlModel,
};
use blocks::{construct_img_path, DocImage, PageBlock};
use markdown::FinalBlock;

const IMAGE_LABELS: &[&str] = &["image", "header_image", "footer_image"];
const LAYOUT_THRESHOLD: f32 = 0.5;
const MAX_NEW_TOKENS: usize = 4096;
const DEFAULT_MIN_PIXELS: i32 = 112896;
const DEFAULT_MAX_PIXELS: i32 = 1003520;

fn is_uniform_image(img: &DynamicImage) -> bool {
    let rgb = img.to_rgb8();
    let Some(first) = rgb.pixels().next() else {
        return true;
    };
    rgb.pixels().all(|p| p == first)
}

struct VlmEntry {
    page: usize,
    block: usize,
    image: DynamicImage,
    prompt: String,
    figure_token_map: HashMap<String, String>,
    content: String,
}

/// PDF 文档解析的内存输出结果（不强制写盘，供服务层直接返回或写盘）。
pub struct PdfOutput {
    pub markdown: String,
    pub images: Vec<(String, DynamicImage)>,
    pub page_count: usize,
}

pub fn run_pdf(
    pdf_path: &Path,
    output_dir: &Path,
    layout: &mut LayoutV4Model,
    vl_model: &mut PaddleOcrVlModel,
    vl_config: &crate::models::paddleocr_vl::ModelConfig,
    tokenizer: &tokenizers::Tokenizer,
    renderer: &mut pdf::PdfRenderer,
    docpost_dir: &Path,
) -> Result<PathBuf> {
    run_pdf_with_ane(
        pdf_path,
        output_dir,
        layout,
        vl_model,
        vl_config,
        tokenizer,
        renderer,
        docpost_dir,
        None,
        LAYOUT_THRESHOLD,
        MAX_NEW_TOKENS,
        DEFAULT_MIN_PIXELS,
        DEFAULT_MAX_PIXELS,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_pdf_with_ane(
    pdf_path: &Path,
    output_dir: &Path,
    layout: &mut LayoutV4Model,
    vl_model: &mut PaddleOcrVlModel,
    vl_config: &crate::models::paddleocr_vl::ModelConfig,
    tokenizer: &tokenizers::Tokenizer,
    renderer: &mut pdf::PdfRenderer,
    docpost_dir: &Path,
    ane_vision: Option<&crate::ane::vision::AneVisionEngine>,
    layout_threshold: f32,
    max_new_tokens: usize,
    min_pixels: i32,
    max_pixels: i32,
) -> Result<PathBuf> {
    let pages = renderer.render_pdf(pdf_path)?;
    let stem = pdf_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let output = run_pages_in_memory(
        &pages,
        &stem,
        &pdf_path.to_string_lossy(),
        layout,
        vl_model,
        vl_config,
        tokenizer,
        docpost_dir,
        ane_vision,
        layout_threshold,
        max_new_tokens,
        min_pixels,
        max_pixels,
    )?;
    write_pdf_output(&output, output_dir, &stem)
}

pub fn write_pdf_output(output: &PdfOutput, output_dir: &Path, stem: &str) -> Result<PathBuf> {
    std::fs::create_dir_all(output_dir)?;
    for (rel_path, img) in &output.images {
        let dest = output_dir.join(rel_path);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        img.save(&dest)?;
    }
    let out_md = output_dir.join(format!("{stem}.md"));
    std::fs::write(&out_md, &output.markdown)?;
    Ok(out_md)
}

#[allow(clippy::too_many_arguments)]
pub fn run_pages_in_memory(
    pages: &[DynamicImage],
    stem: &str,
    input_path_label: &str,
    layout: &mut LayoutV4Model,
    vl_model: &mut PaddleOcrVlModel,
    vl_config: &crate::models::paddleocr_vl::ModelConfig,
    tokenizer: &tokenizers::Tokenizer,
    docpost_dir: &Path,
    ane_vision: Option<&crate::ane::vision::AneVisionEngine>,
    layout_threshold: f32,
    max_new_tokens: usize,
    min_pixels: i32,
    max_pixels: i32,
) -> Result<PdfOutput> {

    let image_labels: Vec<&str> = {
        let mut v: Vec<&str> = IMAGE_LABELS.to_vec();
        v.push("chart");
        v.push("seal");
        v
    };
    let vis_image_labels: Vec<&str> = {
        let mut v: Vec<&str> = IMAGE_LABELS.to_vec();
        v.push("seal");
        v.push("chart");
        v
    };
    let mut non_merge_labels: Vec<&str> = image_labels.clone();
    non_merge_labels.push("table");

    let mut page_blocks: Vec<Vec<PageBlock>> = Vec::with_capacity(pages.len());
    let mut all_imgs_in_doc: Vec<DocImage> = Vec::new();
    let mut entries: Vec<VlmEntry> = Vec::new();
    let mut entry_index: HashMap<(usize, usize), usize> = HashMap::new();
    let mut drop_figures_set: HashSet<String> = HashSet::new();
    let mut first_page_width = 0i32;

    let factor = vl_config.vision_config.patch_size * vl_config.vision_config.spatial_merge_size;
    let patch_size = vl_config.vision_config.patch_size;
    let max_ane_patches = ane_vision.map(|a| a.max_patches()).unwrap_or(0);

    // 将逐页 LayoutV4 检测与 3 级 ANE 视觉编码流水线完全重叠：
    // 每检测完一页，立刻将本页非表格小块送入 ANE 后台线程编码，隐藏 Layout 与 CPU 缩放延迟。
    let feed_q = std::sync::Arc::new(AneFeedQueue::new());
    let mut deferred_ane_tables: Vec<AneStreamTask> = Vec::new();
    let mut gpu_only_indices: Vec<usize> = Vec::new();

    std::thread::scope(|scope| -> Result<()> {
        let (rx_ready, ane_handles) = if let Some(ane) = ane_vision {
            let (rx, h) = spawn_ane_vision_pipeline(
                scope,
                ane,
                std::sync::Arc::clone(&feed_q),
                min_pixels,
                max_pixels,
                vl_config.vision_config.clone(),
            );
            (Some(rx), Some(h))
        } else {
            (None, None)
        };

        let t_layout = std::time::Instant::now();
        for (page_idx, page) in pages.iter().enumerate() {
            let (w, h) = (page.width() as i32, page.height() as i32);
            if page_idx == 0 {
                first_page_width = w;
            }
            if is_uniform_image(page) {
                page_blocks.push(Vec::new());
                continue;
            }
            let raw = layout.raw_boxes(page)?;
            let id2label = &layout.config_id2label;
            let det_boxes = crate::pipeline::layout_post::layout_postprocess_v4(
                raw,
                &|id| {
                    id2label
                        .get(&id)
                        .cloned()
                        .unwrap_or_else(|| id.to_string())
                },
                w,
                h,
                layout_threshold,
            );
            let imgs_in_doc = blocks::gather_imgs(page, &det_boxes);
            let filtered = crate::pipeline::layout_post::filter_boxes(&det_boxes);
            let cropped = blocks::crop_by_boxes(page, &filtered);
            let merged = blocks::merge_blocks(cropped, &non_merge_labels);

            let figures: Vec<(String, [i32; 4])> = imgs_in_doc
                .iter()
                .map(|d| (d.path.clone(), d.coordinate))
                .collect();
            all_imgs_in_doc.extend(imgs_in_doc);

            for (j, block) in merged.iter().enumerate() {
                let Some(block_img) = &block.img else {
                    continue;
                };
                if image_labels.contains(&block.label.as_str()) {
                    continue;
                }
                let mut prompt = "OCR:".to_string();
                let mut img_owned = block_img.clone();
                let mut figure_token_map: HashMap<String, String> = HashMap::new();
                let is_table = block.label == "table";
                if is_table {
                    prompt = "Table Recognition:".to_string();
                    let (new_img, token_map, drop_figs) =
                        table::tokenize_figure_of_table(&img_owned, block.bbox, &figures);
                    img_owned = new_img;
                    figure_token_map = token_map;
                    for p in drop_figs {
                        drop_figures_set.insert(p);
                    }
                } else if block.label.contains("formula") && block.label != "formula_number" {
                    prompt = "Formula Recognition:".to_string();
                    let crop = table::crop_margin(&img_owned);
                    if crop.width() > 2 && crop.height() > 2 {
                        img_owned = crop;
                    }
                }
                let idx = entries.len();
                let rgb_img = DynamicImage::ImageRgb8(img_owned.to_rgb8());
                let (rh, rw) = smart_resize(
                    rgb_img.height() as i32,
                    rgb_img.width() as i32,
                    factor,
                    min_pixels,
                    max_pixels,
                );
                let np = (rh / patch_size) * (rw / patch_size);
                if ane_vision.is_some() && (np as usize) <= max_ane_patches {
                    let task = AneStreamTask {
                        idx,
                        image: rgb_img.clone(),
                        is_table,
                        n_patches: np,
                    };
                    if is_table {
                        deferred_ane_tables.push(task);
                    } else {
                        feed_q.push(task);
                    }
                } else {
                    gpu_only_indices.push(idx);
                }

                entry_index.insert((page_idx, j), idx);
                tracing::debug!(
                    "entry page={} label={} bbox={:?}",
                    page_idx,
                    block.label,
                    block.bbox
                );
                entries.push(VlmEntry {
                    page: page_idx,
                    block: j,
                    image: rgb_img,
                    prompt,
                    figure_token_map,
                    content: String::new(),
                });
            }
            page_blocks.push(merged);
        }
        for t in deferred_ane_tables.drain(..) {
            feed_q.push(t);
        }
        feed_q.seal_and_sort();
        tracing::info!(
            "逐页 LayoutV4 完成: pages={} entries={} 用时 {:.2}s (ANE 已同步预热)",
            pages.len(),
            entries.len(),
            t_layout.elapsed().as_secs_f32()
        );

        let items: Vec<(&DynamicImage, &str, bool)> = entries
            .iter()
            .map(|e| {
                let is_table = page_blocks[e.page][e.block].label == "table";
                (&e.image, e.prompt.as_str(), !is_table)
            })
            .collect();
        let texts = vl_model.generate_batch_consume_stream(
            &items,
            gpu_only_indices,
            if ane_vision.is_some() {
                Some(std::sync::Arc::clone(&feed_q))
            } else {
                None
            },
            rx_ready,
            ane_handles,
            max_new_tokens,
            min_pixels,
            max_pixels,
            vl_config,
            tokenizer,
        )?;
        for (e, text) in entries.iter_mut().zip(texts) {
            e.content = text;
        }
        Ok(())
    })?;

    // 组装每页解析结果。
    let mut pages_final: Vec<Vec<FinalBlock>> = Vec::new();
    let mut image_path_to_content: HashMap<String, String> = HashMap::new();
    let mut entry_lookup: HashMap<(usize, usize), &VlmEntry> = HashMap::new();
    for e in &entries {
        entry_lookup.insert((e.page, e.block), e);
    }

    for (page_idx, blocks) in page_blocks.iter().enumerate() {
        let mut final_blocks: Vec<FinalBlock> = Vec::new();
        for (j, block) in blocks.iter().enumerate() {
            let mut content = String::new();
            if let Some(entry) = entry_lookup.get(&(page_idx, j)) {
                let mut result_str = entry.content.clone();
                let min_count = if block.label == "table" { 5000 } else { 50 };
                result_str = table::truncate_repetitive_content(&result_str, min_count);
                if (result_str.contains("\\(") && result_str.contains("\\)"))
                    || (result_str.contains("\\[") && result_str.contains("\\]"))
                {
                    result_str = result_str.replace('$', "");
                    result_str = result_str
                        .replace("\\(", " $ ")
                        .replace("\\)", " $")
                        .replace("\\[\\[", "\\[")
                        .replace("\\]\\]", "\\]")
                        .replace("\\[", " $$ ")
                        .replace("\\]", " $$ ");
                    if block.label == "formula_number" {
                        result_str = result_str.replace('$', "");
                    }
                }
                if block.label == "table" {
                    let html_str = table::convert_otsl_to_html(&result_str);
                    if !html_str.is_empty() {
                        result_str = html_str;
                    }
                }
                content = result_str;
            }
            let fb = FinalBlock {
                label: block.label.clone(),
                bbox: block.bbox,
                content,
                image_path: None,
                image: None,
                title_level: None,
                group_id: block.group_id.map(|g| g as usize),
                global_block_id: 0,
                global_group_id: 0,
            };
            final_blocks.push(fb);

            if vis_image_labels.contains(&block.label.as_str()) {
                if let Some(block_img) = &block.img {
                    let img_path = construct_img_path(&block.label, &block.bbox);
                    image_path_to_content
                        .insert(img_path.clone(), final_blocks.last().unwrap().content.clone());
                    if drop_figures_set.contains(&img_path) {
                        final_blocks.pop();
                        continue;
                    }
                    let last = final_blocks.last_mut().unwrap();
                    last.image_path = Some(img_path);
                    last.image = Some(block_img.clone());
                }
            }
        }
        pages_final.push(final_blocks);
    }

    // untokenize 需要每个表格块的 figure_token_map：按 (页, 块下标) 重新绑定。
    // final_blocks 与原 blocks 一一对应（被 drop 的图块除外，table 不在其中），
    // 因此用 (page, block_index) → entry 查找，并以 label 顺序对齐到最终列表。
    {
        for (page_idx, fin) in pages_final.iter_mut().enumerate() {
            // 页内 table 块按最终列表顺序对应原 blocks 中 table 块的 entry 顺序。
            let mut table_entries: Vec<&VlmEntry> = Vec::new();
            for (j, block) in page_blocks[page_idx].iter().enumerate() {
                if block.label == "table" {
                    if let Some(e) = entry_lookup.get(&(page_idx, j)) {
                        table_entries.push(e);
                    }
                }
            }
            let mut t = 0;
            for fb in fin.iter_mut() {
                if fb.label == "table" {
                    if t < table_entries.len() {
                        fb.content = table::untokenize_figure_of_table(
                            &fb.content.clone(),
                            &table_entries[t].figure_token_map,
                            &image_path_to_content,
                        );
                    }
                    t += 1;
                }
            }
        }
    }

    // 全局 id 赋值（页序）。
    {
        let mut gid = 0usize;
        for page in pages_final.iter_mut() {
            for b in page.iter_mut() {
                b.global_block_id = gid;
                b.global_group_id = gid;
                gid += 1;
            }
        }
    }

    if let Ok(dump_dir) = std::env::var("DOCKIT_DUMP_ENGINE_INPUT") {
        let dump_path = Path::new(&dump_dir);
        std::fs::create_dir_all(dump_path)?;
        let mut pages_json: Vec<serde_json::Value> = Vec::new();
        for (page_idx, fin) in pages_final.iter().enumerate() {
            let page_img = &pages[page_idx];
            let (pw, ph) = (page_img.width() as f64, page_img.height() as f64);
            let mut blocks_json: Vec<serde_json::Value> = Vec::new();
            for b in fin.iter() {
                let norm = |v: i32, size: f64| -> i64 {
                    ((v as f64) / size * 1000.0).round_ties_even() as i64
                };
                blocks_json.push(serde_json::json!({
                    "block_label": b.label,
                    "block_bbox": [
                        norm(b.bbox[0], pw).clamp(0, 1000),
                        norm(b.bbox[1], ph).clamp(0, 1000),
                        norm(b.bbox[2], pw).clamp(0, 1000),
                        norm(b.bbox[3], ph).clamp(0, 1000),
                    ],
                    "block_content": b.content,
                }));
            }
            page_img.save(dump_path.join(format!("page_{page_idx}.png")))?;
            pages_json.push(serde_json::json!({
                "parsing_res_list": blocks_json,
                "width": page_img.width(),
                "height": page_img.height(),
                "input_path": input_path_label,
                "page_index": page_idx,
                "page_count": pages.len(),
            }));
        }
        std::fs::write(
            dump_path.join("pages.json"),
            serde_json::to_string(&pages_json)?,
        )?;
    }

    // 多页文档且模型包可用时走 doc_postprocess 引擎（与官方 restructure_pages 等价）。
    if pages_final.len() > 1 && docpost_dir.join("bundle.json").exists() {
        return run_pdf_with_engine(
            input_path_label,
            stem,
            pages,
            &pages_final,
            docpost_dir,
        );
    }

    restructure::merge_tables_across_pages(&mut pages_final);
    restructure::assign_levels(&mut pages_final);

    let all_blocks: Vec<FinalBlock> = pages_final.into_iter().flatten().collect();
    let (markdown_text, mut markdown_images) =
        markdown::blocks_to_markdown(&all_blocks, first_page_width);
    // imgs_in_doc 图片也并入 markdown_images（同名覆盖）。
    {
        let mut seen: HashSet<String> = markdown_images.iter().map(|(p, _)| p.clone()).collect();
        let mut by_path: HashMap<String, usize> = markdown_images
            .iter()
            .enumerate()
            .map(|(i, (p, _))| (p.clone(), i))
            .collect();
        for doc_img in &all_imgs_in_doc {
            if let Some(&i) = by_path.get(&doc_img.path) {
                markdown_images[i].1 = doc_img.img.clone();
            } else if seen.insert(doc_img.path.clone()) {
                by_path.insert(doc_img.path.clone(), markdown_images.len());
                markdown_images.push((doc_img.path.clone(), doc_img.img.clone()));
            }
        }
    }

    Ok(PdfOutput {
        markdown: markdown_text,
        images: markdown_images,
        page_count: pages.len(),
    })
}

pub struct Models {
    pub layout: LayoutV4Model,
    pub vl: PaddleOcrVlModel,
    pub vl_config: crate::models::paddleocr_vl::ModelConfig,
    pub tokenizer: tokenizers::Tokenizer,
}

fn run_pdf_with_engine(
    input_path_label: &str,
    stem: &str,
    pages: &[DynamicImage],
    pages_final: &[Vec<FinalBlock>],
    docpost_dir: &Path,
) -> Result<PdfOutput> {
    use docpost::features::GrayImage;
    use docpost::textutil::py_round;
    use serde_json::json;

    let model_settings = json!({
        "use_doc_preprocessor": false,
        "use_layout_detection": true,
        "use_chart_recognition": false,
        "use_seal_recognition": false,
        "use_ocr_for_image_block": false,
        "format_block_content": false,
        "merge_layout_blocks": true,
        "use_layout_deform": false,
        "markdown_ignore_labels": [
            "number", "footnote", "header", "header_image",
            "footer", "footer_image", "aside_text"
        ],
    });
    let mut input_pages: Vec<serde_json::Value> = Vec::new();
    for (page_idx, fin) in pages_final.iter().enumerate() {
        let page_img = &pages[page_idx];
        let (pw, ph) = (page_img.width() as f64, page_img.height() as f64);
        let norm = |v: i32, size: f64| -> i64 {
            py_round(v as f64 / size * 1000.0).clamp(0.0, 1000.0) as i64
        };
        let blocks_json: Vec<serde_json::Value> = fin
            .iter()
            .map(|b| {
                json!({
                    "block_label": b.label,
                    "block_bbox": [
                        norm(b.bbox[0], pw),
                        norm(b.bbox[1], ph),
                        norm(b.bbox[2], pw),
                        norm(b.bbox[3], ph),
                    ],
                    "block_content": b.content,
                })
            })
            .collect();
        input_pages.push(json!({
            "parsing_res_list": blocks_json,
            "width": page_img.width(),
            "height": page_img.height(),
            "model_settings": model_settings.clone(),
            "input_path": input_path_label,
            "page_index": page_idx,
            "page_count": pages_final.len(),
        }));
    }
    let grays: Vec<Option<GrayImage>> = pages
        .iter()
        .map(|img| Some(GrayImage::from_rgb8(&img.to_rgb8())))
        .collect();
    let gray_fn = |pi: usize| -> Option<GrayImage> { grays.get(pi).cloned().flatten() };
    let mut measurements = docpost::features::Measurements {
        lines: HashMap::new(),
    };
    let features_map =
        docpost::features::heading_features(&input_pages, &gray_fn, Some(&mut measurements));
    let mut features_obj = serde_json::Map::new();
    for (k, v) in features_map {
        features_obj.insert(k, v);
    }
    let visual = json!({ "features": features_obj });

    let ctx = docpost::Ctx::new(docpost_dir.to_path_buf());
    let mut raw_pages = input_pages.clone();
    docpost::math_boundaries::apply(&mut raw_pages);
    *ctx.raw_pages.borrow_mut() = Some(serde_json::Value::Array(raw_pages.clone()));
    *ctx.input_pages.borrow_mut() =
        Some((stem.to_string(), serde_json::Value::Array(raw_pages.clone())));

    let mut heading_pages = raw_pages.clone();
    let (mut prepared, mut final_pages, _log) =
        docpost::postprocess::process_in_memory(&ctx, stem, &mut heading_pages, &visual);
    docpost::annotators::annotate_identity(&raw_pages, &mut prepared, &mut final_pages);
    docpost::annotators::annotate_integrity(&raw_pages, &mut prepared, &mut final_pages);
    docpost::annotators::annotate_source_text_structure(
        &raw_pages,
        &mut prepared,
        &mut final_pages,
    );
    docpost::tables_stage::apply(&ctx, &mut prepared, &mut final_pages)?;

    let mut text_features: HashMap<String, serde_json::Value> = HashMap::new();
    let mut label_features: HashMap<String, serde_json::Value> = HashMap::new();
    docpost::features::line_features(
        &prepared,
        &gray_fn,
        &mut text_features,
        &mut label_features,
        Some(&measurements),
    )?;
    let mut visual_map = serde_json::Map::new();
    for (k, v) in text_features {
        visual_map.insert(k, v);
    }
    let mut labels_map = serde_json::Map::new();
    for (k, v) in label_features {
        labels_map.insert(k, v);
    }
    let _ = docpost::text_stage::process(
        &ctx,
        &mut prepared,
        &mut final_pages,
        &mut visual_map,
        &mut labels_map,
    );
    let _ = docpost::extras::apply(&ctx, &raw_pages, &mut final_pages);
    let rendered = docpost::renderer::render(&final_pages);
    let (markdown_text, _repairs) = docpost::extras::markdown_repairs(&rendered, &ctx, true);

    let mut out_images: Vec<(String, DynamicImage)> = Vec::new();
    {
        use std::sync::LazyLock;
        static RE_IMG_REF: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
            fancy_regex::Regex::new(r"page(\d+)_(\d+)_(\d+)_(\d+)_(\d+)\.jpg").unwrap()
        });
        let mut seen: HashSet<String> = HashSet::new();
        for caps in RE_IMG_REF.captures_iter(&markdown_text).filter_map(|c| c.ok()) {
            let m = caps.get(0).unwrap();
            let name = m.as_str().to_string();
            if !seen.insert(name.clone()) {
                continue;
            }
            let pi: usize = caps.get(1).unwrap().as_str().parse().unwrap_or(0);
            if pi == 0 || pi > pages.len() {
                continue;
            }
            let (x1, y1, x2, y2): (i64, i64, i64, i64) = (
                caps.get(2).unwrap().as_str().parse().unwrap_or(0),
                caps.get(3).unwrap().as_str().parse().unwrap_or(0),
                caps.get(4).unwrap().as_str().parse().unwrap_or(0),
                caps.get(5).unwrap().as_str().parse().unwrap_or(0),
            );
            let img = &pages[pi - 1];
            let (iw, ih) = (img.width() as f64, img.height() as f64);
            let bx1 = (py_round(x1 as f64 / 1000.0 * iw) as i64).clamp(0, img.width() as i64);
            let by1 = (py_round(y1 as f64 / 1000.0 * ih) as i64).clamp(0, img.height() as i64);
            let bx2 = (py_round(x2 as f64 / 1000.0 * iw) as i64).clamp(0, img.width() as i64);
            let by2 = (py_round(y2 as f64 / 1000.0 * ih) as i64).clamp(0, img.height() as i64);
            if bx2 <= bx1 || by2 <= by1 {
                continue;
            }
            let rgb = img.to_rgb8();
            let crop = image::imageops::crop_imm(
                &rgb,
                bx1 as u32,
                by1 as u32,
                (bx2 - bx1) as u32,
                (by2 - by1) as u32,
            );
            out_images.push((format!("imgs/{name}"), DynamicImage::ImageRgb8(crop.to_image())));
        }
    }
    Ok(PdfOutput {
        markdown: markdown_text,
        images: out_images,
        page_count: pages.len(),
    })
}

pub fn load_models(vlm_dir: &Path, layout_dir: &Path) -> Result<Models> {
    let vl_config = load_config(vlm_dir)?;
    let tokenizer = load_tokenizer(vlm_dir)?;
    let vl = PaddleOcrVlModel::load(vlm_dir, &vl_config)?;
    let layout = LayoutV4Model::load(layout_dir)?;
    Ok(Models {
        layout,
        vl,
        vl_config,
        tokenizer,
    })
}
