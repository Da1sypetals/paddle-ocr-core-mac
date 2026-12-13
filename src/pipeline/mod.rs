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
    smart_resize, spawn_ane_vision_pipeline, AneFeedQueue, AneStreamTask, PaddleOcrVlModel,
};
use blocks::{construct_img_path, DocImage, PageBlock};
use markdown::FinalBlock;

const IMAGE_LABELS: &[&str] = &["image", "header_image", "footer_image"];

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

pub fn write_pdf_output(output: &PdfOutput, output_dir: &Path, stem: &str) -> Result<PathBuf> {
    std::fs::create_dir_all(output_dir)?;
    for (rel_path, img) in &output.images {
        let dest = output_dir.join(rel_path);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // 与官方一致：PIL 默认 JPEG 质量 75（save 默认值），此处显式指定。
        let mut file = std::fs::File::create(&dest)?;
        let mut encoder =
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 75);
        img.write_with_encoder(encoder)?;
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
    mut progress_cb: Option<&mut dyn FnMut(f64)>,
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
                if let Some(cb) = progress_cb.as_deref_mut() {
                    cb(0.05 * (page_idx + 1) as f64 / pages.len().max(1) as f64);
                }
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
            if let Some(cb) = progress_cb.as_deref_mut() {
                cb(0.05 * (page_idx + 1) as f64 / pages.len().max(1) as f64);
            }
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
        let mut batch_cb = |done: usize, total: usize| {
            if let Some(cb) = progress_cb.as_deref_mut() {
                cb(0.05 + 0.90 * done as f64 / total.max(1) as f64);
            }
        };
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
            Some(&mut batch_cb),
        )?;
        for (e, text) in entries.iter_mut().zip(texts) {
            e.content = text;
        }
        Ok(())
    })?;
    if let Some(cb) = progress_cb.as_deref_mut() {
        cb(0.95);
    }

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

    // 多页文档且模型包可用时走 doc_postprocess 引擎（与官方 restructure_pages 等价）。
    if pages_final.len() > 1 && docpost_dir.join("bundle.json").exists() {
        return run_pdf_with_engine(
            input_path_label,
            stem,
            pages,
            &pages_final,
            &all_imgs_in_doc,
            docpost_dir,
        );
    }

    restructure::merge_tables_across_pages(&mut pages_final);
    restructure::assign_levels(&mut pages_final);

    // 与官方 restructure_pages 的 _mark_figure_noise_blocks 一致：装饰性小图
    // 块在 Markdown 中省略，块省略后其图片也不保存。
    let mut dropped_paths: HashSet<String> = HashSet::new();
    let all_blocks: Vec<FinalBlock> = if docpost::Config::default().figure_noise {
        let page_sizes: Vec<(i32, i32)> = pages
            .iter()
            .map(|p| (p.width() as i32, p.height() as i32))
            .collect();
        let dropped = figure_noise_dropped(&pages_final, &page_sizes);
        dropped_paths = dropped
            .iter()
            .filter_map(|&(pi, bi)| {
                pages_final
                    .get(pi)
                    .and_then(|b| b.get(bi))
                    .and_then(|b| b.image_path.clone())
            })
            .collect();
        let dropped_ref = &dropped;
        pages_final
            .into_iter()
            .enumerate()
            .flat_map(|(pi, blocks)| {
                blocks
                    .into_iter()
                    .enumerate()
                    .filter(move |(bi, _)| !dropped_ref.contains(&(pi, *bi)))
                    .map(|(_, b)| b)
            })
            .collect()
    } else {
        pages_final.into_iter().flatten().collect()
    };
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

    // 与官方 result.py 一致：被标记丢弃的图片路径从保存集中移除，
    // 同路径被存活块保留或仍被正文引用时除外。
    if !dropped_paths.is_empty() {
        let kept_paths: HashSet<&str> = all_blocks
            .iter()
            .filter_map(|b| b.image_path.as_deref())
            .collect();
        markdown_images.retain(|(p, _)| {
            !dropped_paths.contains(p)
                || kept_paths.contains(p.as_str())
                || markdown_text.contains(p.as_str())
        });
    }

    if let Some(cb) = progress_cb.as_deref_mut() {
        cb(1.0);
    }
    Ok(PdfOutput {
        markdown: markdown_text,
        images: markdown_images,
        page_count: pages.len(),
    })
}

/// 与官方 _mark_figure_noise_blocks 一致：收集图片类块引用（框归一化到
/// 0..1000 网格），按 figure_noise.noise 规则（面积 <400、长宽比 >15、
/// 或面积 <2500 且在其他至少 5 页同位重复）判定装饰性小图，
/// 返回应从 Markdown 省略的 (page_idx, block_idx) 集合。
fn figure_noise_dropped(
    pages_blocks: &[Vec<FinalBlock>],
    page_sizes: &[(i32, i32)],
) -> std::collections::HashSet<(usize, usize)> {
    const IGNORE: [&str; 7] = [
        "number",
        "footnote",
        "header",
        "header_image",
        "footer",
        "footer_image",
        "aside_text",
    ];
    let mut refs: Vec<(i64, [i64; 4])> = Vec::new();
    let mut owners: Vec<(usize, usize)> = Vec::new();
    for (pi, blocks) in pages_blocks.iter().enumerate() {
        let Some(&(pw, ph)) = page_sizes.get(pi) else {
            continue;
        };
        if pw <= 0 || ph <= 0 {
            continue;
        }
        for (bi, b) in blocks.iter().enumerate() {
            if b.image.is_none() || IGNORE.contains(&b.label.as_str()) {
                continue;
            }
            // use_layout_detection 为 true、use_chart_recognition 为 false 时
            // seal 与 chart 同样计入图片类块。
            if !matches!(b.label.as_str(), "image" | "seal" | "chart") {
                continue;
            }
            let norm = |v: i32, size: i32| -> i64 {
                docpost::textutil::py_round(v as f64 / size as f64 * 1000.0)
                    .clamp(0.0, 1000.0) as i64
            };
            refs.push((
                (pi + 1) as i64,
                [
                    norm(b.bbox[0], pw),
                    norm(b.bbox[1], ph),
                    norm(b.bbox[2], pw),
                    norm(b.bbox[3], ph),
                ],
            ));
            owners.push((pi, bi));
        }
    }
    docpost::figure_noise::noise(&refs)
        .into_iter()
        .map(|i| owners[i])
        .collect()
}

fn run_pdf_with_engine(
    input_path_label: &str,
    stem: &str,
    pages: &[DynamicImage],
    pages_final: &[Vec<FinalBlock>],
    imgs_in_doc: &[DocImage],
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
                let mut obj = json!({
                    "block_label": b.label,
                    "block_bbox": [
                        norm(b.bbox[0], pw),
                        norm(b.bbox[1], ph),
                        norm(b.bbox[2], pw),
                        norm(b.bbox[3], ph),
                    ],
                    "block_content": b.content,
                });
                // 官方引擎输入为完整页面字典，title_level/group_id 随块保留；
                // 标题级别在未被 ML 改写的块上靠该字段输出，丢失即回退为一级。
                if let Some(tl) = b.title_level {
                    obj["title_level"] = json!(tl);
                }
                if let Some(gid) = b.group_id {
                    obj["group_id"] = json!(gid);
                }
                obj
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
    // 与官方 _build_postprocessed_page_results 一致：引擎输出块（归一化坐标）
    // 转回像素坐标，图片优先复用基础路径裁剪（键：label + 像素框），未命中且为
    // 图片类块时从原页图像按引擎框裁剪；最后走基础格式化（居中 div、宽度
    // 百分比、img_in_ 命名），不再用引擎渲染器的 pageN_ 裸引用格式。
    let first_page_width = pages.first().map(|p| p.width() as i32).unwrap_or(0);
    let mut engine_pages: Vec<Vec<FinalBlock>> = Vec::new();
    for (page_idx, fin) in final_pages.iter().enumerate() {
        let page_img = &pages[page_idx];
        let (iw, ih) = (page_img.width() as f64, page_img.height() as f64);
        let mut basic_images: Vec<(String, [i32; 4], String, DynamicImage)> = Vec::new();
        for b in &pages_final[page_idx] {
            if let (Some(p), Some(im)) = (&b.image_path, &b.image) {
                if !basic_images
                    .iter()
                    .any(|(l, bb, _, _)| *l == b.label && *bb == b.bbox)
                {
                    basic_images.push((b.label.clone(), b.bbox, p.clone(), im.clone()));
                }
            }
        }
        let mut page_blocks: Vec<FinalBlock> = Vec::new();
        for b in docpost::text_features::dblocks(fin) {
            let label = docpost::text_features::dlabel(b).to_string();
            let nb = docpost::text_features::dbbox(b);
            let bbox = [
                (py_round(nb[0] / 1000.0 * iw) as i64).clamp(0, page_img.width() as i64) as i32,
                (py_round(nb[1] / 1000.0 * ih) as i64).clamp(0, page_img.height() as i64) as i32,
                (py_round(nb[2] / 1000.0 * iw) as i64).clamp(0, page_img.width() as i64) as i32,
                (py_round(nb[3] / 1000.0 * ih) as i64).clamp(0, page_img.height() as i64) as i32,
            ];
            let (mut image_path, mut image) = (None, None);
            // 官方按 (label, 像素框) 精确匹配；本移植的归一化往返可能差 1px，
            // 同标签且各坐标相差不超过 1px 时复用基础路径与图片，避免同图双文件。
            let basic_hit = basic_images
                .iter()
                .find(|(l, bb, _, _)| *l == label && *bb == bbox)
                .or_else(|| {
                    basic_images.iter().find(|(l, bb, _, _)| {
                        *l == label && (0..4).all(|k| (bb[k] - bbox[k]).abs() <= 1)
                    })
                });
            if let Some((_, _, p, im)) = basic_hit {
                image_path = Some(p.clone());
                image = Some(im.clone());
            } else if matches!(label.as_str(), "image" | "seal" | "chart") {
                image_path = Some(construct_img_path(&label, &bbox));
                image = blocks::crop_region(page_img, bbox[0], bbox[1], bbox[2], bbox[3]);
            }
            let title_level = b
                .get("title_level")
                .and_then(|v| v.as_i64())
                .map(|v| v as i32);
            page_blocks.push(FinalBlock {
                label,
                bbox,
                content: docpost::text_features::dcontent(b).to_string(),
                image_path,
                image,
                title_level,
                group_id: None,
                global_block_id: 0,
                global_group_id: 0,
            });
        }
        engine_pages.push(page_blocks);
    }
    // 与官方 restructure_pages 的 _mark_figure_noise_blocks 一致（引擎路径同样适用）。
    let mut dropped_paths: HashSet<String> = HashSet::new();
    if ctx.config.figure_noise {
        let page_sizes: Vec<(i32, i32)> = pages
            .iter()
            .map(|p| (p.width() as i32, p.height() as i32))
            .collect();
        let dropped = figure_noise_dropped(&engine_pages, &page_sizes);
        dropped_paths = dropped
            .iter()
            .filter_map(|&(pi, bi)| {
                engine_pages
                    .get(pi)
                    .and_then(|b| b.get(bi))
                    .and_then(|b| b.image_path.clone())
            })
            .collect();
        for (pi, blocks) in engine_pages.iter_mut().enumerate() {
            let mut i = 0usize;
            blocks.retain(|_| {
                let keep = !dropped.contains(&(pi, i));
                i += 1;
                keep
            });
        }
    }
    let mut all_blocks: Vec<FinalBlock> = engine_pages.into_iter().flatten().collect();
    let mut gid = 0usize;
    for b in all_blocks.iter_mut() {
        b.global_block_id = gid;
        b.global_group_id = gid;
        gid += 1;
    }
    let (rendered, all_images) = markdown::blocks_to_markdown(&all_blocks, first_page_width);
    // 与官方 unified 一致：渲染后做 markdown 修复，再按最终文本引用筛选图片。
    let (markdown_text, _repairs) = docpost::extras::markdown_repairs(&rendered, &ctx, true);
    let mut out_images: Vec<(String, DynamicImage)> = all_images
        .into_iter()
        .filter(|(p, _)| markdown_text.contains(p.as_str()))
        .collect();
    // 与官方 save_to_markdown 一致：imgs_in_doc 全部图片也一并保存（同名覆盖）。
    {
        let mut by_path: HashMap<String, usize> = out_images
            .iter()
            .enumerate()
            .map(|(i, (p, _))| (p.clone(), i))
            .collect();
        for doc_img in imgs_in_doc {
            if let Some(&i) = by_path.get(&doc_img.path) {
                out_images[i].1 = doc_img.img.clone();
            } else {
                by_path.insert(doc_img.path.clone(), out_images.len());
                out_images.push((doc_img.path.clone(), doc_img.img.clone()));
            }
        }
    }
    // 与官方 result.py 一致：被标记丢弃的图片路径从保存集中移除，
    // 同路径被存活块保留或仍被正文引用时除外。
    if !dropped_paths.is_empty() {
        let kept_paths: HashSet<&str> = all_blocks
            .iter()
            .filter_map(|b| b.image_path.as_deref())
            .collect();
        out_images.retain(|(p, _)| {
            !dropped_paths.contains(p)
                || kept_paths.contains(p.as_str())
                || markdown_text.contains(p.as_str())
        });
    }
    Ok(PdfOutput {
        markdown: markdown_text,
        images: out_images,
        page_count: pages.len(),
    })
}
