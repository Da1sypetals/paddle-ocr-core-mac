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
use crate::models::paddleocr_vl::{load_config, load_tokenizer, PaddleOcrVlModel};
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

pub fn run_pdf(
    pdf_path: &Path,
    output_dir: &Path,
    layout: &mut LayoutV4Model,
    vl_model: &mut PaddleOcrVlModel,
    vl_config: &crate::models::paddleocr_vl::ModelConfig,
    tokenizer: &tokenizers::Tokenizer,
    renderer: &mut pdf::PdfRenderer,
) -> Result<PathBuf> {
    let pages = renderer.render_pdf(pdf_path)?;
    let stem = pdf_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());

    // 版面检测 + 后处理 + gather_imgs（filter_overlap 之前）。
    struct PagePrep {
        det_boxes: Vec<crate::pipeline::layout_post::DetBox>,
        imgs_in_doc: Vec<DocImage>,
        uniform: bool,
    }
    let mut preps: Vec<PagePrep> = Vec::new();
    let mut first_page_width = 0i32;
    for (page_idx, page) in pages.iter().enumerate() {
        let (w, h) = (page.width() as i32, page.height() as i32);
        if page_idx == 0 {
            first_page_width = w;
        }
        if is_uniform_image(page) {
            preps.push(PagePrep {
                det_boxes: Vec::new(),
                imgs_in_doc: Vec::new(),
                uniform: true,
            });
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
            LAYOUT_THRESHOLD,
        );
        let imgs_in_doc = blocks::gather_imgs(page, &det_boxes);
        preps.push(PagePrep {
            det_boxes,
            imgs_in_doc,
            uniform: false,
        });
    }

    // 每页：filter_overlap → crop → merge → 收集 VLM 条目。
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

    let mut page_blocks: Vec<Vec<PageBlock>> = Vec::new();
    let mut entries: Vec<VlmEntry> = Vec::new();
    let mut entry_index: HashMap<(usize, usize), usize> = HashMap::new();
    let mut drop_figures_set: HashSet<String> = HashSet::new();

    for (page_idx, page) in pages.iter().enumerate() {
        let prep = &preps[page_idx];
        if prep.uniform {
            page_blocks.push(Vec::new());
            continue;
        }
        let filtered = crate::pipeline::layout_post::filter_boxes(&prep.det_boxes);
        let cropped = blocks::crop_by_boxes(page, &filtered);
        let merged = blocks::merge_blocks(cropped, &non_merge_labels);

        let figures: Vec<(String, [i32; 4])> = prep
            .imgs_in_doc
            .iter()
            .map(|d| (d.path.clone(), d.coordinate))
            .collect();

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
            if block.label == "table" {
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
            entry_index.insert((page_idx, j), entries.len());
            tracing::debug!(
                "entry page={} label={} bbox={:?}",
                page_idx,
                block.label,
                block.bbox
            );
            entries.push(VlmEntry {
                page: page_idx,
                block: j,
                image: DynamicImage::ImageRgb8(img_owned.to_rgb8()),
                prompt,
                figure_token_map,
                content: String::new(),
            });
        }
        page_blocks.push(merged);
    }

    // VL 识别（贪心、4096 tokens）：分批解码，权重读取在批内共享。
    const VL_BATCH: usize = 32;
    for chunk in entries.chunks_mut(VL_BATCH) {
        let items: Vec<(&DynamicImage, &str, bool)> = chunk
            .iter()
            .map(|e| {
                let is_table = page_blocks[e.page][e.block].label == "table";
                (&e.image, e.prompt.as_str(), !is_table)
            })
            .collect();
        let texts = vl_model.generate_batch(
            &items,
            MAX_NEW_TOKENS,
            DEFAULT_MIN_PIXELS,
            DEFAULT_MAX_PIXELS,
            vl_config,
            tokenizer,
        )?;
        for (e, text) in chunk.iter_mut().zip(texts) {
            e.content = text;
        }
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
                "input_path": pdf_path.to_string_lossy(),
                "page_index": page_idx,
                "page_count": pages.len(),
            }));
        }
        std::fs::write(
            dump_path.join("pages.json"),
            serde_json::to_string(&pages_json)?,
        )?;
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
        for prep in &preps {
            for doc_img in &prep.imgs_in_doc {
                if let Some(&i) = by_path.get(&doc_img.path) {
                    markdown_images[i].1 = doc_img.img.clone();
                } else if seen.insert(doc_img.path.clone()) {
                    by_path.insert(doc_img.path.clone(), markdown_images.len());
                    markdown_images.push((doc_img.path.clone(), doc_img.img.clone()));
                }
            }
        }
    }

    std::fs::create_dir_all(output_dir)?;
    for (path, img) in &markdown_images {
        let dest = output_dir.join(path);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        img.save(&dest)?;
    }
    let out_md = output_dir.join(format!("{stem}.md"));
    std::fs::write(&out_md, &markdown_text)?;
    Ok(out_md)
}

pub struct Models {
    pub layout: LayoutV4Model,
    pub vl: PaddleOcrVlModel,
    pub vl_config: crate::models::paddleocr_vl::ModelConfig,
    pub tokenizer: tokenizers::Tokenizer,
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
