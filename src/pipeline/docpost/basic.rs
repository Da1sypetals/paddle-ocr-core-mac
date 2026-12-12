use serde_json::{json, Map, Value};

use super::block::{bbox_to_i64, Block, ResPage};
use super::merge_table;
use super::title_level;
use super::Ctx;

/// `re.sub(r"^#+\s", "", content)`（仅字符串起始）。
fn strip_heading_prefix(content: &str) -> String {
    let mut idx = 0usize;
    for c in content.chars() {
        if c == '#' {
            idx += c.len_utf8();
        } else {
            break;
        }
    }
    if idx > 0 {
        if let Some(c) = content[idx..].chars().next() {
            if c.is_whitespace() {
                return content[idx + c.len_utf8()..].to_string();
            }
        }
    }
    content.to_string()
}

fn get_img_obj(block: &Value, model_settings: &Value) -> Option<Value> {
    if let Some(img) = block.get("image") {
        if !img.is_null() {
            return Some(img.clone());
        }
    }
    let label = block.get("block_label").and_then(|v| v.as_str()).unwrap_or("");
    let use_chart = model_settings
        .get("use_chart_recognition")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if label == "image" || label == "seal" || (label == "chart" && !use_chart) {
        let bbox = block
            .get("block_bbox")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let bb = bbox_to_i64(&bbox);
        let path = crate::pipeline::blocks::construct_img_path(
            label,
            &[bb[0] as i32, bb[1] as i32, bb[2] as i32, bb[3] as i32],
        );
        return Some(json!({"path": path, "img": Value::Null}));
    }
    None
}

/// 对应 `_basic_restructure_pages`（concatenate_pages=False）。
pub fn basic_restructure_pages(ctx: &Ctx, pages: &[Value]) -> Vec<ResPage> {
    let mut global_block_id: i64 = 0;
    let mut res_pages: Vec<ResPage> = Vec::new();
    for page in pages {
        let model_settings = page
            .get("model_settings")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let mut blocks: Vec<Block> = Vec::new();
        if let Some(list) = page.get("parsing_res_list").and_then(|v| v.as_array()) {
            for b in list {
                let label = b
                    .get("block_label")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let bbox = b
                    .get("block_bbox")
                    .and_then(|v| v.as_array())
                    .map(|a| bbox_to_i64(a))
                    .unwrap_or([0; 4]);
                let content = strip_heading_prefix(
                    b.get("block_content").and_then(|v| v.as_str()).unwrap_or(""),
                );
                let mut block = Block::new(&label, bbox, content);
                block.polygon_points = b.get("block_polygon_points").cloned();
                block.quad = b.get("block_quad").cloned();
                block.group_id = b.get("group_id").and_then(|v| v.as_i64());
                block.image = get_img_obj(b, &model_settings);
                block.global_block_id = Some(global_block_id);
                block.global_group_id = Some(global_block_id);
                global_block_id += 1;
                blocks.push(block);
            }
        }
        let mut fields: Map<String, Value> = Map::new();
        for key in ["width", "height", "model_settings", "input_path", "page_index", "page_count"] {
            if let Some(v) = page.get(key) {
                fields.insert(key.to_string(), v.clone());
            }
        }
        if !fields.contains_key("model_settings") {
            fields.insert("model_settings".to_string(), model_settings);
        }
        res_pages.push(ResPage { fields, blocks });
    }
    let mut blocks_by_page: Vec<Vec<Block>> = res_pages.iter().map(|p| p.blocks.clone()).collect();
    merge_table::merge_tables_across_pages(
        &mut blocks_by_page,
        &|text: &str| ctx.readonly_soup(text),
        &|prev, curr| merge_table::cached_table_merger(prev, curr),
    );
    title_level::assign_levels_to_parsing_res(&mut blocks_by_page);
    for (page, blocks) in res_pages.iter_mut().zip(blocks_by_page) {
        page.blocks = blocks;
    }
    res_pages
}
