use std::collections::HashMap;

use serde_json::{json, Map, Value};

/// 对应 PaddleOCRVLBlock 的字段集，额外动态属性放 `extra`。
#[derive(Clone, Debug)]
pub struct Block {
    pub label: String,
    pub bbox: [i64; 4],
    pub content: String,
    pub image: Option<Value>,
    pub polygon_points: Option<Value>,
    pub quad: Option<Value>,
    pub group_id: Option<i64>,
    pub global_block_id: Option<i64>,
    pub global_group_id: Option<i64>,
    pub title_level: Option<i64>,
    pub page_index: Option<usize>,
    pub extra: HashMap<String, Value>,
}

impl Block {
    pub fn new(label: &str, bbox: [i64; 4], content: String) -> Block {
        Block {
            label: label.to_string(),
            bbox,
            content,
            image: None,
            polygon_points: None,
            quad: None,
            group_id: None,
            global_block_id: None,
            global_group_id: None,
            title_level: None,
            page_index: None,
            extra: HashMap::new(),
        }
    }

    pub fn set_extra(&mut self, key: &str, value: Value) {
        self.extra.insert(key.to_string(), value);
    }

    pub fn title_level_or(&self, default: i64) -> i64 {
        self.title_level.unwrap_or(default)
    }
}

/// 对应 basic 重组后的页面结果（dict 字段 + Block 列表）。
#[derive(Clone)]
pub struct ResPage {
    pub fields: Map<String, Value>,
    pub blocks: Vec<Block>,
}

impl ResPage {
    pub fn width(&self) -> i64 {
        self.fields.get("width").and_then(|v| v.as_i64()).unwrap_or(0)
    }

    pub fn height(&self) -> i64 {
        self.fields.get("height").and_then(|v| v.as_i64()).unwrap_or(0)
    }
}

pub fn bbox_to_i64(values: &[Value]) -> [i64; 4] {
    let get = |i: usize| -> i64 {
        values
            .get(i)
            .and_then(|v| v.as_f64())
            .map(|v| v as i64)
            .unwrap_or(0)
    };
    [get(0), get(1), get(2), get(3)]
}

pub fn block_to_dict(block: &Block) -> Value {
    let mut d: Map<String, Value> = Map::new();
    d.insert("block_label".to_string(), json!(block.label));
    d.insert("block_content".to_string(), json!(block.content));
    d.insert(
        "block_bbox".to_string(),
        json!(block.bbox.iter().map(|v| Value::from(*v)).collect::<Vec<_>>()),
    );
    if let Some(p) = &block.polygon_points {
        d.insert("block_polygon_points".to_string(), p.clone());
    }
    if let Some(q) = &block.quad {
        d.insert("block_quad".to_string(), q.clone());
    }
    if let Some(g) = block.group_id {
        d.insert("group_id".to_string(), json!(g));
    }
    if let Some(g) = block.global_block_id {
        d.insert("global_block_id".to_string(), json!(g));
    }
    if let Some(g) = block.global_group_id {
        d.insert("global_group_id".to_string(), json!(g));
    }
    if let Some(t) = block.title_level {
        d.insert("title_level".to_string(), json!(t));
    }
    if let Some(img) = &block.image {
        if let Some(path) = img.get("path") {
            d.insert(
                "image".to_string(),
                json!({"path": path.clone(), "img": Value::Null}),
            );
        }
    }
    Value::Object(d)
}
