use std::collections::HashSet;

use serde_json::{json, Map, Value};

use super::graphic_components;
use super::text_features::{dblocks, dblocks_mut, dlabel};
use super::textutil::py_round;
use super::Ctx;

pub fn apply(ctx: &Ctx, raw_pages: &[Value], final_pages: &mut [Value]) -> Vec<Value> {
    let dir = ctx.family_path("graphic");
    let path = dir.join(format!("fold-{}.safetensors", ctx.fold_for(&dir)));
    let pkg = ctx
        .load_model(&path)
        .unwrap_or_else(|e| panic!("graphic package load failed: {e}"));
    let model = pkg
        .models
        .get("model")
        .unwrap_or_else(|| panic!("graphic package has no model key"));
    let (nodes, edges, x) = graphic_components::extract(raw_pages);
    if x.is_empty() {
        return Vec::new();
    }
    let probs = model.predict_proba_f32(&x);
    let p: Vec<f64> = probs.iter().map(|r| r[1]).collect();
    let mut events: Vec<Value> = Vec::new();
    for g in graphic_components::group(&nodes, &edges, &p, 0.5) {
        let pi = g.page_id - 1;
        if !graphic_components::cover_mark(&raw_pages[pi], &g.event["members"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect::<Vec<_>>(), &g.bbox_norm) {
            continue;
        }
        let originals: HashSet<(i64, i64, i64, i64)> = nodes
            .iter()
            .filter(|n| n.page_id == g.page_id && g.visual_members.contains(&n.block))
            .map(|n| {
                (
                    py_round(n.bbox[0] * 1000.0) as i64,
                    py_round(n.bbox[1] * 1000.0) as i64,
                    py_round(n.bbox[2] * 1000.0) as i64,
                    py_round(n.bbox[3] * 1000.0) as i64,
                )
            })
            .collect();
        let page = &mut final_pages[pi];
        let w = page.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let h = page.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let mut hits: Vec<usize> = Vec::new();
        for (i, b) in dblocks(page).iter().enumerate() {
            if matches!(dlabel(b), "image" | "chart" | "seal") {
                let raw = super::text_features::dbbox(b);
                let scales = [w, h, w, h];
                let bx: (i64, i64, i64, i64) = (
                    py_round(raw[0] / scales[0] * 1000.0).clamp(0.0, 1000.0) as i64,
                    py_round(raw[1] / scales[1] * 1000.0).clamp(0.0, 1000.0) as i64,
                    py_round(raw[2] / scales[2] * 1000.0).clamp(0.0, 1000.0) as i64,
                    py_round(raw[3] / scales[3] * 1000.0).clamp(0.0, 1000.0) as i64,
                );
                if originals.contains(&bx) {
                    hits.push(i);
                }
            }
        }
        if hits.is_empty() {
            continue;
        }
        let keeper_idx = hits[0];
        let scales = [w, h, w, h];
        let new_bbox: Vec<Value> = g
            .bbox_norm
            .iter()
            .zip(scales.iter())
            .map(|(v, s)| json!(v * s / 1000.0))
            .collect();
        dblocks_mut(&mut final_pages[pi])[keeper_idx]
            .as_object_mut()
            .unwrap()
            .insert("block_bbox".to_string(), Value::Array(new_bbox));
        let consumed: HashSet<usize> = hits[1..].iter().copied().collect();
        let blocks = dblocks_mut(&mut final_pages[pi]);
        let kept: Vec<Value> = blocks
            .iter()
            .enumerate()
            .filter(|(i, _)| !consumed.contains(i))
            .map(|(_, b)| b.clone())
            .collect();
        *blocks = kept;
        let mut ev = Map::new();
        ev.insert("kind".to_string(), json!("composite_cover_mark"));
        for (k, v) in g.event.as_object().unwrap() {
            ev.insert(k.clone(), v.clone());
        }
        events.push(Value::Object(ev));
    }
    events
}
