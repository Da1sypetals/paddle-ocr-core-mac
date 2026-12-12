use serde_json::{json, Value};

use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox, obj_mut};
use super::textutil::py_trim;

fn overlap(a: [f64; 4], b: [f64; 4]) -> f64 {
    (a[3].min(b[3]) - a[1].max(b[1])).max(0.0)
        / (a[3] - a[1]).min(b[3] - b[1]).max(1.0)
}

pub fn apply(final_pages: &mut [Value]) -> Vec<Value> {
    let mut events: Vec<Value> = Vec::new();
    for pi in 0..final_pages.len() {
        let blocks_snapshot: Vec<Value> = dblocks(&final_pages[pi]).to_vec();
        let num_idx: Vec<usize> = blocks_snapshot
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                dlabel(b) == "formula_number" && !py_trim(dcontent(b)).is_empty()
            })
            .map(|(i, _)| i)
            .collect();
        if num_idx.is_empty() {
            continue;
        }
        let num_set: std::collections::HashSet<usize> = num_idx.iter().copied().collect();
        let mut rest: Vec<Value> = blocks_snapshot
            .iter()
            .enumerate()
            .filter(|(i, _)| !num_set.contains(i))
            .map(|(_, b)| b.clone())
            .collect();
        let mut rest_orig_idx: Vec<usize> = (0..blocks_snapshot.len())
            .filter(|i| !num_set.contains(i))
            .collect();
        for &orig_i in &num_idx {
            let mut n = blocks_snapshot[orig_i].clone();
            let nbox = dbbox(&n);
            let mut best: Option<usize> = None;
            let mut bv = 0.3f64;
            for (i, b) in rest.iter().enumerate() {
                if matches!(dlabel(b), "display_formula" | "formula") {
                    let v = overlap(nbox, dbbox(b));
                    if v > bv {
                        bv = v;
                        best = Some(i);
                    }
                }
            }
            let stripped = py_trim(dcontent(&n)).to_string();
            if let Some(obj) = n.as_object_mut() {
                obj.insert("block_label".to_string(), json!("text"));
                obj.insert("block_content".to_string(), json!(stripped));
            }
            if let Some(best_i) = best {
                rest.insert(best_i + 1, n);
                rest_orig_idx.insert(best_i + 1, orig_i);
                events.push(json!({
                    "kind": "formula_number_text",
                    "page": pi + 1,
                    "placed": "after_formula",
                }));
            } else {
                let after_orig = rest_orig_idx
                    .iter()
                    .position(|&oi| oi > orig_i)
                    .map(|pos| pos);
                let at = after_orig.unwrap_or(rest.len());
                rest.insert(at, n);
                rest_orig_idx.insert(at, orig_i);
                events.push(json!({
                    "kind": "formula_number_text",
                    "page": pi + 1,
                    "placed": "original",
                }));
            }
        }
        *dblocks_mut(&mut final_pages[pi]) = rest;
    }
    events
}
