use serde_json::{json, Value};

use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox, obj_mut};
use super::textutil::py_trim;

pub fn apply(final_pages: &mut [Value], mode: &str) -> Vec<Value> {
    let mut events: Vec<Value> = Vec::new();
    for pi in 0..final_pages.len() {
        let h = final_pages[pi]
            .get("height")
            .and_then(|v| v.as_f64())
            .filter(|x| *x != 0.0)
            .unwrap_or(1.0);
        for bi in 0..dblocks(&final_pages[pi]).len() {
            let lab = dlabel(&dblocks(&final_pages[pi])[bi]).to_string();
            let txt = py_trim(dcontent(&dblocks(&final_pages[pi])[bi])).to_string();
            if txt.is_empty()
                || !matches!(
                    lab.as_str(),
                    "aside_text" | "header" | "footer" | "number" | "footnote"
                )
            {
                continue;
            }
            let keep = if matches!(lab.as_str(), "number" | "footnote") {
                mode == "all_plus"
            } else if lab == "aside_text" {
                true
            } else if matches!(mode, "all" | "all_plus") {
                true
            } else if mode == "aside_mid" {
                let bx = dbbox(&dblocks(&final_pages[pi])[bi]);
                bx[1] / h > 0.10 && bx[3] / h < 0.90
            } else {
                false
            };
            if keep {
                events.push(json!({
                    "kind": "margin_text_kept",
                    "page": pi + 1,
                    "label": lab,
                }));
                let blk = &mut dblocks_mut(&mut final_pages[pi])[bi];
                obj_mut(blk).insert("block_label".to_string(), json!("text"));
                if txt.starts_with('#') {
                    let content = dcontent(blk).to_string();
                    obj_mut(blk)
                        .insert("block_content".to_string(), json!(format!("\\{content}")));
                }
            }
        }
    }
    events
}
