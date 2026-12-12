use serde_json::{json, Value};

use super::text_features::{dblocks, dcontent, dlabel, obj_mut};

pub fn apply(final_pages: &mut [Value]) -> Vec<Value> {
    let any_visual = final_pages
        .iter()
        .flat_map(|p| dblocks(p).iter())
        .any(|b| matches!(dlabel(b), "image" | "chart" | "seal"));
    if any_visual {
        return Vec::new();
    }
    let mut events: Vec<Value> = Vec::new();
    for pi in 0..final_pages.len() {
        for bi in 0..dblocks(&final_pages[pi]).len() {
            let lab = dlabel(&dblocks(&final_pages[pi])[bi]).to_string();
            if matches!(lab.as_str(), "header_image" | "footer_image") {
                events.push(json!({
                    "kind": "marginal_figure_kept",
                    "page": pi + 1,
                    "index": bi,
                    "label": lab,
                }));
                let blk = &mut super::text_features::dblocks_mut(&mut final_pages[pi])[bi];
                obj_mut(blk).insert("block_label".to_string(), json!("image"));
                let is_dict = blk
                    .get("image")
                    .map(|v| v.is_object())
                    .unwrap_or(false);
                if !is_dict {
                    obj_mut(blk).insert(
                        "image".to_string(),
                        json!({"path": format!("page{}_marginal_{}.jpg", pi + 1, bi), "img": null}),
                    );
                }
                let _ = dcontent(blk);
            }
        }
    }
    events
}
