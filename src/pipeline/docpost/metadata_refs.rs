use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::text_features::{dblocks_mut, dcontent, dlabel, dbbox, obj_mut};
use super::text_graph::join;
use super::textutil::py_trim;

static RE_DATE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\d{3,4}\s*[-~～–—－]\s*\d{0,4}\s*[A-Za-z\u{4e00}-\u{9fff}]{1,20}\s*$").unwrap()
});
static RE_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:→|⇒)\s*(?:[①-⑳\d]+[\s·・.,、/～~–—－\-]*)+$").unwrap()
});

pub fn apply(pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        let pw = pre[pi].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ph = pre[pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let seq: Vec<(usize, String, String, [f64; 4])> = super::text_features::dblocks(&pre[pi])
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                !py_trim(dcontent(b)).is_empty()
                    && !matches!(
                        dlabel(b),
                        "number" | "header" | "footer" | "footnote" | "aside_text"
                    )
            })
            .map(|(i, b)| {
                (
                    i,
                    dlabel(b).to_string(),
                    py_trim(dcontent(b)).to_string(),
                    dbbox(b),
                )
            })
            .collect();
        for w in seq.windows(2) {
            let (ai, alab, x, ab) = &w[0];
            let (bi, blab, y, bb) = &w[1];
            if !matches!(alab.as_str(), "text" | "figure_title" | "vision_footnote")
                || !matches!(blab.as_str(), "text" | "figure_title" | "vision_footnote")
                || !RE_DATE.is_match(x).unwrap_or(false)
                || !RE_REF.is_match(y).unwrap_or(false)
            {
                continue;
            }
            if bb[0] < ab[0] + pw * 0.15 || bb[1] > ab[3] - ph * 0.15 {
                continue;
            }
            for pages in [&mut *pre, &mut *final_pages] {
                {
                    let obj = obj_mut(&mut dblocks_mut(&mut pages[pi])[*ai]);
                    obj.insert("block_content".to_string(), json!(join(x, y)));
                    obj.insert("_text_region".to_string(), json!("biographic_reference"));
                }
                {
                    let obj = obj_mut(&mut dblocks_mut(&mut pages[pi])[*bi]);
                    obj.insert("block_content".to_string(), json!(""));
                    obj.insert("_text_region".to_string(), json!("biographic_reference"));
                }
            }
            logs.push(json!({
                "kind": "biographic_reference",
                "page": pi + 1,
                "from": ai,
                "to": bi,
            }));
        }
    }
    logs
}
