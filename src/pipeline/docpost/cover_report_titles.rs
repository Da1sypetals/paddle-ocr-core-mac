use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::text_features::{dblocks, dcontent, dlabel, obj_mut};
use super::textutil::py_trim;

static RE_REPORT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:\d{4}\s*年?\s*(?:年度|半年度|第[一二三四1-4]季度|中期)?\s*(?:报告|報告|年报|年報)(?:摘要|全文)?|(?:\d{4}\s+)?(?:annual|interim|half[- ]year(?:ly)?)\s+report(?:\s+\d{4})?)$")
        .unwrap()
});

const PASS: &[&str] = &[
    "image",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "number",
    "seal",
    "aside_text",
];

pub fn apply(final_pages: &mut [Value]) -> Vec<Value> {
    if final_pages.is_empty() {
        return Vec::new();
    }
    let blocks_snapshot: Vec<Value> = dblocks(&final_pages[0]).to_vec();
    let order: Vec<usize> = blocks_snapshot
        .iter()
        .enumerate()
        .filter(|(_, b)| !PASS.contains(&dlabel(b)))
        .map(|(i, _)| i)
        .collect();
    let mut drop: Vec<bool> = vec![false; blocks_snapshot.len()];
    let mut events: Vec<Value> = Vec::new();
    for w in order.windows(2) {
        let (i, j) = (w[0], w[1]);
        let a = &blocks_snapshot[i];
        let b = &blocks_snapshot[j];
        if drop[i]
            || dlabel(a) != "doc_title"
            || !matches!(dlabel(b), "doc_title" | "paragraph_title")
        {
            continue;
        }
        let ta = py_trim(dcontent(a)).to_string();
        let tb = py_trim(dcontent(b)).to_string();
        if ta.is_empty()
            || ta.contains('\n')
            || ta.chars().count() > 40
            || !RE_REPORT.is_match(&tb).unwrap_or(false)
        {
            continue;
        }
        let blk = &mut super::text_features::dblocks_mut(&mut final_pages[0])[j];
        obj_mut(blk).insert("block_label".to_string(), json!("text"));
        obj_mut(blk).remove("title_level");
        drop[j] = true;
        events.push(json!({
            "kind": "cover_report_name_under_title",
            "page": 1,
            "title": ta,
            "report": tb,
        }));
    }
    events
}
