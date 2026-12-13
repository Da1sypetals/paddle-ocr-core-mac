use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::layout_text;
use super::text_features::{dblocks_mut, dcontent, dlabel, dbbox, obj_mut, visual_f64, visual_truthy};
use super::text_graph::{end_search, is_text, join};
use super::textutil::py_trim;
use super::Ctx;

static RE_NEW_CAPTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:[图圖表]\s*\d|(?:Figure|Fig\.?|Table)\s*\d|[注註]\s*[:：]|Note\s*:)").unwrap()
});
static RE_SEE_END: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:see|in|of|on|and)\s*$").unwrap());

const STREAM_LABELS: &[&str] = &["figure_title", "vision_footnote"];
const STREAM_SKIP: &[&str] = &[
    "header",
    "footer",
    "number",
    "footnote",
    "aside_text",
    "header_image",
    "footer_image",
    "image",
    "chart",
    "display_formula",
    "formula_number",
];

pub fn apply(
    ctx: &Ctx,
    pre: &mut [Value],
    final_pages: &mut [Value],
    visual: &Map<String, Value>,
    mode: &str,
) -> Vec<Value> {
    let paired_columns = ctx.config.paired_caption_columns;
    let flat: Vec<(usize, usize, String, String, [f64; 4])> = pre
        .iter()
        .enumerate()
        .flat_map(|(pi, p)| {
            super::text_features::dblocks(p)
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    !STREAM_SKIP.contains(&dlabel(b)) && !py_trim(dcontent(b)).is_empty()
                })
                .map(move |(bi, b)| (pi, bi, dlabel(b).to_string(), dcontent(b).to_string(), dbbox(b)))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut logs: Vec<Value> = Vec::new();
    for w in flat.windows(2) {
        let (pi, bi, alab, acontent, abox) = &w[0];
        let (pj, bj, blab, bcontent, bbox) = &w[1];
        if !STREAM_LABELS.contains(&alab.as_str()) && !STREAM_LABELS.contains(&blab.as_str()) {
            continue;
        }
        if !(is_text(alab) || STREAM_LABELS.contains(&alab.as_str()))
            || !(is_text(blab) || STREAM_LABELS.contains(&blab.as_str()))
        {
            continue;
        }
        let x = py_trim(acontent).to_string();
        let y = py_trim(bcontent).to_string();
        let (pw_i, ph_i) = (
            pre[*pi].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0),
            pre[*pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0),
        );
        let (pw_j, ph_j) = (
            pre[*pj].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0),
            pre[*pj].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0),
        );
        let (ax, _ay, ar, ab) = (abox[0] / pw_i, abox[1] / ph_i, abox[2] / pw_i, abox[3] / ph_i);
        let (bx, by, br, _bb) = (bbox[0] / pw_j, bbox[1] / ph_j, bbox[2] / pw_j, bbox[3] / ph_j);
        let cross = *pj == *pi + 1;
        let column = (mode == "columns"
            || (paired_columns && alab == "vision_footnote" && blab == "vision_footnote"))
            && *pj == *pi
            && bx > ax + 0.15
            && by < ab - 0.15;
        let paired = column
            && alab == "vision_footnote"
            && blab == "vision_footnote"
            && ab > 0.72
            && by < 0.25;
        if !(cross || column)
            || x.chars().count() < if paired { 8 } else { 15 }
            || y.chars().count() < 5
            || end_search(&layout_text::ending(&x))
            || x.ends_with(':')
            || x.ends_with('：')
        {
            continue;
        }
        if (layout_text::new_item(ctx, &y)
            || RE_NEW_CAPTION.is_match(&y).unwrap_or(false))
            && !RE_SEE_END.is_match(&x).unwrap_or(false)
        {
            continue;
        }
        let av = visual.get(&format!("{pi}:{bi}"));
        let bv = visual.get(&format!("{pj}:{bj}"));
        let (af, bf) = (
            av.and_then(|v| v.get("font")).and_then(|v| v.as_f64()).unwrap_or(0.0),
            bv.and_then(|v| v.get("font")).and_then(|v| v.as_f64()).unwrap_or(0.0),
        );
        if af == 0.0
            || bf == 0.0
            || !(0.72..1.4).contains(&(af / bf))
            || av.map(|v| visual_truthy(v, "rotated")).unwrap_or(false)
            || bv.map(|v| visual_truthy(v, "rotated")).unwrap_or(false)
        {
            continue;
        }
        let avd = av.cloned().unwrap_or_else(|| json!({}));
        let bvd = bv.cloned().unwrap_or_else(|| json!({}));
        if visual_f64(&avd, "last_right", 9.0) > 3.0 || visual_f64(&bvd, "first_left", 9.0) > 1.5 {
            continue;
        }
        if cross && (ab < 0.68 || by > 0.35) {
            continue;
        }
        if cross
            && (ar - ax).min(br - bx) / (ar - ax).max(br - bx) < 0.55
        {
            continue;
        }
        for pages in [&mut *pre, &mut *final_pages] {
            let aa_id = dblocks_mut(&mut pages[*pi])[*bi]
                .get("global_block_id")
                .cloned();
            let bb_id = dblocks_mut(&mut pages[*pj])[*bj]
                .get("global_block_id")
                .cloned();
            {
                let obj = obj_mut(&mut dblocks_mut(&mut pages[*pi])[*bi]);
                obj.insert("block_label".to_string(), json!("text"));
                obj.insert("block_content".to_string(), json!(join(&x, &y)));
                obj.insert("_text_region".to_string(), json!("caption_note_continuation"));
                if let Some(id) = aa_id {
                    obj.insert("global_group_id".to_string(), id);
                }
            }
            {
                let obj = obj_mut(&mut dblocks_mut(&mut pages[*pj])[*bj]);
                obj.insert("block_content".to_string(), json!(""));
                obj.insert("_text_region".to_string(), json!("caption_note_continuation"));
                if let Some(id) = bb_id {
                    obj.insert("global_group_id".to_string(), id);
                }
            }
        }
        logs.push(json!({
            "kind": "caption_note_continuation",
            "from": [pi + 1, bi],
            "to": [pj + 1, bj],
        }));
    }
    logs
}
