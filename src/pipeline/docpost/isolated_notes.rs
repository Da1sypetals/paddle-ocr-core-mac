use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox, obj_mut};
use super::text_graph::is_text;
use super::textutil::{median_or, py_trim};

static RE_EXPLICIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:Source\s*:|Notes?\s*:|[注註]\s*[:：])").unwrap());
static RE_NUMBERED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d{1,2}/\s+").unwrap());

pub fn apply(pre: &mut [Value], final_pages: &mut [Value], visual: &Map<String, Value>) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        let ph = pre[pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let fonts: Vec<f64> = dblocks(&pre[pi])
            .iter()
            .enumerate()
            .filter(|(_, b)| is_text(dlabel(b)) && dcontent(b).chars().count() > 100)
            .filter_map(|(i, _)| {
                visual
                    .get(&format!("{pi}:{i}"))
                    .and_then(|v| v.get("font"))
                    .and_then(|x| x.as_f64())
                    .filter(|f| *f != 0.0)
            })
            .collect();
        let median = if fonts.is_empty() { 0.0 } else { median_or(&fonts, 0.0) };
        for bi in 0..dblocks(&pre[pi]).len() {
            let a = dblocks(&pre[pi])[bi].clone();
            let b = dblocks(&final_pages[pi])[bi].clone();
            if !is_text(dlabel(&a)) || !is_text(dlabel(&b)) {
                continue;
            }
            let s = py_trim(dcontent(&a)).to_string();
            let v = visual.get(&format!("{pi}:{bi}"));
            let font = v
                .and_then(|x| x.get("font"))
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0);
            let bx = dbbox(&a);
            let explicit = RE_EXPLICIT.is_match(&s).unwrap_or(false);
            let numbered = RE_NUMBERED.is_match(&s).unwrap_or(false) && bx[1] / ph > 0.6;
            let small = median != 0.0
                && font != 0.0
                && font < 0.79 * median
                && bx[1] / ph > 0.68
                && (bx[3] - bx[1]) / ph < 0.16;
            let _ = small;
            if numbered || (explicit && median != 0.0 && font != 0.0 && font < 0.9 * median) {
                obj_mut(&mut dblocks_mut(&mut pre[pi])[bi])
                    .insert("_isolated_note".to_string(), json!(true));
                obj_mut(&mut dblocks_mut(&mut final_pages[pi])[bi])
                    .insert("_isolated_note".to_string(), json!(true));
                logs.push(json!({
                    "kind": "isolated_note_track",
                    "page": pi + 1,
                    "index": bi,
                }));
            }
        }
    }
    logs
}
