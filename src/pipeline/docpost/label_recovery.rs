use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::layout_text;
use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox, obj_mut, visual_f64};
use super::text_graph::end_search;
use super::textutil::py_trim;
use super::Ctx;

static RE_DIGITS_WS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d|\s").unwrap());
static RE_LOWER_START: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z」』）)]").unwrap());
static RE_END_PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[。！？.!?]$").unwrap());

const BODY: &[&str] = &["text", "abstract"];

pub fn apply(
    ctx: &Ctx,
    pre: &mut [Value],
    final_pages: &mut [Value],
    visual: &mut Map<String, Value>,
    labels: &mut Map<String, Value>,
) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    let mut repeated: HashMap<String, usize> = HashMap::new();
    for p in pre.iter() {
        for b in dblocks(p) {
            if matches!(dlabel(b), "header" | "footer") {
                let k = RE_DIGITS_WS.replace_all(dcontent(b), "").into_owned();
                *repeated.entry(k).or_insert(0) += 1;
            }
        }
    }
    let promote = |pre: &mut [Value],
                   final_pages: &mut [Value],
                   visual: &mut Map<String, Value>,
                   labels: &mut Map<String, Value>,
                   logs: &mut Vec<Value>,
                   pi: usize,
                   bi: usize,
                   why: &str| {
        for pages in [&mut *pre, &mut *final_pages] {
            obj_mut(&mut dblocks_mut(&mut pages[pi])[bi])
                .insert("block_label".to_string(), json!("text"));
        }
        let key = format!("{pi}:{bi}");
        if let Some(lv) = labels.get(&key).cloned() {
            visual.insert(key, lv);
        }
        logs.push(json!({"kind": why, "page": pi + 1, "index": bi}));
    };
    for pi in 1..pre.len() {
        let prev_h = pre[pi - 1].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ph = pre[pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let src: Vec<(usize, Value)> = dblocks(&pre[pi - 1])
            .iter()
            .enumerate()
            .filter(|(_, b)| BODY.contains(&dlabel(b)) && !py_trim(dcontent(b)).is_empty())
            .map(|(i, b)| (i, b.clone()))
            .collect();
        let Some((ai, a)) = src.last() else { continue };
        let x = layout_text::ending(dcontent(a));
        let av = visual.get(&format!("{}:{}", pi - 1, ai)).cloned().unwrap_or_else(|| json!({}));
        let af = visual_f64(&av, "font", 0.0);
        if x.is_empty()
            || end_search(&x)
            || x.ends_with(':')
            || x.ends_with('：')
            || dbbox(a)[3] < prev_h * 0.65
        {
            continue;
        }
        for bi in 0..dblocks(&pre[pi]).len() {
            let b = dblocks(&pre[pi])[bi].clone();
            let y = py_trim(dcontent(&b)).to_string();
            let lab = dlabel(&b).to_string();
            if (BODY.contains(&lab.as_str()) && !y.is_empty())
                || matches!(lab.as_str(), "paragraph_title" | "doc_title")
            {
                break;
            }
            if !matches!(lab.as_str(), "vision_footnote" | "header" | "figure_title")
                || y.is_empty()
                || dbbox(&b)[1] > ph * 0.4
            {
                continue;
            }
            if !RE_LOWER_START.is_match(&y).unwrap_or(false)
                || y.chars().count() < 5
                || layout_text::new_item(ctx, &y)
            {
                continue;
            }
            if lab == "header"
                && repeated
                    .get(&RE_DIGITS_WS.replace_all(&y, "").into_owned())
                    .copied()
                    .unwrap_or(0)
                    > 1
            {
                continue;
            }
            let bv = labels.get(&format!("{pi}:{bi}")).cloned().unwrap_or_else(|| json!({}));
            let bf = visual_f64(&bv, "font", 0.0);
            if af == 0.0
                || bf == 0.0
                || !(0.75..1.3).contains(&(af / bf))
                || visual_f64(&bv, "first_left", 9.0) > 1.5
            {
                continue;
            }
            if lab == "header" && !RE_END_PUNCT.is_match(&y).unwrap_or(false) {
                continue;
            }
            promote(pre, final_pages, visual, labels, &mut logs, pi, bi, "boundary_prose_label");
            break;
        }
    }
    for pi in 0..pre.len().saturating_sub(1) {
        let nh = pre[pi + 1].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let nn: Vec<(usize, Value)> = dblocks(&pre[pi + 1])
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                !matches!(
                    dlabel(b),
                    "header" | "number" | "footer" | "footnote" | "aside_text"
                ) && !py_trim(dcontent(b)).is_empty()
            })
            .map(|(i, b)| (i, b.clone()))
            .collect();
        let Some((bj, b)) = nn.first() else { continue };
        let y = py_trim(dcontent(b)).to_string();
        if !BODY.contains(&dlabel(b))
            || dbbox(b)[1] / nh > 0.3
            || layout_text::new_item(ctx, &y)
        {
            continue;
        }
        let bv = visual.get(&format!("{}:{}", pi + 1, bj)).cloned().unwrap_or_else(|| json!({}));
        let bf = visual_f64(&bv, "font", 0.0);
        for bi in 0..dblocks(&pre[pi]).len() {
            let a = dblocks(&pre[pi])[bi].clone();
            let x = py_trim(dcontent(&a)).to_string();
            if dlabel(&a) != "footer"
                || x.chars().count() < 30
                || x.chars().count() > 350
                || repeated
                    .get(&RE_DIGITS_WS.replace_all(&x, "").into_owned())
                    .copied()
                    .unwrap_or(0)
                    > 1
                || end_search(&layout_text::ending(&x))
                || x.ends_with(':')
                || x.ends_with('：')
            {
                continue;
            }
            let av = labels.get(&format!("{pi}:{bi}")).cloned().unwrap_or_else(|| json!({}));
            let af = visual_f64(&av, "font", 0.0);
            if af != 0.0
                && bf != 0.0
                && (0.8..1.2).contains(&(af / bf))
                && visual_f64(&av, "last_right", 9.0) < 1.5
                && visual_f64(&bv, "first_left", 9.0) < 1.5
            {
                promote(
                    pre,
                    final_pages,
                    visual,
                    labels,
                    &mut logs,
                    pi,
                    bi,
                    "footer_prose_continuation",
                );
            }
        }
    }
    logs
}
