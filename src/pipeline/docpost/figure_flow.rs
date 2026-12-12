use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::layout_text;
use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox, obj_mut};
use super::text_graph::{end_search, is_text};
use super::textutil::py_trim;
use super::Ctx;

static RE_CAP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:[图圖表]\s*\d|(?:Figure|Fig\.?|Table|Plate)\s*[\dIVX]+|[①-⑳]|[注註]\s*[：:])")
        .unwrap()
});
static RE_ANY_PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[。:：;；!?！？]").unwrap());
static RE_SENT_PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[。.:：,，;；]").unwrap());

pub fn prepare(ctx: &Ctx, pre: &mut [Value], final_pages: &mut [Value], mode: &str) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    if matches!(mode, "captions" | "all") {
        for pi in 0..pre.len() {
            let pw = pre[pi].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let ph = pre[pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let images: Vec<[f64; 4]> = dblocks(&pre[pi])
                .iter()
                .filter(|b| matches!(dlabel(b), "image" | "chart"))
                .map(|b| dbbox(b))
                .collect();
            for bi in 0..dblocks(&pre[pi]).len() {
                let a = dblocks(&pre[pi])[bi].clone();
                let blab = dlabel(&dblocks(&final_pages[pi])[bi]).to_string();
                let s = py_trim(dcontent(&a)).to_string();
                if !(is_text(&blab) || blab == "paragraph_title")
                    || s.chars().count() > 28
                    || s.is_empty()
                    || RE_ANY_PUNCT.is_match(&s).unwrap_or(false)
                {
                    continue;
                }
                let bx = dbbox(&a);
                let (x, y, r, bot) = (bx[0], bx[1], bx[2], bx[3]);
                let near = images.iter().any(|im| {
                    r - x < (im[2] - im[0]) * 0.72
                        && im[0] - pw * 0.01 <= x
                        && r <= im[2] + pw * 0.01
                        && ((y - im[3]) / ph > -0.008
                            && (y - im[3]) / ph < 0.017
                            || (im[1] - bot) / ph > -0.008
                                && (im[1] - bot) / ph < 0.012)
                });
                if near {
                    for pages in [&mut *pre, &mut *final_pages] {
                        obj_mut(&mut dblocks_mut(&mut pages[pi])[bi])
                            .insert("_isolated_note".to_string(), json!(true));
                    }
                    logs.push(json!({
                        "kind": "floating_image_label",
                        "page": pi + 1,
                        "index": bi,
                    }));
                }
            }
        }
    }
    if matches!(mode, "labels" | "all") {
        let flat: Vec<(usize, usize, Value)> = pre
            .iter()
            .enumerate()
            .flat_map(|(pi, p)| {
                dblocks(p)
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| {
                        !py_trim(dcontent(b)).is_empty()
                            && !matches!(dlabel(b), "header" | "footer" | "number" | "footnote")
                    })
                    .map(move |(bi, b)| (pi, bi, b.clone()))
            })
            .collect();
        for k in 0..flat.len() {
            let (pi, bi, a) = &flat[k];
            if !matches!(dlabel(a), "figure_title" | "vision_footnote" | "paragraph_title") {
                continue;
            }
            let s = py_trim(dcontent(a)).to_string();
            if s.chars().count() < 8
                || s.chars().count() > 180
                || RE_CAP.is_match(&s).unwrap_or(false)
                || !RE_SENT_PUNCT.is_match(&s).unwrap_or(false)
            {
                continue;
            }
            if layout_text::new_item(ctx, &s) {
                continue;
            }
            let p = &pre[*pi];
            let (pw, ph) = (
                p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0),
                p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0),
            );
            let ab = dbbox(a);
            let (ax, ay, ar, abot) = (ab[0] / pw, ab[1] / ph, ab[2] / pw, ab[3] / ph);
            let mut good = false;
            for (t, source) in [(k.wrapping_sub(1), false), (k + 1, true)] {
                if t >= flat.len() {
                    continue;
                }
                let (pj, _bj, b) = &flat[t];
                if !is_text(dlabel(b))
                    || pj.abs_diff(*pi) > 1
                    || b.get("_isolated_note").and_then(|v| v.as_bool()) == Some(true)
                {
                    continue;
                }
                let q = &pre[*pj];
                let (qw, qh) = (
                    q.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    q.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0),
                );
                let bb = dbbox(b);
                let (bx, by, br, bbot) = (bb[0] / qw, bb[1] / qh, bb[2] / qw, bb[3] / qh);
                let x = py_trim(dcontent(b)).to_string();
                let (sx, sy, _sr, sb) = if source { (ax, ay, ar, abot) } else { (bx, by, br, bbot) };
                let (tx, ty, _tr, _tb) = if source { (bx, by, br, bbot) } else { (ax, ay, ar, abot) };
                let gap = if source { *pj as i64 - *pi as i64 } else { *pi as i64 - *pj as i64 };
                let prev = if source { &s } else { &x };
                let nxt = if source { &x } else { &s };
                let cross = gap == 1 || (gap == 0 && tx > sx + 0.15 && ty < sb - 0.15);
                let _ = sy;
                if cross
                    && !end_search(&layout_text::ending(prev))
                    && !prev.ends_with(':')
                    && !prev.ends_with('：')
                    && !layout_text::new_item(ctx, nxt)
                {
                    good = true;
                }
            }
            if good {
                for pages in [&mut *pre, &mut *final_pages] {
                    obj_mut(&mut dblocks_mut(&mut pages[*pi])[*bi])
                        .insert("block_label".to_string(), json!("text"));
                }
                logs.push(json!({
                    "kind": "column_body_label_recovery",
                    "page": pi + 1,
                    "index": bi,
                }));
            }
        }
    }
    logs
}
