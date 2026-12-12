use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::text_features::{dblocks, dblocks_mut, dlabel, dbbox, obj_mut};
use super::text_graph::is_text;
use super::textutil::{median_or, py_trim};

static RE_WS_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static RE_END_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r##"[。.!?！？][”’"'）)]*$"##).unwrap());
static RE_START_OK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r##"^[\u{4e00}-\u{9fff}A-Z“「『"(（]"##).unwrap());

pub fn glyph(c: char) -> f64 {
    if ('\u{4e00}'..='\u{9fff}').contains(&c) {
        1.0
    } else if c.is_whitespace() {
        0.3
    } else if "ilIjtfr.,;:!'|".contains(c) {
        0.28
    } else if "mwMW@".contains(c) {
        0.8
    } else if c.is_uppercase() {
        0.65
    } else if c.is_alphabetic() || c.is_numeric() {
        0.5
    } else {
        0.6
    }
}

fn bounds_of(v: &Value) -> Vec<(f64, f64)> {
    v.get("bounds")
        .and_then(|b| b.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|e| {
                    e.as_array().and_then(|pair| {
                        Some((
                            pair.first()?.as_f64()?,
                            pair.get(1)?.as_f64()?,
                        ))
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn searchsorted_left(a: &[f64], x: f64) -> usize {
    a.partition_point(|&v| v < x)
}
fn searchsorted_right(a: &[f64], x: f64) -> usize {
    a.partition_point(|&v| v <= x)
}

pub struct SplitResult {
    pub text: String,
    pub cuts: Vec<(usize, usize)>,
    pub fit: f64,
    pub bounds: Vec<(f64, f64)>,
}

pub fn split(s_in: &str, v: &Value, strict: bool) -> Option<SplitResult> {
    let s_chars_count = s_in.chars().count();
    if s_in.contains('$')
        || s_in.contains('<')
        || s_in.contains('\\')
        || s_chars_count < 150
        || s_chars_count > 6000
    {
        return None;
    }
    let bounds = bounds_of(v);
    let font = v.get("font").and_then(|x| x.as_f64()).unwrap_or(0.0);
    let n = bounds.len();
    if font == 0.0 || n < 5 || n > 65 || v.get("rotated").and_then(|x| x.as_bool()).unwrap_or(false) {
        return None;
    }
    let left = median_or(&bounds.iter().map(|b| b.0).collect::<Vec<_>>(), 0.0);
    let right = bounds.iter().map(|b| b.1).fold(f64::NEG_INFINITY, f64::max);
    let candidates: Vec<usize> = (1..n.saturating_sub(1))
        .filter(|&i| bounds[i].0 > left + font * 1.45 && bounds[i - 1].1 < right - font * 2.0)
        .collect();
    if candidates.is_empty() {
        return None;
    }
    let s = py_trim(&RE_WS_RUN.replace_all(s_in, " ")).to_string();
    let schars: Vec<char> = s.chars().collect();
    let mut prefix: Vec<f64> = vec![0.0];
    for c in &schars {
        prefix.push(prefix.last().unwrap() + glyph(*c));
    }
    let widths: Vec<f64> = bounds.iter().map(|b| b.1 - b.0).collect();
    let scale = widths.iter().sum::<f64>() / prefix.last().copied().unwrap_or(1.0).max(1.0);
    if !(0.6 * font < scale && scale < 2.0 * font) {
        return None;
    }
    let targets: Vec<f64> = widths.iter().map(|w| w / scale).collect();
    let mut positions: Vec<usize> = vec![0];
    for i in 1..schars.len() {
        if schars[i - 1].is_whitespace()
            || ('\u{4e00}'..='\u{9fff}').contains(&schars[i])
            || ('\u{4e00}'..='\u{9fff}').contains(&schars[i - 1])
        {
            positions.push(i);
        }
    }
    positions.push(schars.len());
    positions.dedup();
    let pref: Vec<f64> = positions.iter().map(|&p| prefix[p]).collect();
    let m = positions.len();
    let mut cost = vec![vec![f64::INFINITY; m]; n + 1];
    let mut back = vec![vec![-1i64; m]; n + 1];
    cost[0][0] = 0.0;
    for row in 1..=n {
        let target = targets[row - 1];
        for end in 1..m {
            let lo = searchsorted_left(&pref, pref[end] - target - 4.0);
            let hi = (end).min(searchsorted_right(&pref, pref[end] - (target - 4.0).max(1.0)));
            if hi <= lo {
                continue;
            }
            let mut best_k = lo;
            let mut best_val = f64::INFINITY;
            for k in lo..hi {
                let val = cost[row - 1][k] + (pref[end] - pref[k] - target).powi(2);
                if val < best_val {
                    best_val = val;
                    best_k = k;
                }
            }
            if best_val.is_finite() {
                cost[row][end] = best_val;
                back[row][end] = best_k as i64;
            }
        }
    }
    let total = cost[n][m - 1];
    if !total.is_finite() || total / n as f64 > if strict { 2.0 } else { 5.0 } {
        return None;
    }
    let mut cuts_idx: Vec<usize> = vec![m - 1];
    let mut end = m - 1;
    for row in (1..=n).rev() {
        end = back[row][end] as usize;
        cuts_idx.push(end);
    }
    cuts_idx.reverse();
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    for &row in &candidates {
        let at = positions[cuts_idx[row]];
        let before: String = schars[..at].iter().collect();
        let after: String = schars[at..].iter().collect();
        if !RE_END_PUNCT.is_match(before.trim_end()).unwrap_or(false) {
            continue;
        }
        if !RE_START_OK.is_match(after.trim_start()).unwrap_or(false) {
            continue;
        }
        if at < 35 || schars.len() - at < 35 {
            continue;
        }
        chosen.push((row, at));
    }
    if chosen.is_empty() {
        return None;
    }
    Some(SplitResult {
        text: s,
        cuts: chosen,
        fit: total / n as f64,
        bounds,
    })
}

pub fn apply(
    pre: &mut [Value],
    final_pages: &mut [Value],
    visual: &mut Map<String, Value>,
    strict: bool,
) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for (i, b) in dblocks(&pre[pi]).iter().enumerate() {
            let key = b
                .get("group_id")
                .cloned()
                .or_else(|| b.get("block_id").cloned())
                .unwrap_or_else(|| json!(i));
            let ks = match &key {
                Value::String(s) => format!("s:{s}"),
                Value::Number(n) => format!("n:{n}"),
                _ => "x".to_string(),
            };
            *counts.entry(ks).or_insert(0) += 1;
        }
        let group_count = |b: &Value, bi: usize, counts: &HashMap<String, usize>| -> usize {
            let key = b
                .get("group_id")
                .cloned()
                .or_else(|| b.get("block_id").cloned())
                .unwrap_or_else(|| json!(bi));
            let ks = match &key {
                Value::String(s) => format!("s:{s}"),
                Value::Number(n) => format!("n:{n}"),
                _ => "x".to_string(),
            };
            counts.get(&ks).copied().unwrap_or(0)
        };
        let mut aa: Vec<Value> = Vec::new();
        let mut bb: Vec<Value> = Vec::new();
        for bi in 0..dblocks(&pre[pi]).len() {
            let a = dblocks(&pre[pi])[bi].clone();
            let b = dblocks(&final_pages[pi])[bi].clone();
            let key = a
                .get("_visual_key")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{pi}:{bi}"));
            let v = visual.get(&key).cloned().unwrap_or_else(|| json!({}));
            let mut result: Option<SplitResult> = None;
            if is_text(dlabel(&a))
                && is_text(dlabel(&b))
                && a.get("_text_region").and_then(|x| x.as_bool()) != Some(true)
                && a.get("_code_region").and_then(|x| x.as_bool()) != Some(true)
                && b.get("_leading_continuation").and_then(|x| x.as_bool()) != Some(true)
                && group_count(&a, bi, &counts) == 1
            {
                let content = a.get("block_content").and_then(|x| x.as_str()).unwrap_or("");
                result = split(content, &v, strict);
            }
            let Some(result) = result else {
                aa.push(a);
                bb.push(b);
                continue;
            };
            let s = result.text.clone();
            let schars: Vec<char> = s.chars().collect();
            let nb = result.bounds.len();
            let mut boundaries: Vec<(usize, usize)> = vec![(0, 0)];
            boundaries.extend(result.cuts.iter().copied());
            boundaries.push((nb, schars.len()));
            let font = v.get("font").and_then(|x| x.as_f64()).unwrap_or(0.0);
            for (k, w) in boundaries.windows(2).enumerate() {
                let ((first, start), (end, stop)) = (w[0], w[1]);
                let segment: String = schars[start..stop].iter().collect::<String>().trim().to_string();
                let seg_bounds = &result.bounds[first..end];
                let mut vv = v.clone();
                if let Some(obj) = vv.as_object_mut() {
                    let min_x = seg_bounds.iter().map(|b| b.0).fold(f64::INFINITY, f64::min);
                    let max_x = seg_bounds.iter().map(|b| b.1).fold(f64::NEG_INFINITY, f64::max);
                    obj.insert(
                        "bounds".to_string(),
                        json!(seg_bounds.iter().map(|b| json!([b.0, b.1])).collect::<Vec<_>>()),
                    );
                    obj.insert("lines".to_string(), json!(seg_bounds.len()));
                    obj.insert(
                        "first_left".to_string(),
                        json!((seg_bounds[0].0 - min_x) / font),
                    );
                    obj.insert(
                        "last_right".to_string(),
                        json!((max_x - seg_bounds[seg_bounds.len() - 1].1) / font),
                    );
                    obj.insert(
                        "extent".to_string(),
                        json!(seg_bounds.iter().map(|b| b.1 - b.0).sum::<f64>() / font),
                    );
                }
                let vk = format!("{key}:segment:{k}");
                visual.insert(vk.clone(), vv);
                for (old, dest) in [(&a, &mut aa), (&b, &mut bb)] {
                    let mut c = old.clone();
                    let bx = dbbox(old);
                    let ident = format!("paragraph-{pi}-{bi}-{k}");
                    if let Some(obj) = c.as_object_mut() {
                        obj.insert("block_content".to_string(), json!(segment.clone()));
                        obj.insert("_visual_key".to_string(), json!(vk.clone()));
                        obj.insert("group_id".to_string(), json!(ident.clone()));
                        obj.insert("global_group_id".to_string(), json!(ident.clone()));
                        obj.insert("global_block_id".to_string(), json!(ident));
                        obj.insert(
                            "block_bbox".to_string(),
                            json!([
                                bx[0],
                                bx[1] + (bx[3] - bx[1]) * first as f64 / nb as f64,
                                bx[2],
                                bx[1] + (bx[3] - bx[1]) * end as f64 / nb as f64,
                            ]),
                        );
                    }
                    dest.push(c);
                }
            }
            logs.push(json!({
                "kind": "visual_paragraph_split",
                "page": pi + 1,
                "index": bi,
                "segments": boundaries.len() - 1,
                "fit_error": result.fit,
            }));
        }
        *dblocks_mut(&mut pre[pi]) = aa;
        *dblocks_mut(&mut final_pages[pi]) = bb;
    }
    logs
}
