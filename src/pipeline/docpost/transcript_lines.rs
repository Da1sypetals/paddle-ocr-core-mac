use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox, obj_mut};
use super::text_graph::{is_text, speaker_re};
use super::textutil::{median_or, py_trim};

static RE_WS_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static RE_WS_FIND: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static RE_LOWER_START: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z]").unwrap());
static RE_SENT_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r##"^[A-Z"“]"##).unwrap());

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

fn split_prefix(text: &str, v: &Value) -> Option<(String, String, i64, f64, f64)> {
    let s = py_trim(&RE_WS_RUN.replace_all(text, " ")).to_string();
    let schars: Vec<char> = s.chars().collect();
    let lines = bounds_of(v);
    let n = lines.len();
    let font = v.get("font").and_then(|x| x.as_f64()).unwrap_or(1.0);
    if n < 8
        || schars.len() < 250
        || v.get("rotated").and_then(|x| x.as_bool()).unwrap_or(false)
        || !RE_LOWER_START.is_match(&s).unwrap_or(false)
    {
        return None;
    }
    let lefts: Vec<f64> = lines.iter().map(|b| b.0).collect();
    let median = median_or(&lefts, 0.0);
    let indent: Vec<usize> = (1..n).filter(|&i| lines[i].0 > median + 1.5 * font).collect();
    if indent.is_empty() {
        return None;
    }
    let row = indent[0];
    if row >= n - 1 {
        return None;
    }
    let widths: Vec<f64> = lines.iter().map(|b| b.1 - b.0).collect();
    let pitch = widths.iter().sum::<f64>() / (schars.len().saturating_sub(n - 1)).max(1) as f64;
    if !(0.4 * font < pitch && pitch < 1.6 * font) {
        return None;
    }
    let targets: Vec<f64> = widths.iter().map(|w| w / pitch).collect();
    let mut positions: Vec<usize> = vec![0];
    for m in RE_WS_FIND.find_iter(&s).filter_map(|x| x.ok()) {
        positions.push(s[..m.end()].chars().count());
    }
    positions.push(schars.len());
    positions.sort();
    positions.dedup();
    let m = positions.len();
    let mut cost = vec![vec![f64::INFINITY; m]; n + 1];
    let mut back = vec![vec![-1i64; m]; n + 1];
    cost[0][0] = 0.0;
    for k in 1..=n {
        let target = targets[k - 1];
        for end in 1..m {
            let mut start = end as i64 - 1;
            while start >= 0 {
                let seg: String = schars[positions[start as usize]..positions[end]]
                    .iter()
                    .collect();
                let length = seg.trim().chars().count() as f64;
                if length > target + 18.0 {
                    break;
                }
                if length < (2.0f64).max(target - 18.0) || !cost[k - 1][start as usize].is_finite() {
                    start -= 1;
                    continue;
                }
                let value = cost[k - 1][start as usize] + (length - target).powi(2);
                if value < cost[k][end] {
                    cost[k][end] = value;
                    back[k][end] = start;
                }
                start -= 1;
            }
        }
    }
    if !cost[n][m - 1].is_finite() || cost[n][m - 1] / n as f64 > 15.0 {
        return None;
    }
    let mut cuts: Vec<usize> = vec![m - 1];
    let mut j = m - 1;
    for k in (1..=n).rev() {
        j = back[k][j] as usize;
        cuts.push(j);
    }
    cuts.reverse();
    let cut = positions[cuts[row]];
    if cut < 30 || schars.len() - cut < 50 {
        return None;
    }
    let after: String = schars[cut..].iter().collect();
    if !RE_SENT_START.is_match(&after).unwrap_or(false) {
        return None;
    }
    let before: String = schars[..cut].iter().collect();
    Some((
        before.trim_end().to_string(),
        after.trim_start().to_string(),
        row as i64 + 1,
        cost[n][m - 1] / n as f64,
        pitch,
    ))
}

pub fn apply(pre: &mut [Value], final_pages: &mut [Value], visual: &Map<String, Value>) -> Vec<Value> {
    let count = pre
        .iter()
        .flat_map(|p| dblocks(p).iter())
        .filter(|b| speaker_re().is_match(dcontent(b)).unwrap_or(false))
        .count();
    if (count as f64) < (5.0f64).max(pre.len() as f64 * 0.3) {
        return Vec::new();
    }
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        let ids: Vec<usize> = dblocks(&pre[pi])
            .iter()
            .enumerate()
            .filter(|(i, b)| {
                is_text(dlabel(b))
                    && is_text(dlabel(&dblocks(&final_pages[pi])[*i]))
                    && !py_trim(dcontent(b)).is_empty()
            })
            .map(|(i, _)| i)
            .collect();
        if ids.is_empty() {
            continue;
        }
        let first = ids[0];
        let box0 = dbbox(&dblocks(&pre[pi])[first]);
        let keys: Vec<usize> = ids
            .iter()
            .copied()
            .filter(|&i| dbbox(&dblocks(&pre[pi])[i]) == box0)
            .collect();
        let text: String = keys
            .iter()
            .map(|&i| dcontent(&dblocks(&pre[pi])[i]))
            .collect::<Vec<_>>()
            .join(" ");
        let v = visual.get(&format!("{pi}:{first}")).cloned().unwrap_or_else(|| json!({}));
        let Some((a_text, b_text, line_no, fit_error, pitch)) = split_prefix(&text, &v) else {
            continue;
        };
        for pages in [&mut *pre, &mut *final_pages] {
            let original = dblocks(&pages[pi])[first].clone();
            let mut prefix = original.clone();
            if let Some(obj) = prefix.as_object_mut() {
                obj.insert("block_content".to_string(), json!(a_text.clone()));
                obj.insert("_leading_continuation".to_string(), json!(true));
            }
            let mut body = original;
            if let Some(obj) = body.as_object_mut() {
                obj.insert("block_content".to_string(), json!(b_text.clone()));
                obj.remove("_leading_continuation");
            }
            let mut output: Vec<Value> = Vec::new();
            for (i, old) in dblocks(&pages[pi]).iter().enumerate() {
                if i == first {
                    output.push(prefix.clone());
                    output.push(body.clone());
                } else if !keys.contains(&i) {
                    output.push(old.clone());
                }
            }
            *dblocks_mut(&mut pages[pi]) = output;
        }
        logs.push(json!({
            "kind": "transcript_indent_prefix",
            "page": pi + 1,
            "prefix_characters": a_text.chars().count(),
            "line": line_no,
            "fit_error": fit_error,
            "pitch": pitch,
        }));
    }
    logs
}
