use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::charcount;
use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox, obj_mut};
use super::text_graph::{is_text, list_match};
use super::textutil::py_trim;

static RE_ATTR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:[~～]|--|—|－|-\s*[\u{4e00}-\u{9fff}])").unwrap());

fn latin(s: &str) -> bool {
    charcount::latin(s) as f64 / (s.chars().count().max(1) as f64) > 0.5
}
fn cjkf(s: &str) -> bool {
    charcount::cjk(s) as f64 / (s.chars().count().max(1) as f64) > 0.4
}

fn pairlines(a: &str, b: &str) -> String {
    let aa: Vec<&str> = a.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    let bb: Vec<&str> = b.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    if aa.len() == bb.len() && aa.len() > 1 && latin(a) && cjkf(b) {
        aa.iter()
            .zip(bb.iter())
            .map(|(x, y)| format!("{x} {y}"))
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        format!("{a} {b}")
    }
}

pub fn apply(pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        let pw = pre[pi].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ph = pre[pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let bs_snapshot: Vec<Value> = dblocks(&pre[pi]).to_vec();
        let mut used: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let body_lefts: Vec<f64> = bs_snapshot
            .iter()
            .filter(|b| dlabel(b) == "text" && dcontent(b).chars().count() > 220)
            .map(|b| dbbox(b)[0])
            .collect();
        let margin = body_lefts.iter().copied().fold(f64::INFINITY, f64::min);
        let margin = if margin.is_infinite() { 0.0 } else { margin } / pw;
        for bi in 0..bs_snapshot.len() {
            let b = &bs_snapshot[bi];
            let s = py_trim(dcontent(b)).to_string();
            if !is_text(dlabel(b)) || !RE_ATTR.is_match(&s).unwrap_or(false) || s.chars().count() > 180 {
                continue;
            }
            let mut candidates: Vec<usize> = Vec::new();
            let mut below = bi;
            let mut j = bi;
            while j > 0 && j + 6 > bi {
                j -= 1;
                if j + 1 <= bi.saturating_sub(6) {
                    break;
                }
                let a = &bs_snapshot[j];
                if matches!(dlabel(a), "number" | "footnote" | "header" | "footer") {
                    continue;
                }
                if !is_text(dlabel(a)) || used.contains(&j) {
                    break;
                }
                let ab = dbbox(a);
                let bb_below = dbbox(&bs_snapshot[below]);
                let gap = (bb_below[1] - ab[3]) / ph;
                let t = py_trim(dcontent(a)).to_string();
                if t.is_empty() {
                    continue;
                }
                if RE_ATTR.is_match(&t).unwrap_or(false)
                    || t.chars().count() > 650
                    || ab[0] / pw < margin + 0.025
                    || gap > 0.065
                {
                    break;
                }
                candidates.push(j);
                below = j;
                if list_match(&t) {
                    break;
                }
            }
            if candidates.is_empty() {
                continue;
            }
            candidates.sort();
            candidates.push(bi);
            let mut pieces: Vec<String> = Vec::new();
            let mut k = 0usize;
            while k < candidates.len() {
                let j = candidates[k];
                let a = &bs_snapshot[j];
                let mut t = dcontent(a).to_string();
                if k + 1 < candidates.len().saturating_sub(1) {
                    let b2 = &bs_snapshot[candidates[k + 1]];
                    let ab = dbbox(a);
                    let bb2 = dbbox(b2);
                    if bb2[0] > ab[2]
                        && (ab[3].min(bb2[3]) - ab[1].max(bb2[1]))
                            > 0.65 * (ab[3] - ab[1]).min(bb2[3] - bb2[1])
                        && latin(&t)
                        && cjkf(dcontent(b2))
                    {
                        pieces.push(pairlines(&t, dcontent(b2)));
                        k += 2;
                        continue;
                    }
                }
                let ll: Vec<String> = t
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();
                let n = ll.len() / 2;
                if n >= 2
                    && ll.len() == 2 * n
                    && ll[..n].iter().all(|z| latin(z))
                    && ll[n..].iter().all(|z| cjkf(z))
                {
                    t = ll[..n]
                        .iter()
                        .zip(ll[n..].iter())
                        .map(|(x, y)| format!("{x} {y}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                }
                pieces.push(t);
                k += 1;
            }
            let text = pieces.join(" ");
            let anchor = candidates[0];
            for &j in &candidates {
                used.insert(j);
                for pages in [&mut *pre, &mut *final_pages] {
                    let blk = &mut dblocks_mut(&mut pages[pi])[j];
                    let has_id = blk.get("global_block_id").cloned();
                    if let Some(obj) = blk.as_object_mut() {
                        obj.insert(
                            "block_content".to_string(),
                            json!(if j == anchor { text.clone() } else { String::new() }),
                        );
                        obj.insert("_text_region".to_string(), json!("attributed_quote"));
                        if let Some(id) = has_id {
                            obj.insert("global_group_id".to_string(), id);
                        }
                    }
                }
            }
            logs.push(json!({
                "kind": "attributed_quote_region",
                "page": pi + 1,
                "blocks": candidates,
                "characters": text.chars().count(),
            }));
        }
    }
    logs
}
