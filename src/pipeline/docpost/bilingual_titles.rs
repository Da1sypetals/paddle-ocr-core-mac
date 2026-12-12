use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox};
use super::text_graph::join;
use super::textutil::{py_round, py_trim};

static RE_CJK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\u{3400}-\u{9fff}\u{f900}-\u{faff}]").unwrap());
static RE_LATIN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z][A-Za-z0-9 ,.:;&()'’\-/]*$").unwrap());

fn split(text: &str) -> Option<Vec<(String, usize)>> {
    let lines: Vec<String> = text
        .lines()
        .map(|l| py_trim(l).to_string())
        .filter(|l| !l.is_empty())
        .collect();
    if !(2..=4).contains(&lines.len()) {
        return None;
    }
    let kinds: Vec<char> = lines
        .iter()
        .map(|l| {
            if RE_CJK.is_match(l).unwrap_or(false) {
                'c'
            } else if RE_LATIN.is_match(l).unwrap_or(false) {
                'l'
            } else {
                'o'
            }
        })
        .collect();
    if kinds.contains(&'o') {
        return None;
    }
    let mut groups: Vec<(char, Vec<String>)> = Vec::new();
    for (l, k) in lines.into_iter().zip(kinds) {
        if let Some(last) = groups.last_mut() {
            if last.0 == k {
                last.1.push(l);
                continue;
            }
        }
        groups.push((k, vec![l]));
    }
    if groups.len() != 2 || groups[0].0 != 'c' {
        return None;
    }
    let mut out = Vec::new();
    for (_k, ls) in groups {
        let mut s = ls[0].clone();
        for l in &ls[1..] {
            s = join(&s, l);
        }
        out.push((s, ls.len()));
    }
    Some(out)
}

pub fn apply(final_pages: &mut [Value]) -> Vec<Value> {
    let mut events: Vec<Value> = Vec::new();
    for pi in 0..final_pages.len() {
        let blocks_snapshot: Vec<Value> = dblocks(&final_pages[pi]).to_vec();
        let mut out: Vec<Value> = Vec::new();
        for b in &blocks_snapshot {
            let parts = if matches!(dlabel(b), "paragraph_title" | "doc_title") {
                split(dcontent(b))
            } else {
                None
            };
            let Some(parts) = parts else {
                out.push(b.clone());
                continue;
            };
            let bx = dbbox(b);
            let total: usize = parts.iter().map(|(_, n)| *n).sum();
            let mut top = bx[1];
            for (k, (text, n)) in parts.iter().enumerate() {
                let mut nb = b.clone();
                let h = (bx[3] - bx[1]) * *n as f64 / total as f64;
                if let Some(obj) = nb.as_object_mut() {
                    obj.insert("block_content".to_string(), json!(text));
                    obj.insert(
                        "block_bbox".to_string(),
                        json!([bx[0], py_round(top), bx[2], py_round(top + h)]),
                    );
                    obj.remove("block_polygon_points");
                    if k == 1 {
                        let level = if dlabel(b) == "paragraph_title" {
                            b.get("title_level")
                                .and_then(|v| v.as_i64())
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        obj.insert("block_label".to_string(), json!("paragraph_title"));
                        obj.insert("title_level".to_string(), json!(level + 1));
                    }
                }
                top += h;
                out.push(nb);
            }
            events.push(json!({
                "kind": "bilingual_title_split",
                "page": pi + 1,
                "parts": parts.len(),
            }));
        }
        *dblocks_mut(&mut final_pages[pi]) = out;
    }
    events
}
