use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox, obj_mut};
use super::textutil::py_trim;

static RE_NONWORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\W\d_]+").unwrap());

pub fn apply(pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut groups: Vec<(String, Vec<(usize, usize, f64, f64)>)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for pi in 0..pre.len() {
        let pw = pre[pi].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ph = pre[pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        for (bi, b) in dblocks(&pre[pi]).iter().enumerate() {
            let s = py_trim(dcontent(b)).to_string();
            let lab = dlabel(b).to_string();
            let bx = dbbox(b);
            let (x, y) = (bx[0] / pw, bx[1] / ph);
            if !matches!(lab.as_str(), "text" | "paragraph_title" | "doc_title" | "figure_title")
                || !(2..70).contains(&s.chars().count())
                || !(y < 0.16 || y > 0.82)
            {
                continue;
            }
            let key = RE_NONWORD
                .replace_all(&s, "")
                .to_lowercase();
            if key.chars().count() < 2 {
                continue;
            }
            match index.get(key.as_str()) {
                Some(&gi) => groups[gi].1.push((pi, bi, y, x)),
                None => {
                    index.insert(key.clone(), groups.len());
                    groups.push((key, vec![(pi, bi, y, x)]));
                }
            }
        }
    }
    let mut logs: Vec<Value> = Vec::new();
    for (_key, items) in &groups {
        let pages: std::collections::HashSet<usize> = items.iter().map(|i| i.0).collect();
        if pages.len() < 3 {
            continue;
        }
        for &(pi, bi, y, _x) in items {
            let peers: std::collections::HashSet<usize> = items
                .iter()
                .filter(|&&(_, _, yy, _)| (y - yy).abs() < 0.055)
                .map(|i| i.0)
                .collect();
            if peers.len() < 3 {
                continue;
            }
            for pages2 in [&mut *pre, &mut *final_pages] {
                obj_mut(&mut dblocks_mut(&mut pages2[pi])[bi])
                    .insert("_isolated_note".to_string(), json!(true));
            }
            logs.push(json!({
                "kind": "repeated_marginal_marker",
                "page": pi + 1,
                "index": bi,
                "repeated_pages": peers.len(),
            }));
        }
    }
    logs
}
