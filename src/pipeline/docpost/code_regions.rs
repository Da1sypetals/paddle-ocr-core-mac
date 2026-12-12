use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::charcount;
use super::regions_text;
use super::text_features::{dblocks, dcontent, dlabel, dbbox, obj_mut};
use super::Ctx;

static RE_CODE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:subroutine|implicit|dimension|common|continue|endif|return|integer|double precision)\b")
        .unwrap()
});
static RE_START: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:recursive\s+)?(?:subroutine|(?:real|double precision|integer)\s+function)\b")
        .unwrap()
});
static RE_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bend\s*$").unwrap());

pub const ALLOW: &[&str] = &[
    "text",
    "paragraph_title",
    "doc_title",
    "abstract",
    "header",
    "footer",
    "vision_footnote",
    "figure_title",
    "algorithm",
    "code_txt",
];

pub fn plain(ctx: &Ctx, s: &str) -> String {
    if s.contains("<table") {
        regions_text::plain(ctx, s).replace("\\n", " ")
    } else {
        s.to_string()
    }
}

pub fn code_re() -> &'static Regex {
    &RE_CODE
}

fn page_stats(ctx: &Ctx, page_blocks: &[Value]) -> (usize, usize, usize, String) {
    let bs: Vec<&Value> = page_blocks
        .iter()
        .filter(|b| !dcontent(b).trim().is_empty())
        .collect();
    let text: String = bs
        .iter()
        .map(|b| plain(ctx, dcontent(b)))
        .collect::<Vec<_>>()
        .join(" ");
    let count = RE_CODE.find_iter(&text).filter_map(|m| m.ok()).count();
    let vertical = bs
        .iter()
        .filter(|b| ALLOW.contains(&dlabel(b)))
        .filter(|b| dbbox(b)[3] - dbbox(b)[1] > 3.0 * (dbbox(b)[2] - dbbox(b)[0]))
        .count();
    let n = bs.iter().filter(|b| ALLOW.contains(&dlabel(b))).count();
    (count, vertical, n, text)
}

pub fn apply(ctx: &Ctx, pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let npages = pre.len();
    let mut strong: Vec<bool> = Vec::new();
    let mut weak: Vec<bool> = Vec::new();
    for p in pre.iter() {
        let (count, vertical, n, text) = page_stats(ctx, dblocks(p));
        strong.push(count >= 3 && (vertical as f64) >= (2.0f64).max(n as f64 * 0.3));
        weak.push(
            count >= 3
                && (charcount::cjk(&text) as f64) < text.chars().count() as f64 * 0.03,
        );
    }
    let mut active = strong.clone();
    for _ in 0..8 {
        let prev = active.clone();
        for i in 0..npages {
            if !prev[i] && weak[i] {
                let neigh = (i > 0 && prev[i - 1]) || (i + 1 < npages && prev[i + 1]);
                if neigh {
                    active[i] = true;
                }
            }
        }
    }
    let mut groups: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    let mut group_order: Vec<String> = Vec::new();
    for pi in 0..final_pages.len() {
        for (bi, b) in dblocks(&final_pages[pi]).iter().enumerate() {
            if dlabel(b) == "table" {
                let key = match b.get("global_group_id") {
                    Some(v) => format!("{v:?}"),
                    None => format!("self:{pi}:{bi}"),
                };
                if !groups.contains_key(&key) {
                    group_order.push(key.clone());
                }
                groups.entry(key).or_default().push((pi, bi));
            }
        }
    }
    let mut convertible: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    for key in &group_order {
        let keys = &groups[key];
        if keys.iter().all(|&(pi, bi)| {
            active[pi] && dlabel(&dblocks(&pre[pi])[bi]) == "table"
        }) {
            convertible.extend(keys.iter().copied());
        }
    }
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        if !active[pi] {
            continue;
        }
        let mut selected: Vec<(usize, String)> = Vec::new();
        for bi in 0..dblocks(&pre[pi]).len() {
            let a = &dblocks(&pre[pi])[bi];
            if ALLOW.contains(&dlabel(a)) || convertible.contains(&(pi, bi)) {
                if !dcontent(a).trim().is_empty() {
                    selected.push((bi, plain(ctx, dcontent(a))));
                }
            }
        }
        if selected.len() < 2 {
            continue;
        }
        selected.sort_by(|x, y| {
            let bx = dbbox(&dblocks(&pre[pi])[x.0]);
            let by = dbbox(&dblocks(&pre[pi])[y.0]);
            bx[0]
                .partial_cmp(&by[0])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(by[3].partial_cmp(&bx[3]).unwrap_or(std::cmp::Ordering::Equal))
        });
        let mut chunks: Vec<Vec<(usize, String)>> = Vec::new();
        let mut current: Vec<(usize, String)> = Vec::new();
        for (bi, s) in selected {
            if !current.is_empty()
                && (RE_START.is_match(&s).unwrap_or(false)
                    || RE_END.is_match(&current[current.len() - 1].1).unwrap_or(false))
            {
                chunks.push(std::mem::take(&mut current));
            }
            current.push((bi, s));
        }
        if !current.is_empty() {
            chunks.push(current);
        }
        for parts in &chunks {
            let anchor = parts[0].0;
            let sjoined: String = parts
                .iter()
                .map(|(_, t)| t.trim())
                .collect::<Vec<_>>()
                .join(" ");
            for &(bi, _) in parts {
                let content = if bi == anchor { sjoined.clone() } else { String::new() };
                let a_bid = dblocks(&pre[pi])[bi]
                    .get("block_id")
                    .cloned()
                    .unwrap_or_else(|| json!(bi));
                let b_gbid = dblocks(&final_pages[pi])[bi]
                    .get("global_block_id")
                    .cloned()
                    .unwrap_or(Value::Null);
                {
                    let blk = &mut super::text_features::dblocks_mut(&mut pre[pi])[bi];
                    if let Some(obj) = blk.as_object_mut() {
                        obj.insert("block_label".to_string(), json!("text"));
                        obj.insert("block_content".to_string(), json!(content.clone()));
                        obj.insert("_code_region".to_string(), json!(true));
                        obj.insert("group_id".to_string(), a_bid);
                    }
                }
                {
                    let blk = &mut super::text_features::dblocks_mut(&mut final_pages[pi])[bi];
                    if let Some(obj) = blk.as_object_mut() {
                        obj.insert("block_label".to_string(), json!("text"));
                        obj.insert("block_content".to_string(), json!(content.clone()));
                        obj.insert("_code_region".to_string(), json!(true));
                        obj.insert("global_group_id".to_string(), b_gbid);
                    }
                }
            }
            logs.push(json!({
                "kind": "rotated_code_region",
                "page": pi + 1,
                "blocks": parts.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
                "characters": sjoined.chars().count(),
            }));
        }
    }
    logs
}
