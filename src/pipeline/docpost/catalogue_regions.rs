use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::regions_text;
use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox, obj_mut};
use super::text_graph::is_text;
use super::textutil::py_trim;
use super::Ctx;

static RE_HEADER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)c[aog]talogue\s+of\s+authors").unwrap());
static RE_AUTHOR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*[A-Z][A-Za-z\-\u{2019}']{2,}\s*[,\.]\s+(?:[A-Z]|Mrs|Miss|Dr|Rev)").unwrap()
});
static RE_BIB: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:\d+\s*vols?\.?|\d{1,2}mo|8vo|4to|folio)\b").unwrap());
static RE_PAGE_NUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d{1,3}$").unwrap());

fn bib_count(s: &str) -> usize {
    RE_BIB.find_iter(s).filter_map(|m| m.ok()).count()
}

pub fn apply(ctx: &Ctx, pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut logs = convert_tables(ctx, pre, final_pages);
    let mut active = false;
    let mut current: Vec<(usize, usize)> = Vec::new();
    let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
    for pi in 0..pre.len() {
        let text: String = dblocks(&pre[pi])
            .iter()
            .filter(|b| dlabel(b) != "table")
            .map(|b| dcontent(b))
            .collect::<Vec<_>>()
            .join(" ");
        let head: String = text.chars().take(500).collect();
        let explicit = RE_HEADER.is_match(&head).unwrap_or(false);
        let bib = bib_count(&text);
        let enabled = explicit || (active && bib >= 3);
        if !enabled {
            if current.len() > 1 {
                groups.push(std::mem::take(&mut current));
            }
            current.clear();
            active = false;
            continue;
        }
        active = true;
        for bi in 0..dblocks(&pre[pi]).len() {
            let (s, lab) = {
                let b = &dblocks(&pre[pi])[bi];
                (py_trim(dcontent(b)).to_string(), dlabel(b).to_string())
            };
            if matches!(lab.as_str(), "header" | "footer" | "number" | "footnote")
                || RE_HEADER.is_match(&s).unwrap_or(false)
                || RE_PAGE_NUM.is_match(&s).unwrap_or(false)
            {
                continue;
            }
            if !is_text(&lab) || s.is_empty() {
                if !s.is_empty() && matches!(lab.as_str(), "paragraph_title" | "doc_title" | "table") {
                    if current.len() > 1 {
                        groups.push(std::mem::take(&mut current));
                    }
                }
                continue;
            }
            if RE_AUTHOR.is_match(&s).unwrap_or(false) {
                if current.len() > 1 {
                    groups.push(std::mem::take(&mut current));
                }
                current = vec![(pi, bi)];
            } else if !current.is_empty() {
                current.push((pi, bi));
            }
        }
    }
    if current.len() > 1 {
        groups.push(current);
    }
    for keys in &groups {
        let text: String = keys
            .iter()
            .map(|&(pi, bi)| dcontent(&dblocks(&pre[pi])[bi]).to_string())
            .collect::<Vec<_>>()
            .join(" ");
        for &(pi, bi) in keys {
            let is_anchor = (pi, bi) == keys[0];
            for pages in [&mut *pre, &mut *final_pages] {
                let blk = &mut dblocks_mut(&mut pages[pi])[bi];
                let has_id = blk.get("global_block_id").cloned();
                if let Some(obj) = blk.as_object_mut() {
                    obj.insert(
                        "block_content".to_string(),
                        json!(if is_anchor { text.clone() } else { String::new() }),
                    );
                    obj.insert("_text_region".to_string(), json!("catalogue_author"));
                    if let Some(id) = has_id {
                        obj.insert("global_group_id".to_string(), id);
                    }
                }
            }
        }
        logs.push(json!({
            "kind": "catalogue_author_region",
            "blocks": keys.iter().map(|(pi, bi)| json!([pi + 1, bi])).collect::<Vec<_>>(),
            "characters": text.chars().count(),
        }));
    }
    logs
}

pub fn convert_tables(ctx: &Ctx, pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut active = false;
    let mut can: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    for pi in 0..pre.len() {
        let text: String = dblocks(&pre[pi])
            .iter()
            .map(|b| regions_text::plain(ctx, dcontent(b)))
            .collect::<Vec<_>>()
            .join(" ");
        let head: String = text.chars().take(600).collect();
        let explicit = RE_HEADER.is_match(&head).unwrap_or(false);
        active = explicit || (active && bib_count(&text) >= 3);
        if active {
            for (bi, b) in dblocks(&pre[pi]).iter().enumerate() {
                if dlabel(b) == "table" && bib_count(dcontent(b)) >= 3 {
                    can.insert((pi, bi));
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
    let mut safe: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    for key in &group_order {
        let keys = &groups[key];
        if keys.iter().all(|k| can.contains(k)) {
            safe.extend(keys.iter().copied());
        }
    }
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        let mut aa: Vec<Value> = Vec::new();
        let mut bb: Vec<Value> = Vec::new();
        for bi in 0..dblocks(&pre[pi]).len() {
            if !safe.contains(&(pi, bi)) {
                aa.push(dblocks(&pre[pi])[bi].clone());
                bb.push(dblocks(&final_pages[pi])[bi].clone());
                continue;
            }
            let a = dblocks(&pre[pi])[bi].clone();
            let b = dblocks(&final_pages[pi])[bi].clone();
            let soup = ctx.readonly_soup(dcontent(&a));
            let mut rows: Vec<String> = Vec::new();
            for row in soup.find_all_tr() {
                let joined = row
                    .cells()
                    .iter()
                    .map(|c| c.get_text(" ", true))
                    .collect::<Vec<_>>()
                    .join(" ");
                if !joined.trim().is_empty() {
                    rows.push(joined);
                }
            }
            let bx = dbbox(&a);
            let nrows = rows.len().max(1);
            for (k, s) in rows.iter().enumerate() {
                let ident = 1000000000i64 + pi as i64 * 100000 + bi as i64 * 1000 + k as i64;
                let new_bbox = json!([
                    bx[0],
                    bx[1] + (bx[3] - bx[1]) * k as f64 / nrows as f64,
                    bx[2],
                    bx[1] + (bx[3] - bx[1]) * (k + 1) as f64 / nrows as f64,
                ]);
                for (original, dest) in [(&a, &mut aa), (&b, &mut bb)] {
                    let mut c = original.clone();
                    if let Some(obj) = c.as_object_mut() {
                        obj.insert("block_label".to_string(), json!("text"));
                        obj.insert("block_content".to_string(), json!(s));
                        obj.insert("block_bbox".to_string(), new_bbox.clone());
                        obj.insert("block_id".to_string(), json!(ident));
                        obj.insert("group_id".to_string(), json!(ident));
                        obj.insert("global_block_id".to_string(), json!(ident));
                        obj.insert("global_group_id".to_string(), json!(ident));
                    }
                    dest.push(c);
                }
            }
            logs.push(json!({
                "kind": "bibliographic_table_rows",
                "page": pi + 1,
                "index": bi,
                "rows": rows.len(),
            }));
        }
        *dblocks_mut(&mut pre[pi]) = aa;
        *dblocks_mut(&mut final_pages[pi]) = bb;
    }
    logs
}
