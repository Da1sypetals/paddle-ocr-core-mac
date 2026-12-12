use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::block::ResPage;
use super::fast_html::Soup;
use super::Ctx;

static RE_CAPTION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(?:table|tab\.|表)\s*[\d一二三四五六七八九十]").unwrap());
static RE_HEADER_BAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[。;；!?]").unwrap());
static RE_CLAUSE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)[.;。；]|\b(?:the|and|shall|must|should|will|with|for)\b").unwrap()
});
static RE_SUBHEAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)^\s*([A-Z][.)]\s+.{3,160}?)(?=\s+1[.)]\s+)").unwrap());
static RE_SUBHEAD_BAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[.!?。]").unwrap());

fn label(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
fn content(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}
fn bbox(b: &Value) -> [f64; 4] {
    match b.get("block_bbox").and_then(|v| v.as_array()) {
        Some(a) => [0, 1, 2, 3].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0)),
        None => [0.0; 4],
    }
}
fn page_blocks(page: &Value) -> Vec<Value> {
    page.get("parsing_res_list")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default()
}
fn cell_int(cell: &Soup, key: &str) -> i64 {
    cell.get(key).and_then(|v| v.parse().ok()).unwrap_or(1)
}

fn proposal(ctx: &Ctx, block: &Value, page: &Value) -> Option<(Vec<String>, Vec<String>)> {
    if label(block) != "table" {
        return None;
    }
    let (x, y, xx, yy) = {
        let bb = bbox(block);
        (bb[0], bb[1], bb[2], bb[3])
    };
    let w = page.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let h = page.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
    if (xx - x) < w * 0.65 || (yy - y) < h * 0.42 {
        return None;
    }
    let soup = ctx.readonly_soup(content(block));
    let rows = soup.find_all_tr();
    if !(2..=3).contains(&rows.len()) {
        return None;
    }
    let cells: Vec<Vec<std::rc::Rc<Soup>>> =
        rows.iter().map(|r| r.cells()).collect();
    let cols = cells[0].len();
    if !(2..=4).contains(&cols) || cells.iter().any(|r| r.len() != cols) {
        return None;
    }
    if cells
        .iter()
        .flatten()
        .any(|c| cell_int(c, "colspan") > 1 || cell_int(c, "rowspan") > 1)
    {
        return None;
    }
    let texts: Vec<Vec<String>> = cells
        .iter()
        .map(|row| {
            row.iter()
                .map(|c| c.get_text(" ", true).replace("\\n", "\n"))
                .collect()
        })
        .collect();
    let headers = texts[0].clone();
    let bodies: Vec<String> = (0..cols)
        .map(|i| {
            texts[1..]
                .iter()
                .map(|row| row[i].clone())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .collect();
    if !headers.iter().all(|s| {
        let l = s.chars().count();
        (3..=90).contains(&l)
            && s.split_whitespace().count() <= 12
            && !RE_HEADER_BAD.is_match(s).unwrap_or(false)
    }) {
        return None;
    }
    if bodies.iter().filter(|s| s.chars().count() >= 250).count() < 2
        || bodies.iter().map(|s| s.chars().count()).sum::<usize>() < 900
    {
        return None;
    }
    let joined = bodies.join(" ");
    if joined.chars().filter(|c| c.is_numeric()).count() as f64
        / (joined.chars().count().max(1) as f64)
        > 0.12
    {
        return None;
    }
    if bodies
        .iter()
        .filter(|s| RE_CLAUSE.is_match(s).unwrap_or(false))
        .count()
        < 2
    {
        return None;
    }
    for b in page_blocks(page).iter() {
        if std::ptr::eq(b, block) {
            continue;
        }
        if RE_CAPTION.is_match(content(b)).unwrap_or(false) {
            let gap = y - bbox(b)[3];
            if gap >= 0.0 && gap < h * 0.13 {
                return None;
            }
        }
    }
    Some((headers, bodies))
}

fn template_proposal(
    ctx: &Ctx,
    block: &Value,
    page: &Value,
    vocabulary: &HashSet<String>,
) -> Option<(Vec<String>, Vec<String>)> {
    if label(block) != "table" {
        return None;
    }
    let (x, y, xx, yy) = {
        let bb = bbox(block);
        (bb[0], bb[1], bb[2], bb[3])
    };
    let w = page.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let h = page.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
    if xx - x < w * 0.55 || yy - y < h * 0.38 {
        return None;
    }
    for b in page_blocks(page).iter() {
        if std::ptr::eq(b, block) {
            continue;
        }
        if RE_CAPTION.is_match(content(b)).unwrap_or(false) {
            let gap = y - bbox(b)[3];
            if gap >= 0.0 && gap < h * 0.13 {
                return None;
            }
        }
    }
    let soup = ctx.readonly_soup(content(block));
    let rows = soup.find_all_tr();
    let mut occupied: HashSet<(usize, usize)> = HashSet::new();
    let mut columns: HashMap<usize, Vec<String>> = HashMap::new();
    for (ri, row) in rows.iter().enumerate() {
        let mut col = 0usize;
        for cell in row.cells() {
            while occupied.contains(&(ri, col)) {
                col += 1;
            }
            if cell_int(&cell, "colspan") != 1 {
                return None;
            }
            let text = cell.get_text(" ", true).replace("\\n", "\n");
            columns.entry(col).or_default().push(text);
            for dy in 0..cell_int(&cell, "rowspan").max(0) as usize {
                occupied.insert((ri + dy, col));
            }
            col += 1;
        }
    }
    if !(2..=4).contains(&columns.len()) {
        return None;
    }
    let mut vocab_sorted: Vec<String> = vocabulary.iter().cloned().collect();
    vocab_sorted.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()));
    let mut headers: Vec<String> = Vec::new();
    let mut bodies: Vec<String> = Vec::new();
    let mut cols_sorted: Vec<usize> = columns.keys().copied().collect();
    cols_sorted.sort_unstable();
    for col in cols_sorted {
        let parts = &columns[&col];
        let text = parts
            .iter()
            .filter(|p| !p.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        let text = text.trim().to_string();
        if text.is_empty() {
            headers.push(String::new());
            bodies.push(String::new());
            continue;
        }
        let matched = vocab_sorted.iter().find(|cand| text.starts_with(cand.as_str()));
        let Some(matched) = matched else {
            return None;
        };
        headers.push(matched.clone());
        bodies.push(text[matched.len()..].trim().to_string());
    }
    if headers.iter().filter(|s| !s.is_empty()).count() < 2
        || bodies.iter().map(|s| s.chars().count()).sum::<usize>() < 400
    {
        return None;
    }
    let total_body: usize = bodies.iter().map(|s| s.chars().count()).sum();
    let digits = bodies
        .iter()
        .flat_map(|s| s.chars())
        .filter(|c| c.is_numeric())
        .count();
    if digits as f64 / (total_body.max(1) as f64) > 0.15 {
        return None;
    }
    Some((headers, bodies))
}

pub fn apply(ctx: &Ctx, pages: &mut [Value], log: &mut Vec<Value>) {
    let mut votes: HashMap<Vec<String>, i64> = HashMap::new();
    for p in pages.iter() {
        for b in page_blocks(p).iter() {
            if let Some((headers, _)) = proposal(ctx, b, p) {
                *votes.entry(headers).or_insert(0) += 1;
            }
        }
    }
    let mut vocabulary: HashSet<String> = HashSet::new();
    for (hs, count) in &votes {
        if *count >= 3 {
            for h in hs {
                vocabulary.insert(h.clone());
            }
        }
    }
    if vocabulary.is_empty() {
        return;
    }
    for pi in 0..pages.len() {
        let page_orig = pages[pi].clone();
        let input_blocks = page_blocks(&page_orig);
        let mut new_blocks: Vec<Value> = Vec::new();
        for (bi, b) in input_blocks.iter().enumerate() {
            let q = template_proposal(ctx, b, &page_orig, &vocabulary);
            let Some((headers, bodies)) = q else {
                new_blocks.push(b.clone());
                continue;
            };
            let (x, y, xx, yy) = {
                let bb = bbox(b);
                (bb[0], bb[1], bb[2], bb[3])
            };
            let cw = (xx - x) / headers.len() as f64;
            let lineheight = ((yy - y) * 0.04).min(36.0);
            let group = format!("{pi}:{bi}");
            for (col, (head, body)) in headers.iter().zip(bodies.iter()).enumerate() {
                if head.is_empty() && body.is_empty() {
                    continue;
                }
                let mut parts: Vec<(String, &str)> = vec![(head.clone(), "header")];
                let mut body_rest = body.clone();
                if let Ok(Some(caps)) = RE_SUBHEAD.captures(body) {
                    let m1 = caps.get(1).unwrap().as_str();
                    let tail = &m1[m1.char_indices().nth(2).map(|(i, _)| i).unwrap_or(m1.len())..];
                    if !RE_SUBHEAD_BAD.is_match(tail).unwrap_or(false) {
                        parts.push((m1.trim().to_string(), "subheader"));
                        body_rest = body[caps.get(0).unwrap().end()..].trim().to_string();
                    }
                }
                parts.push((body_rest, "body"));
                let mut cy = y;
                for (text, kind) in parts {
                    let mut item = b.clone();
                    let label_v = if kind == "body" { "text" } else { "paragraph_title" };
                    let bottom = if kind == "body" { yy } else { cy + lineheight };
                    let new_bbox = [
                        (x + col as f64 * cw).round_ties_even(),
                        cy.round_ties_even(),
                        (x + (col + 1) as f64 * cw).round_ties_even(),
                        bottom.round_ties_even(),
                    ];
                    if let Some(obj) = item.as_object_mut() {
                        obj.insert("block_label".to_string(), json!(label_v));
                        obj.insert("block_content".to_string(), json!(text));
                        obj.insert(
                            "block_bbox".to_string(),
                            json!(new_bbox.iter().map(|v| json!(v.round_ties_even())).collect::<Vec<_>>()),
                        );
                        let mut meta: Map<String, Value> = Map::new();
                        meta.insert("group".to_string(), json!(group));
                        meta.insert("kind".to_string(), json!(kind));
                        meta.insert("column".to_string(), json!(col));
                        obj.insert("_narrative_column".to_string(), Value::Object(meta));
                    }
                    new_blocks.push(item);
                    cy = bottom + 2.0;
                }
            }
            log.push(json!({
                "kind": "narrative_columns_recovered",
                "page": pi + 1,
                "headers": headers,
                "column_count": headers.len(),
                "source_bbox": Value::from(bbox(b).iter().map(|v| json!(v)).collect::<Vec<_>>()),
                "body_lengths": bodies.iter().map(|s| s.chars().count()).collect::<Vec<_>>(),
            }));
        }
        if let Some(obj) = pages[pi].as_object_mut() {
            obj.insert("parsing_res_list".to_string(), Value::Array(new_blocks));
        }
    }
}

pub fn attach(results: &mut [ResPage], original: &HashMap<(usize, [i64; 4]), Value>) {
    for (pi, p) in results.iter_mut().enumerate() {
        for b in p.blocks.iter_mut() {
            if let Some(src) = original.get(&(pi, b.bbox)) {
                if let Some(meta) = src.get("_narrative_column").cloned() {
                    b.extra.insert("_narrative_column".to_string(), meta);
                }
            }
        }
    }
}

pub fn finalize(results: &mut [ResPage], log: &mut Vec<Value>) {
    let mut previous: i64 = 1;
    let mut groups: HashMap<String, i64> = HashMap::new();
    for pi in 0..results.len() {
        for bi in 0..results[pi].blocks.len() {
            let meta = results[pi].blocks[bi].extra.get("_narrative_column").cloned();
            let Some(meta) = meta else {
                let label = results[pi].blocks[bi].label.clone();
                if label == "doc_title" {
                    previous = 1;
                } else if label == "paragraph_title" {
                    previous = results[pi].blocks[bi].title_level.unwrap_or(1) + 1;
                }
                continue;
            };
            let group = meta.get("group").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let kind = meta.get("kind").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let base = groups.entry(group).or_insert_with(|| (previous + 1).min(5));
            let depth = *base + if kind == "subheader" { 1 } else { 0 };
            if kind == "body" {
                results[pi].blocks[bi].label = "text".to_string();
                continue;
            }
            results[pi].blocks[bi].label = "paragraph_title".to_string();
            results[pi].blocks[bi].title_level = Some(depth - 1);
            log.push(json!({
                "kind": "narrative_column_heading",
                "page": pi + 1,
                "text": results[pi].blocks[bi].content,
                "new": depth,
            }));
        }
    }
}
