use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::Value;

use super::heading_ml_features::{norm, MlRecord};

static RE_IDS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:WBS|ISBN|ISSN|DOI|Report\s*(?:No|Number)|Document\s*(?:No|Number))\b")
        .unwrap()
});
static RE_CONT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:continued|cont\.?d)\b|[续續]").unwrap());
static RE_MARK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\(?:underline|textbf)|__|\*\*").unwrap());
static RE_INDEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:index|contents|glossary|code)\b|[目索]引|目[录錄]").unwrap());
static RE_DIGITS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+").unwrap());

fn block_label(b: &Value) -> String {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("").to_string()
}
fn block_content(b: &Value) -> String {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("").to_string()
}
fn block_bbox(b: &Value) -> [f64; 4] {
    let arr = b.get("block_bbox").and_then(|v| v.as_array());
    match arr {
        Some(a) => [0, 1, 2, 3].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0)),
        None => [0.0; 4],
    }
}

/// heading_layout_context.augment：x 后拼接 75 列上下文特征（float32）。
pub fn augment(x: &[Vec<f32>], meta: &[MlRecord], pages: &[Value]) -> Vec<Vec<f32>> {
    let labels9 = [
        "table",
        "image",
        "header",
        "text",
        "paragraph_title",
        "doc_title",
        "figure_title",
        "content",
        "number",
    ];
    let mut stats: Vec<Vec<f64>> = Vec::new();
    let mut header_texts: HashMap<String, HashSet<usize>> = HashMap::new();
    let mut family_pages: HashMap<String, HashSet<usize>> = HashMap::new();
    for (pi, p) in pages.iter().enumerate() {
        let w = p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let h = p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let bs = p
            .get("parsing_res_list")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut features: Vec<f64> = Vec::new();
        for label in labels9 {
            let chosen: Vec<&Value> = bs.iter().filter(|b| block_label(b) == label).collect();
            let areas: Vec<f64> = chosen
                .iter()
                .map(|b| {
                    let bb = block_bbox(b);
                    (bb[2] - bb[0]).max(0.0) * (bb[3] - bb[1]).max(0.0) / w / h
                })
                .collect();
            features.push(chosen.len() as f64);
            features.push(areas.iter().sum());
            features.push(areas.iter().copied().fold(0.0f64, f64::max));
        }
        stats.push(features);
        for b in &bs {
            if block_label(b) == "header" {
                let key = norm(&block_content(b));
                header_texts.entry(key.clone()).or_default().insert(pi);
                let fam = RE_DIGITS.replace_all(&key, "#").into_owned();
                family_pages.entry(fam).or_default().insert(pi);
            }
        }
    }
    let npages = stats.len();
    let docmean: Vec<f64> = if npages > 0 {
        (0..27)
            .map(|k| stats.iter().map(|row| row[k]).sum::<f64>() / npages as f64)
            .collect()
    } else {
        vec![0.0; 27]
    };
    let page_count = (pages.len() as i64).max(1) as f64;
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(meta.len());
    for (k, r) in meta.iter().enumerate() {
        let pi = r.page - 1;
        let p = &pages[pi];
        let h = p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let bs = p
            .get("parsing_res_list")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let (a, b, c, d) = (r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]);
        let mut context: Vec<f64> = Vec::new();
        context.extend_from_slice(&stats[pi]);
        context.extend_from_slice(&docmean);
        for label in ["table", "image", "text", "paragraph_title"] {
            let mut below: Vec<f64> = Vec::new();
            let mut above: Vec<f64> = Vec::new();
            let mut overlap: Vec<f64> = Vec::new();
            for q in bs.iter().filter(|q| block_label(q) == label) {
                let (u, v, uu, vv) = {
                    let bb = block_bbox(q);
                    (bb[0], bb[1], bb[2], bb[3])
                };
                let horizontal = (c.min(uu) - a.max(u)).max(0.0)
                    / (c - a).min(uu - u).max(1.0);
                if horizontal < 0.2 {
                    continue;
                }
                if v >= d - 3.0 {
                    below.push((v - d).max(0.0) / h);
                }
                if vv <= b + 3.0 {
                    above.push((b - vv).max(0.0) / h);
                }
                let inter = (c.min(uu) - a.max(u)).max(0.0) * (d.min(vv) - b.max(v)).max(0.0);
                overlap.push(inter / ((c - a) * (d - b)).max(1.0));
            }
            context.push(below.iter().copied().fold(f64::INFINITY, f64::min).min(1.0).max(0.0));
            context.push(above.iter().copied().fold(f64::INFINITY, f64::min).min(1.0).max(0.0));
            context.push(overlap.iter().copied().fold(0.0f64, f64::max));
        }
        let key = norm(&r.text);
        let mut ps: Vec<usize> = header_texts
            .get(&key)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        ps.sort_unstable();
        let span = if ps.is_empty() {
            0
        } else {
            ps[ps.len() - 1] - ps[0] + 1
        } as f64;
        let fam_key = RE_DIGITS.replace_all(&key, "#").into_owned();
        let fam_count = family_pages.get(&fam_key).map(|s| s.len()).unwrap_or(0) as f64;
        context.extend([
            ps.len() as f64 / page_count,
            span / page_count,
            ps.len() as f64 / span.max(1.0),
            header_texts.len() as f64 / page_count,
            fam_count / page_count,
            if RE_IDS.is_match(&r.text).unwrap_or(false) { 1.0 } else { 0.0 },
            if RE_CONT.is_match(&r.text).unwrap_or(false) { 1.0 } else { 0.0 },
            if RE_MARK.is_match(&r.text).unwrap_or(false) { 1.0 } else { 0.0 },
            if RE_INDEX.is_match(&r.text).unwrap_or(false) { 1.0 } else { 0.0 },
        ]);
        let mut row = x[k].clone();
        row.extend(context.iter().map(|&v| v as f32));
        out.push(row);
    }
    out
}
