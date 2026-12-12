use std::collections::HashSet;
use std::sync::LazyLock;

use fancy_regex::Regex;

use super::column_alignment::{align, kind};
use super::table_graph::{norm, Frag};

static RE_TOTAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:合计|合計|总计|總計|grand total|^total)\s*$").unwrap());
static RE_LOWER_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z，,）)]").unwrap());
static RE_STOP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[。.!?！？]$").unwrap());
static RE_CN_ITEM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*[（(]?[一二三四五六七八九十]+[、．.）)]").unwrap());
static RE_TOKEN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z]{2,}|[\u{4e00}-\u{9fff}]+").unwrap());
static RE_ROW_NUM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*\d{1,5}[.)、．]?\s*$").unwrap());
static RE_NONDIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\D").unwrap());

fn numeric_sequence(rows: &[Vec<String>]) -> Vec<f64> {
    let mut vals = Vec::new();
    for row in rows {
        if !row.is_empty() && RE_ROW_NUM.is_match(&row[0]).unwrap_or(false) {
            let digits = RE_NONDIGIT.replace_all(&row[0], "");
            if let Ok(v) = digits.parse::<f64>() {
                vals.push(v);
            }
        }
    }
    vals
}

fn row_stats(row: &[String]) -> Vec<f64> {
    let n = (row.len()).max(1);
    let ks: Vec<usize> = row.iter().map(|s| kind(s)).collect();
    let mut out: Vec<f64> = (0..6)
        .map(|c| ks.iter().filter(|&&k| k == c).count() as f64 / n as f64)
        .collect();
    out.push((row.iter().map(|s| s.chars().count()).sum::<usize>() as f64 / n as f64).ln_1p());
    out
}

struct FragTerms {
    first: Vec<String>,
    last: Vec<String>,
    span: f64,
    total_last: f64,
    lower_first: f64,
    stop_last: f64,
    cn_item: f64,
    numbers: Vec<f64>,
    head_tokens: HashSet<String>,
    tail_tokens: HashSet<String>,
    norm_rows: Vec<Vec<String>>,
    stats_first: Vec<f64>,
    stats_last: Vec<f64>,
}

fn fragment_terms(f: &Frag) -> FragTerms {
    let rows = &f.tab.rows;
    let first: Vec<String> = rows.first().cloned().unwrap_or_default();
    let last: Vec<String> = rows.last().cloned().unwrap_or_default();
    let token = |rr: &[Vec<String>]| -> HashSet<String> {
        let joined = rr
            .iter()
            .map(|row| row.join(" "))
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        RE_TOKEN
            .find_iter(&joined)
            .filter_map(|m| m.ok())
            .map(|m| m.as_str().to_string())
            .collect()
    };
    FragTerms {
        first: first.clone(),
        last: last.clone(),
        span: (f.doc_bottom - f.doc_top).max(0.2),
        total_last: if !last.is_empty() && RE_TOTAL.is_match(&last[0]).unwrap_or(false) {
            1.0
        } else {
            0.0
        },
        lower_first: if !first.is_empty() && RE_LOWER_START.is_match(&first[0]).unwrap_or(false) {
            1.0
        } else {
            0.0
        },
        stop_last: if !last.is_empty() && RE_STOP.is_match(&last[0]).unwrap_or(false) {
            1.0
        } else {
            0.0
        },
        cn_item: if rows
            .iter()
            .any(|r| !r.is_empty() && RE_CN_ITEM.is_match(&r[0]).unwrap_or(false))
        {
            1.0
        } else {
            0.0
        },
        numbers: numeric_sequence(rows),
        head_tokens: token(&rows[..2.min(rows.len())]),
        tail_tokens: token(&rows[rows.len().saturating_sub(2)..]),
        norm_rows: (0..3)
            .map(|i| {
                rows.get(i)
                    .map(|r| r.iter().map(|x| norm(x)).collect())
                    .unwrap_or_default()
            })
            .collect(),
        stats_first: row_stats(&first),
        stats_last: row_stats(&last),
    }
}

pub fn extras(a: &Frag, b: &Frag) -> Vec<f32> {
    let ra = &a.tab.rows;
    let rb = &b.tab.rows;
    let fa = fragment_terms(a);
    let fb = fragment_terms(b);
    let aa = &fa.last;
    let bb = &fb.first;
    let span = fa.span;
    let spb = fb.span;
    let geom = [
        (a.doc_bottom - a.bbox[3]) / span,
        (b.bbox[1] - b.doc_top) / spb,
        (a.bbox[3] - a.bbox[1]) / span,
        (b.bbox[3] - b.bbox[1]) / spb,
    ];
    let n = aa.len().max(bb.len()).max(1);
    let boundary = [
        aa.iter()
            .zip(bb.iter())
            .filter(|(x, y)| x.trim().is_empty() && y.trim().is_empty())
            .count() as f64
            / n as f64,
        aa.iter()
            .zip(bb.iter())
            .filter(|(x, y)| x.trim().is_empty() != y.trim().is_empty())
            .count() as f64
            / n as f64,
        fa.total_last,
        fb.lower_first,
        fa.stop_last,
        fa.cn_item,
        fb.cn_item,
    ];
    let (va, vb) = (&fa.numbers, &fb.numbers);
    let mut seq = vec![
        va.len() as f64 / (ra.len().max(1) as f64),
        vb.len() as f64 / (rb.len().max(1) as f64),
        if !va.is_empty() && !vb.is_empty() { 1.0 } else { 0.0 },
        if !va.is_empty() && !vb.is_empty() && va[va.len() - 1] + 1.0 == vb[0] {
            1.0
        } else {
            0.0
        },
        if !va.is_empty() && !vb.is_empty() && vb[0] <= va[va.len() - 1] {
            1.0
        } else {
            0.0
        },
    ];
    if !va.is_empty() && !vb.is_empty() {
        let d = vb[0] - va[va.len() - 1];
        seq.push(d.abs().ln_1p().copysign(d));
    } else {
        seq.push(0.0);
    }
    let dp = if a.tab.ncols.min(b.tab.ncols) >= 1 && a.tab.ncols.max(b.tab.ncols) <= 25 {
        let (cost, pairs) = align(&a.tab, &b.tab);
        [cost, pairs.len() as f64 / (a.tab.ncols.max(b.tab.ncols) as f64)]
    } else {
        [2.0, 0.0]
    };
    let (xa, xb, xt) = (&fa.head_tokens, &fb.head_tokens, &fa.tail_tokens);
    let overlap = [
        xa.intersection(xb).count() as f64 / (xa.union(xb).count().max(1) as f64),
        xt.intersection(xb).count() as f64 / (xt.union(xb).count().max(1) as f64),
    ];
    let mut schema: Vec<f64> = Vec::new();
    for i in 0..3 {
        let (x, y) = (&fa.norm_rows[i], &fb.norm_rows[i]);
        schema.push(if x.len() == y.len() { 1.0 } else { 0.0 });
        schema.push(
            x.iter()
                .zip(y.iter())
                .filter(|(v, w)| v == w)
                .count() as f64
                / (x.len().max(y.len()).max(1) as f64),
        );
    }
    let mut out: Vec<f64> = Vec::new();
    out.extend(geom);
    out.extend(boundary);
    out.extend(seq);
    out.extend(dp);
    out.extend(overlap);
    out.extend(schema);
    out.extend(fa.stats_last.iter().copied());
    out.extend(fb.stats_first.iter().copied());
    out.iter().map(|&v| v as f32).collect()
}
