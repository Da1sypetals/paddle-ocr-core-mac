use std::sync::LazyLock;

use fancy_regex::Regex;

use super::table_graph::{Frag, Tab};

static RE_WS_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static RE_NUMKIND: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\d.,，%％()（）+−\-—/]+$").unwrap());

pub fn kind(s: &str) -> usize {
    let s = RE_WS_RUN.replace_all(s, "");
    if s.is_empty() {
        return 0;
    }
    if RE_NUMKIND.is_match(&*s).unwrap_or(false) {
        return if s.contains('%') || s.contains('％') { 2 } else { 1 };
    }
    if ["y", "n", "yes", "no", "是", "否"].contains(&s.to_lowercase().as_str()) {
        return 3;
    }
    if s.chars().count() < 35 {
        4
    } else {
        5
    }
}

pub fn profiles(tab: &Tab) -> Vec<[f64; 7]> {
    let width = tab.ncols;
    let mut out = vec![[0.0f64; 7]; width];
    let start = tab.grid.len().saturating_sub(25);
    for row in &tab.grid[start..] {
        for &(col, cs, _rs, ref s) in row {
            if cs != 1 {
                continue;
            }
            out[col][kind(s)] += 1.0;
            out[col][6] += (s.chars().count() as f64).ln_1p();
        }
    }
    for row in out.iter_mut() {
        let n = row[..6].iter().sum::<f64>().max(1.0);
        for k in 0..6 {
            row[k] /= n;
        }
        row[6] /= n * 5.0;
    }
    out
}

pub fn align(a: &Tab, b: &Tab) -> (f64, Vec<(usize, usize)>) {
    let x = profiles(a);
    let y = profiles(b);
    let (n, m) = (x.len(), y.len());
    let mut c = vec![vec![0.0f64; m]; n];
    for i in 0..n {
        for j in 0..m {
            let mut sum = 0.0f64;
            for k in 0..7 {
                sum += (x[i][k] - y[j][k]).abs();
            }
            let mut cost = sum * 0.5;
            if x[i][0] > 0.9 || y[j][0] > 0.9 {
                cost *= 0.4;
            }
            c[i][j] = cost;
        }
    }
    let inf = f64::INFINITY;
    let mut dp = vec![vec![inf; m + 1]; n + 1];
    dp[0][0] = 0.0;
    let mut back: std::collections::HashMap<(usize, usize), (usize, usize)> =
        std::collections::HashMap::new();
    for i in 0..=n {
        for j in 0..=m {
            let d = dp[i][j];
            if i < n && j < m {
                let value = d + c[i][j];
                if value < dp[i + 1][j + 1] {
                    dp[i + 1][j + 1] = value;
                    back.insert((i + 1, j + 1), (i, j));
                }
            }
            if i < n && d + 0.65 < dp[i + 1][j] {
                dp[i + 1][j] = d + 0.65;
                back.insert((i + 1, j), (i, j));
            }
            if j < m && d + 0.65 < dp[i][j + 1] {
                dp[i][j + 1] = d + 0.65;
                back.insert((i, j + 1), (i, j));
            }
        }
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut at = (n, m);
    while at != (0, 0) {
        let previous = back[&at];
        if at.0 > previous.0 && at.1 > previous.1 {
            pairs.push(previous);
        }
        at = previous;
    }
    pairs.reverse();
    (dp[n][m] / (n.max(m).max(1) as f64), pairs)
}

pub fn continuation(a: &Frag, b: &Frag) -> Option<(f64, Vec<(usize, usize)>, [usize; 2])> {
    let ta = &a.tab;
    let tb = &b.tab;
    let (n, m) = (ta.ncols, tb.ncols);
    if !(a.page + 1 == b.page && a.rank + 1 == a.tables_on_page && b.rank == 0) {
        return None;
    }
    if !(3..=20).contains(&n.min(m)) || !(3..=20).contains(&n.max(m)) || (n as i64 - m as i64).abs() > 3 {
        return None;
    }
    if !a.body_after.is_empty()
        || b.body_before
            .iter()
            .any(|q| q.get("block_label").and_then(|v| v.as_str()) != Some("table_title"))
    {
        return None;
    }
    let (ba, bb) = (a.bbox, b.bbox);
    let wa = ba[2] - ba[0];
    let wb = bb[2] - bb[0];
    if (wa - wb).abs() / wa.max(wb).max(0.01) > 0.13 || (ba[0] - bb[0]).abs() > 0.07 {
        return None;
    }
    if ba[3] < a.doc_bottom - 0.08 || bb[1] > b.doc_top + 0.08 {
        return None;
    }
    let first = &tb.rows[0];
    let last = &ta.rows[ta.rows.len() - 1];
    if !last.is_empty() {
        let s = last[0].trim().to_lowercase();
        if matches!(s.as_str(), "合计" | "合計" | "总计" | "總計" | "total" | "grand total") {
            return None;
        }
    }
    let nonempty = first.iter().filter(|s| !s.trim().is_empty()).count();
    let numeric = first.iter().filter(|s| matches!(kind(s), 1 | 2)).count();
    if !(numeric >= 2 || (nonempty <= 2 && first.len() >= 3)) {
        return None;
    }
    let (cost, pairs) = align(ta, tb);
    let strict = (wa - wb).abs() / wa.max(wb).max(0.01) < 0.025
        && (ba[0] - bb[0]).abs() < 0.015
        && ba[3] >= a.doc_bottom - 0.025
        && bb[1] <= b.doc_top + 0.025;
    let mut limit = 0.3f64;
    if strict {
        limit = if nonempty <= 2 && first.len() >= 4 {
            0.7
        } else if nonempty <= 2 {
            0.45
        } else {
            0.36
        };
    }
    if cost < limit && pairs.len() >= n.min(m).saturating_sub(1) {
        Some((cost, pairs, [n, m]))
    } else {
        None
    }
}
