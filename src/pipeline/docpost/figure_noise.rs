use std::collections::HashSet;
use std::sync::LazyLock;

use fancy_regex::Regex;

static RE_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"!\[[^\]]*\]\([^)]*?page(\d+)_(\d+)_(\d+)_(\d+)_(\d+)\.\w+\)").unwrap()
});

fn iou(a: [i64; 4], b: [i64; 4]) -> f64 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0);
    let inter = ix * iy;
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if u > 0 {
        inter as f64 / u as f64
    } else {
        0.0
    }
}

pub fn noise(refs: &[(i64, [i64; 4])]) -> HashSet<usize> {
    let mut out: HashSet<usize> = HashSet::new();
    for (i, (page, b)) in refs.iter().enumerate() {
        let w = (b[2] - b[0]).max(1) as f64;
        let h = (b[3] - b[1]).max(1) as f64;
        let area = (b[2] - b[0]) * (b[3] - b[1]);
        if area < 400 || (w / h).max(h / w) > 15.0 {
            out.insert(i);
            continue;
        }
        if area < 2500 {
            let pages: HashSet<i64> = refs
                .iter()
                .filter(|(p, c)| *p != *page && iou(*b, *c) > 0.8)
                .map(|(p, _)| *p)
                .collect();
            if pages.len() >= 5 {
                out.insert(i);
            }
        }
    }
    out
}

pub fn apply(text: &str) -> (String, usize) {
    let matches: Vec<(usize, usize, i64, [i64; 4])> = RE_REF
        .captures_iter(text)
        .filter_map(|c| c.ok())
        .map(|caps| {
            let m = caps.get(0).unwrap();
            let page: i64 = caps.get(1).unwrap().as_str().parse().unwrap_or(0);
            let bx = [
                caps.get(2).unwrap().as_str().parse().unwrap_or(0),
                caps.get(3).unwrap().as_str().parse().unwrap_or(0),
                caps.get(4).unwrap().as_str().parse().unwrap_or(0),
                caps.get(5).unwrap().as_str().parse().unwrap_or(0),
            ];
            (m.start(), m.end(), page, bx)
        })
        .collect();
    let refs: Vec<(i64, [i64; 4])> = matches.iter().map(|m| (m.2, m.3)).collect();
    let drop = noise(&refs);
    if drop.is_empty() {
        return (text.to_string(), 0);
    }
    let mut out = String::new();
    let mut last = 0usize;
    for (i, m) in matches.iter().enumerate() {
        if drop.contains(&i) {
            out.push_str(&text[last..m.0]);
            last = m.1;
        }
    }
    out.push_str(&text[last..]);
    (out, drop.len())
}
