use std::collections::HashMap;

use serde_json::Value;

use super::text_features::{dbbox, dblocks, dlabel};

pub struct PanelInfo {
    pub bands: HashMap<usize, i64>,
    pub gutter: f64,
    pub cuts: Vec<f64>,
    pub main: Vec<usize>,
}

pub fn detect(p: &Value) -> Option<PanelInfo> {
    let bs = dblocks(p);
    let w = p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let h = p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
    if bs.iter().any(|b| dlabel(b) == "table") {
        return None;
    }
    let main: Vec<usize> = bs
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            matches!(dlabel(b), "text" | "abstract") && {
                let bx = dbbox(b);
                bx[2] - bx[0] > 0.15 * w
                    && bx[2] - bx[0] < 0.43 * w
                    && bx[1] > 0.1 * h
                    && bx[3] < 0.94 * h
            }
        })
        .map(|(i, _)| i)
        .collect();
    if main.len() < 12 {
        return None;
    }
    let mut xs: Vec<f64> = main.iter().map(|&i| dbbox(&bs[i])[0]).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut split = (0.0f64, 0.0f64);
    let mut best = f64::NEG_INFINITY;
    for w2 in xs.windows(2) {
        let gap = w2[1] - w2[0];
        if gap > best {
            best = gap;
            split = (w2[0], w2[1]);
        }
    }
    let gutter = (split.0 + split.1) / 2.0;
    if split.1 - split.0 < 0.16 * w {
        return None;
    }
    let left: Vec<usize> = main.iter().copied().filter(|&i| dbbox(&bs[i])[0] < gutter).collect();
    let right: Vec<usize> = main.iter().copied().filter(|&i| dbbox(&bs[i])[0] >= gutter).collect();
    if left.len().min(right.len()) < 4 {
        return None;
    }
    let mut intervals: Vec<(f64, f64)> = main.iter().map(|&i| (dbbox(&bs[i])[1], dbbox(&bs[i])[3])).collect();
    intervals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut union: Vec<(f64, f64)> = Vec::new();
    for (y, b) in intervals {
        if union.is_empty() || y > union[union.len() - 1].1 {
            union.push((y, b));
        } else {
            let last = union.last_mut().unwrap();
            last.1 = last.1.max(b);
        }
    }
    let cuts: Vec<f64> = union
        .windows(2)
        .filter(|w| w[1].0 - w[0].1 > 0.045 * h)
        .map(|w| (w[0].1 + w[1].0) / 2.0)
        .collect();
    if cuts.len() < 2 {
        return None;
    }
    let band_of = |i: usize| -> i64 {
        cuts.iter().filter(|&&c| dbbox(&bs[i])[1] > c).count() as i64
    };
    let mut bands_map: HashMap<i64, Vec<usize>> = HashMap::new();
    for &i in &main {
        bands_map.entry(band_of(i)).or_default().push(i);
    }
    if bands_map.len() != cuts.len() + 1
        || bands_map.values().any(|ii| {
            ii.len() < 3
                || !ii.iter().any(|i| left.contains(i))
                || !ii.iter().any(|i| right.contains(i))
        })
    {
        return None;
    }
    let mut bands: HashMap<usize, i64> = HashMap::new();
    for i in 0..bs.len() {
        bands.insert(i, band_of(i));
    }
    Some(PanelInfo {
        bands,
        gutter,
        cuts,
        main,
    })
}

pub fn order(p: &Value, info: &PanelInfo) -> Vec<usize> {
    let bs = dblocks(p);
    let w = p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let top = info.main.iter().map(|&i| dbbox(&bs[i])[1]).fold(f64::INFINITY, f64::min);
    let bottom = info.main.iter().map(|&i| dbbox(&bs[i])[3]).fold(f64::NEG_INFINITY, f64::max);
    let mut idx: Vec<usize> = (0..bs.len()).collect();
    idx.sort_by(|&a, &b| {
        let key = |i: usize| {
            let bx = dbbox(&bs[i]);
            let (x, y, r, bot) = (bx[0], bx[1], bx[2], bx[3]);
            let mut band = info.bands.get(&i).copied().unwrap_or(0);
            if bot < top {
                band = -1;
            } else if y > bottom {
                band = info.cuts.len() as i64 + 1;
            }
            let mut col: i64 = if x < info.gutter { 0 } else { 1 };
            if r - x < 0.14 * w && r < info.gutter - 0.15 * w {
                col = -1;
            }
            (band, col, y.to_bits(), i)
        };
        let (ka, kb) = (key(a), key(b));
        ka.0.cmp(&kb.0)
            .then(ka.1.cmp(&kb.1))
            .then(dbbox(&bs[a])[1].partial_cmp(&dbbox(&bs[b])[1]).unwrap_or(std::cmp::Ordering::Equal))
            .then(ka.3.cmp(&kb.3))
    });
    idx
}
