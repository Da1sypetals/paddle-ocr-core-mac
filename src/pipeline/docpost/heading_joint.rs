use std::collections::HashSet;
use std::sync::LazyLock;

use fancy_regex::Regex;

use super::heading_ml_features::{fsize, norm, pair_features, sequence_of, MlRecord};
use super::textutil::nfkc;
use super::trees::TreeClassifier;

pub fn py_isupper(s: &str) -> bool {
    let mut any_cased = false;
    for c in s.chars() {
        if c.is_lowercase() {
            return false;
        }
        if c.is_uppercase() {
            any_cased = true;
        }
    }
    any_cased
}

const CN_ORD: &str = "零〇一二三四五六七八九十百千两兩";

static RE_ORD_CN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^第([{CN_ORD}\d]+([章节節部篇卷]))")).unwrap());
static RE_ORD_EN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(chapter|section|part|appendix|annex)\s+([IVXLCDM]+|\d+(?:\.\d+)*)\b").unwrap());
static RE_ORD_DEC: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\d+(?:\.\d+)*)(?:[.)、:\s]|$)").unwrap());

pub fn ordinal(s: &str) -> (String, Vec<i64>) {
    let s = nfkc(s);
    let s = s.trim();
    if let Ok(Some(caps)) = RE_ORD_CN.captures(s) {
        return (format!("cn_{}", caps.get(2).unwrap().as_str()), Vec::new());
    }
    if let Ok(Some(caps)) = RE_ORD_EN.captures(s) {
        let num_s = caps.get(2).unwrap().as_str();
        let nums = if num_s.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
            num_s.split('.').map(|p| p.parse().unwrap_or(0)).collect()
        } else {
            Vec::new()
        };
        return (caps.get(1).unwrap().as_str().to_lowercase(), nums);
    }
    if let Ok(Some(caps)) = RE_ORD_DEC.captures(s) {
        return (
            "decimal".to_string(),
            caps.get(1)
                .unwrap()
                .as_str()
                .split('.')
                .map(|p| p.parse().unwrap_or(0))
                .collect(),
        );
    }
    let pats: Vec<(String, String)> = vec![
        (format!(r"^\([0-9]+\)"), "number_paren".into()),
        (format!(r"^[{}]+[、.\s]", CN_ORD), "cn_list".into()),
        (format!(r"^\\([{CN_ORD}]+\\)"), "cn_paren".into()),
        (r"^[IVXLCDM]+[.)\s]".into(), "roman_upper".into()),
        (r"^[ivxlcdm]+[.)\s]".into(), "roman_lower".into()),
        (r"^\([A-Z]\)".into(), "letter_upper_paren".into()),
        (r"^\([a-z]\)".into(), "letter_lower_paren".into()),
        (r"^[A-Z][.)]".into(), "letter_upper".into()),
        (r"^[a-z][.)]".into(), "letter_lower".into()),
    ];
    for (pat, name) in pats {
        if let Ok(re) = Regex::new(&pat) {
            if re.is_match(s).unwrap_or(false) {
                return (name, Vec::new());
            }
        }
    }
    ("plain".to_string(), Vec::new())
}

pub fn graph_edges(meta: &[MlRecord]) -> Vec<(usize, usize)> {
    let n = meta.len();
    if n < 2 {
        return Vec::new();
    }
    let z: Vec<[f64; 4]> = meta
        .iter()
        .map(|r| {
            [
                fsize(r).ln(),
                r.bbox[0] / r.width * 2.0,
                r.visual_f64("density", 0.25),
                if py_isupper(&r.text) { 0.2 } else { 0.0 },
            ]
        })
        .collect();
    let ords: Vec<(String, Vec<i64>)> = meta.iter().map(|r| ordinal(&r.text)).collect();
    let seq: Vec<String> = meta.iter().map(sequence_of).collect();
    let keys: Vec<String> = meta.iter().map(|r| norm(&r.text)).collect();
    let mut edges: HashSet<(usize, usize)> = HashSet::new();
    for i in 0..n {
        let mut dist: Vec<f64> = (0..n)
            .map(|j| {
                let mut d = 0.0;
                for k in 0..4 {
                    let diff = z[j][k] - z[i][k];
                    d += diff * diff;
                }
                if seq[j] != seq[i] {
                    d += 0.15;
                }
                d
            })
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            dist[a]
                .partial_cmp(&dist[b])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let take = n.min(9);
        let mut candidates: HashSet<usize> = order[..take].iter().copied().collect();
        for j in i.saturating_sub(5)..(i + 6).min(n) {
            candidates.insert(j);
        }
        let mut same: Vec<usize> = (0..n)
            .filter(|&j| {
                j != i
                    && (keys[j] == keys[i]
                        || (ords[i].0 != "plain"
                            && ords[j].0 == ords[i].0
                            && ords[j].1.len() == ords[i].1.len()))
            })
            .collect();
        same.sort_by(|&a, &b| (a as i64 - i as i64).abs().cmp(&(b as i64 - i as i64).abs()).then(a.cmp(&b)));
        for &j in same.iter().take(8) {
            candidates.insert(j);
        }
        for j in 0..n.min(3) {
            candidates.insert(j);
        }
        for j in candidates {
            if i != j {
                edges.insert((i.min(j), i.max(j)));
            }
        }
        let _ = &mut dist;
    }
    let mut edges: Vec<(usize, usize)> = edges.into_iter().collect();
    edges.sort_unstable();
    edges
}

pub fn relation_features(
    a: &MlRecord,
    b: &MlRecord,
    fa: &[f32],
    fb: &[f32],
    oa: &(String, Vec<i64>),
    ob: &(String, Vec<i64>),
) -> Vec<f32> {
    let mut common = 0usize;
    for (u, v) in oa.1.iter().zip(ob.1.iter()) {
        if u != v {
            break;
        }
        common += 1;
    }
    let na = &oa.1;
    let nb = &ob.1;
    let extra: Vec<f32> = vec![
        if oa.0 == ob.0 { 1.0 } else { 0.0 },
        if oa.0 == "plain" { 1.0 } else { 0.0 },
        if ob.0 == "plain" { 1.0 } else { 0.0 },
        na.len() as f32,
        nb.len() as f32,
        common as f32,
        if !na.is_empty() && !nb.is_empty() && na.len() < nb.len() && nb[..na.len()] == na[..] {
            1.0
        } else {
            0.0
        },
        if !na.is_empty() && !nb.is_empty() && nb.len() < na.len() && na[..nb.len()] == nb[..] {
            1.0
        } else {
            0.0
        },
        if !na.is_empty()
            && !nb.is_empty()
            && na.len() == nb.len()
            && na[..na.len() - 1] == nb[..nb.len() - 1]
        {
            1.0
        } else {
            0.0
        },
        if a.page == 1 { 1.0 } else { 0.0 },
        if b.page == 1 { 1.0 } else { 0.0 },
    ];
    let mut out = pair_features(a, b, fa, fb);
    out.extend(extra);
    out
}

#[derive(Clone)]
pub struct RelFactors {
    pub jidx: Vec<usize>,
    pub vm: Vec<f64>,
    pub v0: Vec<f64>,
    pub vp: Vec<f64>,
}

/// heading_joint_relations.arrays(factors(...)) 的 CPU 直算版本。
pub fn factor_arrays(meta: &[MlRecord], x: &[Vec<f32>], model: &TreeClassifier) -> Vec<Option<RelFactors>> {
    let n = meta.len();
    if n < 2 {
        return vec![None; n];
    }
    let edges = graph_edges(meta);
    let classes = model.classes_kind();
    let col_of = |c: i64| -> Option<usize> { classes.iter().position(|&x| x == c) };
    let ords: Vec<(String, Vec<i64>)> = meta.iter().map(|r| ordinal(&r.text)).collect();
    let log_floor = (1e-5f64).ln();
    let mut per_j: Vec<Vec<(usize, [f64; 3])>> = vec![Vec::new(); n];
    // 批量预测（每 4096 条边），与 python 分块无关，结果逐边提取。
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(edges.len());
    for &(i, j) in &edges {
        rows.push(relation_features(&meta[i], &meta[j], &x[i], &x[j], &ords[i], &ords[j]));
    }
    let probs = model.predict_proba_f32(&rows);
    for (e, &(i, j)) in edges.iter().enumerate() {
        let lp = |c: i64| -> f64 {
            match col_of(c) {
                Some(k) => probs[e][k].max(1e-5).ln(),
                None => log_floor,
            }
        };
        per_j[j].push((i, [lp(-1), lp(0), lp(1)]));
    }
    per_j
        .into_iter()
        .map(|v| {
            if v.is_empty() {
                None
            } else {
                Some(RelFactors {
                    jidx: v.iter().map(|&(i, _)| i).collect(),
                    vm: v.iter().map(|&(_, lp)| lp[0]).collect(),
                    v0: v.iter().map(|&(_, lp)| lp[1]).collect(),
                    vp: v.iter().map(|&(_, lp)| lp[2]).collect(),
                })
            }
        })
        .collect()
}
