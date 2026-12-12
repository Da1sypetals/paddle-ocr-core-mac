use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::Value;

use super::textutil::{nfkc, py_trim};

pub const LABELS: [&str; 8] = [
    "doc_title",
    "paragraph_title",
    "text",
    "header",
    "aside_text",
    "figure_title",
    "content",
    "footer",
];
pub const FAMILIES: [&str; 19] = [
    "plain",
    "caps",
    "major",
    "num",
    "num_paren",
    "cn",
    "cn_paren",
    "cn_upper",
    "cn_章",
    "cn_节",
    "cn_部",
    "cn_篇",
    "cn_卷",
    "en_chapter",
    "en_section",
    "en_part",
    "roman",
    "letter",
    "stem",
];

static RE_UNWRAP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\+(?:text|mathrm|textrm|textbf|textit|underline)\s*\{([^{}]*)\}").unwrap()
});
static RE_NONWORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w]").unwrap());
static RE_NUMBER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(\d+(?:[.\-]\d+)*)").unwrap());
static RE_NUMSEP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.\-]").unwrap());

/// global_hierarchy.export_records 的记录。
#[derive(Clone)]
pub struct MlRecord {
    pub page: usize,
    pub index: usize,
    pub label: String,
    pub level: i64,
    pub text: String,
    pub original_label: Option<String>,
    pub original_text: Option<String>,
    pub bbox: [f64; 4],
    pub width: f64,
    pub height: f64,
    pub visual: Value,
    pub estimated_font: f64,
    pub family: (String, i64),
    pub toc_hint: Option<i64>,
}

impl MlRecord {
    pub fn visual_f64(&self, key: &str, default: f64) -> f64 {
        self.visual
            .get(key)
            .and_then(|v| v.as_f64())
            .unwrap_or(default)
    }
}

pub fn norm(s: &str) -> String {
    let mut s = nfkc(s);
    if s.contains('\\') {
        for _ in 0..6 {
            match RE_UNWRAP.replace_all(&s, "$1") {
                r => {
                    let r_string = r.into_owned();
                    if r_string == s {
                        break;
                    }
                    s = r_string;
                }
            }
        }
    }
    let stripped = RE_NONWORD.replace_all(&s, "");
    stripped.to_lowercase()
}

pub fn fsize(r: &MlRecord) -> f64 {
    let a = r.visual_f64("font", r.estimated_font);
    let b = r.estimated_font;
    (if a > b * 1.8 { b } else { a }).max(0.1)
}

pub fn med(xs: &[f64], default: f64) -> f64 {
    super::textutil::median_or(xs, default)
}

pub fn number(s: &str) -> Vec<i64> {
    let normalized = nfkc(s);
    match RE_NUMBER.captures(&normalized) {
        Ok(Some(caps)) => {
            let m = caps.get(1).unwrap().as_str().to_string();
            RE_NUMSEP
                .split(&m)
                .filter_map(|p| p.ok())
                .filter_map(|p| p.parse::<i64>().ok())
                .collect()
        }
        _ => Vec::new(),
    }
}

pub fn pair_features(a: &MlRecord, b: &MlRecord, fa: &[f32], fb: &[f32]) -> Vec<f32> {
    let na = number(&a.text);
    let nb = number(&b.text);
    let mut common = 0usize;
    for (x, y) in na.iter().zip(nb.iter()) {
        if x != y {
            break;
        }
        common += 1;
    }
    let dens = |r: &MlRecord| r.visual_f64("density", 0.25);
    let feats: Vec<f64> = vec![
        fsize(b) / fsize(a),
        dens(b) / dens(a).max(0.01),
        b.bbox[0] / b.width - a.bbox[0] / a.width,
        (b.bbox[0] + b.bbox[2]) / b.width / 2.0 - (a.bbox[0] + a.bbox[2]) / a.width / 2.0,
        (b.page as i64 - a.page as i64) as f64,
        if b.page == a.page { 1.0 } else { 0.0 },
        (b.level - a.level) as f64,
        if a.family == b.family { 1.0 } else { 0.0 },
        if a.label == b.label { 1.0 } else { 0.0 },
        if norm(&a.text) == norm(&b.text) { 1.0 } else { 0.0 },
        common as f64,
        na.len() as f64,
        nb.len() as f64,
        if !na.is_empty()
            && !nb.is_empty()
            && na.len() == nb.len()
            && na[..na.len() - 1] == nb[..nb.len() - 1]
            && nb[nb.len() - 1] == na[na.len() - 1] + 1
        {
            1.0
        } else {
            0.0
        },
        if !na.is_empty() && !nb.is_empty() && nb.len() > na.len() && nb[..na.len()] == na[..] {
            1.0
        } else {
            0.0
        },
        if !nb.is_empty() && nb[nb.len() - 1] == 1 {
            1.0
        } else {
            0.0
        },
        if !na.is_empty() && !nb.is_empty() && nb[0] > na[0] {
            1.0
        } else {
            0.0
        },
    ];
    let mut out: Vec<f32> = Vec::with_capacity(fa.len() * 3 + feats.len());
    out.extend_from_slice(fa);
    out.extend_from_slice(fb);
    out.extend(fa.iter().zip(fb.iter()).map(|(x, y)| y - x));
    out.extend(feats.iter().map(|&v| v as f32));
    out
}

const CN_CHARS: &str = "一二三四五六七八九十百千零〇两兩";

static RE_SEQ_CN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(r"^([{CN_CHARS}]+)(?:[、.\s]+|(?=[\u4e00-\u9fff]))")).unwrap()
});

pub fn sequence(text: &str, family_str: &str, depth: i64) -> String {
    let s = nfkc(text);
    let s = py_trim(&s);
    if let Ok(Some(caps)) = RE_SEQ_CN.captures(s) {
        let m1 = caps.get(1).unwrap().as_str();
        if m1.chars().count() <= 4 {
            return if family_str == "plain" {
                "cn_bare".to_string()
            } else {
                family_str.to_string()
            };
        }
    }
    if ["plain", "caps", "major"].contains(&family_str) {
        return family_str.to_string();
    }
    let mut out = format!("{family_str}:{depth}");
    if s.starts_with('(') {
        out.push_str(":paren");
    }
    out
}

pub fn sequence_of(r: &MlRecord) -> String {
    sequence(&r.text, &r.family.0, r.family.1)
}
