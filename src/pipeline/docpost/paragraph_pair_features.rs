use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::Value;

use super::charcount;
use super::text_features::{dblocks, dcontent, dlabel, dbbox};
use super::textutil::{median_or, py_trim};

pub const LABELS: &[&str] = &[
    "text",
    "abstract",
    "reference_content",
    "vertical_text",
    "content",
    "algorithm",
    "code",
    "code_txt",
    "doc_title",
    "paragraph_title",
];

static RE_WORDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z]+").unwrap());
static RE_UPPER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Z]").unwrap());
static RE_PHONE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?:\+?\d[\d ()-]{7,}\d)").unwrap());
static RE_EMAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}").unwrap());
static RE_LIST_START: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(?:\d+[.)、]|[•●▪\-]|[（(][一二三四五六七八九十\d]+[）)])").unwrap()
});
static RE_LOWER_START: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z]").unwrap());
static RE_UPPER_START: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Z]").unwrap());
static RE_DIGIT_START: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[\d]").unwrap());
static RE_PUNCT_START: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[,;，；）)]").unwrap());
static RE_SENT_END: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r##"[。.!?！？][”’"')）]*$"##).unwrap());
static RE_CONTACT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:Phone|Fax|Email|Tel|Address|Contact)\b|电话|传真|邮箱|地址|联系人|主编|总监")
        .unwrap()
});

pub struct PairRow {
    pub page: usize,
    pub index: usize,
    pub bbox: [f64; 4],
    pub text: String,
    pub features: Vec<f32>,
    pub label: String,
}

pub fn describe(pages: &[Value]) -> Vec<PairRow> {
    let mut nodes: Vec<PairRow> = Vec::new();
    for (pi, p) in pages.iter().enumerate() {
        let pw = p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ph = p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let refs: Vec<[f64; 4]> = dblocks(p)
            .iter()
            .filter(|b| {
                dlabel(b) == "text"
                    && dcontent(b).chars().count() >= 100
                    && dbbox(b)[2] - dbbox(b)[0] > 0.25 * pw
            })
            .map(|b| dbbox(b))
            .collect();
        for (bi, b) in dblocks(p).iter().enumerate() {
            let lab = dlabel(b);
            if !LABELS.contains(&lab) || py_trim(dcontent(b)).is_empty() {
                continue;
            }
            let raw = dbbox(b);
            let bx = [raw[0] / pw, raw[1] / ph, raw[2] / pw, raw[3] / ph];
            let s = py_trim(dcontent(b)).to_string();
            let w = (bx[2] - bx[0]).max(0.001);
            let h = (bx[3] - bx[1]).max(0.001);
            let c = s.chars().count().max(1) as f64;
            let words = RE_WORDS.find_iter(&s).filter_map(|m| m.ok()).count();
            let nletters = charcount::latin(&s);
            let widths: Vec<f64> = refs
                .iter()
                .filter(|q| (q[0] - raw[0]).abs() < 0.06 * pw)
                .map(|q| q[2] - q[0])
                .collect();
            let fraction = if widths.is_empty() {
                1.0
            } else {
                (raw[2] - raw[0]) / median_or(&widths, 1.0)
            };
            let phone = RE_PHONE.is_match(&s).unwrap_or(false);
            let email = s.contains('@') && RE_EMAIL.is_match(&s).unwrap_or(false);
            let mut features: Vec<f32> = vec![
                (c.ln_1p()) as f32,
                c as f32,
                (s.matches('\n').count() + 1) as f32,
                words as f32,
                (s.chars().filter(|ch| ch.is_numeric()).count() as f64 / c) as f32,
                (charcount::cjk(&s) as f64 / c) as f32,
                (nletters as f64 / c) as f32,
                (RE_UPPER.find_iter(&s).filter_map(|m| m.ok()).count() as f64
                    / (nletters.max(1) as f64)) as f32,
                (charcount::count_in(&s, ".，,。;；:：!！?？") as f64 / c) as f32,
                w as f32,
                h as f32,
                (w * h) as f32,
                (w / h.max(0.001)) as f32,
                fraction as f32,
                (h / (c * h / w).sqrt().max(1.0)) as f32,
                if phone { 1.0 } else { 0.0 },
                if email { 1.0 } else { 0.0 },
                if RE_LIST_START.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
                if RE_LOWER_START.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
                if RE_UPPER_START.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
                if RE_DIGIT_START.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
                if RE_PUNCT_START.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
                if RE_SENT_END.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
                if s.ends_with(':') || s.ends_with('：') { 1.0 } else { 0.0 },
                if s.ends_with(['-', ',', '，', ';', '；']) { 1.0 } else { 0.0 },
                (s.chars().filter(|&ch| ch == '(' || ch == '（').count() as i64
                    - s.chars().filter(|&ch| ch == ')' || ch == '）').count() as i64)
                    as f32,
                if RE_CONTACT.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
            ];
            features.extend(bx.iter().map(|&v| v as f32));
            for k in LABELS {
                features.push(if lab == *k { 1.0 } else { 0.0 });
            }
            nodes.push(PairRow {
                page: pi,
                index: bi,
                bbox: bx,
                text: s,
                features,
                label: lab.to_string(),
            });
        }
    }
    nodes
}

pub fn pair(a: &PairRow, b: &PairRow) -> Vec<f32> {
    let (ax, ay, ar, ab) = (a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]);
    let (bx, by, br, bb) = (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]);
    let w1 = ar - ax;
    let w2 = br - bx;
    let mut out: Vec<f32> = Vec::new();
    out.extend(a.features.iter().copied());
    out.extend(b.features.iter().copied());
    out.extend(
        a.features
            .iter()
            .zip(b.features.iter())
            .map(|(x, y)| y - x),
    );
    out.extend([
        (b.page as f64 - a.page as f64) as f32,
        (b.index as f64 - a.index as f64) as f32,
        (by - ab) as f32,
        (bx - ax) as f32,
        (br - ar) as f32,
        (ar.min(br) - ax.max(bx)) as f32,
        (ab.min(bb) - ay.max(by)) as f32,
        ((w2 - w1).abs()) as f32,
        (w2 / w1.max(0.001)) as f32,
        if a.label == b.label { 1.0 } else { 0.0 },
        if a.text.trim_end().ends_with('-')
            && b.text.starts_with(|c: char| c.is_ascii_lowercase())
        {
            1.0
        } else {
            0.0
        },
    ]);
    out
}
