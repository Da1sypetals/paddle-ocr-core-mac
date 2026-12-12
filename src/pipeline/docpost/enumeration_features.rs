use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;

use super::textutil::nfkc;

const CN_CHARS: &str = "一二三四五六七八九十百零〇两";
const CIRCLED: &str = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳";
const BULLETS: &str = "•●▪■□◆◇►▶➢✓✔·○◦▫";
const FAMILIES: &[&str] = &[
    "circled",
    "bullet",
    "cn_article",
    "cn_paren",
    "cn_list",
    "num_paren",
    "num",
    "roman_paren",
    "roman",
    "letter_paren",
    "letter",
];

static RE_ARTICLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(r"^第([{CN_CHARS}\d]+)[条條款项項章节節]")).unwrap()
});
static RE_CN_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^[(（]([{CN_CHARS}]{{1,3}})[)）]")).unwrap());
static RE_CN_LIST: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^([{CN_CHARS}]{{1,3}})[、.]")).unwrap());
static RE_NUM_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[(（](\d{1,3})[)）]").unwrap());
static RE_NUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\d{1,3})[.)、](?!\d)").unwrap());
static RE_ROMAN_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^[(（]([ivx]{1,4})[)）]\s").unwrap());
static RE_ROMAN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^([ivx]{1,4})[.)]\s").unwrap());
static RE_LETTER_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[(（]([a-zA-Z])[)）]\s?").unwrap());
static RE_LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^([a-zA-Z])[.)]\s").unwrap());
static RE_BULLET_DASH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[-–—*]\s").unwrap());

fn cnint(s: &str) -> i64 {
    let mut v: i64 = 0;
    let mut cur: i64 = 0;
    for ch in s.chars() {
        if ch == '十' {
            cur = (if cur == 0 { 1 } else { cur }) * 10;
            v += cur;
            cur = 0;
        } else if ch == '百' {
            cur = (if cur == 0 { 1 } else { cur }) * 100;
            v += cur;
            cur = 0;
        } else {
            cur = "零一二三四五六七八九".find(ch).map(|i| i as i64).unwrap_or(0);
        }
    }
    v + cur
}

fn roman_map() -> HashMap<&'static str, i64> {
    [
        ("i", 1), ("ii", 2), ("iii", 3), ("iv", 4), ("v", 5), ("vi", 6), ("vii", 7),
        ("viii", 8), ("ix", 9), ("x", 10), ("xi", 11), ("xii", 12),
    ]
    .into_iter()
    .collect()
}

pub fn marker(text: &str) -> (Option<&'static str>, i64) {
    let raw = text.trim_start();
    if let Some(c) = raw.chars().next() {
        if CIRCLED.contains(c) {
            let idx = CIRCLED.chars().position(|x| x == c).unwrap() as i64 + 1;
            return (Some("circled"), idx);
        }
    }
    let s = nfkc(raw);
    if s.is_empty() {
        return (None, 0);
    }
    let first = s.chars().next().unwrap();
    if BULLETS.contains(first) || RE_BULLET_DASH.is_match(&s).unwrap_or(false) {
        return (Some("bullet"), 0);
    }
    if let Ok(Some(caps)) = RE_ARTICLE.captures(&s) {
        let g = caps.get(1).unwrap().as_str();
        let v = if g.chars().all(|c| c.is_ascii_digit()) {
            g.parse().unwrap_or(0)
        } else {
            cnint(g)
        };
        return (Some("cn_article"), v);
    }
    if let Ok(Some(caps)) = RE_CN_PAREN.captures(&s) {
        return (Some("cn_paren"), cnint(caps.get(1).unwrap().as_str()));
    }
    if let Ok(Some(caps)) = RE_CN_LIST.captures(&s) {
        return (Some("cn_list"), cnint(caps.get(1).unwrap().as_str()));
    }
    if let Ok(Some(caps)) = RE_NUM_PAREN.captures(&s) {
        return (Some("num_paren"), caps.get(1).unwrap().as_str().parse().unwrap_or(0));
    }
    if let Ok(Some(caps)) = RE_NUM.captures(&s) {
        return (Some("num"), caps.get(1).unwrap().as_str().parse().unwrap_or(0));
    }
    let roman = roman_map();
    if let Ok(Some(caps)) = RE_ROMAN_PAREN.captures(&s) {
        let g = caps.get(1).unwrap().as_str().to_lowercase();
        if let Some(&v) = roman.get(g.as_str()) {
            return (Some("roman_paren"), v);
        }
    }
    if let Ok(Some(caps)) = RE_ROMAN.captures(&s) {
        let g = caps.get(1).unwrap().as_str().to_lowercase();
        if let Some(&v) = roman.get(g.as_str()) {
            return (Some("roman"), v);
        }
    }
    if let Ok(Some(caps)) = RE_LETTER_PAREN.captures(&s) {
        let c = caps.get(1).unwrap().as_str().chars().next().unwrap();
        return (Some("letter_paren"), c.to_lowercase().next().unwrap() as i64 - 96);
    }
    if let Ok(Some(caps)) = RE_LETTER.captures(&s) {
        let c = caps.get(1).unwrap().as_str().chars().next().unwrap();
        return (Some("letter"), c.to_lowercase().next().unwrap() as i64 - 96);
    }
    (None, 0)
}

pub fn features(a: &str, b: &str) -> Vec<f32> {
    let (fa, oa) = marker(a);
    let (fb, ob) = marker(b);
    let mut x: Vec<f32> = vec![
        if fa.is_some() { 1.0 } else { 0.0 },
        if fb.is_some() { 1.0 } else { 0.0 },
        if fa.is_some() && fa == fb { 1.0 } else { 0.0 },
        if fa.is_some() && fa == fb && ob == oa + 1 { 1.0 } else { 0.0 },
        if fb.is_some() && ob == 1 { 1.0 } else { 0.0 },
        if fa.is_some() && fa == fb && fa == Some("bullet") { 1.0 } else { 0.0 },
    ];
    for f in FAMILIES {
        x.push(if fb == Some(f) { 1.0 } else { 0.0 });
    }
    let lines: Vec<&str> = a.lines().filter(|t| !t.trim().is_empty()).collect();
    let last = lines.last().map(|l| marker(l).0).unwrap_or(None);
    x.push(if last.is_some() { 1.0 } else { 0.0 });
    x.push(if last.is_some() && last == fb { 1.0 } else { 0.0 });
    x.push(lines.iter().filter(|l| marker(l).0.is_some()).count() as f32);
    x
}
