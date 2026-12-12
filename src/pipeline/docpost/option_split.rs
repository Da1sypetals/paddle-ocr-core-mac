use std::sync::LazyLock;

use fancy_regex::Regex;
use super::textutil::py_trim;

static RE_MARK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:(?<=^)|(?<=[\s\u{3000}]))(?:([A-H])\s*[\.．、]|[（(]([A-H])[)）])(?=\s*[^\s\d,，;；.．、:：)）\]])")
        .unwrap()
});
static RE_LEADER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.{4,}|…{2,}|·{4,}").unwrap());
static RE_CAPTION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:fig(?:ure)?\.?|table|图|表)\s*\d").unwrap());
static RE_REFERENCE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"et al\.|\b(?:19|20)\d\d[a-z]?[\.,;)]|^\s*\[\d+\]|[A-Z][a-z]+,\s+(?:[A-Z]\.\s*){1,3}[,;]?")
        .unwrap()
});
static RE_MATH_SPAN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\$\$.*?\$\$|\$[^$]*\$|\\\(.*?\\\)").unwrap());
static RE_PARA_SPLIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\n\s*\n)").unwrap());
const SKIP: &[&str] = &["#", "|", "<", "$$", "\\[", "![", "```"];

fn split_paragraph(p: &str) -> Vec<String> {
    let s = py_trim(p).to_string();
    if s.is_empty()
        || SKIP.iter().any(|k| s.starts_with(k))
        || s.matches('\n').count() > 8
        || RE_LEADER.is_match(&s).unwrap_or(false)
        || RE_CAPTION.is_match(&s).unwrap_or(false)
        || RE_REFERENCE.is_match(&s).unwrap_or(false)
    {
        return vec![p.to_string()];
    }
    let schars: Vec<char> = s.chars().collect();
    let spans: Vec<(usize, usize)> = RE_MATH_SPAN
        .find_iter(&s)
        .filter_map(|m| m.ok())
        .map(|m| (s[..m.start()].chars().count(), s[..m.end()].chars().count()))
        .collect();
    let inmath = |k: usize| spans.iter().any(|&(a, b)| a <= k && k < b);
    let mut marks: Vec<(usize, usize, char)> = Vec::new();
    for caps in RE_MARK.captures_iter(&s).filter_map(|c| c.ok()) {
        let m = caps.get(0).unwrap();
        let pos = s[..m.start()].chars().count();
        if inmath(pos) {
            continue;
        }
        let letter = caps
            .get(1)
            .map(|g| g.as_str())
            .or_else(|| caps.get(2).map(|g| g.as_str()))
            .and_then(|g| g.chars().next())
            .unwrap_or('?');
        marks.push((pos, s[..m.end()].chars().count(), letter));
    }
    let mut chain: Vec<usize> = Vec::new();
    let mut want = 'A';
    let mut last_end: Option<usize> = None;
    for (pos, end, letter) in &marks {
        let has_content = last_end.map(|le| {
            schars[le..*pos].iter().collect::<String>().trim() != ""
        }) == Some(true);
        if *letter == want && (chain.is_empty() || has_content) {
            chain.push(*pos);
            want = char::from_u32(want as u32 + 1).unwrap_or(want);
            last_end = Some(*end);
        } else if *letter == 'A' && chain.len() < 2 {
            chain = vec![*pos];
            want = 'B';
            last_end = Some(*end);
        } else if !chain.is_empty() && *letter != want && !has_content {
            if chain.len() < 2 {
                chain = Vec::new();
                want = 'A';
                last_end = None;
            }
        }
    }
    let Some(le) = last_end else { return vec![p.to_string()] };
    if chain.len() < 2 || schars[le..].iter().collect::<String>().trim().is_empty() {
        return vec![p.to_string()];
    }
    let mut cuts: Vec<usize> = vec![0];
    cuts.extend(chain.iter().copied().filter(|c| *c > 0));
    cuts.push(schars.len());
    let parts: Vec<String> = cuts
        .windows(2)
        .filter_map(|w| {
            let seg: String = schars[w[0]..w[1]].iter().collect();
            let t = seg.trim().to_string();
            if t.is_empty() { None } else { Some(t) }
        })
        .collect();
    if parts.len() > 1 {
        parts
    } else {
        vec![p.to_string()]
    }
}

pub fn apply(text: &str) -> (String, usize) {
    let mut out = String::new();
    let mut n = 0usize;
    let mut last = 0usize;
    let mut seps: Vec<(usize, usize)> = Vec::new();
    for m in RE_PARA_SPLIT.find_iter(text).filter_map(|m| m.ok()) {
        if m.as_str().starts_with('\n') {
            seps.push((m.start(), m.end()));
        }
    }
    let mut idx = 0usize;
    let mut cur = 0usize;
    while idx < seps.len() {
        let (a, b) = seps[idx];
        let para = &text[cur..a];
        let parts = split_paragraph(para);
        if parts.len() > 1 {
            n += 1;
            out.push_str(&parts.join("\n\n"));
        } else {
            out.push_str(para);
        }
        out.push_str(&text[a..b]);
        cur = b;
        idx += 1;
    }
    let para = &text[cur..];
    let parts = split_paragraph(para);
    if parts.len() > 1 {
        n += 1;
        out.push_str(&parts.join("\n\n"));
    } else {
        out.push_str(para);
    }
    let _ = last;
    (out, n)
}
