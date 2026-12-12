use std::sync::LazyLock;

use fancy_regex::Regex;

use super::enumeration_features;
use super::text_graph::join;

static RE_NL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s*\n\s*").unwrap());
static RE_LEADER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\.{3,}|…{2,}|·{3,}|_{3,}|-{4,})\s*[\dIVXLCivxlc]+\s*$").unwrap()
});
static RE_PAGE_END: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\s|\.{2,}|…+)(?:\d{1,4}|[ivxlc]{1,6})\s*$").unwrap()
});
static RE_MATH_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(?:\\\[.*\\\]|\$\$.*\$\$|\$[^$]+\$|\\\(.*\\\))\s*$").unwrap()
});

pub fn render(text: &str) -> String {
    if !text.contains('\n') || text.to_lowercase().contains("<table") || text.contains("```") {
        return RE_NL.replace_all(text, " ").into_owned();
    }
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() < 2 {
        return lines.join(" ");
    }
    let contents = lines
        .iter()
        .filter(|l| RE_LEADER.is_match(l).unwrap_or(false) || RE_PAGE_END.is_match(l).unwrap_or(false))
        .count() as f64
        >= lines.len() as f64 * 0.5;
    let mut out = String::new();
    for (i, line) in lines.iter().enumerate() {
        if i == 0 {
            out = line.to_string();
            continue;
        }
        let hard = RE_MATH_LINE.is_match(line).unwrap_or(false)
            || RE_MATH_LINE.is_match(lines[i - 1]).unwrap_or(false)
            || (!contents && enumeration_features::marker(line).0.is_some());
        if hard {
            out = format!("{}\n\n{}", out.trim_end(), line);
        } else {
            out = join(&out, line);
        }
    }
    out
}
