use std::sync::LazyLock;

use fancy_regex::Regex;

static RE_MARKERS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[.．…·]{2,}|\s\s+").unwrap());

pub fn page_number_suffix(s_in: &str) -> bool {
    let s: Vec<char> = s_in.trim_end().chars().collect();
    if s.is_empty() {
        return false;
    }
    let end = s.len();
    let mut i = end;
    while i > 0 && s[i - 1].is_numeric() {
        i -= 1;
    }
    if i < end {
        if i > 0 && s[i - 1].is_whitespace() {
            return true;
        }
        if i > 0 && (s[i - 1] == '-' || s[i - 1] == '–') {
            let mut j = i - 1;
            while j > 0 && s[j - 1].is_whitespace() {
                j -= 1;
            }
            let k0 = j;
            while j > 0 && s[j - 1].is_numeric() {
                j -= 1;
            }
            if j < k0 && j > 0 && s[j - 1].is_whitespace() {
                return true;
            }
        }
    }
    let mut i = s.len();
    while i > 0 && (s[i - 1].is_numeric() || matches!(s[i - 1], '–' | '—' | '-')) {
        i -= 1;
    }
    while i < s.len() && !s[i].is_numeric() {
        i += 1;
    }
    if i == s.len() {
        return false;
    }
    let before: String = s[..i].iter().collect();
    let last_newline = before.rfind('\n').map(|p| p + 1).unwrap_or(0);
    RE_MARKERS
        .find_iter(&before)
        .filter_map(|m| m.ok())
        .any(|m| m.end() > last_newline)
}
