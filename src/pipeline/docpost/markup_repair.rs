use std::sync::LazyLock;

use fancy_regex::Regex;

static RE_DISPLAY_DOLLAR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\$\$(.*?)\$\$").unwrap());
static RE_DISPLAY_BRACKET: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\\\[(.*?)\\\]").unwrap());
static RE_INLINE_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\\\((.*?)\\\)").unwrap());
static RE_CURRENCY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\$\s?\d+(?:,\d{3})*(?:\.\d+)?(?:\s?(?:[kKmMbBtT]|bn|mn|million|billion|trillion|thousand|万|亿))?(?:\s*[-–—~]\s*\$?\d+(?:,\d{3})*(?:\.\d+)?(?:\s?(?:[kKmMbBtT]|bn|mn|million|billion|trillion|thousand|万|亿))?)?(?:\s*/\s*(?:[A-Za-z][A-Za-z0-9._-]*|[\u{4e00}-\u{9fff}]+))?\+?(?=$|[,.;:!?)\]}>，。；：！？）】]|\s*[+\-–—/×=]\s*\$|\s+(?![+\-*/=<>≤≥≠±×÷^_\\|]))",
    )
    .unwrap()
});
static RE_TABLE_SPLIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)(<table\b.*?</table>)").unwrap());

fn match_at(re: &Regex, s: &str, byte_pos: usize) -> Option<(usize, String, usize)> {
    let caps = re.captures_from_pos(s, byte_pos).ok().flatten()?;
    let m0 = caps.get(0)?;
    if m0.start() != byte_pos {
        return None;
    }
    let g1 = caps.get(1)?.as_str().to_string();
    Some((m0.start(), g1, m0.end()))
}

fn currency_match(s: &str, byte_pos: usize) -> Option<usize> {
    let m = RE_CURRENCY.find_from_pos(s, byte_pos).ok().flatten()?;
    if m.start() == byte_pos {
        Some(m.end())
    } else {
        None
    }
}

fn find_inline_math_end(schars: &[char], s: &str, byte_of: &[usize], start: usize) -> Option<usize> {
    let n = schars.len();
    let mut j = start + 1;
    while j < n {
        let ch = schars[j];
        if ch == '\\' {
            j += 2;
            continue;
        }
        if ch == '$' {
            if schars.get(j + 1) == Some(&'$') {
                return None;
            }
            if j > start + 1
                && schars[j - 1].is_whitespace()
                && j + 1 < n
                && !schars[j + 1].is_whitespace()
                && !",.;:!?)]}>，。；：！？）】".contains(schars[j + 1])
            {
                return None;
            }
            let jbyte = byte_of[j];
            if currency_match(s, jbyte).is_none()
                && (j + 1 >= n || !schars[j + 1].is_numeric())
            {
                return Some(j);
            }
            return None;
        }
        j += 1;
    }
    None
}

fn paragraph(s_in: &str) -> String {
    let schars: Vec<char> = s_in.chars().collect();
    let mut byte_of: Vec<usize> = Vec::with_capacity(schars.len() + 1);
    let mut acc = 0usize;
    for c in &schars {
        byte_of.push(acc);
        acc += c.len_utf8();
    }
    byte_of.push(acc);
    let n = schars.len();
    let mut out = String::new();
    let mut i = 0usize;
    while i < n {
        let ib = byte_of[i];
        if schars[i] == '$' && schars.get(i + 1) == Some(&'$') {
            if let Some((_s, body, end)) = match_at(&RE_DISPLAY_DOLLAR, s_in, ib) {
                out.push_str("\\[");
                out.push_str(&body.replace('$', ""));
                out.push_str("\\]");
                i = s_in[..end].chars().count();
                continue;
            }
            out.push_str("$$");
            i += 2;
            continue;
        }
        if schars[i] == '\\' && schars.get(i + 1) == Some(&'[') {
            if let Some((_s, body, end)) = match_at(&RE_DISPLAY_BRACKET, s_in, ib) {
                out.push_str("\\[");
                out.push_str(&body.replace('$', ""));
                out.push_str("\\]");
                i = s_in[..end].chars().count();
                continue;
            }
        }
        if schars[i] == '\\' && schars.get(i + 1) == Some(&'(') {
            if let Some((_s, body, end)) = match_at(&RE_INLINE_PAREN, s_in, ib) {
                out.push_str("\\(");
                out.push_str(&body);
                out.push_str("\\)");
                i = s_in[..end].chars().count();
                continue;
            }
        }
        if schars[i] == '\\' {
            if i + 1 < n {
                out.push(schars[i]);
                out.push(schars[i + 1]);
                i += 2;
            } else {
                out.push('\\');
                i += 1;
            }
            continue;
        }
        if schars[i] == '$' {
            if let Some(cend) = currency_match(s_in, ib) {
                out.push_str(&s_in[ib..cend]);
                i = s_in[..cend].chars().count();
                continue;
            }
            if let Some(end) = find_inline_math_end(&schars, s_in, &byte_of, i) {
                let body: String = schars[i + 1..end].iter().collect();
                if !body.trim().is_empty() {
                    out.push_str("\\(");
                    out.push_str(&body);
                    out.push_str("\\)");
                    i = end + 1;
                    continue;
                }
            }
            out.push('$');
            i += 1;
            continue;
        }
        out.push(schars[i]);
        i += 1;
    }
    out
}

pub fn apply(md: &str) -> String {
    let mut out = String::new();
    let mut last = 0usize;
    for caps in RE_TABLE_SPLIT.captures_iter(md).filter_map(|c| c.ok()) {
        let m = caps.get(1).unwrap();
        let (a, b) = (m.start(), m.end());
        let plain = &md[last..a];
        out.push_str(
            &plain
                .split("\n\n")
                .map(paragraph)
                .collect::<Vec<_>>()
                .join("\n\n"),
        );
        out.push_str(m.as_str());
        last = b;
    }
    let plain = &md[last..];
    out.push_str(
        &plain
            .split("\n\n")
            .map(paragraph)
            .collect::<Vec<_>>()
            .join("\n\n"),
    );
    out
}
