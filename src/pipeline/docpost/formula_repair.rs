use std::collections::HashSet;
use std::sync::LazyLock;

use fancy_regex::Regex;

static RE_DISPLAY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)\\\[(.*?)\\\]").unwrap());
static RE_TABLE_SPLIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)(<table\b.*?</table>)").unwrap());
static RE_ALIGN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\(begin|end)\{(?:align|eqnarray|flalign|align\*|eqnarray\*|flalign\*)\}").unwrap()
});
static RE_ALIGNAT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\begin\{alignat\*?\}\{\d+\}|\\end\{alignat\*?\}").unwrap());
static RE_GATHER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\(begin|end)\{(?:gather|gather\*|gathered|multline|multline\*)\}").unwrap()
});
static RE_EQUATION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\(?:begin|end)\{(?:equation|equation\*|displaymath|split)\}").unwrap());
static RE_TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\tag\*?\{([^{}]*)\}").unwrap());
static RE_DROP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\(?:label\{[^{}]*\}|nonumber\b|notag\b)").unwrap());
static RE_FONT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\(?:mathsf|mathit|mathtt|mathnormal|mathscr|textsl)(?![a-zA-Z])").unwrap()
});
static RE_RULE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\(?:hline|toprule|midrule|bottomrule)(?![a-zA-Z])|\\cline\{[^{}]*\}").unwrap()
});
static RE_SIZED: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\(?:big|Big|bigg|Bigg)[lrm]?(?![a-zA-Z])\s*(?=[/|.])").unwrap());
static RE_STRAY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?<!\\)\\(?=\d)").unwrap());
static RE_MOD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\mod(?![a-zA-Z])").unwrap());
static RE_BEGIN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\begin\{[^{}]*\}(?:\{[^{}]*\})?|\\end\{[^{}]*\}").unwrap());
static RE_OPNAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\operatorname\*?\{([^{}]*)\}").unwrap());
static RE_ESCAPED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?<!\\)\\\\(?=(?:mathrm|mathbf|mathit|mathsf|text|textrm|textbf|quad|qquad|times|frac|cdot|div|operatorname|left|right|sum|int|sqrt|pm)(?![a-zA-Z]))")
        .unwrap()
});
static RE_LRTOK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\\left(?![a-zA-Z])\s*(\\[{}|]|\\[a-zA-Z]+|[()\[\]|./<>])|\\right(?![a-zA-Z])\s*(\\[{}|]|\\[a-zA-Z]+|[()\[\]|./<>])|\\begin\{[^{}]*\}|\\end\{[^{}]*\}|\\\\|&|\\.")
        .unwrap()
});
static RE_OP_CLEAN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\s~\\,]+").unwrap());

const NAMED: &[&str] = &[
    "max", "min", "sup", "inf", "lim", "det", "exp", "log", "ln", "limsup", "liminf",
];

fn braces(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut depth: i64 = 0;
    let mut out = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && i + 1 < chars.len() {
            out.push(c);
            out.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            if depth == 0 {
                i += 1;
                continue;
            }
            depth -= 1;
        }
        out.push(c);
        i += 1;
    }
    out.push_str(&"}".repeat(depth.max(0) as usize));
    out
}

fn byte_to_char(s: &str, byte: usize) -> usize {
    s[..byte].chars().count()
}

fn group_breaks(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut depth: i64 = 0;
    let mut env: Vec<i64> = vec![0];
    let mut i = 0usize;
    while i < chars.len() {
        let byte = s.char_indices().nth(i).map(|(b, _)| b).unwrap_or(s.len());
        if let Ok(Some(m)) = RE_BEGIN.find_from_pos(s, byte) {
            if m.start() == byte {
                let matched: String = chars[i..i + m.as_str().chars().count()].iter().collect();
                if matched.starts_with("\\begin") {
                    env.push(depth);
                } else if env.len() > 1 {
                    env.pop();
                }
                out.push_str(&matched);
                i += matched.chars().count();
                continue;
            }
        }
        if chars[i] == '\\' && chars.get(i + 1) == Some(&'\\') {
            out.push_str(if depth == *env.last().unwrap() { "\\\\" } else { " " });
            i += 2;
            continue;
        }
        let c = chars[i];
        if c == '\\' && i + 1 < chars.len() {
            out.push(c);
            out.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth = (depth - 1).max(0);
        }
        out.push(c);
        i += 1;
    }
    out
}

fn operator(name_raw: &str) -> String {
    let name: String = RE_OP_CLEAN.replace_all(name_raw, "").into_owned();
    if NAMED.contains(&name.as_str()) {
        format!("\\{name} ")
    } else {
        format!("\\operatorname{{{name}}}")
    }
}

fn aligned_delimiters(s_in: &str) -> String {
    let mut s = s_in.to_string();
    let mut stack: Vec<(usize, usize, String, i64, bool)> = Vec::new();
    let mut env: i64 = 0;
    let mut spans: Vec<((usize, usize, String, i64, bool), (usize, usize, String))> = Vec::new();
    for caps in RE_LRTOK.captures_iter(&s).filter_map(|c| c.ok()) {
        let m = caps.get(0).unwrap();
        let t = m.as_str();
        if t.starts_with("\\left") {
            if let Some(g) = caps.get(1) {
                stack.push((m.start(), m.end(), g.as_str().to_string(), env, false));
            }
        } else if t.starts_with("\\right") {
            if let Some(g) = caps.get(2) {
                if let Some(o) = stack.pop() {
                    if o.4 {
                        spans.push((o, (m.start(), m.end(), g.as_str().to_string())));
                    }
                }
            }
        } else if t.starts_with("\\begin") {
            env += 1;
        } else if t.starts_with("\\end") {
            env = (env - 1).max(0);
        } else if (t == "&" || t == "\\\\") && stack.last().map(|o| o.3) == Some(env) {
            if let Some(o) = stack.last_mut() {
                o.4 = true;
            }
        }
    }
    let mut rep: Vec<(usize, usize, String)> = Vec::new();
    for (o, c) in &spans {
        rep.push((o.0, o.1, if o.2 == "." { String::new() } else { o.2.clone() }));
        rep.push((c.0, c.1, if c.2 == "." { String::new() } else { c.2.clone() }));
    }
    rep.sort_by(|a, b| b.0.cmp(&a.0));
    for (a, b, t) in rep {
        s.replace_range(a..b, &t);
    }
    s
}

fn sub_all(re: &Regex, s: &str, f: &dyn Fn(&str, &fancy_regex::Captures<'_, str>) -> String) -> String {
    let mut out = String::new();
    let mut last = 0usize;
    for caps in re.captures_iter(s).filter_map(|c| c.ok()) {
        let m = caps.get(0).unwrap();
        out.push_str(&s[last..m.start()]);
        out.push_str(&f(m.as_str(), &caps));
        last = m.end();
    }
    out.push_str(&s[last..]);
    out
}

pub fn repair(body: &str) -> String {
    let s = RE_ESCAPED.replace_all(body, "\\").into_owned();
    let s = sub_all(&RE_ALIGN, &s, &|_, caps| {
        format!("\\{}{{aligned}}", caps.get(1).unwrap().as_str())
    });
    let s = sub_all(&RE_ALIGNAT, &s, &|whole, _| {
        if whole.starts_with("\\begin") {
            "\\begin{aligned}".to_string()
        } else {
            "\\end{aligned}".to_string()
        }
    });
    let s = sub_all(&RE_GATHER, &s, &|_, caps| {
        if caps.get(1).unwrap().as_str() == "begin" {
            "\\begin{array}{c}".to_string()
        } else {
            "\\end{array}".to_string()
        }
    });
    let s = RE_EQUATION.replace_all(&s, "").into_owned();
    let s = sub_all(&RE_TAG, &s, &|_, caps| {
        format!("\\quad({})", caps.get(1).unwrap().as_str().trim())
    });
    let s = RE_DROP.replace_all(&s, "").into_owned();
    let s = braces(&s);
    let s = sub_all(&RE_FONT, &s, &|whole, _| {
        if whole == "\\mathscr" {
            "\\mathcal".to_string()
        } else {
            "\\mathrm".to_string()
        }
    });
    let s = RE_RULE.replace_all(&s, " ").into_owned();
    let s = RE_SIZED.replace_all(&s, "").into_owned();
    let s = RE_STRAY.replace_all(&s, "").into_owned();
    let s = group_breaks(&s);
    let s = RE_MOD.replace_all(&s, "\\bmod").into_owned();
    let s = sub_all(&RE_OPNAME, &s, &|_, caps| operator(caps.get(1).unwrap().as_str()));
    let s = aligned_delimiters(&s);
    s
}

pub fn apply(text: &str) -> (String, usize) {
    let mut out = String::new();
    let mut count = 0usize;
    let mut last = 0usize;
    let repair_chunk = |chunk: &str, out: &mut String, count: &mut usize| {
        let mut clast = 0usize;
        for caps in RE_DISPLAY.captures_iter(chunk).filter_map(|c| c.ok()) {
            let m = caps.get(0).unwrap();
            let new = repair(caps.get(1).unwrap().as_str());
            if new != caps.get(1).unwrap().as_str() {
                *count += 1;
            }
            out.push_str(&chunk[clast..m.start()]);
            out.push_str("\\[");
            out.push_str(&new);
            out.push_str("\\]");
            clast = m.end();
        }
        out.push_str(&chunk[clast..]);
    };
    for caps in RE_TABLE_SPLIT.captures_iter(text).filter_map(|c| c.ok()) {
        let m = caps.get(1).unwrap();
        repair_chunk(&text[last..m.start()], &mut out, &mut count);
        out.push_str(m.as_str());
        last = m.end();
    }
    repair_chunk(&text[last..], &mut out, &mut count);
    let _ = HashSet::<i64>::new();
    let _ = byte_to_char;
    (out, count)
}
