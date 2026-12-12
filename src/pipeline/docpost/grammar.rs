use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;

use super::heading_ml_features::{fsize, MlRecord};
use super::textutil::nfkc;

const CN_NUMBERING: &str = "零〇一二三四五六七八九十百千两兩";

pub fn cnint(s: &str) -> i64 {
    if s.chars().all(|c| c.is_ascii_digit()) && !s.is_empty() {
        return s.parse::<i64>().unwrap_or(0);
    }
    let num_val = |c: char| -> Option<i64> {
        match c {
            '零' | '〇' => Some(0),
            '一' => Some(1),
            '二' | '两' | '兩' => Some(2),
            '三' => Some(3),
            '四' => Some(4),
            '五' => Some(5),
            '六' => Some(6),
            '七' => Some(7),
            '八' => Some(8),
            '九' => Some(9),
            _ => None,
        }
    };
    let mut total: i64 = 0;
    let mut num: i64 = 0;
    for c in s.chars() {
        if let Some(v) = num_val(c) {
            num = v;
        } else {
            let mult = match c {
                '十' => 10,
                '百' => 100,
                '千' => 1000,
                _ => 1,
            };
            total += (if num == 0 { 1 } else { num }) * mult;
            num = 0;
        }
    }
    total + num
}

fn roman(s: &str) -> i64 {
    let val = |c: char| -> i64 {
        match c.to_ascii_uppercase() {
            'I' => 1,
            'V' => 5,
            'X' => 10,
            'L' => 50,
            'C' => 100,
            'D' => 500,
            'M' => 1000,
            _ => 0,
        }
    };
    let v: Vec<i64> = s.chars().map(&val).collect();
    let mut sum = 0i64;
    for i in 0..v.len() {
        if i + 1 < v.len() && v[i] < v[i + 1] {
            sum -= v[i];
        } else {
            sum += v[i];
        }
    }
    sum
}

pub type Token = (String, Vec<i64>, i64);

static RE_CN_PART: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^第([{CN_NUMBERING}\d]+)([部篇卷章节節])")).unwrap());
static RE_EN_PART: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(part|chapter|section)\s+(\d+|[IVXLCDM]+)\b").unwrap());
static RE_DEC_LETTER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\d{1,3}(?:\.\d{1,3})*)\.([A-Za-z])(?:[.)、:：\s]|$)").unwrap());
static RE_DECIMAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\d{1,3}(?:\.\d{1,3})*)(?:[.)、:：\s]|$)").unwrap());
static RE_CN_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^\(([{CN_NUMBERING}]+|\d{{1,3}})\)")).unwrap());
static RE_CN_LIST: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^([{CN_NUMBERING}]{{1,5}})[、.．\s]")).unwrap());
static RE_ROMAN_TOK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([IVXLCDM]+|[ivxlcdm]+)[.)、\s]").unwrap());
static RE_LETTER_TOK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\(?)([A-Za-z])[.)、]").unwrap());
static RE_SEGMENT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(?:附[录錄]|appendix\b|annex\b)").unwrap());
static RE_LETTER_SEQ: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([A-Z])[.)]\s").unwrap());

pub fn token(text: &str) -> Option<Token> {
    let s = nfkc(text);
    let s = s.trim();
    if let Ok(Some(caps)) = RE_CN_PART.captures(s) {
        let kind = match caps.get(2).unwrap().as_str() {
            "部" | "篇" | "卷" => "part",
            "章" => "chapter",
            _ => "section",
        };
        return Some((
            format!("cn_{kind}"),
            Vec::new(),
            cnint(caps.get(1).unwrap().as_str()),
        ));
    }
    if let Ok(Some(caps)) = RE_EN_PART.captures(s) {
        let num_s = caps.get(2).unwrap().as_str();
        let v = if num_s.chars().all(|c| c.is_ascii_digit()) {
            num_s.parse::<i64>().unwrap_or(0)
        } else {
            roman(num_s)
        };
        return Some((
            format!("en_{}", caps.get(1).unwrap().as_str().to_lowercase()),
            Vec::new(),
            v,
        ));
    }
    if let Ok(Some(caps)) = RE_DEC_LETTER.captures(s) {
        let ns: Vec<i64> = caps
            .get(1)
            .unwrap()
            .as_str()
            .split('.')
            .map(|p| p.parse().unwrap_or(0))
            .collect();
        let letter = caps.get(2).unwrap().as_str().chars().next().unwrap();
        return Some((
            "decimal_letter".to_string(),
            ns,
            letter.to_lowercase().next().unwrap() as i64 - 96,
        ));
    }
    if let Ok(Some(caps)) = RE_DECIMAL.captures(s) {
        let mut ns: Vec<i64> = caps
            .get(1)
            .unwrap()
            .as_str()
            .split('.')
            .map(|p| p.parse().unwrap_or(0))
            .collect();
        while ns.len() > 1 && *ns.last().unwrap() == 0 {
            ns.pop();
        }
        let last = *ns.last().unwrap_or(&0);
        ns.pop();
        return Some(("decimal".to_string(), ns, last));
    }
    if let Ok(Some(caps)) = RE_CN_PAREN.captures(s) {
        let inner = caps.get(1).unwrap().as_str();
        let kind = if inner.chars().all(|c| c.is_ascii_digit()) {
            "number_paren"
        } else {
            "cn_paren"
        };
        return Some((kind.to_string(), Vec::new(), cnint(inner)));
    }
    if let Ok(Some(caps)) = RE_CN_LIST.captures(s) {
        return Some((
            "cn_list".to_string(),
            Vec::new(),
            cnint(caps.get(1).unwrap().as_str()),
        ));
    }
    if let Ok(Some(caps)) = RE_ROMAN_TOK.captures(s) {
        let m = caps.get(1).unwrap().as_str();
        let kind = if m.chars().all(|c| c.is_ascii_uppercase()) {
            "roman_upper"
        } else {
            "roman_lower"
        };
        return Some((kind.to_string(), Vec::new(), roman(m)));
    }
    if let Ok(Some(caps)) = RE_LETTER_TOK.captures(s) {
        let paren = !caps.get(1).unwrap().as_str().is_empty();
        let ch = caps.get(2).unwrap().as_str().chars().next().unwrap();
        let kind = format!(
            "letter_{}{}",
            if ch.is_ascii_uppercase() {
                "upper"
            } else {
                "lower"
            },
            if paren { "_paren" } else { "" }
        );
        return Some((kind, Vec::new(), ch.to_lowercase().next().unwrap() as i64 - 96));
    }
    None
}

fn corrected_tokens(meta: &[MlRecord]) -> Vec<Option<Token>> {
    let mut out: Vec<Option<Token>> = meta.iter().map(|r| token(&r.text)).collect();
    let mut last_letter: Option<char> = None;
    for (i, r) in meta.iter().enumerate() {
        let s = nfkc(&r.text);
        let s = s.trim();
        if let Ok(Some(caps)) = RE_LETTER_SEQ.captures(s) {
            let ch = caps.get(1).unwrap().as_str().chars().next().unwrap();
            let prev = if ch > 'A' {
                Some((ch as u32 - 1).try_into().ok().unwrap_or('\0'))
            } else {
                None
            };
            let prev_char = prev.filter(|&p| p != '\0');
            let is_letter_context = prev_char.is_some() && last_letter == prev_char;
            if "CDLM".contains(ch) || is_letter_context || ch == 'A' {
                out[i] = Some(("letter_upper".to_string(), Vec::new(), ch as i64 - 64));
            }
        }
        if let Some(t) = &out[i] {
            if t.0 == "letter_upper" {
                last_letter = s.chars().next().filter(|c| c.is_ascii_uppercase());
            }
        }
    }
    out
}

pub fn induce(meta: &[MlRecord]) -> Vec<Vec<(String, usize, f64)>> {
    let tokens = corrected_tokens(meta);
    let mut segments: Vec<i64> = Vec::with_capacity(meta.len());
    let mut segment: i64 = 0;
    for r in meta {
        if RE_SEGMENT.is_match(&r.text).unwrap_or(false) {
            segment += 1;
        }
        segments.push(segment);
    }
    let mut tokens = tokens;
    let majors: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| matches!(t, Some(tok) if tok.0 == "cn_part" || tok.0 == "cn_chapter"))
        .map(|(i, _)| i)
        .collect();
    for k in 1..majors.len().saturating_sub(1) {
        let (a, i, b) = (majors[k - 1], majors[k], majors[k + 1]);
        let (ta, t, tb) = (tokens[a].clone().unwrap(), tokens[i].clone().unwrap(), tokens[b].clone().unwrap());
        if segments[a] == segments[i]
            && segments[i] == segments[b]
            && ta.0 == "cn_part"
            && tb.0 == "cn_part"
            && t.0 == "cn_chapter"
            && ta.2 + 1 == t.2
            && t.2 == tb.2 - 1
        {
            let ok = [a, b]
                .iter()
                .all(|&j| (fsize(&meta[j]) / fsize(&meta[i])).ln().abs() < 0.25);
            if ok {
                tokens[i] = Some(("cn_part".to_string(), Vec::new(), t.2));
            }
        }
    }
    let mut groups: HashMap<(i64, String, Vec<i64>), Vec<usize>> = HashMap::new();
    let mut group_order: Vec<(i64, String, Vec<i64>)> = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        if let Some(tok) = t {
            let key = (segments[i], tok.0.clone(), tok.1.clone());
            if !groups.contains_key(&key) {
                group_order.push(key.clone());
            }
            groups.entry(key).or_default().push(i);
        }
    }
    let mut runs: Vec<(usize, Vec<usize>)> = Vec::new();
    for key in &group_order {
        let inds = &groups[key];
        let mut current: Vec<usize> = Vec::new();
        for &i in inds {
            if let Some(&j) = current.last() {
                let delta = tokens[i].as_ref().unwrap().2 - tokens[j].as_ref().unwrap().2;
                if !(1..=3).contains(&delta)
                    || (fsize(&meta[i]) / fsize(&meta[j])).ln().abs() > 0.4
                {
                    if current.len() >= 3 {
                        runs.push((0, current.clone()));
                    }
                    current = Vec::new();
                }
            }
            current.push(i);
        }
        if current.len() >= 3 {
            runs.push((0, current));
        }
    }
    let mut hints: Vec<Vec<(String, usize, f64)>> = vec![Vec::new(); meta.len()];
    let mut supported: HashSet<usize> = HashSet::new();
    for (_, inds) in &runs {
        let consecutive = inds
            .windows(2)
            .filter(|w| tokens[w[1]].as_ref().unwrap().2 == tokens[w[0]].as_ref().unwrap().2 + 1)
            .count();
        if consecutive < 2 {
            continue;
        }
        for w in inds.windows(2) {
            hints[w[1]].push(("equal".to_string(), w[0], 1.0));
        }
        supported.extend(inds.iter().copied());
    }
    // decimal 父级提示。
    let mut active: HashMap<Vec<i64>, usize> = HashMap::new();
    for i in 0..meta.len() {
        if i > 0 && segments[i] != segments[i - 1] {
            active.clear();
        }
        let Some(t) = &tokens[i] else { continue };
        if t.0 != "decimal" && t.0 != "decimal_letter" {
            continue;
        }
        if t.0 == "decimal_letter" {
            if let Some(&parent) = active.get(&t.1) {
                if supported.contains(&i) {
                    hints[i].push(("parent".to_string(), parent, 1.0));
                }
            }
            continue;
        }
        let mut number = t.1.clone();
        number.push(t.2);
        let prefixes: Vec<Vec<i64>> = active
            .keys()
            .filter(|p| p.len() >= number.len() && p[..number.len() - 1] == number[..number.len() - 1])
            .cloned()
            .collect();
        for p in prefixes {
            active.remove(&p);
        }
        let parent_key = number[..number.len() - 1].to_vec();
        if let Some(&parent) = active.get(&parent_key) {
            if supported.contains(&i) || number.len() >= 3 {
                hints[i].push(("parent".to_string(), parent, 1.0));
            }
        }
        active.insert(number, i);
    }
    // chapter/section 角色。
    let mut active2: HashMap<String, usize> = HashMap::new();
    for i in 0..meta.len() {
        if i > 0 && segments[i] != segments[i - 1] {
            active2.clear();
        }
        let Some(t) = &tokens[i] else { continue };
        for lang in ["cn", "en"] {
            let fam = &t.0;
            if fam == &format!("{lang}_part") && supported.contains(&i) {
                active2.insert(format!("{lang}_part"), i);
                active2.remove(&format!("{lang}_chapter"));
            } else if fam == &format!("{lang}_chapter") && supported.contains(&i) {
                if let Some(&parent) = active2.get(&format!("{lang}_part")) {
                    hints[i].push(("parent".to_string(), parent, 1.0));
                }
                active2.insert(format!("{lang}_chapter"), i);
            } else if fam == &format!("{lang}_section") && supported.contains(&i) {
                let parent = active2
                    .get(&format!("{lang}_chapter"))
                    .copied()
                    .or_else(|| active2.get(&format!("{lang}_part")).copied());
                if let Some(parent) = parent {
                    hints[i].push(("parent".to_string(), parent, 1.0));
                }
            }
        }
    }
    // reset_nesting.augment。
    let (extra, _relations) = nesting_hints(meta);
    for (i, h) in extra {
        if !hints[i].iter().any(|(kind, _, _)| kind == "parent") {
            hints[i].extend(h);
        }
    }
    hints
}

fn nesting_hints(meta: &[MlRecord]) -> (Vec<(usize, Vec<(String, usize, f64)>)>, HashMap<String, String>) {
    let tok = corrected_tokens(meta);
    let fams: Vec<Option<(String, Vec<i64>)>> = tok
        .iter()
        .map(|t| t.as_ref().map(|tok| (tok.0.clone(), tok.1.clone())))
        .collect();
    let order: Vec<(usize, (String, Vec<i64>), i64)> = tok
        .iter()
        .enumerate()
        .filter_map(|(i, t)| {
            t.as_ref().and_then(|tok| {
                fams[i].as_ref().map(|f| (i, f.clone(), tok.2))
            })
        })
        .collect();
    let mut starts: HashMap<(String, Vec<i64>), Vec<usize>> = HashMap::new();
    let mut seen: HashSet<(String, Vec<i64>)> = HashSet::new();
    for &(i, ref f, n) in &order {
        if n == 1 && (seen.contains(f) || seen.iter().any(|g| g != f)) {
            starts.entry(f.clone()).or_default().push(i);
        }
        seen.insert(f.clone());
    }
    let mut relations: HashMap<String, String> = HashMap::new();
    for (child, restarts) in &starts {
        if restarts.len() < 2 {
            continue;
        }
        let mut counts: HashMap<String, (i64, usize)> = HashMap::new();
        let mut counts_order: Vec<String> = Vec::new();
        for &s in restarts {
            let last_child: i64 = order
                .iter()
                .filter(|e| e.0 < s && &e.1 == child)
                .map(|&(i, _, _)| i as i64)
                .max()
                .unwrap_or(-1);
            let mut between: HashSet<String> = HashSet::new();
            for &(i, ref f, _) in &order {
                if i < s && f != child && (i as i64) > last_child {
                    between.insert(f.0.clone());
                }
            }
            for f in between {
                let e = counts.entry(f.clone()).or_insert_with(|| {
                    counts_order.push(f.clone());
                    (0, counts_order.len())
                });
                e.0 += 1;
            }
        }
        if counts.is_empty() {
            continue;
        }
        let (parent, c) = counts
            .iter()
            .max_by(|a, b| a.1 .0.cmp(&b.1 .0).then(b.1 .1.cmp(&a.1 .1)))
            .map(|(p, &(c, _))| (p.clone(), c))
            .unwrap();
        if (c as f64) < 0.8 * restarts.len() as f64 {
            continue;
        }
        if relations.get(&parent) == Some(&child.0) {
            continue;
        }
        relations.insert(child.0.clone(), parent);
    }
    let mut hints: HashMap<usize, Vec<(String, usize, f64)>> = HashMap::new();
    for &(i, ref f, _) in &order {
        let Some(p) = relations.get(&f.0) else { continue };
        if let Some(cand) = order
            .iter()
            .filter(|e| e.0 < i && e.1 .0 == *p)
            .map(|&(j, _, _)| j)
            .last()
        {
            hints
                .entry(i)
                .or_default()
                .push(("parent".to_string(), cand, 1.0));
        }
    }
    (hints.into_iter().collect(), relations)
}
