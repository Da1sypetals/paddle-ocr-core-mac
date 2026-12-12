use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::text_table_recovery::html_escape;

static RE_CODE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b([A-Z]{2,4}\s?\d{3,4}[A-Za-z]?)\b").unwrap());
static RE_YEAR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bYear\s*([1-6])\s*Semester\s*([1-3])\b").unwrap());
static RE_HEADER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)Code\s+Course\s+Title\s+Units?").unwrap());
static RE_PROGRAM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:B\.?Sc|B\.?A|B\.?Eng|M\.?Sc|Diploma|Bachelor|Master)\s+(?:in|of)\b").unwrap()
});
static RE_ELECTIVE_FIND: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bElectives?\s+(?:[1-9]|Courses?|in\b)").unwrap());
static RE_WS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static RE_UNITS_TAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s+(\d{1,2}(?:\.\d)?)$").unwrap());
static RE_ELECTIVE_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^Electives?\b").unwrap());
static RE_ONLY_NUMSPACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[\d\s.]+$").unwrap());

#[derive(Clone, Debug)]
struct Item {
    kind: String,
    code: String,
    title: String,
    units: String,
    year: i64,
    text: String,
}

fn make_item(text: &str) -> Item {
    let squashed = RE_WS.replace_all(text, " ").trim().to_string();
    let code_caps = RE_CODE.captures(&squashed).ok().flatten().filter(|c| c.get(0).unwrap().start() == 0);
    if let Some(caps) = code_caps {
        let m = caps.get(0).unwrap();
        let code = caps.get(1).unwrap().as_str().to_string();
        let rest = squashed[m.end()..].trim().to_string();
        let (title, units) = match RE_UNITS_TAIL.captures(&rest) {
            Ok(Some(uc)) => {
                let um = uc.get(0).unwrap();
                (
                    rest[..um.start()].trim().to_string(),
                    uc.get(1).unwrap().as_str().to_string(),
                )
            }
            _ => (rest, String::new()),
        };
        let year_digit = code
            .chars()
            .find(|c| c.is_ascii_digit())
            .map(|c| c as i64 - '0' as i64)
            .unwrap_or(0);
        return Item {
            kind: "row".to_string(),
            code,
            title,
            units,
            year: year_digit,
            text: squashed,
        };
    }
    let year_caps = RE_YEAR.captures(&squashed).ok().flatten().filter(|c| c.get(0).unwrap().start() == 0);
    if let Some(caps) = year_caps {
        let m = caps.get(0).unwrap();
        return Item {
            kind: "section".to_string(),
            code: String::new(),
            title: String::new(),
            units: String::new(),
            year: caps.get(1).unwrap().as_str().parse().unwrap_or(0),
            text: m.as_str().to_string(),
        };
    }
    if RE_HEADER.is_match(&squashed).unwrap_or(false)
        && {
            // HEADER.fullmatch(text)
            let full = Regex::new(r"(?i)^Code\s+Course\s+Title\s+Units?$").unwrap();
            full.is_match(&squashed).unwrap_or(false)
        }
    {
        return Item {
            kind: "header".to_string(),
            code: String::new(),
            title: String::new(),
            units: String::new(),
            year: 0,
            text: squashed,
        };
    }
    if RE_PROGRAM.is_match(&squashed).unwrap_or(false) && {
        let m = RE_PROGRAM.find(&squashed).ok().flatten();
        m.map(|mm| mm.start() == 0).unwrap_or(false)
    } {
        return Item {
            kind: "program".to_string(),
            code: String::new(),
            title: String::new(),
            units: String::new(),
            year: 0,
            text: squashed,
        };
    }
    if RE_ELECTIVE_START.is_match(&squashed).unwrap_or(false) {
        return Item {
            kind: "section".to_string(),
            code: String::new(),
            title: String::new(),
            units: String::new(),
            year: 0,
            text: squashed,
        };
    }
    Item {
        kind: "continuation".to_string(),
        code: String::new(),
        title: String::new(),
        units: String::new(),
        year: 0,
        text: squashed,
    }
}

fn split_line(line: &str) -> Vec<Item> {
    let mut starts: Vec<usize> = Vec::new();
    for re in [&*RE_CODE, &*RE_YEAR, &*RE_HEADER, &*RE_PROGRAM, &*RE_ELECTIVE_FIND] {
        for m in re.find_iter(line).filter_map(|m| m.ok()) {
            starts.push(m.start());
        }
    }
    starts.sort();
    starts.dedup();
    if starts.is_empty() {
        return vec![make_item(line)];
    }
    if starts[0] > 0 {
        starts.insert(0, 0);
    }
    let mut bounds = starts.clone();
    bounds.push(line.len());
    let mut out = Vec::new();
    for w in bounds.windows(2) {
        let seg = &line[w[0]..w[1]];
        if !seg.trim().is_empty() {
            out.push(make_item(seg));
        }
    }
    out
}

fn transition(last: i64, it: &Item) -> (f64, i64) {
    let year = it.year;
    if it.kind == "program" {
        return (0.0, 0);
    }
    if year == 0 {
        return (0.0, last);
    }
    if last == 0 {
        return (0.0, year);
    }
    if year < last {
        (6.0 * (last - year) as f64, year)
    } else {
        (((year - last - 1).max(0)) as f64 * 1.5, year)
    }
}

struct BeamState {
    cost: f64,
    yl: i64,
    yr: i64,
    prev: i64,
    left: Vec<Item>,
    right: Vec<Item>,
}

fn lanes(text: &str) -> Vec<Vec<Item>> {
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    let parts: Vec<Vec<Item>> = lines.iter().map(|l| split_line(l)).collect();
    let dual = parts.iter().any(|row| row.iter().filter(|i| i.kind == "row").count() > 1)
        || lines.iter().any(|s| RE_HEADER.find_iter(s).filter_map(|m| m.ok()).count() >= 2);
    if !dual {
        return vec![parts.into_iter().flatten().collect()];
    }
    let mut beam: Vec<BeamState> = vec![BeamState {
        cost: 0.0,
        yl: 0,
        yr: 0,
        prev: 0,
        left: Vec::new(),
        right: Vec::new(),
    }];
    for pieces in &parts {
        let options: Vec<(Vec<Item>, Vec<Item>)> = if pieces.len() >= 2 {
            (1..pieces.len())
                .map(|cut| (pieces[..cut].to_vec(), pieces[cut..].to_vec()))
                .collect()
        } else {
            vec![(pieces.clone(), Vec::new()), (Vec::new(), pieces.clone())]
        };
        let mut new_states: Vec<BeamState> = Vec::new();
        for st in &beam {
            for (ll, rr) in &options {
                let mut c = st.cost;
                let (mut nl, mut nr) = (st.yl, st.yr);
                for it in ll {
                    let (delta, n) = transition(nl, it);
                    c += delta;
                    nl = n;
                }
                for it in rr {
                    let (delta, n) = transition(nr, it);
                    c += delta;
                    nr = n;
                }
                if nl != 0 && nr != 0 && nl > nr {
                    c += 2.0 * (nl - nr) as f64;
                }
                let side: i64 = if !ll.is_empty() && !rr.is_empty() {
                    c += 0.05 * (ll.len() as i64 - rr.len() as i64).abs() as f64;
                    2
                } else {
                    let s = if !ll.is_empty() { 0 } else { 1 };
                    if pieces[0].kind == "continuation" && st.prev < 2 && s != st.prev {
                        c += 0.3;
                    }
                    s
                };
                let mut left = st.left.clone();
                left.extend(ll.iter().cloned());
                let mut right = st.right.clone();
                right.extend(rr.iter().cloned());
                new_states.push(BeamState {
                    cost: c,
                    yl: nl,
                    yr: nr,
                    prev: side,
                    left,
                    right,
                });
            }
        }
        new_states.sort_by(|a, b| a.cost.partial_cmp(&b.cost).unwrap_or(std::cmp::Ordering::Equal));
        let mut best: Vec<BeamState> = Vec::new();
        let mut seen: HashSet<(i64, i64, i64)> = HashSet::new();
        for st in new_states {
            if seen.insert((st.yl, st.yr, st.prev)) {
                best.push(st);
            }
        }
        best.sort_by(|a, b| a.cost.partial_cmp(&b.cost).unwrap_or(std::cmp::Ordering::Equal));
        best.truncate(24);
        beam = best;
    }
    let best = beam
        .into_iter()
        .min_by(|a, b| a.cost.partial_cmp(&b.cost).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();
    vec![best.left, best.right]
}

struct Chunk {
    html: String,
    items: Vec<Item>,
    closed: bool,
}

fn convert(text: &str) -> Vec<Chunk> {
    let mut chunks: Vec<(Vec<Item>, bool)> = Vec::new();
    let mut current: Vec<Item> = Vec::new();
    let mut lastyear: i64 = 0;
    for lane in lanes(text) {
        for it in lane {
            let kind = it.kind.clone();
            if kind == "program" {
                if !current.is_empty() {
                    chunks.push((std::mem::take(&mut current), true));
                }
                lastyear = 0;
                continue;
            }
            if kind == "section" && it.year == 1 && lastyear > 1 {
                if !current.is_empty() {
                    chunks.push((std::mem::take(&mut current), true));
                }
            }
            if it.year != 0 {
                lastyear = it.year;
            }
            if kind == "continuation" {
                let s = it.text.clone();
                if !current.is_empty()
                    && current[current.len() - 1].kind == "row"
                    && !s.is_empty()
                    && !RE_ONLY_NUMSPACE.is_match(&s).unwrap_or(false)
                {
                    let mut s2 = s.clone();
                    let last_units = current[current.len() - 1].units.clone();
                    if !last_units.is_empty() {
                        let pat = format!(r"\s+{}$", regex_escape(&last_units));
                        if let Ok(re) = Regex::new(&pat) {
                            s2 = re.replace_all(&s2, "").into_owned();
                        }
                    }
                    let last = current.last_mut().unwrap();
                    last.title.push(' ');
                    last.title.push_str(&s2);
                }
                continue;
            }
            current.push(it);
        }
    }
    if !current.is_empty() {
        chunks.push((current, false));
    }
    let mut out = Vec::new();
    for (items, closed) in chunks {
        let mut rows: Vec<String> = Vec::new();
        for it in &items {
            if it.kind == "row" {
                rows.push(format!(
                    "<tr><td>{}</td><td>{}</td><td>{}</td></tr>",
                    html_escape(&it.code),
                    html_escape(&it.title),
                    html_escape(&it.units)
                ));
            } else if it.kind == "header" {
                rows.push("<tr><td>Code</td><td>Course Title</td><td>Units</td></tr>".to_string());
            } else {
                rows.push(format!(
                    "<tr><td colspan=\"3\">{}</td></tr>",
                    html_escape(&it.text)
                ));
            }
        }
        if items.iter().any(|i| i.kind == "row") {
            out.push(Chunk {
                html: format!("<table>{}</table>", rows.join("")),
                items,
                closed,
            });
        }
    }
    out
}

fn regex_escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if ".+*?()|[]{}^$\\".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

fn dlabel(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
fn dcontent(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}
fn dblocks(page: &Value) -> &[Value] {
    page.get("parsing_res_list").and_then(|v| v.as_array()).map(|a| a.as_slice()).unwrap_or(&[])
}
fn dblocks_mut<'a>(page: &'a mut Value) -> &'a mut Vec<Value> {
    page.get_mut("parsing_res_list").and_then(|v| v.as_array_mut()).unwrap()
}

pub fn apply(pages: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut strong: Vec<(usize, usize)> = Vec::new();
    for (pi, p) in pages.iter().enumerate() {
        for (bi, b) in dblocks(p).iter().enumerate() {
            let s = dcontent(b);
            if matches!(dlabel(b), "content" | "text")
                && RE_CODE.find_iter(s).filter_map(|m| m.ok()).count() >= 4
                && (RE_HEADER.is_match(s).unwrap_or(false) || RE_YEAR.is_match(s).unwrap_or(false))
            {
                strong.push((pi, bi));
            }
        }
    }
    if strong.len() < 3 {
        return Vec::new();
    }
    let strong_set: HashSet<(usize, usize)> = strong.iter().copied().collect();
    let strong_pages: HashSet<usize> = strong.iter().map(|(pi, _)| *pi).collect();
    let mut eligible: Vec<(usize, usize)> = Vec::new();
    for (pi, p) in pages.iter().enumerate() {
        for (bi, b) in dblocks(p).iter().enumerate() {
            let s = dcontent(b);
            if !matches!(dlabel(b), "content" | "text") {
                continue;
            }
            if RE_CODE.is_match(s).unwrap_or(false) && strong_set.contains(&(pi, bi)) {
                eligible.push((pi, bi));
            } else if RE_CODE.find_iter(s).filter_map(|m| m.ok()).count() >= 1
                && (RE_HEADER.is_match(s).unwrap_or(false) || RE_YEAR.is_match(s).unwrap_or(false))
                && strong_pages.iter().any(|j| pi.abs_diff(*j) <= 1)
            {
                eligible.push((pi, bi));
            }
        }
    }
    let mut pos_list: Vec<(usize, usize, Value, Value)> = Vec::new();
    let mut byid: HashMap<Value, usize> = HashMap::new();
    for (pi, page) in final_pages.iter().enumerate() {
        for (bi, b) in dblocks(page).iter().enumerate() {
            pos_list.push((
                pi,
                bi,
                b.get("global_block_id").cloned().unwrap_or(Value::Null),
                b.get("global_group_id").cloned().unwrap_or(Value::Null),
            ));
        }
    }
    for (idx, e) in pos_list.iter().enumerate() {
        byid.insert(e.2.clone(), idx);
    }
    let root_of = |mut g: Value| -> Value {
        let mut seen: HashSet<Value> = HashSet::new();
        loop {
            let Some(&idx) = byid.get(&g) else { break };
            let next = pos_list[idx].3.clone();
            if next == g || seen.contains(&g) {
                break;
            }
            seen.insert(g.clone());
            g = next;
        }
        g
    };
    let group_set: HashSet<Value> = eligible
        .iter()
        .filter_map(|pos| pos_list.iter().find(|e| (e.0, e.1) == *pos))
        .map(|e| root_of(e.3.clone()))
        .collect();
    for (pi, bi, own_id, grp) in &pos_list {
        if !group_set.contains(&root_of(grp.clone())) {
            continue;
        }
        let old = dblocks(&pages[*pi])[*bi].clone();
        if matches!(dlabel(&old), "content" | "text") {
            if let Some(obj) = dblocks_mut(&mut final_pages[*pi])[*bi].as_object_mut() {
                obj.insert("block_content".to_string(), old.get("block_content").cloned().unwrap_or(Value::Null));
                obj.insert("block_label".to_string(), old.get("block_label").cloned().unwrap_or(Value::Null));
                obj.insert("global_group_id".to_string(), own_id.clone());
            }
        }
    }
    let mut logs: Vec<Value> = Vec::new();
    let mut chains: Vec<Vec<((usize, usize), String)>> = Vec::new();
    let mut current: Vec<((usize, usize), String)> = Vec::new();
    let mut previous: Option<(usize, usize)> = None;
    let mut lastyear: i64 = 0;
    let flat: Vec<(usize, usize)> = pages
        .iter()
        .enumerate()
        .flat_map(|(pi, p)| (0..dblocks(p).len()).map(move |bi| (pi, bi)))
        .collect();
    let order: HashMap<(usize, usize), usize> =
        flat.iter().enumerate().map(|(i, pos)| (*pos, i)).collect();
    for pos in &eligible {
        let (pi, bi) = *pos;
        let old_content = dcontent(&dblocks(&pages[pi])[bi]).to_string();
        let chunks = convert(&old_content);
        if chunks.is_empty() {
            continue;
        }
        let mut newprogram = false;
        if let Some(prev) = previous {
            let between = &flat[order[&prev] + 1..order[pos]];
            newprogram = pi - prev.0 > 1
                || between.iter().any(|(x, y)| {
                    matches!(dlabel(&dblocks(&pages[*x])[*y]), "paragraph_title" | "doc_title")
                        && !dcontent(&dblocks(&pages[*x])[*y]).trim().is_empty()
                });
        }
        if let Some(obj) = dblocks_mut(&mut final_pages[pi])[bi].as_object_mut() {
            obj.insert("block_content".to_string(), json!(""));
            obj.insert("block_label".to_string(), json!("table"));
        }
        for chunk in &chunks {
            let firstyear = chunk
                .items
                .iter()
                .find(|i| i.year != 0)
                .map(|i| i.year)
                .unwrap_or(0);
            let reset = firstyear == 1 && lastyear > 1;
            if !current.is_empty() && (newprogram || reset) {
                chains.push(std::mem::take(&mut current));
            }
            current.push((*pos, chunk.html.clone()));
            newprogram = false;
            lastyear = chunk
                .items
                .iter()
                .rev()
                .find(|i| i.year != 0)
                .map(|i| i.year)
                .unwrap_or(lastyear);
            if chunk.closed {
                chains.push(std::mem::take(&mut current));
                lastyear = 0;
            }
        }
        previous = Some(*pos);
        logs.push(json!({
            "kind": "course_table_recovered",
            "page": pi + 1,
            "block": bi,
            "chunks": chunks.len(),
        }));
    }
    if !current.is_empty() {
        chains.push(current);
    }
    for chain in &chains {
        let (cpi, cbi) = chain[0].0;
        let mut text = String::from("<table>");
        for (_, s) in chain {
            let inner = s.strip_prefix("<table>").unwrap_or(s);
            let inner = inner.strip_suffix("</table>").unwrap_or(inner);
            text.push_str(inner);
        }
        text.push_str("</table>");
        if let Some(obj) = dblocks_mut(&mut final_pages[cpi])[cbi].as_object_mut() {
            let cur = obj
                .get("block_content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            obj.insert("block_content".to_string(), json!(format!("{}\n\n{}", cur, text)));
        }
    }
    logs
}
