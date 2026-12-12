use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::table_graph::{parse_tab, Tab, SKIP};
use super::textutil::py_trim;
use super::Ctx;

pub fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(c),
        }
    }
    out
}

pub fn html_rows(rows: &[Vec<String>]) -> String {
    let mut out = String::from("<table>");
    for row in rows {
        out.push_str("<tr>");
        for cell in row {
            out.push_str("<td>");
            out.push_str(&html_escape(cell));
            out.push_str("</td>");
        }
        out.push_str("</tr>");
    }
    out.push_str("</table>");
    out
}

static RE_UNIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(days|hours|minutes|months|years)\s*$").unwrap());
static RE_UNIT_FULL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(days|hours|minutes|months|years)\s*").unwrap());
static RE_LABEL_NUM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z][A-Za-z ]{0,18}\s+\d+\b").unwrap());
static RE_DATE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b").unwrap());
static RE_MEAN_TOTAL_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:Mean|Total)\b").unwrap());
static RE_DATE_SUFFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s+:?\s*(\d[\d,]*(?:\.\d+)?(?:\s+\([^\d]*\))?)\s*$").unwrap());
static RE_TOTAL_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^Total\s+[\d,]+\s*$").unwrap());
static RE_MEAN_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^Mean\s*=").unwrap());
static RE_ACRONYM_KEY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Z][A-Za-z0-9&/().-]{1,17}$").unwrap());

const CIRCLED: &str = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳";

fn circled_index_of(c: char) -> Option<i64> {
    CIRCLED.chars().position(|x| x == c).map(|i| i as i64 + 1)
}

pub fn acronym_key(s: &str) -> bool {
    let s = s.trim();
    if !RE_ACRONYM_KEY.is_match(s).unwrap_or(false) {
        return false;
    }
    let upper = s.chars().filter(|c| c.is_uppercase()).count() as i64;
    let lower = s.chars().filter(|c| c.is_lowercase()).count() as i64;
    upper >= 2 && upper >= 2 * lower
}

fn numbered_measurement_rows(text: &str) -> Option<(Vec<Vec<String>>, String)> {
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut records = 0usize;
    let mut summaries = 0usize;
    let mut unit: Option<String> = None;
    let mut i = 0usize;
    while i < lines.len() {
        let s = &lines[i];
        let unit_match = RE_UNIT.captures(s).ok().flatten();
        let unit_hit = unit_match.is_some()
            && i + 1 < lines.len()
            && RE_LABEL_NUM.is_match(&lines[i + 1]).unwrap_or(false)
            && !RE_DATE.is_match(s).unwrap_or(false)
            && !RE_MEAN_TOTAL_START.is_match(s).unwrap_or(false);
        if unit_hit {
            let caps = unit_match.unwrap();
            let mstart = caps.get(0).unwrap().start();
            let ugroup = caps.get(1).unwrap().as_str().to_string();
            let mut label = py_trim(&s[..mstart]).to_string();
            if label.is_empty() {
                if let Some(last) = rows.last() {
                    if last.len() == 1 {
                        label = rows.pop().unwrap()[0].clone();
                    }
                }
            }
            if label.is_empty() {
                return None;
            }
            let lowered = ugroup.to_lowercase();
            if unit.is_some() && unit.as_deref() != Some(lowered.as_str()) {
                return None;
            }
            unit = Some(lowered);
            rows.push(vec![label, ugroup]);
            i += 1;
            continue;
        }
        let dates: Vec<(usize, usize)> = RE_DATE
            .find_iter(s)
            .filter_map(|m| m.ok())
            .map(|m| (m.start(), m.end()))
            .collect();
        if dates.len() == 2 && RE_LABEL_NUM.is_match(s).unwrap_or(false) {
            let tail = &s[dates[1].1..];
            let suffix = RE_DATE_SUFFIX.captures(tail).ok().flatten();
            let Some(caps) = suffix else { return None };
            let at = dates[1].1 + caps.get(0).unwrap().start();
            let prefix = py_trim(s[..at].trim_end_matches([' ', ':'])).to_string();
            rows.push(vec![prefix, caps.get(1).unwrap().as_str().to_string()]);
            records += 1;
        } else if RE_TOTAL_LINE.is_match(s).unwrap_or(false) {
            rows.push(vec![String::new(), s.clone()]);
            summaries += 1;
        } else if RE_MEAN_LINE.is_match(s).unwrap_or(false) {
            rows.push(vec![s.clone(), String::new()]);
            summaries += 1;
        } else if i + 1 < lines.len()
            && RE_UNIT_FULL
                .captures(&lines[i + 1])
                .ok()
                .flatten()
                .map(|c| c.get(0).unwrap().as_str() == lines[i + 1])
                .unwrap_or(false)
        {
            rows.push(vec![s.clone()]);
        } else {
            return None;
        }
        i += 1;
    }
    if records >= 5
        && summaries >= 1
        && unit.is_some()
        && rows.iter().all(|r| r.len() == 2)
    {
        Some((rows, unit.unwrap()))
    } else {
        None
    }
}

fn circled_continuation_rows(text: &str, previous: &Tab) -> Option<Vec<Vec<String>>> {
    if previous.ncols != 1 {
        return None;
    }
    let old: Vec<i64> = previous
        .rows
        .iter()
        .flat_map(|r| r.iter())
        .filter_map(|s| s.chars().next().and_then(circled_index_of))
        .collect();
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let nums: Vec<i64> = lines
        .iter()
        .filter_map(|s| s.chars().next().and_then(circled_index_of))
        .collect();
    let wanted: Vec<i64> = if old.is_empty() {
        Vec::new()
    } else {
        let start = old[old.len() - 1] + 1;
        (0..nums.len() as i64).map(|k| start + k).collect()
    };
    if old.is_empty()
        || nums.len() < 2
        || lines.is_empty()
        || lines[0].chars().next().and_then(circled_index_of).is_none()
        || nums != wanted
    {
        return None;
    }
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut prose: Vec<String> = Vec::new();
    for s in &lines {
        if s.chars().next().and_then(circled_index_of).is_some() {
            if !prose.is_empty() {
                rows.push(vec![prose.join(" ")]);
                prose.clear();
            }
            rows.push(vec![s.clone()]);
        } else {
            prose.push(s.clone());
        }
    }
    if !prose.is_empty() {
        rows.push(vec![prose.join(" ")]);
    }
    Some(rows)
}

fn acronym_rows(text: &str) -> Option<Vec<Vec<String>>> {
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut unparsed = 0usize;
    let mut i = 0usize;
    while i < lines.len() {
        let parts: Vec<&str> = lines[i].splitn(2, char::is_whitespace).filter(|p| !p.is_empty()).collect();
        // python split(None, 1)：按任意空白切分并丢弃前导空白，parts 至多 2 个非空首尾段
        let mut it = lines[i].split_whitespace();
        let first = it.next().unwrap_or("");
        let rest: String = {
            let start = lines[i].find(first).map(|p| p + first.len()).unwrap_or(lines[i].len());
            lines[i][start..].trim_start().to_string()
        };
        let _ = parts;
        if !rest.is_empty() && acronym_key(first) && rest.chars().count() > 3 {
            rows.push(vec![first.to_string(), rest]);
            i += 1;
        } else if acronym_key(lines[i])
            && i + 1 < lines.len()
            && !acronym_key(lines[i + 1])
            && lines[i + 1].chars().count() > 4
        {
            rows.push(vec![lines[i].to_string(), lines[i + 1].to_string()]);
            i += 2;
        } else {
            unparsed += 1;
            i += 1;
        }
    }
    if rows.len() < 8 || unparsed as f64 > (lines.len() as f64 * 0.08).max(1.0) {
        return None;
    }
    let keys: Vec<String> = rows
        .iter()
        .map(|r| super::table_graph::norm(&r[0]).chars().take(2).collect())
        .collect();
    if (keys.windows(2).filter(|w| w[0] <= w[1]).count() as f64)
        < 0.75 * (keys.len().saturating_sub(1) as f64)
    {
        return None;
    }
    Some(rows)
}

static RE_SCALE_Q: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d+[.)]\s+.+$").unwrap());

fn scale_rows(text: &str, header: &[String]) -> Option<Vec<Vec<String>>> {
    let labels = header.join(" ").to_lowercase();
    if !(labels.contains("disagree") && labels.contains("agree")) || !(4..=6).contains(&header.len()) {
        return None;
    }
    let count = header.len() - 1;
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let wanted: String = (1..=count).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut question: Vec<String> = Vec::new();
    for line in &lines {
        if RE_SCALE_Q.is_match(line).unwrap_or(false) {
            if !question.is_empty() {
                return None;
            }
            question = vec![line.clone()];
        } else if line.split_whitespace().collect::<Vec<_>>().join(" ") == wanted && !question.is_empty() {
            let mut row = vec![question.join(" ")];
            row.extend(wanted.split_whitespace().map(|s| s.to_string()));
            rows.push(row);
            question.clear();
        } else if !question.is_empty() {
            question.push(line.clone());
        }
    }
    if rows.len() >= 5 && question.is_empty() {
        let mut out = vec![header.to_vec()];
        out.extend(rows);
        Some(out)
    } else {
        None
    }
}

fn dlabel(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
fn dcontent(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}
fn dbbox(b: &Value) -> [f64; 4] {
    match b.get("block_bbox").and_then(|v| v.as_array()) {
        Some(a) => [0, 1, 2, 3].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0)),
        None => [0.0; 4],
    }
}
fn dblocks(page: &Value) -> &[Value] {
    page.get("parsing_res_list").and_then(|v| v.as_array()).map(|a| a.as_slice()).unwrap_or(&[])
}
fn dblocks_mut<'a>(page: &'a mut Value) -> &'a mut Vec<Value> {
    page.get_mut("parsing_res_list")
        .and_then(|v| v.as_array_mut())
        .unwrap()
}

type TabRef = std::rc::Rc<Tab>;

pub fn apply(ctx: &Ctx, pages: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut tables: Vec<(usize, usize, TabRef)> = Vec::new();
    let mut candidates: Vec<(usize, usize, Vec<Vec<String>>)> = Vec::new();
    for (pi, page) in pages.iter().enumerate() {
        for (bi, b) in dblocks(page).iter().enumerate() {
            if dlabel(b) == "table" && dcontent(b).contains("<table") {
                tables.push((pi, bi, parse_tab(ctx, dcontent(b))));
            } else if matches!(dlabel(b), "text" | "content") {
                if let Some(rows) = acronym_rows(dcontent(b)) {
                    candidates.push((pi, bi, rows));
                }
            }
        }
    }
    let mut accepted: Vec<(usize, usize, Vec<Vec<String>>, &'static str)> = Vec::new();
    let mut schemas: HashMap<(usize, usize), String> = HashMap::new();
    for (pi, bi, rows) in &candidates {
        let neighbors = candidates
            .iter()
            .any(|(p, _, _,)| (*p).abs_diff(*pi) == 1);
        let glossary = tables.iter().any(|(p, _, t)| {
            p.abs_diff(*pi) == 1
                && t.rows.len() >= 5
                && t.ncols == 2
                && t.rows
                    .iter()
                    .filter(|r| r.len() == 2 && acronym_key(&r[0]))
                    .count() as f64
                    >= 0.8 * t.rows.len() as f64
        });
        if neighbors || glossary {
            accepted.push((*pi, *bi, rows.clone(), "acronym_table_recovered"));
        }
    }
    let mut bypage: HashMap<usize, Vec<(usize, usize, TabRef)>> = HashMap::new();
    for (tp, tb, t) in &tables {
        bypage.entry(*tp).or_default().push((*tp, *tb, t.clone()));
    }
    for pi in 0..pages.len() {
        let mut near: Vec<(usize, usize, TabRef)> = Vec::new();
        if pi > 0 {
            if let Some(v) = bypage.get(&(pi - 1)) {
                near.extend(v.iter().cloned());
            }
        }
        if let Some(v) = bypage.get(&(pi + 1)) {
            near.extend(v.iter().cloned());
        }
        if near.is_empty() {
            continue;
        }
        for bi in 0..dblocks(&pages[pi]).len() {
            if !matches!(dlabel(&dblocks(&pages[pi])[bi]), "text" | "content") {
                continue;
            }
            let content = dcontent(&dblocks(&pages[pi])[bi]).to_string();
            for (tp, _, t) in &near {
                if tp.abs_diff(pi) != 1 || t.rows.is_empty() {
                    continue;
                }
                if let Some(rows) = scale_rows(&content, &t.rows[0]) {
                    accepted.push((pi, bi, rows, "rating_scale_table_recovered"));
                    break;
                }
            }
        }
    }
    let mut measurements: Vec<(usize, usize, Vec<Vec<String>>, String)> = Vec::new();
    for (pi, page) in pages.iter().enumerate() {
        for (bi, b) in dblocks(page).iter().enumerate() {
            if !matches!(dlabel(b), "text" | "content") {
                continue;
            }
            if let Some((rows, unit)) = numbered_measurement_rows(dcontent(b)) {
                measurements.push((pi, bi, rows, unit));
            }
        }
    }
    for (pi, bi, rows, unit) in &measurements {
        if !measurements
            .iter()
            .any(|(pj, _, _, u)| pj.abs_diff(*pi) == 1 && u == unit)
        {
            continue;
        }
        accepted.push((*pi, *bi, rows.clone(), "numbered_measurements_recovered"));
        schemas.insert((*pi, *bi), format!("dated_records:{}", unit));
    }
    for pi in 1..pages.len() {
        for bi in 0..dblocks(&pages[pi]).len() {
            if dlabel(&dblocks(&pages[pi])[bi]) != "algorithm"
                || dblocks(&pages[pi])[..bi]
                    .iter()
                    .any(|q| !SKIP.contains(&dlabel(q)))
            {
                continue;
            }
            let body: Vec<usize> = dblocks(&pages[pi - 1])
                .iter()
                .enumerate()
                .filter(|(_, q)| !SKIP.contains(&dlabel(q)))
                .map(|(j, _)| j)
                .collect();
            let Some(&pj) = body.last() else { continue };
            if dlabel(&dblocks(&pages[pi - 1])[pj]) != "table" {
                continue;
            }
            let box_ = dbbox(&dblocks(&pages[pi])[bi]);
            let qb = dbbox(&dblocks(&pages[pi - 1])[pj]);
            let w = pages[pi].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let pw = pages[pi - 1].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let ph = pages[pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let prev_h = pages[pi - 1].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if ((box_[2] - box_[0]) / w - (qb[2] - qb[0]) / pw).abs() > 0.08
                || box_[1] / ph > 0.2
                || qb[3] / prev_h < 0.8
            {
                continue;
            }
            let prev_tab = parse_tab(ctx, dcontent(&dblocks(&pages[pi - 1])[pj]));
            let content = dcontent(&dblocks(&pages[pi])[bi]).to_string();
            if let Some(rows) = circled_continuation_rows(&content, &prev_tab) {
                accepted.push((pi, bi, rows, "numbered_single_column_recovered"));
                schemas.insert((pi, bi), "circled_single_column".to_string());
                schemas.insert((pi - 1, pj), "circled_single_column".to_string());
            }
        }
    }
    if accepted.is_empty() {
        return Vec::new();
    }
    let mut byid: HashMap<Value, usize> = HashMap::new();
    let mut pos_list: Vec<(usize, usize, Value, Value)> = Vec::new();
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
    for (idx, entry) in pos_list.iter().enumerate() {
        byid.insert(entry.2.clone(), idx);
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
    let touched: HashSet<Value> = accepted
        .iter()
        .map(|(pi, bi, _, _)| {
            let entry = pos_list.iter().find(|e| e.0 == *pi && e.1 == *bi).unwrap();
            root_of(entry.3.clone())
        })
        .collect();
    for (pi, bi, own_id, grp) in &pos_list {
        if !touched.contains(&root_of(grp.clone())) {
            continue;
        }
        let old = dblocks(&pages[*pi])[*bi].clone();
        if matches!(dlabel(&old), "text" | "content" | "algorithm") {
            if let Some(obj) = dblocks_mut(&mut final_pages[*pi])[*bi].as_object_mut() {
                obj.insert("block_content".to_string(), old.get("block_content").cloned().unwrap_or(Value::Null));
                obj.insert("block_label".to_string(), old.get("block_label").cloned().unwrap_or(Value::Null));
                obj.insert("global_group_id".to_string(), own_id.clone());
            }
        }
    }
    let mut logs: Vec<Value> = Vec::new();
    for (pi, bi, rows, kind) in &accepted {
        let html = html_rows(rows);
        for page in [&mut pages[*pi], &mut final_pages[*pi]] {
            if let Some(obj) = dblocks_mut(page)[*bi].as_object_mut() {
                obj.insert("block_label".to_string(), json!("table"));
                obj.insert("block_content".to_string(), json!(html));
            }
        }
        logs.push(json!({
            "kind": kind,
            "page": pi + 1,
            "block": bi,
            "rows": rows.len(),
        }));
    }
    for ((pi, bi), schema) in &schemas {
        if let Some(obj) = dblocks_mut(&mut pages[*pi])[*bi].as_object_mut() {
            obj.insert("recovered_table_schema".to_string(), json!(schema));
        }
    }
    logs
}
