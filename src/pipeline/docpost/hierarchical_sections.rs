use std::collections::HashMap;
use std::rc::Rc;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::fast_html::Soup;
use super::table_graph::{parse_tab, Tab};
use super::text_table_recovery::html_escape;
use super::Ctx;

static RE_UNIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:第?\s*(\d{1,3})\s*单元|\bunit\s+(\d{1,3})\b)").unwrap());
static RE_GROUP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:第\s*\d+\s*组|\bgroup\s+\d+\b)").unwrap());

fn safe_int(s: Option<&str>) -> i64 {
    match s.and_then(|v| v.trim().parse::<i64>().ok()) {
        Some(v) => v.clamp(1, 1000),
        None => 1,
    }
}

fn unit_of_row(row: &Soup) -> Option<i64> {
    let cc = row.cells();
    if cc.len() != 1 || safe_int(cc[0].get("colspan")) < 3 {
        return None;
    }
    let s = cc[0].get_text(" ", true);
    let caps = RE_UNIT.captures(&s).ok().flatten()?;
    if !RE_GROUP.is_match(&s).unwrap_or(false) {
        return None;
    }
    let g = caps.get(1).or_else(|| caps.get(2))?;
    g.as_str().trim().parse().ok()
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

struct TableEntry {
    page: usize,
    index: usize,
    tab: Rc<Tab>,
    units: Vec<Option<i64>>,
    hits: Vec<i64>,
}

enum Part {
    Text(String),
    Group(usize),
}

pub fn apply(ctx: &Ctx, pages: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut all_tables: Vec<TableEntry> = Vec::new();
    let mut counts_order: Vec<(usize, usize)> = Vec::new();
    let mut resets = 0usize;
    let mut total_hits = 0usize;
    for (pi, page) in pages.iter().enumerate() {
        for (bi, b) in dblocks(page).iter().enumerate() {
            if dlabel(b) != "table"
                || !dcontent(b).contains("<table")
                || b.get("logical_table_handled").and_then(|v| v.as_bool()) == Some(true)
            {
                continue;
            }
            let t = parse_tab(ctx, dcontent(b));
            let numbers: Vec<Option<i64>> = t.trs.iter().map(|r| unit_of_row(r)).collect();
            let hits: Vec<i64> = numbers.iter().filter_map(|n| *n).collect();
            if !hits.is_empty() {
                match counts_order.iter_mut().find(|(w, _)| *w == t.ncols) {
                    Some(e) => e.1 += hits.len(),
                    None => counts_order.push((t.ncols, hits.len())),
                }
                resets += hits.iter().filter(|&&h| h == 1).count();
                total_hits += hits.len();
            }
            all_tables.push(TableEntry {
                page: pi,
                index: bi,
                tab: t,
                units: numbers,
                hits,
            });
        }
    }
    if resets < 4 || total_hits < 20 {
        return Vec::new();
    }
    let mut best: Option<(usize, usize)> = None;
    for e in &counts_order {
        if best.map(|b| e.1 > b.1).unwrap_or(true) {
            best = Some(*e);
        }
    }
    let width = best.map(|e| e.0).unwrap_or(0);
    let candidates: Vec<usize> = all_tables
        .iter()
        .enumerate()
        .filter(|(_, t)| !t.hits.is_empty() && (t.tab.ncols as i64 - width as i64).abs() <= 2)
        .map(|(i, _)| i)
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }
    let cand_set: std::collections::HashSet<usize> = candidates.iter().copied().collect();
    let mut selected: Vec<usize> = Vec::new();
    for i in candidates[0]..=candidates[candidates.len() - 1] {
        let t = &all_tables[i];
        if (t.tab.ncols as i64 - width as i64).abs() <= 2
            && (!t.hits.is_empty() || (cand_set.contains(&(i.wrapping_sub(1))) && cand_set.contains(&(i + 1))))
        {
            selected.push(i);
        }
    }
    struct Group {
        anchor: (usize, usize),
        rows: Vec<String>,
        members: Vec<Vec<i64>>,
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut current: Option<usize> = None;
    let mut previous: Option<(usize, usize)> = None;
    let mut output: Vec<((usize, usize), Vec<Part>)> = Vec::new();
    for &si in &selected {
        let t = &all_tables[si];
        let (pi, bi) = (t.page, t.index);
        let anchor = (pi, bi);
        let rows = &t.tab.trs;
        let numbers = &t.units;
        if let Some((pp, _)) = previous {
            if pi - pp > 1 {
                current = None;
            }
        }
        if let Some(obj) = dblocks_mut(&mut pages[pi])[bi].as_object_mut() {
            obj.insert("logical_table_handled".to_string(), json!(true));
        }
        if let Some(obj) = dblocks_mut(&mut final_pages[pi])[bi].as_object_mut() {
            obj.insert("block_content".to_string(), json!(""));
        }
        let out_entry = {
            match output.iter().position(|(k, _)| *k == anchor) {
                Some(idx) => idx,
                None => {
                    output.push((anchor, Vec::new()));
                    output.len() - 1
                }
            }
        };
        for (ri, row) in rows.iter().enumerate() {
            let cc = row.cells();
            let parent_label = cc.len() == 1
                && safe_int(cc[0].get("colspan")) >= 3
                && numbers[ri].is_none()
                && ri + 1 < rows.len()
                && numbers[ri + 1] == Some(1);
            if parent_label {
                current = None;
                output[out_entry].1.push(Part::Text(format!(
                    "<p>{}</p>",
                    html_escape(&cc[0].get_text(" ", true))
                )));
                continue;
            }
            if numbers[ri] == Some(1) {
                current = None;
            }
            if current.is_none() {
                groups.push(Group {
                    anchor,
                    rows: Vec::new(),
                    members: Vec::new(),
                });
                let gi = groups.len() - 1;
                current = Some(gi);
                output[out_entry].1.push(Part::Group(gi));
            }
            let gi = current.unwrap();
            groups[gi].rows.push(row.to_html());
            let member = vec![(pi + 1) as i64, bi as i64];
            if !groups[gi].members.contains(&member) {
                groups[gi].members.push(member);
            }
        }
        previous = Some((pi, bi));
    }
    for (anchor, parts) in &output {
        let mut strs: Vec<String> = Vec::new();
        for p in parts {
            match p {
                Part::Text(s) => strs.push(s.clone()),
                Part::Group(gi) => {
                    strs.push(format!("<table>{}</table>", groups[*gi].rows.join("")));
                }
            }
        }
        let joined = strs.join("\n\n");
        if let Some(obj) = dblocks_mut(&mut final_pages[anchor.0])[anchor.1].as_object_mut() {
            obj.insert("block_content".to_string(), json!(joined));
        }
    }
    groups
        .iter()
        .map(|g| {
            json!({
                "kind": "restarted_child_unit_section",
                "fragments": g.members,
                "rows": g.rows.len(),
            })
        })
        .collect()
}
