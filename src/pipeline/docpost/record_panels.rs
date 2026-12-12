use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::fast_html::{Child, Soup};
use super::table_graph::{parse_tab, Tab};
use super::text_table_recovery::html_escape;
use super::Ctx;

static RE_CODE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Za-z]{2,5}$").unwrap());
static RE_CJK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\u{3400}-\u{9fff}]").unwrap());
static RE_HEADER_WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)版|code|字|拆分").unwrap());

const IGNORE: &[&str] = &[
    "header",
    "header_image",
    "footer",
    "footer_image",
    "number",
    "aside_text",
    "footnote",
];

fn is_code(text: &str) -> bool {
    let text = text.trim();
    RE_CODE.is_match(text).unwrap_or(false)
        && text.chars().filter(|c| c.is_uppercase()).count() as f64 >= text.chars().count() as f64 / 2.0
}

fn panel_intervals(tab: &Tab) -> Vec<(usize, usize)> {
    let width = tab.ncols;
    if !(4..=20).contains(&width) || tab.nrows < 1 {
        return Vec::new();
    }
    let mut scalar: Vec<Vec<String>> = vec![Vec::new(); width];
    for row in &tab.grid {
        for (col, span, _rs, text) in row {
            if *span == 1 {
                scalar[*col].push(text.clone());
            }
        }
    }
    let mut blank: Vec<bool> = vec![false; width];
    for c in 0..width {
        blank[c] = !scalar[c].is_empty()
            && scalar[c].iter().filter(|s| s.trim().is_empty()).count() as f64
                / scalar[c].len() as f64
                > 0.96;
    }
    let mut candidates: HashMap<usize, f64> = HashMap::new();
    for start in 0..width.saturating_sub(3) {
        let (aa, bb) = (&scalar[start + 1], &scalar[start + 3]);
        if aa.len().min(bb.len()) < 1 {
            continue;
        }
        let rate = (aa.iter().filter(|s| is_code(s)).count() as f64 / aa.len() as f64)
            .min(bb.iter().filter(|s| is_code(s)).count() as f64 / bb.len() as f64);
        let keys: Vec<&String> = scalar[start].iter().filter(|s| !s.trim().is_empty()).collect();
        if rate >= 0.68
            && !keys.is_empty()
            && keys.iter().filter(|s| RE_CJK.is_match(s).unwrap_or(false)).count() as f64
                / keys.len() as f64
                >= 0.65
        {
            candidates.insert(start, rate);
        }
    }
    let mut dp: HashMap<usize, (f64, Vec<(usize, usize)>)> = HashMap::new();
    dp.insert(0, (0.0, Vec::new()));
    for col in 0..width {
        let Some((score, path)) = dp.get(&col).cloned() else {
            continue;
        };
        let mut options: Vec<(usize, f64, Vec<(usize, usize)>)> = Vec::new();
        if blank[col] {
            options.push((col + 1, score - 0.03, path.clone()));
        }
        if let Some(&rate) = candidates.get(&col) {
            let mut p = path.clone();
            p.push((col, col + 4));
            options.push((col + 4, score + 4.0 * rate, p));
        }
        for (end, value, p) in options {
            if end <= width {
                match dp.get(&end) {
                    Some(&(best, _)) if value <= best => {}
                    _ => {
                        dp.insert(end, (value, p));
                    }
                }
            }
        }
    }
    dp.get(&width).map(|(_, p)| p.clone()).unwrap_or_default()
}

fn safe_int(s: Option<&str>) -> i64 {
    match s.and_then(|v| v.trim().parse::<i64>().ok()) {
        Some(v) => v.clamp(1, 1000),
        None => 1,
    }
}

fn clone_children(children: &[Child]) -> Vec<Child> {
    children
        .iter()
        .map(|c| match c {
            Child::Text(t) => Child::Text(t.clone()),
            Child::Elem(e) => Child::Elem(e.clone()),
        })
        .collect()
}

fn cell_html(cell: &Soup, colspan: Option<&str>) -> String {
    match colspan {
        None => cell.to_html(),
        Some(cs) => {
            let mut attrs = cell.attrs.clone();
            match attrs.iter_mut().find(|(k, _)| k == "colspan") {
                Some(e) => e.1 = cs.to_string(),
                None => attrs.push(("colspan".to_string(), cs.to_string())),
            }
            Soup::with_parts(&cell.name, attrs, clone_children(&cell.children)).to_html()
        }
    }
}

fn extract_panels(tab: &Tab, intervals: &[(usize, usize)]) -> Vec<Vec<(String, Option<String>)>> {
    let mut out: Vec<Vec<(String, Option<String>)>> = Vec::new();
    for &(start, end) in intervals {
        let mut rows: Vec<(String, Option<String>)> = Vec::new();
        for (row, grid) in tab.trs.iter().zip(tab.grid.iter()) {
            let cells = row.cells();
            let mut picked: Vec<(Rc<Soup>, Option<String>)> = Vec::new();
            for (cell, (col, span, _rs, _text)) in cells.iter().zip(grid.iter()) {
                if *col >= start && *col < end {
                    let cs = if col + span > end {
                        Some((end - col).to_string())
                    } else {
                        None
                    };
                    picked.push((cell.clone(), cs));
                    let _ = grid;
                }
            }
            if picked.is_empty() {
                continue;
            }
            let nonempty: Vec<&(Rc<Soup>, Option<String>)> = picked
                .iter()
                .filter(|(c, _)| !c.get_text("", true).is_empty())
                .collect();
            let label: Option<String> = if nonempty.len() == 1 {
                Some(nonempty[0].0.get_text(" ", true))
            } else {
                None
            };
            let marker = label.is_some()
                && label.as_ref().unwrap().chars().count() <= 30
                && safe_int(
                    nonempty[0]
                        .1
                        .as_deref()
                        .or_else(|| nonempty[0].0.get("colspan")),
                ) >= 3;
            if nonempty.len() == 4 {
                let texts: Vec<String> =
                    nonempty.iter().map(|(c, _)| c.get_text("", false)).collect();
                if !is_code(&texts[1])
                    && !is_code(&texts[3])
                    && texts.iter().all(|t| t.chars().count() < 20)
                    && texts
                        .iter()
                        .filter(|t| RE_HEADER_WORD.is_match(t).unwrap_or(false))
                        .count()
                        >= 3
                {
                    continue;
                }
            }
            if marker {
                rows.push(("label".to_string(), label));
            } else {
                let mut markup = String::from("<tr>");
                for (cell, cs) in &picked {
                    markup.push_str(&cell_html(cell, cs.as_deref()));
                }
                markup.push_str("</tr>");
                rows.push(("row".to_string(), Some(markup)));
            }
        }
        out.push(rows);
    }
    out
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
    page.get_mut("parsing_res_list").and_then(|v| v.as_array_mut()).unwrap()
}

struct Unit {
    page: usize,
    index: usize,
    panel: usize,
    bbox: [f64; 4],
    rows: Vec<(String, Option<String>)>,
}

enum GroupKind {
    Label,
    Rows,
}

struct Group {
    anchor: (usize, usize),
    label: Option<String>,
    rows: Vec<String>,
    members: Vec<Vec<i64>>,
    kind: GroupKind,
}

pub fn apply(ctx: &Ctx, pages: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut candidates: Vec<(usize, usize, Rc<Tab>, Vec<(usize, usize)>)> = Vec::new();
    for (pi, page) in pages.iter().enumerate() {
        for (bi, b) in dblocks(page).iter().enumerate() {
            if dlabel(b) != "table"
                || !dcontent(b).contains("<table")
                || b.get("logical_table_handled").and_then(|v| v.as_bool()) == Some(true)
            {
                continue;
            }
            let tab = parse_tab(ctx, dcontent(b));
            let intervals = panel_intervals(&tab);
            if !intervals.is_empty() {
                candidates.push((pi, bi, tab, intervals));
            }
        }
    }
    if candidates.len() < 8
        || candidates.iter().map(|c| c.2.nrows).sum::<usize>() < 80
    {
        return Vec::new();
    }
    let selected: HashSet<(usize, usize)> =
        candidates.iter().map(|(pi, bi, _, _)| (*pi, *bi)).collect();
    let mut units: Vec<Unit> = Vec::new();
    for (pi, bi, tab, intervals) in &candidates {
        let b = dblocks(&pages[*pi])[*bi].clone();
        let bx = dbbox(&b);
        let width = bx[2] - bx[0];
        for (panel, ((_, _), rows)) in intervals
            .iter()
            .zip(extract_panels(tab, intervals).into_iter())
            .enumerate()
        {
            let x0 = bx[0] + width * panel as f64 / intervals.len() as f64;
            let x1 = bx[0] + width * (panel + 1) as f64 / intervals.len() as f64;
            units.push(Unit {
                page: *pi,
                index: *bi,
                panel,
                bbox: [x0, bx[1], x1, bx[3]],
                rows,
            });
        }
        if let Some(obj) = dblocks_mut(&mut pages[*pi])[*bi].as_object_mut() {
            obj.insert("logical_table_handled".to_string(), json!(true));
        }
        if let Some(obj) = dblocks_mut(&mut final_pages[*pi])[*bi].as_object_mut() {
            obj.insert("block_content".to_string(), json!(""));
        }
    }
    let mut ordered: Vec<Unit> = Vec::new();
    let mut unit_pages: Vec<usize> = units.iter().map(|u| u.page).collect();
    unit_pages.sort();
    unit_pages.dedup();
    for pi in unit_pages {
        let mut here: Vec<Unit> = Vec::new();
        let mut rest: Vec<Unit> = Vec::new();
        for u in std::mem::take(&mut units) {
            if u.page == pi {
                here.push(u);
            } else {
                rest.push(u);
            }
        }
        units = rest;
        here.sort_by(|a, b| a.bbox[0].partial_cmp(&b.bbox[0]).unwrap_or(std::cmp::Ordering::Equal));
        let mut columns: Vec<Vec<Unit>> = Vec::new();
        for u in here {
            let page_w = pages[pi].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let col_idx = columns
                .iter()
                .position(|c| (c[0].bbox[0] - u.bbox[0]).abs() < page_w * 0.07);
            match col_idx {
                Some(ci) => columns[ci].push(u),
                None => columns.push(vec![u]),
            }
        }
        for mut column in columns {
            column.sort_by(|a, b| a.bbox[1].partial_cmp(&b.bbox[1]).unwrap_or(std::cmp::Ordering::Equal));
            ordered.extend(column);
        }
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut active: Option<usize> = None;
    let mut prev: Option<(usize, usize, [f64; 4])> = None;
    for u in &ordered {
        let pi = u.page;
        let bx = u.bbox;
        let page = &pages[pi];
        let pw = page.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ph = page.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let same_column = prev
            .map(|(pp, _, pb)| pp == pi && (bx[0] - pb[0]).abs() < pw * 0.07)
            .unwrap_or(false);
        let detached = same_column
            && prev.map(|(_, _, pb)| bx[1] - pb[3] > 0.006 * ph).unwrap_or(false);
        let mut external: Vec<String> = Vec::new();
        for (bi, b) in dblocks(page).iter().enumerate() {
            let bb = dbbox(b);
            let s = dcontent(b).trim();
            if selected.contains(&(pi, bi)) || IGNORE.contains(&dlabel(b)) || s.is_empty() {
                continue;
            }
            if bx[0] - 0.02 * pw <= (bb[0] + bb[2]) / 2.0
                && (bb[0] + bb[2]) / 2.0 <= bx[2] + 0.02 * pw
                && (-0.015 * ph..0.035 * ph).contains(&(bx[1] - bb[3]))
            {
                external.push(s.to_string());
            }
        }
        let mut discontinuity = prev.map(|(pp, _, _)| pi - pp > 1).unwrap_or(true);
        if let Some((pp, _, oldbox)) = prev {
            if !same_column {
                let source = &pages[pp];
                let sh = source.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let sw = source.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
                for b in dblocks(source) {
                    let bb = dbbox(b);
                    if dlabel(b) == "image"
                        && dcontent(b).trim().is_empty()
                        && oldbox[0] < (bb[0] + bb[2]) / 2.0
                        && (bb[0] + bb[2]) / 2.0 < oldbox[2]
                        && (0.0..0.025 * sh).contains(&(bb[1] - oldbox[3]))
                        && bb[3] - bb[1] < 0.035 * sh
                        && bb[2] - bb[0] < 0.15 * sw
                    {
                        discontinuity = true;
                    }
                }
            }
            if (pp, prev.map(|x| x.1).unwrap_or(0)) != (pi, u.index) {
                for check_page in pp..=pi {
                    for (check_index, b) in dblocks(&pages[check_page]).iter().enumerate() {
                        let key = (check_page, check_index);
                        if (pp, prev.map(|x| x.1).unwrap_or(0)) < key
                            && key < (pi, u.index)
                            && dlabel(b) == "table"
                            && !selected.contains(&key)
                        {
                            discontinuity = true;
                        }
                    }
                }
            }
        }
        if detached || !external.is_empty() || discontinuity {
            active = None;
        }
        for (kind, value) in &u.rows {
            if kind == "label" {
                active = None;
                groups.push(Group {
                    anchor: (pi, u.index),
                    label: value.clone(),
                    rows: Vec::new(),
                    members: Vec::new(),
                    kind: GroupKind::Label,
                });
                continue;
            }
            if active.is_none() {
                groups.push(Group {
                    anchor: (pi, u.index),
                    label: None,
                    rows: Vec::new(),
                    members: Vec::new(),
                    kind: GroupKind::Rows,
                });
                active = Some(groups.len() - 1);
            }
            let gi = active.unwrap();
            groups[gi].rows.push(value.clone().unwrap_or_default());
            let member = vec![(pi + 1) as i64, u.index as i64, u.panel as i64];
            if !groups[gi].members.contains(&member) {
                groups[gi].members.push(member);
            }
        }
        prev = Some((pi, u.index, bx));
    }
    let mut output: Vec<((usize, usize), Vec<String>)> = Vec::new();
    let mut logs: Vec<Value> = Vec::new();
    for g in &groups {
        let entry = match output.iter().position(|(k, _)| *k == g.anchor) {
            Some(i) => i,
            None => {
                output.push((g.anchor, Vec::new()));
                output.len() - 1
            }
        };
        if matches!(g.kind, GroupKind::Label) {
            if let Some(label) = &g.label {
                output[entry].1.push(format!("<p>{}</p>", html_escape(label)));
            }
        }
        if !g.rows.is_empty() {
            output[entry]
                .1
                .push(format!("<table>{}</table>", g.rows.join("")));
            logs.push(json!({
                "kind": "record_panel_section",
                "fragments": g.members,
                "rows": g.rows.len(),
            }));
        }
    }
    for (anchor, parts) in &output {
        let joined = parts.join("\n\n");
        if let Some(obj) = dblocks_mut(&mut final_pages[anchor.0])[anchor.1].as_object_mut() {
            obj.insert("block_content".to_string(), json!(joined));
        }
    }
    logs
}
