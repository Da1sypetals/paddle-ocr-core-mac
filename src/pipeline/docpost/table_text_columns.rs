use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::fast_html::{Child, Soup};
use super::table_graph::{norm, parse_tab, Tab, SKIP};
use super::text_table_recovery::html_rows;
use super::textutil::py_trim;
use super::Ctx;

static RE_CAPTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:table|tab\.?|表)\s*([A-Za-z]?\d+(?:[.\-－—]\d+)*|[一二三四五六七八九十]+)")
        .unwrap()
});
static RE_CONT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:续表|續表|接上表|[（(]续[）)]|\bcontinued\s*(?:[）)]|$)|\bcont[’']?d\s*(?:[）)]|$))")
        .unwrap()
});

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
fn dnum(b: &Value, key: &str) -> f64 {
    b.get(key).and_then(|v| v.as_f64()).unwrap_or(0.0)
}

fn caption(page: &Value) -> Option<(String, bool, usize)> {
    for (i, b) in dblocks(page).iter().enumerate() {
        if dlabel(b) == "table" {
            break;
        }
        let s = py_trim(dcontent(b));
        if let Ok(Some(caps)) = RE_CAPTION.captures(s) {
            if s.chars().count() < 220 {
                return Some((
                    norm(caps.get(1).unwrap().as_str()),
                    RE_CONT.is_match(s).unwrap_or(false),
                    i,
                ));
            }
        }
    }
    None
}

fn reset_text_groups(pages: &[Value], final_pages: &mut [Value], positions: &[(usize, usize)]) {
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
    let touched: HashSet<Value> = positions
        .iter()
        .filter_map(|pos| pos_list.iter().find(|e| (e.0, e.1) == *pos))
        .map(|e| root_of(e.3.clone()))
        .collect();
    for (pi, bi, own_id, grp) in &pos_list {
        if !touched.contains(&root_of(grp.clone())) {
            continue;
        }
        let old = dblocks(&pages[*pi])[*bi].clone();
        if dlabel(&old) != "table" {
            if let Some(obj) = dblocks_mut(&mut final_pages[*pi])[*bi].as_object_mut() {
                obj.insert("block_content".to_string(), old.get("block_content").cloned().unwrap_or(Value::Null));
                obj.insert("block_label".to_string(), old.get("block_label").cloned().unwrap_or(Value::Null));
                obj.insert("global_group_id".to_string(), own_id.clone());
            }
        }
    }
}

fn clone_soup(s: &Soup) -> Soup {
    Soup::with_parts(
        &s.name,
        s.attrs.clone(),
        s.children
            .iter()
            .map(|c| match c {
                Child::Text(t) => Child::Text(t.clone()),
                Child::Elem(e) => Child::Elem(Rc::new(clone_soup(e))),
            })
            .collect(),
    )
}

fn append_to_last_cell(soup_root: &Soup, suffix: &str) -> Option<String> {
    fn find_cell_path(node: &Soup, path: &mut Vec<usize>, best: &mut Option<Vec<usize>>) {
        if node.name == "tr" {
            let cells: Vec<usize> = node
                .children
                .iter()
                .enumerate()
                .filter(|(_, c)| matches!(c, Child::Elem(e) if e.name == "td" || e.name == "th"))
                .map(|(i, _)| i)
                .collect();
            if let Some(&ci) = cells.last() {
                let mut p = path.clone();
                p.push(ci);
                *best = Some(p);
            }
        }
        for (i, child) in node.children.iter().enumerate() {
            if let Child::Elem(e) = child {
                path.push(i);
                find_cell_path(e, path, best);
                path.pop();
            }
        }
    }
    fn node_at_mut<'a>(root: &'a mut Soup, path: &[usize]) -> &'a mut Soup {
        let mut cur = root;
        for &idx in path {
            match &mut cur.children[idx] {
                Child::Elem(e) => {
                    cur = Rc::get_mut(e).expect("克隆树节点应可变");
                }
                Child::Text(_) => unreachable!(),
            }
        }
        cur
    }
    let mut cloned = clone_soup(soup_root);
    let mut best: Option<Vec<usize>> = None;
    find_cell_path(&cloned, &mut Vec::new(), &mut best);
    let path = best?;
    node_at_mut(&mut cloned, &path)
        .children
        .push(Child::Text(suffix.to_string()));
    Some(cloned.to_html())
}

pub fn apply(ctx: &Ctx, pages: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let caps: Vec<Option<(String, bool, usize)>> =
        pages.iter().map(|p| caption(p)).collect();
    let mut known: HashMap<String, Vec<(usize, usize, Rc<Tab>)>> = HashMap::new();
    for (pi, page) in pages.iter().enumerate() {
        let Some(cap) = &caps[pi] else { continue };
        for (bi, b) in dblocks(page).iter().enumerate() {
            if dlabel(b) != "table" {
                continue;
            }
            let t = parse_tab(ctx, dcontent(b));
            if t.ncols == 2 && t.rows.len() >= 2 && t.rows[0].len() == 2 {
                known.entry(cap.0.clone()).or_default().push((pi, bi, t));
            }
        }
    }
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pages.len() {
        let Some(cap) = &caps[pi] else { continue };
        if !cap.1 || !known.contains_key(&cap.0) {
            continue;
        }
        let neighbors: Vec<&(usize, usize, Rc<Tab>)> = known[&cap.0]
            .iter()
            .filter(|(x_pi, _, _)| x_pi.abs_diff(pi) == 1)
            .collect();
        if neighbors.is_empty() {
            continue;
        }
        let page_w = dnum(&pages[pi], "width");
        let page_h = dnum(&pages[pi], "height");
        let blocks_snapshot: Vec<Value> = dblocks(&pages[pi]).to_vec();
        let tables: Vec<usize> = blocks_snapshot
            .iter()
            .enumerate()
            .filter(|(_, b)| dlabel(b) == "table")
            .map(|(i, _)| i)
            .collect();
        if tables.len() > 1 {
            continue;
        }
        let (np, nb, nt) = neighbors[0];
        let neighbor = dblocks(&pages[*np])[*nb].clone();
        let nbox = dbbox(&neighbor);
        let nwidth = dnum(&pages[*np], "width");
        let mut left = nbox[0] / nwidth * page_w;
        let mut right = nbox[2] / nwidth * page_w;
        let mut width = right - left;
        let mut table_bi: Option<usize> = None;
        let start: usize;
        if let Some(&bi) = tables.first() {
            let tb = &blocks_snapshot[bi];
            let tab = parse_tab(ctx, dcontent(tb));
            if tab.ncols != 2 || tab.rows.is_empty() || tab.rows[0].len() != 2 {
                continue;
            }
            if tab.rows[0].iter().map(|s| norm(s)).collect::<Vec<_>>()
                != nt.rows[0].iter().map(|s| norm(s)).collect::<Vec<_>>()
            {
                continue;
            }
            let tbox = dbbox(tb);
            left = tbox[0];
            right = tbox[2];
            width = right - left;
            start = bi + 1;
            table_bi = Some(bi);
        } else {
            start = cap.2 + 1;
        }
        let extras: Vec<(usize, Value)> = blocks_snapshot
            .iter()
            .enumerate()
            .skip(start)
            .filter(|(_, b)| !SKIP.contains(&dlabel(b)) && !py_trim(dcontent(b)).is_empty())
            .map(|(i, b)| (i, b.clone()))
            .collect();
        if extras.len() < 3
            || extras.iter().map(|(_, b)| dcontent(b).chars().count()).sum::<usize>() < 300
        {
            continue;
        }
        if extras
            .iter()
            .any(|(_, b)| !matches!(dlabel(b), "text" | "content" | "paragraph_title"))
        {
            continue;
        }
        if extras.iter().any(|(_, b)| {
            let bx = dbbox(b);
            bx[0] < left - 0.05 * width || bx[2] > right + 0.08 * width
        }) {
            continue;
        }
        let rightside_count = extras
            .iter()
            .filter(|(_, b)| dbbox(b)[0] >= left + 0.18 * width)
            .count();
        if (rightside_count as f64) < 0.8 * extras.len() as f64 {
            continue;
        }
        if let Some(bi) = table_bi {
            if rightside_count != extras.len()
                || extras.iter().map(|(_, b)| dbbox(b)[1]).fold(f64::INFINITY, f64::min)
                    < dbbox(&blocks_snapshot[bi])[3] - 0.015 * page_h
            {
                continue;
            }
            if extras.iter().map(|(_, b)| dbbox(b)[0]).fold(f64::NEG_INFINITY, f64::max)
                - extras.iter().map(|(_, b)| dbbox(b)[0]).fold(f64::INFINITY, f64::min)
                > 0.15 * width
            {
                continue;
            }
            let soup = ctx.readonly_soup(dcontent(&blocks_snapshot[bi]));
            let suffix = format!(
                "\n{}",
                extras.iter().map(|(_, b)| dcontent(b)).collect::<Vec<_>>().join("\n")
            );
            let Some(newhtml) = append_to_last_cell(&soup, &suffix) else {
                continue;
            };
            let positions: Vec<(usize, usize)> = extras.iter().map(|(i, _)| (pi, *i)).collect();
            reset_text_groups(pages, final_pages, &positions);
            for (i, _) in &extras {
                if let Some(obj) = dblocks_mut(&mut pages[pi])[*i].as_object_mut() {
                    obj.insert("block_content".to_string(), json!(""));
                }
                if let Some(obj) = dblocks_mut(&mut final_pages[pi])[*i].as_object_mut() {
                    obj.insert("block_content".to_string(), json!(""));
                }
            }
            let max_bottom = extras
                .iter()
                .map(|(_, b)| dbbox(b)[3])
                .fold(f64::NEG_INFINITY, f64::max);
            if let Some(obj) = dblocks_mut(&mut pages[pi])[bi].as_object_mut() {
                obj.insert("block_content".to_string(), json!(newhtml));
                let cur = obj
                    .get("block_bbox")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let mut nb: Vec<Value> = cur;
                while nb.len() < 4 {
                    nb.push(json!(0));
                }
                let old_y2 = nb[3].as_f64().unwrap_or(0.0);
                nb[3] = json!(old_y2.max(max_bottom));
                obj.insert("block_bbox".to_string(), Value::Array(nb));
                obj.insert("table_rebuild".to_string(), json!(true));
            }
            logs.push(json!({
                "kind": "captioned_table_tail_recovered",
                "page": pi + 1,
                "blocks": extras.len(),
            }));
        } else {
            let mut ordered: Vec<&(usize, Value)> = extras.iter().collect();
            ordered.sort_by(|a, b| {
                let key = |ib: &(usize, Value)| {
                    (
                        (dbbox(&ib.1)[1] / page_h.max(1.0) * 200.0).round_ties_even() as i64,
                        dbbox(&ib.1)[0].to_bits(),
                        ib.0,
                    )
                };
                let (ka, kb) = (key(a), key(b));
                ka.0.cmp(&kb.0)
                    .then(dbbox(&a.1)[0].partial_cmp(&dbbox(&b.1)[0]).unwrap_or(std::cmp::Ordering::Equal))
                    .then(a.0.cmp(&b.0))
            });
            let mut rows: Vec<Vec<String>> = Vec::new();
            let mut key = String::new();
            let mut parts: Vec<String> = Vec::new();
            let mut broke = false;
            for ib in &ordered {
                let b = &ib.1;
                if dbbox(b)[0] < left + 0.18 * width {
                    if dcontent(b).chars().count() > 70 {
                        broke = true;
                        break;
                    }
                    if !parts.is_empty() {
                        rows.push(vec![key.clone(), parts.join("\n")]);
                        parts.clear();
                    }
                    key = dcontent(b).to_string();
                } else {
                    parts.push(dcontent(b).to_string());
                }
            }
            if broke {
                continue;
            }
            if !parts.is_empty() {
                rows.push(vec![key.clone(), parts.join("\n")]);
            }
            let mut all_rows = vec![nt.rows[0].clone()];
            all_rows.extend(rows.clone());
            let newhtml = html_rows(&all_rows);
            let bi = extras[0].0;
            let positions: Vec<(usize, usize)> = extras.iter().map(|(i, _)| (pi, *i)).collect();
            reset_text_groups(pages, final_pages, &positions);
            let min_y = extras.iter().map(|(_, b)| dbbox(b)[1]).fold(f64::INFINITY, f64::min);
            let max_y = extras.iter().map(|(_, b)| dbbox(b)[3]).fold(f64::NEG_INFINITY, f64::max);
            if let Some(obj) = dblocks_mut(&mut pages[pi])[bi].as_object_mut() {
                obj.insert(
                    "block_bbox".to_string(),
                    json!([left, min_y, right, max_y]),
                );
            }
            let own_id = dblocks(&final_pages[pi])[bi]
                .get("global_block_id")
                .cloned()
                .unwrap_or(Value::Null);
            if let Some(obj) = dblocks_mut(&mut final_pages[pi])[bi].as_object_mut() {
                obj.insert("global_group_id".to_string(), own_id);
                obj.insert("block_label".to_string(), json!("table"));
                obj.insert("block_content".to_string(), json!(newhtml.clone()));
            }
            logs.push(json!({
                "kind": "captioned_prose_table_recovered",
                "page": pi + 1,
                "rows": rows.len(),
                "blocks": extras.len(),
            }));
            for (i, _) in &extras {
                if *i == bi {
                    continue;
                }
                if let Some(obj) = dblocks_mut(&mut pages[pi])[*i].as_object_mut() {
                    obj.insert("block_content".to_string(), json!(""));
                }
                if let Some(obj) = dblocks_mut(&mut final_pages[pi])[*i].as_object_mut() {
                    obj.insert("block_content".to_string(), json!(""));
                }
            }
            if let Some(obj) = dblocks_mut(&mut pages[pi])[bi].as_object_mut() {
                obj.insert("block_content".to_string(), json!(newhtml));
                obj.insert("block_label".to_string(), json!("table"));
                obj.insert("table_rebuild".to_string(), json!(true));
            }
        }
    }
    logs
}
