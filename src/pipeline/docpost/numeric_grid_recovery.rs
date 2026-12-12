use std::rc::Rc;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::fast_html::{Child, Soup};
use super::table_graph::{fragments, norm, Frag};
use super::Ctx;

static RE_NUMBER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[+−-]?(?:\d+(?:[.,]\d+)?|\.\d+)%?$").unwrap());

pub fn is_number(s: &str) -> bool {
    RE_NUMBER.is_match(s).unwrap_or(false)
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

fn expand_pair(ctx: &Ctx, a: &Frag, b: &Frag) -> Option<String> {
    let (ta, tb) = (&a.tab, &b.tab);
    let (ra, rb) = (&ta.rows, &tb.rows);
    if !(2 <= ra.len() && ra.len() == rb.len() && ra.len() <= 5 && ta.ncols == 2 && (5..=40).contains(&tb.ncols)) {
        return None;
    }
    if ra.iter().zip(rb.iter()).any(|(x, y)| x.len() != 2 || y.len() != tb.ncols) {
        return None;
    }
    if ra.iter().zip(rb.iter()).any(|(x, y)| {
        x[0].is_empty() || norm(&x[0]) != norm(&y[0]) || is_number(&x[0])
    }) {
        return None;
    }
    let values: Vec<Vec<String>> = ra
        .iter()
        .map(|x| x[1].split_whitespace().map(|s| s.to_string()).collect())
        .collect();
    if values.iter().any(|v| {
        v.len() != tb.ncols - 1 || v.iter().any(|s| !is_number(s))
    }) {
        return None;
    }
    if rb.iter().any(|row| row[1..].iter().any(|s| !is_number(s.trim()))) {
        return None;
    }
    let soup = ctx.readonly_soup(&a.html);
    let mut root = clone_soup(&soup);
    // 在克隆树上按行序替换第二格为多个数值格。
    fn rebuild(node: &mut Soup, values: &[Vec<String>], row_idx: &mut usize) -> bool {
        if node.name == "tr" && *row_idx >= values.len() {
            return true;
        }
        if node.name == "tr" {
            let cell_positions: Vec<usize> = node
                .children
                .iter()
                .enumerate()
                .filter(|(_, c)| matches!(c, Child::Elem(e) if e.name == "td" || e.name == "th"))
                .map(|(i, _)| i)
                .collect();
            if cell_positions.len() != 2 {
                return false;
            }
            for &ci in &cell_positions {
                if let Child::Elem(cell) = &node.children[ci] {
                    if cell.get("colspan").is_some() || cell.get("rowspan").is_some() {
                        return false;
                    }
                }
            }
            let second = cell_positions[1];
            node.children.remove(second);
            for v in &values[*row_idx] {
                node.children.push(Child::Elem(Rc::new(Soup::with_parts(
                    "td",
                    Vec::new(),
                    vec![Child::Text(v.clone())],
                ))));
            }
            *row_idx += 1;
            return true;
        }
        for child in node.children.iter_mut() {
            if let Child::Elem(e) = child {
                let e_mut = Rc::get_mut(e).expect("克隆树节点应可变");
                if !rebuild(e_mut, values, row_idx) {
                    return false;
                }
            }
        }
        true
    }
    let mut row_idx = 0usize;
    if !rebuild(&mut root, &values, &mut row_idx) {
        return None;
    }
    Some(root.to_html())
}

pub fn apply(ctx: &Ctx, pages: &mut [Value], final_pages: &[Value]) -> Vec<Value> {
    let fs = fragments(ctx, pages, Some(final_pages));
    let mut events: Vec<Value> = Vec::new();
    for w in fs.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if !(a.page + 1 == b.page && a.rank + 1 == a.tables_on_page && b.rank == 0) {
            continue;
        }
        if !a.body_after.is_empty() || !b.body_before.is_empty() {
            continue;
        }
        let (aa, bb) = (a.bbox, b.bbox);
        let wa = aa[2] - aa[0];
        let wb = bb[2] - bb[0];
        if (wa - wb).abs() / wa.max(wb) > 0.08 || (aa[0] - bb[0]).abs() > 0.04 {
            continue;
        }
        if aa[3] < a.doc_bottom - 0.08 || bb[1] > b.doc_top + 0.08 {
            continue;
        }
        for (src, neighbor) in [(a, b), (b, a)] {
            if let Some(recovered) = expand_pair(ctx, src, neighbor) {
                let (pi, bi) = (src.page, src.index);
                if let Some(obj) = pages[pi]
                    .get_mut("parsing_res_list")
                    .and_then(|v| v.as_array_mut())
                    .and_then(|arr| arr.get_mut(bi))
                    .and_then(|x| x.as_object_mut())
                {
                    obj.insert("block_content".to_string(), json!(recovered));
                    obj.insert("table_rebuild".to_string(), json!(true));
                }
                events.push(json!({
                    "kind": "numeric_columns_recovered",
                    "page": pi + 1,
                    "block": bi,
                    "columns": neighbor.tab.ncols,
                }));
            }
        }
    }
    events
}
