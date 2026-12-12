use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::fast_html::{Child, Soup};
use super::structural_links::{clean, is_header, sim};
use super::table_graph::{norm, Frag};
use super::Ctx;

static RE_NUMS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+(?:\.\d+)?").unwrap());
static RE_CONT_TAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\s*[（(]\s*(?:cont(?:inued)?\.?|续|續)\s*[）)]\s*$").unwrap());
static RE_TERMINAL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.!?。！？;；:]\s*$").unwrap());

#[derive(Clone)]
enum Node {
    Elem {
        name: String,
        attrs: Vec<(String, String)>,
        children: Vec<Node>,
    },
    Text(String),
}

fn soup_to_node(s: &Soup) -> Node {
    let mut children = Vec::new();
    for ch in &s.children {
        match ch {
            Child::Text(t) => children.push(Node::Text(t.clone())),
            Child::Elem(e) => children.push(soup_to_node(e)),
        }
    }
    Node::Elem {
        name: s.name.clone(),
        attrs: s.attrs.clone(),
        children,
    }
}

fn node_to_soup(n: &Node) -> Soup {
    match n {
        Node::Text(_) => Soup::new(""),
        Node::Elem {
            name,
            attrs,
            children,
        } => Soup::with_parts(
            name,
            attrs.clone(),
            children
                .iter()
                .map(|c| match c {
                    Node::Text(t) => Child::Text(t.clone()),
                    Node::Elem { .. } => Child::Elem(std::rc::Rc::new(node_to_soup(c))),
                })
                .collect(),
        ),
    }
}

fn collect_strings<'a>(n: &'a Node, strip: bool, out: &mut Vec<&'a str>) {
    if let Node::Elem { children, .. } = n {
        for c in children {
            match c {
                Node::Text(t) => {
                    if strip {
                        let t2 = t.trim();
                        if !t2.is_empty() {
                            out.push(t2);
                        }
                    } else {
                        out.push(t.as_str());
                    }
                }
                Node::Elem { .. } => collect_strings(c, strip, out),
            }
        }
    }
}

fn text_content(n: &Node, sep: &str, strip: bool) -> String {
    let mut parts: Vec<&str> = Vec::new();
    collect_strings(n, strip, &mut parts);
    parts.join(sep)
}

fn tr_paths(n: &Node, path: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if let Node::Elem { name, children, .. } = n {
        if name == "tr" {
            out.push(path.clone());
        }
        for (i, c) in children.iter().enumerate() {
            path.push(i);
            tr_paths(c, path, out);
            path.pop();
        }
    }
}

fn all_tr_paths(root: &Node) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    tr_paths(root, &mut Vec::new(), &mut out);
    out
}

fn node_at_mut<'a>(root: &'a mut Node, path: &[usize]) -> &'a mut Node {
    let mut cur = root;
    for &idx in path {
        match cur {
            Node::Elem { children, .. } => {
                cur = &mut children[idx];
            }
            Node::Text(_) => unreachable!(),
        }
    }
    cur
}

fn node_at<'a>(root: &'a Node, path: &[usize]) -> &'a Node {
    let mut cur = root;
    for &idx in path {
        match cur {
            Node::Elem { children, .. } => {
                cur = &children[idx];
            }
            Node::Text(_) => unreachable!(),
        }
    }
    cur
}

fn cell_child_indices(tr: &Node) -> Vec<usize> {
    if let Node::Elem { children, .. } = tr {
        children
            .iter()
            .enumerate()
            .filter(|(_, c)| matches!(c, Node::Elem { name, .. } if name == "td" || name == "th"))
            .map(|(i, _)| i)
            .collect()
    } else {
        Vec::new()
    }
}

fn aligned_header(a: &[String], b: &[String]) -> bool {
    let aa: Vec<&String> = a.iter().filter(|s| !clean(s).is_empty()).collect();
    let bb: Vec<&String> = b.iter().filter(|s| !clean(s).is_empty()).collect();
    let aa_owned: Vec<String> = aa.iter().map(|s| (*s).clone()).collect();
    let bb_owned: Vec<String> = bb.iter().map(|s| (*s).clone()).collect();
    if aa.len().min(bb.len()) < 2 || !is_header(&aa_owned) || !is_header(&bb_owned) {
        return false;
    }
    let nums = |v: &[&String]| -> Vec<Vec<String>> {
        v.iter()
            .map(|s| {
                RE_NUMS
                    .find_iter(s)
                    .filter_map(|m| m.ok())
                    .map(|m| m.as_str().to_string())
                    .collect()
            })
            .collect()
    };
    if nums(&aa) != nums(&bb) {
        return false;
    }
    let (n, m) = (aa.len(), bb.len());
    let mut dp = vec![vec![0.0f64; m + 1]; n + 1];
    for i in 0..n {
        for j in 0..m {
            let s = sim(aa[i], bb[j]);
            dp[i + 1][j + 1] = dp[i][j + 1]
                .max(dp[i + 1][j])
                .max(dp[i][j] + if s > 0.65 { s } else { 0.0 });
        }
    }
    dp[n][m] / (n.max(m) as f64) > if n == m && n >= 4 { 0.92 } else { 0.955 }
}

fn duplicate_column(root: &mut Node, other: &Node) -> bool {
    let paths = all_tr_paths(root);
    let other_paths = all_tr_paths(other);
    if paths.len() < 6 || other_paths.is_empty() {
        return false;
    }
    let row_text_at = |r: &Node, p: &[usize]| -> Vec<String> {
        let tr = node_at(r, p);
        cell_child_indices(tr)
            .iter()
            .map(|&ci| {
                if let Node::Elem { children, .. } = tr {
                    text_content(&children[ci], "", false)
                } else {
                    String::new()
                }
            })
            .collect()
    };
    let cc_cells: Vec<usize> = {
        let tr = node_at(root, &paths[0]);
        cell_child_indices(tr)
    };
    let nn_cells: Vec<String> = {
        let tr = node_at(other, &other_paths[0]);
        cell_child_indices(tr)
            .iter()
            .map(|&ci| {
                if let Node::Elem { children, .. } = tr {
                    text_content(&children[ci], " ", true)
                } else {
                    String::new()
                }
            })
            .collect()
    };
    let n = cc_cells.len();
    if n != nn_cells.len() + 1 {
        return false;
    }
    for path in &paths {
        let tr = node_at(root, path);
        let cells = cell_child_indices(tr);
        if cells.len() != n {
            return false;
        }
        for &ci in &cells {
            if let Node::Elem { attrs, .. } = &tr {
                let _ = attrs;
            }
            if let Node::Elem { children, .. } = tr {
                if let Node::Elem { attrs, name, .. } = &children[ci] {
                    let _ = name;
                    for key in ["rowspan", "colspan"] {
                        let v = attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
                        let iv: i64 = v.and_then(|s| s.trim().parse().ok()).unwrap_or(1);
                        // python int(c.get(key, 1))：缺失时 1；非整数抛错（此处按 1 容错，与 int 异常路径不等价，但生成 HTML 均为合法整数）
                        if v.is_some() && iv != 1 {
                            return false;
                        }
                    }
                }
            }
        }
    }
    for i in 0..n.saturating_sub(1) {
        let vals: Vec<(String, String)> = paths
            .iter()
            .map(|p| {
                let texts = row_text_at(root, p);
                (norm(&texts[i]), norm(&texts[i + 1]))
            })
            .collect();
        if vals.is_empty() || vals[0].0.is_empty() || vals[0].0 != vals[0].1 {
            continue;
        }
        let distinct: std::collections::HashSet<&str> = vals[1..]
            .iter()
            .map(|(a, _)| a.as_str())
            .filter(|a| !a.is_empty())
            .collect();
        if distinct.len() < 3
            || (vals.iter().filter(|(a, b)| a == b).count() as f64) < 0.98 * vals.len() as f64
        {
            continue;
        }
        let head: Vec<String> = {
            let tr = node_at(root, &paths[0]);
            cell_child_indices(tr)
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i + 1)
                .map(|(_, &ci)| {
                    if let Node::Elem { children, .. } = tr {
                        text_content(&children[ci], " ", true)
                    } else {
                        String::new()
                    }
                })
                .collect()
        };
        if !aligned_header(&head, &nn_cells) {
            continue;
        }
        for path in paths.iter() {
            let p = path.clone();
            let cells = cell_child_indices(node_at(root, &p));
            let tr = node_at_mut(root, &p);
            if let Node::Elem { children, .. } = tr {
                children.remove(cells[i + 1]);
            }
        }
        return true;
    }
    false
}
pub fn repair(ctx: &Ctx, chain: &[&Frag]) -> (Vec<String>, Vec<Value>) {
    let orig_htmls: Vec<String> = chain.iter().map(|f| f.html.clone()).collect();
    if chain.len() < 2 {
        return (orig_htmls, Vec::new());
    }
    let mut soups: Vec<Node> = chain
        .iter()
        .map(|f| soup_to_node(&ctx.readonly_soup(&f.html)))
        .collect();
    let mut events: Vec<Value> = Vec::new();
    for i in 0..soups.len() {
        for j in [i.wrapping_sub(1), i + 1] {
            if j < soups.len() && j != i {
                let (dup, other_clone) = {
                    let other = soup_to_node(&node_to_soup(&soups[j]));
                    (other.clone(), other)
                };
                let _ = dup;
                if duplicate_column(&mut soups[i], &other_clone) {
                    events.push(json!({
                        "kind": "duplicated_column_removed",
                        "page": chain[i].page + 1,
                    }));
                    break;
                }
            }
        }
    }
    for i in 1..soups.len() {
        let prev_paths = all_tr_paths(&soups[i - 1]);
        let curr_paths = all_tr_paths(&soups[i]);
        if prev_paths.is_empty() || curr_paths.is_empty() {
            continue;
        }
        let first_path = all_tr_paths(&soups[0])[0].clone();
        let ha: Vec<String> = {
            let tr = node_at(&soups[0], &first_path);
            cell_child_indices(tr)
                .iter()
                .map(|&ci| {
                    if let Node::Elem { children, .. } = tr {
                        text_content(&children[ci], " ", true)
                    } else {
                        String::new()
                    }
                })
                .collect()
        };
        let hb: Vec<String> = {
            let tr = node_at(&soups[i], &curr_paths[0]);
            cell_child_indices(tr)
                .iter()
                .map(|&ci| {
                    if let Node::Elem { children, .. } = tr {
                        text_content(&children[ci], " ", true)
                    } else {
                        String::new()
                    }
                })
                .collect()
        };
        let mut skip = 0usize;
        if ha.iter().map(|s| norm(s)).collect::<Vec<_>>()
            == hb.iter().map(|s| norm(s)).collect::<Vec<_>>()
        {
            skip = 1;
        } else if aligned_header(&ha, &hb) {
            let p0 = curr_paths[0].clone();
            let parent_path = p0[..p0.len() - 1].to_vec();
            let last_idx = *p0.last().unwrap();
            if let Node::Elem { children, .. } = node_at_mut(&mut soups[i], &parent_path) {
                children.remove(last_idx);
            }
            events.push(json!({
                "kind": "aligned_repeated_header_removed",
                "page": chain[i].page + 1,
            }));
        }
        let curr_paths2 = all_tr_paths(&soups[i]);
        if curr_paths2.len() <= skip {
            continue;
        }
        let prev_path = prev_paths[prev_paths.len() - 1].clone();
        let curr_row_path = curr_paths2[skip].clone();
        let a_texts: Vec<String> = {
            let tr = node_at(&soups[i - 1], &prev_path);
            cell_child_indices(tr)
                .iter()
                .map(|&ci| {
                    if let Node::Elem { children, .. } = tr {
                        text_content(&children[ci], " ", true)
                    } else {
                        String::new()
                    }
                })
                .collect()
        };
        let b_texts: Vec<String> = {
            let tr = node_at(&soups[i], &curr_row_path);
            cell_child_indices(tr)
                .iter()
                .map(|&ci| {
                    if let Node::Elem { children, .. } = tr {
                        text_content(&children[ci], " ", true)
                    } else {
                        String::new()
                    }
                })
                .collect()
        };
        if a_texts.len() != 2 || b_texts.len() != 2 {
            continue;
        }
        let has_span = {
            let mut found = false;
            for (root, path) in [
                (&soups[i - 1] as &Node, &prev_path),
                (&soups[i] as &Node, &curr_row_path),
            ] {
                let tr = node_at(root, path);
                if let Node::Elem { children, .. } = tr {
                    for &ci in &cell_child_indices(tr) {
                        if let Node::Elem { attrs, .. } = &children[ci] {
                            if attrs
                                .iter()
                                .any(|(k, v)| (k == "rowspan" || k == "colspan") && !v.is_empty())
                            {
                                found = true;
                            }
                        }
                    }
                }
            }
            found
        };
        if has_span {
            continue;
        }
        if a_texts[0].is_empty() || a_texts[1].chars().count() < 50 || b_texts[1].chars().count() < 30 {
            continue;
        }
        let explicit = if let Ok(Some(caps)) = RE_CONT_TAIL.captures(&b_texts[0]) {
            let m = caps.get(0).unwrap();
            clean(&b_texts[0][..m.start()]) == clean(&a_texts[0])
        } else {
            false
        };
        let incomplete = b_texts[0].is_empty()
            && b_texts[1].starts_with(|c: char| c.is_ascii_lowercase())
            && !RE_TERMINAL.is_match(&a_texts[1]).unwrap_or(false);
        if !explicit && !incomplete {
            continue;
        }
        // 把 curr 行第二格的子节点移动到 prev 行第二格，并删除 curr 行。
        {
            let tr_b = node_at(&soups[i], &curr_row_path);
            let b_cell_idx = cell_child_indices(tr_b)[1];
            let mut b_children: Vec<Node> = Vec::new();
            if let Node::Elem { children, .. } = tr_b {
                if let Node::Elem { children: cc, .. } = &children[b_cell_idx] {
                    b_children = cc.clone();
                }
            }
            let a_cell_idx = cell_child_indices(node_at(&soups[i - 1], &prev_path))[1];
            let tr_a = node_at_mut(&mut soups[i - 1], &prev_path);
            if let Node::Elem { children, .. } = tr_a {
                if let Node::Elem { children: cc, .. } = &mut children[a_cell_idx] {
                    cc.push(Node::Text(" ".to_string()));
                    cc.extend(b_children);
                }
            }
        }
        {
            let parent_path = curr_row_path[..curr_row_path.len() - 1].to_vec();
            let last_idx = *curr_row_path.last().unwrap();
            if let Node::Elem { children, .. } = node_at_mut(&mut soups[i], &parent_path) {
                children.remove(last_idx);
            }
        }
        events.push(json!({
            "kind": "split_row_rejoined",
            "pages": [chain[i - 1].page + 1, chain[i].page + 1],
            "explicit_continuation": explicit,
        }));
    }
    if events.is_empty() {
        return (orig_htmls, Vec::new());
    }
    let revised = soups.iter().map(|s| node_to_soup(s).to_html()).collect();
    (revised, events)
}
