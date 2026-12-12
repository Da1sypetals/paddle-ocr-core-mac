use std::collections::HashSet;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::charcount;
use super::layout_text;
use super::text_features::{block_of, dblocks, dcontent, dbbox, visual_f64, Node};
use super::text_graph::end_search;
use super::textutil::py_trim;
use super::Ctx;

static RE_SEMI_DIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[;；\d]$").unwrap());
static RE_PERCENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*%").unwrap());
static RE_TILDE_X: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[~～—－]").unwrap());
static RE_QUOTE_INTRO: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:曰|[说說][道過过]?|[记記载載]曰|云|奏[称稱]|[言谓謂]之?曰?)[:：]$").unwrap()
});

const FLOAT: &[&str] = &[
    "table",
    "image",
    "chart",
    "figure_title",
    "display_formula",
    "formula_number",
    "vision_footnote",
];

fn flag(pages: &[Value], n: &Node, key: &str) -> bool {
    super::text_features::block_truthy(block_of(pages, n), key)
}

fn valid(pages: &[Value], n: &Node) -> bool {
    !n.transcript
        && !flag(pages, n, "_code_region")
        && !flag(pages, n, "_text_region")
        && !super::text_features::visual_truthy(&n.visual, "rotated")
}

pub fn apply(
    ctx: &Ctx,
    nodes: &[Node],
    visible: &[(usize, usize, String)],
    pages: &[Value],
    fixed: &[(usize, usize)],
    mode: &str,
) -> (Vec<(usize, usize)>, Vec<Value>) {
    let mut out: HashSet<usize> = fixed.iter().map(|(i, _)| *i).collect();
    let mut inc: HashSet<usize> = fixed.iter().map(|(_, j)| *j).collect();
    let mut proposals: Vec<(i64, usize, usize, String)> = Vec::new();
    let mut logs: Vec<Value> = Vec::new();
    for w in nodes.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if !valid(pages, a)
            || !valid(pages, b)
            || flag(pages, b, "_explicit_paragraph_start")
        {
            continue;
        }
        let x = layout_text::ending(&a.text);
        let y = py_trim(&b.text).to_string();
        let gap = b.page as i64 - a.page as i64;
        let (ax, ay, ar, ab) = (a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]);
        let (bx, by, br, _bb) = (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]);
        let af = visual_f64(&a.visual, "font", 0.0);
        let bf = visual_f64(&b.visual, "font", 0.0);
        if gap > 1 || x.is_empty() || y.is_empty() {
            continue;
        }
        let natural = x.chars().count() > 30
            && y.chars().count() > 15
            && !matches!(
                block_of(pages, a)
                    .get("block_label")
                    .and_then(|v| v.as_str())
                    .unwrap_or(""),
                "content" | "reference_content" | "algorithm" | "code" | "code_txt"
            )
            && !RE_SEMI_DIGIT.is_match(&x).unwrap_or(false)
            && !RE_PERCENT.is_match(&x).unwrap_or(false)
            && visual_f64(&a.visual, "last_right", 9.0) < 1.7
            && !end_search(&x)
            && !x.ends_with(':')
            && !x.ends_with('：')
            && !layout_text::new_item(ctx, &y)
            && !RE_TILDE_X.is_match(&x).unwrap_or(false);
        let middle = &visible[a.vindex + 1..b.vindex];
        let clear = middle.iter().all(|(_, _, l)| FLOAT.contains(&l.as_str()));
        let similar = af != 0.0 && bf != 0.0 && (0.7..1.4).contains(&(af / bf));
        if gap == 0
            && natural
            && clear
            && similar
            && visual_f64(&b.visual, "first_left", 9.0) < 1.3
            && (-0.008..0.045).contains(&(by - ab))
        {
            let overlap = ar.min(br) - ax.max(bx);
            if overlap > 0.5 * (ar - ax).min(br - bx)
                && ((ax - bx).abs() < 0.065 || (ar - br).abs() < 0.065)
                && a.id < b.id
            {
                proposals.push((8, a.id, b.id, "figure_wrap_width_change".to_string()));
            }
        }
        if matches!(mode, "corridor" | "quote" | "track" | "combined")
            && gap == 0
            && natural
            && bx > ax + 0.15
            && by < ab - 0.10
            && similar
        {
            let mut obstruct = false;
            for (pi, bi, lab) in middle {
                if FLOAT.contains(&lab.as_str()) {
                    continue;
                }
                let q = &pages[*pi];
                let block = &dblocks(q)[*bi];
                let raw = dbbox(block);
                let qw = q.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let qh = q.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let (hx, hy, hr, hb) = (raw[0] / qw, raw[1] / qh, raw[2] / qw, raw[3] / qh);
                let after_source = (hx - ax).abs() < 0.12 && hy >= ab - 0.01;
                let before_dest = (hx - bx).abs() < 0.12 && hb <= by + 0.01;
                let _ = hr;
                if after_source || before_dest {
                    obstruct = true;
                    break;
                }
            }
            if !obstruct && a.id < b.id {
                proposals.push((7, a.id, b.id, "geometric_column_corridor".to_string()));
            }
        }
        if matches!(mode, "quote" | "combined")
            && clear
            && (x.ends_with(':') || x.ends_with('：'))
            && !layout_text::new_item(ctx, &y)
            && x.chars().count() > 10
            && y.chars().count() > 30
        {
            let cjk = charcount::cjk(&x) as f64 > x.chars().count() as f64 * 0.4;
            let quoted = RE_QUOTE_INTRO.is_match(&x).unwrap_or(false);
            if cjk
                && quoted
                && similar
                && (gap == 1 || (0.0..0.04).contains(&(by - ab)))
                && visual_f64(&b.visual, "first_left", 0.0) > 1.3
                && a.id < b.id
            {
                proposals.push((9, a.id, b.id, "indented_direct_quotation".to_string()));
            }
        }
    }
    if matches!(mode, "track" | "combined") {
        for i in 0..nodes.len() {
            let a = &nodes[i];
            if !valid(pages, a)
                || !(layout_text::ending(&a.text).ends_with(':')
                    || layout_text::ending(&a.text).ends_with('：'))
                || a.text.chars().count() < 25
            {
                continue;
            }
            let (ax, _ay, ar, _ab) = (a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]);
            for j in (i + 2)..(i + 16).min(nodes.len()) {
                let b = &nodes[j];
                let (bx, by, br, _bb) = (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]);
                if b.page as i64 - a.page as i64 > 1 {
                    break;
                }
                if visual_f64(&b.visual, "first_left", 9.0) > 1.2 {
                    continue;
                }
                if !valid(pages, b) || (ax - bx).abs() > 0.025 || (ar - br).abs() > 0.03 {
                    continue;
                }
                let mid = &nodes[i + 1..j];
                if !mid.iter().all(|n| {
                    valid(pages, n) && n.bbox[0] > ax + 0.028 && n.bbox[2] < ar + 0.015
                }) {
                    break;
                }
                if visual_f64(&mid[0].visual, "first_left", 9.0) > 1.0 {
                    break;
                }
                let vv = &visible[a.vindex + 1..b.vindex];
                if vv
                    .iter()
                    .any(|(_, _, l)| !(super::text_graph::is_text(l) || FLOAT.contains(&l.as_str())))
                {
                    break;
                }
                if layout_text::new_item(ctx, &b.text) {
                    break;
                }
                if a.id < b.id {
                    proposals.push((
                        8,
                        a.id,
                        b.id,
                        "narrative_track_across_indented_quote".to_string(),
                    ));
                }
                break;
            }
        }
    }
    proposals.retain(|(_, i, j, _)| !out.contains(i) && !inc.contains(j));
    proposals.sort_by(|x, y| y.0.cmp(&x.0).then((x.2 - x.1).cmp(&(y.2 - y.1))));
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    for (_w, i, j, why) in &proposals {
        if out.contains(i) || inc.contains(j) {
            continue;
        }
        let crosses = fixed
            .iter()
            .chain(chosen.iter())
            .any(|&(k, l)| (*i < k && k < *j && *j < l) || (k < *i && *i < l && l < *j));
        if crosses {
            continue;
        }
        out.insert(*i);
        inc.insert(*j);
        chosen.push((*i, *j));
        logs.push(json!({
            "kind": why,
            "from": [nodes[*i].page + 1, nodes[*i].index],
            "to": [nodes[*j].page + 1, nodes[*j].index],
        }));
    }
    (chosen, logs)
}

pub fn longgap(
    ctx: &Ctx,
    nodes: &[Node],
    visible: &[(usize, usize, String)],
    pages: &[Value],
    fixed: &[(usize, usize)],
) -> (Vec<(usize, usize)>, Vec<Value>) {
    let mut out: HashSet<usize> = fixed.iter().map(|(i, _)| *i).collect();
    let mut inc: HashSet<usize> = fixed.iter().map(|(_, j)| *j).collect();
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    let mut logs: Vec<Value> = Vec::new();
    for w in nodes.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let gap = b.page as i64 - a.page as i64;
        let x = layout_text::ending(&a.text);
        let y = py_trim(&b.text).to_string();
        if !(1 < gap && gap <= 12) || out.contains(&a.id) || inc.contains(&b.id) {
            continue;
        }
        if a.transcript
            || flag(pages, a, "_text_region")
            || flag(pages, b, "_text_region")
            || flag(pages, a, "_code_region")
            || flag(pages, b, "_code_region")
        {
            continue;
        }
        let mid = &visible[a.vindex + 1..b.vindex];
        if mid.is_empty() || !mid.iter().all(|(_, _, l)| FLOAT.contains(&l.as_str())) {
            continue;
        }
        if x.is_empty()
            || y.is_empty()
            || layout_text::reference_end(ctx, &x)
            || end_search(&x)
            || layout_text::new_item(ctx, &y)
            || x.ends_with(':')
            || x.ends_with('：')
        {
            continue;
        }
        if super::text_features::visual_truthy(&a.visual, "rotated")
            || super::text_features::visual_truthy(&b.visual, "rotated")
        {
            continue;
        }
        let af = visual_f64(&a.visual, "font", 0.0);
        let bf = visual_f64(&b.visual, "font", 0.0);
        if af != 0.0 && bf != 0.0 && !(0.75..1.33).contains(&(af / bf)) {
            continue;
        }
        chosen.push((a.id, b.id));
        out.insert(a.id);
        inc.insert(b.id);
        logs.push(json!({
            "kind": "long_floating_region_bridge",
            "from": [a.page + 1, a.index],
            "to": [b.page + 1, b.index],
        }));
    }
    (chosen, logs)
}
