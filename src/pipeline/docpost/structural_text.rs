use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::layout_text;
use super::text_features::{block_of, dblocks, dcontent, dlabel, dbbox, visual_f64, Node};
use super::text_graph::{end_search, is_text, TEXT_LABELS};
use super::textutil::py_trim;
use super::Ctx;

static RE_WS_DIGITS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+|\d+").unwrap());
static RE_BIB_TAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:\d{1,2}mo|8vo|4to|folio)\.?$").unwrap());
static RE_TILDE_X: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[~～—－]").unwrap());
static RE_LOWER_CONT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z,;，；）)]").unwrap());
static RE_TAIL_PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[-,，；;]$").unwrap());
static RE_LETTER_OPT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*([a-h])[.)]\s+").unwrap());
static RE_QUOTE_Y: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[~～]").unwrap());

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

fn natural(ctx: &Ctx, pages: &[Value], a: &Node, b: &Node) -> bool {
    let x = layout_text::ending(&a.text);
    let y = py_trim(&b.text).to_string();
    !x.is_empty()
        && !y.is_empty()
        && !layout_text::reference_end(ctx, &x)
        && !flag(pages, b, "_explicit_paragraph_start")
        && !RE_TILDE_X.is_match(&x).unwrap_or(false)
        && !RE_BIB_TAIL.is_match(&x).unwrap_or(false)
        && !layout_text::new_item(ctx, &y)
        && !x.ends_with(':')
        && !x.ends_with('：')
        && (!end_search(&x) || RE_LOWER_CONT.is_match(&y).unwrap_or(false))
}

pub fn apply(
    ctx: &Ctx,
    nodes: &[Node],
    visible: &[(usize, usize, String)],
    pages: &[Value],
    fixed: &[(usize, usize)],
    mode: &str,
) -> (Vec<(usize, usize)>, Vec<Value>) {
    let wide_paren = ctx.config.wide_parenthesis;
    let mut proposals: Vec<(i64, usize, usize, String)> = Vec::new();
    let mut logs: Vec<Value> = Vec::new();
    let mut out: HashSet<usize> = fixed.iter().map(|(i, _)| *i).collect();
    let mut inc: HashSet<usize> = fixed.iter().map(|(_, j)| *j).collect();
    let add = |proposals: &mut Vec<(i64, usize, usize, String)>,
               out: &HashSet<usize>,
               inc: &HashSet<usize>,
               a: &Node,
               b: &Node,
               why: &str,
               weight: i64| {
        if a.id < b.id && !out.contains(&a.id) && !inc.contains(&b.id) {
            proposals.push((weight, a.id, b.id, why.to_string()));
        }
    };
    let mut repeat: HashMap<String, usize> = HashMap::new();
    for p in pages {
        let ph = p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        for b in dblocks(p) {
            if matches!(dlabel(b), "paragraph_title" | "doc_title")
                && dbbox(b)[1] / ph < 0.16
            {
                let k = RE_WS_DIGITS.replace_all(dcontent(b), "").into_owned();
                *repeat.entry(k).or_insert(0) += 1;
            }
        }
    }
    let barriers = |a: &Node, b: &Node| -> Vec<String> {
        let mut hard = Vec::new();
        for (pi, bi, lab) in &visible[a.vindex + 1..b.vindex] {
            if lab == "paragraph_title" || lab == "doc_title" {
                let p = &pages[*pi];
                let ph = p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let b0 = &dblocks(p)[*bi];
                let y = dbbox(b0)[1] / ph;
                let k = RE_WS_DIGITS.replace_all(dcontent(b0), "").into_owned();
                if y < 0.16 && repeat.get(&k).copied().unwrap_or(0) >= 3 {
                    continue;
                }
                hard.push(lab.clone());
            } else if !FLOAT.contains(&lab.as_str()) {
                hard.push(lab.clone());
            }
        }
        hard
    };
    for w in nodes.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if flag(pages, b, "_explicit_paragraph_start") {
            continue;
        }
        if a.transcript
            || flag(pages, a, "_code_region")
            || flag(pages, b, "_code_region")
            || flag(pages, a, "_text_region")
            || flag(pages, b, "_text_region")
        {
            continue;
        }
        let gap = b.page as i64 - a.page as i64;
        let (ax, _ay, ar, ab) = (a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]);
        let (bx, by0, br, _bb) = (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]);
        let x = layout_text::ending(&a.text);
        let y = py_trim(&b.text).to_string();
        if super::text_features::visual_truthy(&a.visual, "rotated")
            || super::text_features::visual_truthy(&b.visual, "rotated")
            || !barriers(a, b).is_empty()
        {
            continue;
        }
        let font = visual_f64(&a.visual, "font", 0.0);
        let fontb = visual_f64(&b.visual, "font", 0.0);
        let similar = font != 0.0 && fontb != 0.0 && (0.75..1.33).contains(&(font / fontb));
        let flush = visual_f64(&b.visual, "first_left", 9.0) < 1.2;
        let filled = visual_f64(&a.visual, "last_right", 9.0) < 1.5;
        let aligned = (ar - br).abs() < 0.1
            && ((ax - bx).abs() < 0.09
                || ar.min(br) - ax.max(bx) > 0.65 * (ar - ax).max(br - bx));
        let column = gap == 0 && bx > ax + 0.15 && by0 < ab - 0.12;
        if matches!(mode, "geometry" | "structure" | "all") {
            if gap == 0 && ((aligned && by0 > ab - 0.015) || column) && natural(ctx, pages, a, b) {
                let mid = &visible[a.vindex + 1..b.vindex];
                if !mid.is_empty()
                    && mid.iter().all(|(_, _, l)| FLOAT.contains(&l.as_str()))
                    && flush
                {
                    add(&mut proposals, &out, &inc, a, b, "floating_obstacle", 7);
                } else if mid.is_empty()
                    && similar
                    && flush
                    && filled
                    && (column || by0 - ab < 0.04)
                {
                    add(&mut proposals, &out, &inc, a, b, "flush_fragment", 5);
                }
            }
            if (0..=4).contains(&gap) && gap > 0 && a.last && b.first {
                if gap > 1 && natural(ctx, pages, a, b) && RE_TAIL_PUNCT.is_match(&x).unwrap_or(false) {
                    add(&mut proposals, &out, &inc, a, b, "skip_illustration_pages", 7);
                }
                if gap == 1
                    && !layout_text::reference_end(ctx, &x)
                    && filled
                    && flush
                    && similar
                    && x.chars().count() > 30
                    && y.chars().count() > 20
                    && !layout_text::new_item(ctx, &y)
                    && !x.ends_with(':')
                    && !x.ends_with('：')
                {
                    if br - bx > 0.22
                        && (visual_f64(&b.visual, "lines", 0.0) >= 2.0
                            || ((br - bx) - (ar - ax)).abs() < 0.05)
                    {
                        add(&mut proposals, &out, &inc, a, b, "page_filled_line", 6);
                    }
                }
                if gap == 1 && natural(ctx, pages, a, b) {
                    add(&mut proposals, &out, &inc, a, b, "running_heading_bridge", 5);
                }
                if gap == 1
                    && x.chars().filter(|&c| c == '(' || c == '（').count()
                        > x.chars().filter(|&c| c == ')' || c == '）').count()
                    && (y.chars().take(100).collect::<String>().contains(')')
                        || y.chars().rev().take(10).collect::<String>().contains(')')
                        || (wide_paren
                            && (format!(
                                "{}{}",
                                y.chars().take(100).collect::<String>(),
                                y.chars().rev().take(10).collect::<String>()
                            )
                            .contains('）'))))
                {
                    add(&mut proposals, &out, &inc, a, b, "open_parenthesis", 6);
                }
            }
        }
        if matches!(mode, "structure" | "all") {
            let ma = RE_LETTER_OPT.captures(&x).ok().flatten();
            let mb = RE_LETTER_OPT.captures(&y).ok().flatten();
            if let (Some(ma), Some(mb)) = (ma, mb) {
                let ga = ma.get(1).unwrap().as_str();
                let gb = mb.get(1).unwrap().as_str();
                if ga.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
                    && gb.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
                    && (gb.chars().next().unwrap() as i32)
                        == (ga.chars().next().unwrap() as i32) + 1
                    && x.chars().count() < 160
                    && y.chars().count() < 160
                    && gap <= 1
                    && (gap != 0 || (ax - bx).abs() < 0.06)
                {
                    add(&mut proposals, &out, &inc, a, b, "lettered_options", 7);
                }
            }
            if gap <= 1
                && RE_QUOTE_Y.is_match(&y).unwrap_or(false)
                && y.chars().count() < 180
                && x.chars().count() > 40
                && !RE_QUOTE_Y.is_match(&x).unwrap_or(false)
                && (gap != 0 || by0 - ab < 0.04)
            {
                add(&mut proposals, &out, &inc, a, b, "quote_attribution", 7);
            }
        }
    }
    if matches!(mode, "tracks" | "all") {
        for i in 0..nodes.len() {
            let a = &nodes[i];
            if a.transcript {
                continue;
            }
            for j in (i + 2)..(i + 10).min(nodes.len()) {
                let b = &nodes[j];
                let gap = b.page as i64 - a.page as i64;
                let (ax, _ay, ar, ab) = (a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]);
                let (bx, by0, br, _bb) = (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]);
                if gap > 1 {
                    break;
                }
                if gap == 0 && by0 < ab {
                    continue;
                }
                if (ax - bx).abs() > 0.035 || (ar - br).abs() > 0.055 {
                    continue;
                }
                let mid = &nodes[i + 1..j];
                if !mid.iter().all(|c| {
                    c.bbox[0] > ax.max(bx) + 0.018
                        && c.bbox[2] < ar.max(br) + 0.015
                        && c.bbox[2] - c.bbox[0] < (ar - ax) * 0.97
                }) {
                    continue;
                }
                if visible[a.vindex + 1..b.vindex]
                    .iter()
                    .any(|(_, _, l)| !is_text(l) && !FLOAT.contains(&l.as_str()))
                {
                    continue;
                }
                if a.text.chars().count() < 65 || b.text.chars().count() < 40 {
                    continue;
                }
                add(&mut proposals, &out, &inc, a, b, "narrative_around_quote", 8);
                break;
            }
        }
    }
    proposals.sort_by(|x, y| y.0.cmp(&x.0).then((x.2 - x.1).cmp(&(y.2 - y.1))));
    let mut selected: Vec<(usize, usize)> = Vec::new();
    for (_w, i, j, why) in &proposals {
        if out.contains(i) || inc.contains(j) {
            continue;
        }
        let crosses = fixed
            .iter()
            .chain(selected.iter())
            .any(|&(k, l)| (*i < k && k < *j && *j < l) || (k < *i && *i < l && l < *j));
        if crosses {
            continue;
        }
        out.insert(*i);
        inc.insert(*j);
        selected.push((*i, *j));
        logs.push(json!({
            "kind": why,
            "from": [nodes[*i].page + 1, nodes[*i].index],
            "to": [nodes[*j].page + 1, nodes[*j].index],
        }));
    }
    let _ = TEXT_LABELS;
    (selected, logs)
}
