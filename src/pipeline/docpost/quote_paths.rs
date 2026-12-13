use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::charcount;
use super::layout_text;
use super::text_features::{block_of, dlabel, visual_f64, visual_truthy, Node};
use super::text_graph::is_text;
use super::Ctx;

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

fn cjkf(s: &str) -> bool {
    charcount::cjk(s) as f64 > s.chars().count() as f64 * 0.35
}

fn normal(pages: &[Value], n: &Node) -> bool {
    matches!(dlabel(block_of(pages, n)), "text" | "abstract")
        && !super::text_features::block_truthy(block_of(pages, n), "_code_region")
        && !super::text_features::block_truthy(block_of(pages, n), "_text_region")
        && !super::text_features::block_truthy(block_of(pages, n), "_isolated_note")
        && !visual_truthy(&n.visual, "rotated")
}

pub fn apply(
    ctx: &Ctx,
    nodes: &[Node],
    visible: &[(usize, usize, String)],
    pages: &[Value],
    fixed: &[(usize, usize)],
    mode: &str,
) -> (Vec<(usize, usize)>, Vec<Value>) {
    let guarded = ctx.config.quote_paths_guarded;
    let mut logs: Vec<Value> = Vec::new();
    let mut out: HashMap<usize, usize> = fixed.iter().copied().collect();
    let mut inc: HashMap<usize, usize> = fixed.iter().map(|(i, j)| (*j, *i)).collect();
    let mut extra: Vec<(usize, usize)> = Vec::new();
    let body: Vec<&Node> = nodes
        .iter()
        .filter(|n| {
            n.text.chars().count() > 100
                && n.bbox[2] - n.bbox[0] > 0.55
                && cjkf(&n.text)
                && visual_f64(&n.visual, "lines", 0.0) >= 3.0
        })
        .collect();
    let conventional = body.len() > 20
        && body
            .iter()
            .filter(|n| visual_f64(&n.visual, "first_left", 0.0) > 1.5)
            .count() as f64
            > body.len() as f64 * 0.3;
    if conventional && matches!(mode, "track" | "both") {
        for i in 0..nodes.len() {
            let a = &nodes[i];
            if !normal(pages, a)
                || !(layout_text::ending(&a.text).ends_with(':')
                    || layout_text::ending(&a.text).ends_with('：'))
                || !cjkf(&a.text)
                || a.text.chars().count() < 20
            {
                continue;
            }
            let (ax, _ay, ar, _ab) = (a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]);
            let af = visual_f64(&a.visual, "font", 0.0);
            for j in (i + 2)..(i + 20).min(nodes.len()) {
                let b = &nodes[j];
                let (bx, _by, br, _bb) = (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]);
                if b.page as i64 - a.page as i64 > 1 {
                    break;
                }
                let mut effective_ax = ax;
                if guarded
                    && visual_f64(&a.visual, "lines", 0.0) == 1.0
                    && (0.03..0.07).contains(&(ax - bx))
                    && br - bx > 0.55
                {
                    effective_ax = bx;
                }
                if !normal(pages, b) || (effective_ax - bx).abs() > 0.012 {
                    continue;
                }
                if visual_f64(&b.visual, "first_left", 9.0) > 1.1 {
                    break;
                }
                let bf = visual_f64(&b.visual, "font", 0.0);
                if af == 0.0 || bf == 0.0 || !(0.9..1.12).contains(&(af / bf)) {
                    break;
                }
                let mid = &nodes[i + 1..j];
                if guarded
                    && mid.iter().any(|n| {
                        layout_text::new_item(ctx, &n.text)
                            || n.text.trim_end().ends_with(':')
                            || n.text.trim_end().ends_with('：')
                            || (n.text.chars().filter(|c| *c == '+').count()
                                + n.text.chars().filter(|c| *c == '=').count())
                                > (2.0f64).max(n.text.chars().count() as f64 * 0.03) as usize
                    })
                {
                    break;
                }
                if !mid.iter().all(|n| {
                    normal(pages, n)
                        && n.bbox[0] > effective_ax + 0.032
                        && n.bbox[2] < ar.max(br) + 0.018
                }) {
                    break;
                }
                if visual_f64(&mid[0].visual, "first_left", 9.0) > 1.2 {
                    break;
                }
                if visible[a.vindex + 1..b.vindex]
                    .iter()
                    .any(|(_, _, l)| !is_text(l) && !FLOAT.contains(&l.as_str()))
                {
                    break;
                }
                let (ii, jj) = (a.id, b.id);
                if !out.contains_key(&ii)
                    && !inc.contains_key(&jj)
                    && !fixed
                        .iter()
                        .chain(extra.iter())
                        .any(|&(k, l)| (ii < k && k < jj && jj < l) || (k < ii && ii < l && l < jj))
                {
                    extra.push((ii, jj));
                    out.insert(ii, jj);
                    inc.insert(jj, ii);
                    logs.push(json!({
                        "kind": "typographic_narrative_resume",
                        "from": [a.page + 1, a.index],
                        "to": [b.page + 1, b.index],
                    }));
                }
                break;
            }
        }
    }
    if matches!(mode, "colon" | "both") {
        for w in nodes.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            if !normal(pages, a)
                || !normal(pages, b)
                || b.page != a.page + 1
                || !a.last
                || !b.first
            {
                continue;
            }
            let x = layout_text::ending(&a.text);
            let y = &b.text;
            let (av, bv) = (&a.visual, &b.visual);
            if !(x.ends_with(':') || x.ends_with('：')) || !cjkf(&x) || !cjkf(y) {
                continue;
            }
            if !RE_QUOTE_INTRO.is_match(&x).unwrap_or(false) {
                continue;
            }
            if visible[a.vindex + 1..b.vindex]
                .iter()
                .any(|(_, _, l)| !FLOAT.contains(&l.as_str()))
            {
                continue;
            }
            if (a.bbox[2] - b.bbox[2]).abs() > 0.05 || (a.bbox[0] - b.bbox[0]).abs() > 0.08 {
                continue;
            }
            let af = visual_f64(av, "font", 0.0);
            let bf = visual_f64(bv, "font", 0.0);
            if af != 0.0
                && bf != 0.0
                && (0.8..1.25).contains(&(af / bf))
                && !layout_text::new_item(ctx, y)
            {
                let (ii, jj) = (a.id, b.id);
                if !out.contains_key(&ii)
                    && !inc.contains_key(&jj)
                    && !fixed
                        .iter()
                        .chain(extra.iter())
                        .any(|&(k, l)| (ii < k && k < jj && jj < l) || (k < ii && ii < l && l < jj))
                {
                    extra.push((ii, jj));
                    out.insert(ii, jj);
                    inc.insert(jj, ii);
                    logs.push(json!({
                        "kind": "cross_page_direct_speech",
                        "from": [a.page + 1, a.index],
                        "to": [b.page + 1, b.index],
                    }));
                }
            }
        }
    }
    let mut result = fixed.to_vec();
    result.extend(extra);
    (result, logs)
}
