use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::edge_gate;
use super::text_features::{visual_f64, Node};
use super::textutil::py_trim;
use super::Ctx;

static RE_START: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:The|This|These|Those|A|An|In|For|However|Moreover|Although|When|According|Each|Another)\s")
        .unwrap()
});
static RE_END_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r##"[.!?][)\]"']*$"##).unwrap());
static RE_LOWER_Y: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z]").unwrap());

pub fn apply(
    ctx: &Ctx,
    nodes: &[Node],
    visible: &[(usize, usize, String)],
    fixed: &[(usize, usize)],
    pages: &[Value],
) -> (Vec<(usize, usize)>, Vec<Value>) {
    let cfg = &ctx.config;
    let mut kept: Vec<(usize, usize)> = Vec::new();
    let mut logs: Vec<Value> = Vec::new();
    for &(i, j) in fixed {
        let (a, b) = (&nodes[i], &nodes[j]);
        let x = py_trim(&a.text).to_string();
        let y = py_trim(&b.text).to_string();
        let gap = b.page as i64 - a.page as i64;
        let mid = &visible[a.vindex + 1..b.vindex];
        let mid_floats = mid.iter().all(|(_, _, l)| {
            matches!(l.as_str(), "image" | "chart" | "figure_title" | "vision_footnote")
        });
        let mid_floats_wide = mid.iter().all(|(_, _, l)| {
            matches!(
                l.as_str(),
                "image"
                    | "chart"
                    | "figure_title"
                    | "vision_footnote"
                    | "table"
                    | "display_formula"
                    | "formula_number"
            )
        });
        let mut cut = !edge_gate::protected(pages, a, b)
            && gap == 0
            && x.chars().count() > 70
            && y.chars().count() > 80
            && x.ends_with(')')
            && x.chars().filter(|&c| c == '(').count() == x.chars().filter(|&c| c == ')').count()
            && RE_START.is_match(&y).unwrap_or(false)
            && b.bbox[1] - a.bbox[3] > 0.06
            && !mid.is_empty()
            && mid_floats
            && x.chars().filter(|c| c.is_ascii_alphabetic()).count() as f64
                > x.chars().count() as f64 * 0.5;
        let af = visual_f64(&a.visual, "font", 0.0);
        let bf = visual_f64(&b.visual, "font", 0.0);
        let fontcut = cfg.font_barrier
            && !edge_gate::protected(pages, a, b)
            && gap == 0
            && af != 0.0
            && bf != 0.0
            && af.min(bf) / af.max(bf) < 0.65
            && visual_f64(&a.visual, "lines", 0.0) >= 1.0
            && visual_f64(&b.visual, "lines", 0.0) >= 3.0
            && RE_END_PUNCT.is_match(&x).unwrap_or(false)
            && RE_LOWER_Y.is_match(&y).unwrap_or(false)
            && b.bbox[1] - a.bbox[3] > 0.05
            && !mid.is_empty()
            && mid_floats_wide;
        let indentcut = cfg.indent_barrier
            && !edge_gate::protected(pages, a, b)
            && gap == 0
            && RE_END_PUNCT.is_match(&x).unwrap_or(false)
            && RE_LOWER_Y.is_match(&y).unwrap_or(false)
            && visual_f64(&b.visual, "first_left", 0.0) > 1.8
            && visual_f64(&b.visual, "lines", 0.0) >= 3.0
            && b.bbox[1] - a.bbox[3] > 0.04
            && !mid.is_empty()
            && mid_floats_wide;
        cut = cut || fontcut || indentcut;
        if cut {
            logs.push(json!({
                "kind": "closed_parenthetical_paragraph",
                "from": [a.page + 1, a.index],
                "to": [b.page + 1, b.index],
            }));
        } else {
            kept.push((i, j));
        }
    }
    (kept, logs)
}
