use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::edge_gate;
use super::layout_text;
use super::paragraph_lines::glyph;
use super::text_features::{block_of, dblocks_mut, dlabel, obj_mut, visual_f64, Node};
use super::text_graph::end_search;
use super::textutil::py_trim;
use super::Ctx;

static RE_BULLET_X: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[•●]\s*").unwrap());
static RE_DASH_Y: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[-–]\s+[A-Z]").unwrap());
static RE_END_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r##"[。！？.!?][”’"）)]*$"##).unwrap());
static RE_UPPER_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\u{4e00}-\u{9fff}A-Z]").unwrap());

pub fn apply(
    ctx: &Ctx,
    pages: &mut [Value],
    nodes: &[Node],
    visible: &[(usize, usize, String)],
    fixed: &[(usize, usize)],
    mode: &str,
) -> (Vec<(usize, usize)>, Vec<Value>) {
    let mut logs: Vec<Value> = Vec::new();
    let mut out: HashMap<usize, usize> = fixed.iter().copied().collect();
    let mut inc: HashMap<usize, usize> = fixed.iter().map(|(i, j)| (*j, *i)).collect();
    let mut edges: Vec<(usize, usize)> = fixed.to_vec();
    if matches!(mode, "nested" | "both") {
        for w in nodes.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            let (i, j) = (a.id, b.id);
            let x = py_trim(&a.text).to_string();
            let y = py_trim(&b.text).to_string();
            if out.contains_key(&i)
                || inc.contains_key(&j)
                || b.page != a.page + 1
                || !a.last
                || !b.first
            {
                continue;
            }
            if edge_gate::protected(pages, a, b)
                || !RE_BULLET_X.is_match(&x).unwrap_or(false)
                || !RE_DASH_Y.is_match(&y).unwrap_or(false)
                || end_search(&layout_text::ending(&x))
            {
                continue;
            }
            if visible[a.vindex + 1..b.vindex].iter().any(|(_, _, l)| {
                !matches!(
                    l.as_str(),
                    "image" | "chart" | "figure_title" | "vision_footnote" | "table"
                )
            }) {
                continue;
            }
            let af = visual_f64(&a.visual, "font", 0.0);
            let bf = visual_f64(&b.visual, "font", 0.0);
            if af == 0.0
                || bf == 0.0
                || !(0.8..1.25).contains(&(af / bf))
                || (a.bbox[0] - b.bbox[0]).abs() > 0.06
            {
                continue;
            }
            edges.push((i, j));
            out.insert(i, j);
            inc.insert(j, i);
            logs.push(json!({
                "kind": "nested_bullet_continuation",
                "from": [a.page + 1, a.index],
                "to": [b.page + 1, b.index],
            }));
        }
    }
    if matches!(mode, "prefix" | "both") {
        let mut inserted: HashMap<usize, Vec<usize>> = HashMap::new();
        for (j, i) in inc.clone() {
            let (a, b) = (&nodes[i], &nodes[j]);
            if out.contains_key(&j) {
                continue;
            }
            if edge_gate::protected(pages, a, b)
                || !matches!(dlabel(block_of(pages, b)), "text" | "abstract")
            {
                continue;
            }
            let s = &b.text;
            let vv = &b.visual;
            let font = visual_f64(vv, "font", 0.0);
            let width = visual_f64(vv, "crop_width", 0.0) / font.max(1.0);
            let ll: Vec<String> = s
                .lines()
                .map(|l| py_trim(l).to_string())
                .filter(|l| !l.is_empty())
                .collect();
            if ll.len() != 2 || font == 0.0 || width < 8.0 {
                continue;
            }
            let cross = b.page == a.page + 1
                || (b.page == a.page
                    && b.bbox[0] > a.bbox[0] + 0.15
                    && b.bbox[1] < a.bbox[3] - 0.1);
            if !cross
                || !RE_END_PUNCT.is_match(&ll[0]).unwrap_or(false)
                || !RE_UPPER_START.is_match(&ll[1]).unwrap_or(false)
            {
                continue;
            }
            let n1: f64 = ll[0].chars().map(glyph).sum();
            let n2: f64 = ll[1].chars().map(glyph).sum();
            if !(0.5 * width < n1 && n1 < 1.3 * width)
                || n2 < 2.2 * width
                || visual_f64(vv, "lines", 0.0) < 4.0
            {
                continue;
            }
            let mut tail = block_of(pages, b).clone();
            let ident = format!("continued-paragraph-tail-{}-{}", b.page, b.index);
            if let Some(obj) = tail.as_object_mut() {
                obj.insert("block_content".to_string(), json!(ll[1].clone()));
                obj.insert("global_block_id".to_string(), json!(ident.clone()));
                obj.insert("global_group_id".to_string(), json!(ident));
            }
            let mut cur = b.index;
            loop {
                let extra = inserted
                    .get(&b.page)
                    .map(|v| v.iter().filter(|&&p| p <= cur).count())
                    .unwrap_or(0);
                if cur == b.index + extra {
                    break;
                }
                cur = b.index + extra;
            }
            obj_mut(&mut dblocks_mut(&mut pages[b.page])[cur])
                .insert("block_content".to_string(), json!(ll[0].clone()));
            dblocks_mut(&mut pages[b.page]).insert(cur + 1, tail);
            inserted.entry(b.page).or_default().push(cur + 1);
            logs.push(json!({
                "kind": "semantic_continuation_prefix",
                "page": b.page + 1,
                "index": b.index,
                "prefix_chars": ll[0].chars().count(),
                "tail_chars": ll[1].chars().count(),
            }));
        }
    }
    let _ = ctx;
    (edges, logs)
}
