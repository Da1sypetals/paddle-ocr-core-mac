use serde_json::{json, Value};

use super::paragraph_pair_features;
use super::text_features::{block_of, Node};

fn source_key(n: &Node, pages: &[Value]) -> String {
    block_of(pages, n)
        .get("_visual_key")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .split(":segment:")
        .next()
        .unwrap_or("")
        .split(":part:")
        .next()
        .unwrap_or("")
        .to_string()
}

fn visual10(v: &Value) -> [f32; 10] {
    let mut out = [0.0f32; 10];
    for (i, k) in [
        "font",
        "lines",
        "first_left",
        "first_right",
        "last_left",
        "last_right",
        "median_left",
        "median_right",
        "extent",
        "rotated",
    ]
    .iter()
    .enumerate()
    {
        out[i] = match v.get(*k) {
            Some(Value::Bool(b)) => if *b { 1.0 } else { 0.0 },
            Some(Value::Number(x)) => x.as_f64().unwrap_or(0.0) as f32,
            _ => 0.0,
        };
    }
    out
}

pub fn extract(
    nodes: &[Node],
    pages: &[Value],
    links: &[(usize, usize)],
) -> Vec<Vec<f32>> {
    let synthetic: Vec<Value> = {
        let widths: Vec<(f64, f64)> = pages
            .iter()
            .map(|p| {
                (
                    p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0),
                )
            })
            .collect();
        let mut by_page: Vec<Vec<Value>> = (0..pages.len()).map(|_| Vec::new()).collect();
        for n in nodes {
            let raw = n.bbox;
            let (pw, ph) = widths[n.page];
            by_page[n.page].push(json!({
                "block_label": block_of(pages, n).get("block_label").cloned().unwrap_or_else(|| json!("text")),
                "block_bbox": [raw[0] * pw, raw[1] * ph, raw[2] * pw, raw[3] * ph],
                "block_content": n.text,
            }));
        }
        by_page
            .iter()
            .enumerate()
            .map(|(i, blocks)| {
                json!({
                    "width": widths[i].0,
                    "height": widths[i].1,
                    "parsing_res_list": blocks,
                })
            })
            .collect()
    };
    let rows = paragraph_pair_features::describe(&synthetic);
    assert_eq!(rows.len(), nodes.len(), "runtime feature row count mismatch");
    links
        .iter()
        .map(|&(i, j)| {
            let (a, b) = (&nodes[i], &nodes[j]);
            let mut x = paragraph_pair_features::pair(&rows[i], &rows[j]);
            let ba = block_of(pages, a);
            let bb = block_of(pages, b);
            let same_source = {
                let (sa, sb) = (source_key(a, pages), source_key(b, pages));
                !sa.is_empty() && sa == sb
            };
            let same_source_index = a.page == b.page && a.source_index == b.source_index;
            x.extend([
                if same_source { 1.0 } else { 0.0 },
                if same_source_index { 1.0 } else { 0.0 },
                if super::text_features::block_truthy(ba, "_source_list_column") { 1.0 } else { 0.0 },
                if super::text_features::block_truthy(bb, "_source_list_column") { 1.0 } else { 0.0 },
                if super::text_features::block_truthy(ba, "_source_exercise_lines") { 1.0 } else { 0.0 },
                if super::text_features::block_truthy(bb, "_source_exercise_lines") { 1.0 } else { 0.0 },
                if super::text_features::block_truthy(bb, "_explicit_paragraph_start") { 1.0 } else { 0.0 },
                if super::text_features::block_truthy(ba, "_standalone_demoted_heading") { 1.0 } else { 0.0 },
                if super::text_features::block_truthy(bb, "_standalone_demoted_heading") { 1.0 } else { 0.0 },
            ]);
            x.extend(visual10(&a.visual));
            x.extend(visual10(&b.visual));
            x
        })
        .collect()
}
