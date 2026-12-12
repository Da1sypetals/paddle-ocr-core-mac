use serde_json::{Map, Value};

use super::text_features;
use super::text_graph::is_text;
use super::Ctx;

pub fn process(
    ctx: &Ctx,
    pre: &mut [Value],
    final_pages: &mut [Value],
    visual: &mut Map<String, Value>,
    labels: &mut Map<String, Value>,
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let cfg = &ctx.config;
    let mut logs: Vec<Value> = Vec::new();
    if cfg.early_running_markers {
        logs.extend(super::running_text::apply(pre, final_pages));
    }
    if cfg.metadata_references {
        logs.extend(super::metadata_refs::apply(pre, final_pages));
    }
    logs.extend(super::label_recovery::apply(ctx, pre, final_pages, visual, labels));
    let mut merged: Map<String, Value> = visual.clone();
    for (k, v) in labels.iter() {
        merged.insert(k.clone(), v.clone());
    }
    logs.extend(super::caption_streams::apply(ctx, pre, final_pages, &merged, "crosspage"));
    let (gl, nodes, visible, fixed) = super::graph_pipeline::graph(ctx, pre, final_pages, visual);
    logs.extend(gl);
    let (mut fixed, gl) = super::paragraph_guard::apply(ctx, &nodes, &visible, &fixed, final_pages);
    logs.extend(gl);
    if cfg.quote_closure {
        panic!("quote_closure enabled but engine/quote_closure.py is not ported");
    }
    if let Some(mode) = &cfg.tail_regions {
        let (edges, gl) = super::tail_regions::apply(ctx, final_pages, &nodes, &visible, &fixed, mode);
        fixed = edges;
        logs.extend(gl);
    }
    let (kept, gate_events) =
        super::paragraph_runtime_gate::filter_links(ctx, &nodes, final_pages, &fixed);
    let (kept, identity_events) =
        super::paragraph_identity::filter_links(final_pages, &nodes, &kept);
    text_features::merge_nodes(&nodes, &kept, final_pages);
    for page in final_pages.iter_mut() {
        for b in text_features::dblocks_mut(page).iter_mut() {
            if is_text(super::text_features::dlabel(b)) {
                let content = super::text_features::dcontent(b).to_string();
                b.as_object_mut()
                    .unwrap()
                    .insert("block_content".to_string(), serde_json::json!(super::line_breaks::render(&content)));
            }
        }
    }
    (logs, gate_events, identity_events)
}
