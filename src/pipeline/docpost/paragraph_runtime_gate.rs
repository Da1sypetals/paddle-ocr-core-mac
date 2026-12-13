use serde_json::{json, Value};

use super::enumeration_features;
use super::paragraph_runtime_features;
use super::text_features::Node;
use super::Ctx;

pub fn filter_links(
    ctx: &Ctx,
    nodes: &[Node],
    pages: &[Value],
    links: &[(usize, usize)],
) -> (Vec<(usize, usize)>, Vec<Value>) {
    if links.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let cfg = &ctx.config;
    let dir = ctx.family_path("paragraph-runtime");
    let path = dir.join(format!("fold-{}.safetensors", ctx.fold_for(&dir)));
    let pkg = ctx
        .load_model(&path)
        .unwrap_or_else(|e| panic!("paragraph-runtime package load failed: {e}"));
    let model = pkg
        .models
        .get("model")
        .unwrap_or_else(|| panic!("paragraph-runtime package has no model key"));
    let base = paragraph_runtime_features::extract(nodes, pages, links);
    let rows: Vec<Vec<f32>> = base
        .iter()
        .zip(links.iter())
        .map(|(x, &(i, j))| {
            let (a, b) = (&nodes[i], &nodes[j]);
            let mut row = x.clone();
            row.extend(enumeration_features::features(&a.text, &b.text));
            row.push(if a.page == b.page { 1.0 } else { 0.0 });
            row
        })
        .collect();
    let probs = model.predict_proba_f32(&rows);
    let mut kept: Vec<(usize, usize)> = Vec::new();
    let mut logs: Vec<Value> = Vec::new();
    for (idx, &(i, j)) in links.iter().enumerate() {
        let (a, b) = (&nodes[i], &nodes[j]);
        let p = probs[idx][1];
        let threshold = if a.page == b.page {
            cfg.paragraph_same_page_threshold
        } else {
            cfg.paragraph_cross_page_threshold
        };
        if p < threshold {
            logs.push(json!({
                "kind": "current_fragment_pair_veto",
                "from": [a.page + 1, a.index],
                "to": [b.page + 1, b.index],
                "p_join": p,
                "threshold": threshold,
            }));
        } else {
            kept.push((i, j));
        }
    }
    (kept, logs)
}
