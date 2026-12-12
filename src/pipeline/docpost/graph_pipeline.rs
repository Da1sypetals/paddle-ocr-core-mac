use serde_json::{Map, Value};

use super::Ctx;

pub fn graph(
    ctx: &Ctx,
    pre: &mut [Value],
    final_pages: &mut [Value],
    visual: &mut Map<String, Value>,
) -> (
    Vec<Value>,
    Vec<super::text_features::Node>,
    Vec<(usize, usize, String)>,
    Vec<(usize, usize)>,
) {
    let mut logs: Vec<Value> = Vec::new();
    logs.extend(super::figure_flow::prepare(ctx, pre, final_pages, "captions"));
    logs.extend(super::figure_flow::prepare(ctx, pre, final_pages, "labels"));
    logs.extend(super::semantic_regions::apply(ctx, pre, final_pages, "scripts"));
    logs.extend(super::running_text::apply(pre, final_pages));
    logs.extend(super::inventory_text::apply(ctx, pre, final_pages));
    logs.extend(super::isolated_notes::apply(pre, final_pages, visual));
    logs.extend(super::clean_repetition::apply(pre, final_pages));
    logs.extend(super::transcript_lines::apply(pre, final_pages, visual));
    logs.extend(super::quoted_regions::apply(pre, final_pages));
    logs.extend(super::catalogue_regions::apply(ctx, pre, final_pages));
    logs.extend(super::regions_text::lexical(ctx, pre, final_pages));
    logs.extend(super::regions_text::navigation(ctx, pre, final_pages));
    logs.extend(super::code_recovery::apply(ctx, pre, final_pages, "comments"));
    let (ll, nodes, visible, fixed0) =
        super::layout_text::apply(ctx, pre, final_pages, visual);
    logs.extend(ll);
    let mut fixed = fixed0;
    let (extra, el) =
        super::structural_text::apply(ctx, &nodes, &visible, final_pages, &fixed, "structure");
    fixed.extend(extra);
    logs.extend(el);
    let (more, ml) =
        super::geometric_links::apply(ctx, &nodes, &visible, final_pages, &fixed, "corridor");
    fixed.extend(more);
    logs.extend(ml);
    let (more, ml) =
        super::geometric_links::longgap(ctx, &nodes, &visible, final_pages, &fixed);
    fixed.extend(more);
    logs.extend(ml);
    let (combined, ml) =
        super::quote_paths::apply(ctx, &nodes, &visible, final_pages, &fixed, "both");
    fixed = combined;
    logs.extend(ml);
    (logs, nodes, visible, fixed)
}
