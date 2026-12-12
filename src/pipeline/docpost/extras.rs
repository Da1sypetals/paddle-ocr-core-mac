use serde_json::{json, Map, Value};

use super::Ctx;

pub fn apply(ctx: &Ctx, raw_pages: &[Value], final_pages: &mut [Value]) -> Map<String, Value> {
    let cfg = &ctx.config;
    let mut events = Map::new();
    events.insert(
        "graphic_components".to_string(),
        Value::Array(super::graphic_component_apply::apply(ctx, raw_pages, final_pages)),
    );
    if cfg.figure_marginal_if_none {
        events.insert(
            "marginal_figures".to_string(),
            Value::Array(super::marginal_figures::apply(final_pages)),
        );
    }
    if cfg.formula_number_after {
        events.insert(
            "formula_numbers".to_string(),
            Value::Array(super::formula_numbers_after::apply(final_pages)),
        );
    }
    if let Some(mode) = &cfg.margin_text {
        events.insert(
            "margin_text".to_string(),
            Value::Array(super::marginal_text::apply(final_pages, mode)),
        );
    }
    if cfg.bilingual_titles {
        events.insert(
            "bilingual_titles".to_string(),
            Value::Array(super::bilingual_titles::apply(final_pages)),
        );
    }
    if cfg.cover_report_titles {
        events.insert(
            "cover_report_titles".to_string(),
            Value::Array(super::cover_report_titles::apply(final_pages)),
        );
    }
    events
}

pub fn markdown_repairs(text: &str, ctx: &Ctx, apply_markup: bool) -> (String, Map<String, Value>) {
    let cfg = &ctx.config;
    let mut events = Map::new();
    let mut text = text.to_string();
    if apply_markup {
        text = super::markup_repair::apply(&text);
    }
    if cfg.option_split {
        let (t, count) = super::option_split::apply(&text);
        text = t;
        if count > 0 {
            events.insert(
                "option_split".to_string(),
                json!([{"kind": "options_split", "count": count}]),
            );
        }
    }
    if cfg.formula_single_line_env {
        let (t, count) = super::formula_wrappers::apply(&text);
        text = t;
        if count > 0 {
            events.insert(
                "formula_wrappers".to_string(),
                json!([{"kind": "single_line_env_unwrapped", "count": count}]),
            );
        }
    }
    if cfg.formula_repair {
        let (t, count) = super::formula_repair::apply(&text);
        text = t;
        if count > 0 {
            events.insert(
                "formula_repair".to_string(),
                json!([{"kind": "display_formula_repaired", "count": count}]),
            );
        }
    }
    if cfg.figure_noise {
        let (t, count) = super::figure_noise::apply(&text);
        text = t;
        if count > 0 {
            events.insert(
                "figure_noise".to_string(),
                json!([{"kind": "image_noise_removed", "count": count}]),
            );
        }
    }
    (text, events)
}
