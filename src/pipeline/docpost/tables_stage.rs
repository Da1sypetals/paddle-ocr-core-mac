use anyhow::Context;
use serde_json::Value;

use super::{Ctx};

pub fn apply(ctx: &Ctx, prepared: &mut [Value], final_pages: &mut [Value]) -> anyhow::Result<Vec<Value>> {
    let mut logs: Vec<Value> = Vec::new();
    logs.extend(super::text_table_recovery::apply(ctx, prepared, final_pages));
    logs.extend(super::table_text_columns::apply(ctx, prepared, final_pages));
    logs.extend(super::numeric_grid_recovery::apply(ctx, prepared, final_pages));
    logs.extend(super::hierarchical_sections::apply(ctx, prepared, final_pages));
    logs.extend(super::record_panels::apply(ctx, prepared, final_pages));
    let dir = ctx.family_path("tables");
    let fold = ctx.fold_for(&dir);
    let pkg = ctx.load_model(&dir.join(format!("fold-{fold}.safetensors")))?;
    let feature_version = pkg
        .extras
        .get("feature_version")
        .and_then(|v| v.as_i64())
        .unwrap_or(1);
    ctx.table_features_v2.set(feature_version == 2);
    let model = pkg
        .models
        .get("model")
        .context("tables package 缺少 model")?;
    logs.extend(super::table_graph::apply(ctx, prepared, final_pages, model));
    logs.extend(super::table_graph::split_questionnaires(ctx, final_pages));
    logs.extend(super::course_tables::apply(prepared, final_pages));
    Ok(logs)
}
