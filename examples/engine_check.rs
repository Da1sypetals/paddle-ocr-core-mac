use std::path::PathBuf;

use dockit_ocr::pipeline::docpost::features::GrayImage;
use dockit_ocr::pipeline::docpost::{
    annotators, extras, math_boundaries, postprocess, renderer, tables_stage, text_stage, Ctx,
};
use serde_json::{json, Value};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dump_dir = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    let name = args.get(3).cloned().unwrap_or_else(|| "doc".to_string());
    let text = std::fs::read_to_string(dump_dir.join("pages.json")).unwrap();
    let mut pages: Vec<Value> = serde_json::from_str(&text).unwrap();
    for p in pages.iter_mut() {
        if let Some(obj) = p.as_object_mut() {
            obj.entry("model_settings")
                .or_insert_with(|| json!({}));
        }
    }
    let grays: Vec<Option<GrayImage>> = (0..pages.len())
        .map(|i| {
            let path = dump_dir.join(format!("page_{i}.png"));
            image::open(&path).ok().map(|img| {
                let rgb = img.to_rgb8();
                GrayImage::from_rgb8(&rgb)
            })
        })
        .collect();
    let gray_fn = |pi: usize| -> Option<GrayImage> { grays.get(pi).cloned().flatten() };
    let mut measurements = dockit_ocr::pipeline::docpost::features::Measurements {
        lines: std::collections::HashMap::new(),
    };
    let features_map =
        dockit_ocr::pipeline::docpost::features::heading_features(&pages, &gray_fn, Some(&mut measurements));
    let mut features_obj = serde_json::Map::new();
    for (k, v) in features_map {
        features_obj.insert(k, v);
    }
    let visual = json!({ "features": features_obj });

    let ctx = Ctx::new(PathBuf::from("../checkpoints/doc_postprocess_models"));
    let mut raw_pages = pages.clone();
    let source_events = math_boundaries::apply(&mut raw_pages);
    *ctx.raw_pages.borrow_mut() = Some(Value::Array(raw_pages.clone()));
    *ctx.input_pages.borrow_mut() = Some((name.clone(), Value::Array(raw_pages.clone())));

    let mut heading_pages = raw_pages.clone();
    let (mut prepared, mut final_pages, log) =
        postprocess::process_in_memory(&ctx, &name, &mut heading_pages, &visual);
    annotators::annotate_identity(&raw_pages, &mut prepared, &mut final_pages);
    annotators::annotate_integrity(&raw_pages, &mut prepared, &mut final_pages);
    annotators::annotate_source_text_structure(&raw_pages, &mut prepared, &mut final_pages);
    let headings_final = final_pages.clone();
    let tables_log = tables_stage::apply(&ctx, &mut prepared, &mut final_pages).unwrap();
    let mut text_features: std::collections::HashMap<String, Value> =
        std::collections::HashMap::new();
    let mut label_features: std::collections::HashMap<String, Value> =
        std::collections::HashMap::new();
    dockit_ocr::pipeline::docpost::features::line_features(
        &prepared,
        &gray_fn,
        &mut text_features,
        &mut label_features,
        Some(&measurements),
    )
    .unwrap();
    let mut visual_map = serde_json::Map::new();
    for (k, v) in text_features {
        visual_map.insert(k, v);
    }
    let mut labels_map = serde_json::Map::new();
    for (k, v) in label_features {
        labels_map.insert(k, v);
    }
    let (text_log, gate_events, identity_events) =
        text_stage::process(&ctx, &mut prepared, &mut final_pages, &mut visual_map, &mut labels_map);
    let extras_events = extras::apply(&ctx, &raw_pages, &mut final_pages);
    let rendered = renderer::render(&final_pages);
    let (markdown, repair_events) = extras::markdown_repairs(&rendered, &ctx, true);

    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(
        out_dir.join("prepared.json"),
        serde_json::to_string_pretty(&Value::Array(prepared)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("final_pages.json"),
        serde_json::to_string_pretty(&Value::Array(headings_final)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("headings_log.json"),
        serde_json::to_string_pretty(&Value::Array(log)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("source_events.json"),
        serde_json::to_string_pretty(&Value::Array(source_events)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("final_tables.json"),
        serde_json::to_string_pretty(&Value::Array(final_pages.clone())).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("tables_log.json"),
        serde_json::to_string_pretty(&Value::Array(tables_log)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("final_text.json"),
        serde_json::to_string_pretty(&Value::Array(final_pages.clone())).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("text_log.json"),
        serde_json::to_string_pretty(&Value::Array(text_log)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("gate_events.json"),
        serde_json::to_string_pretty(&Value::Array(gate_events)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("identity_events.json"),
        serde_json::to_string_pretty(&Value::Array(identity_events)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("final_extras.json"),
        serde_json::to_string_pretty(&Value::Array(final_pages.clone())).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("extras_events.json"),
        serde_json::to_string_pretty(&Value::Object(extras_events)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        out_dir.join("repair_events.json"),
        serde_json::to_string_pretty(&Value::Object(repair_events)).unwrap(),
    )
    .unwrap();
    std::fs::write(out_dir.join("markdown.md"), &markdown).unwrap();
    println!("engine_check done");
}
