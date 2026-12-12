use std::collections::HashMap;

use dockit_ocr::pipeline::docpost::features::{self, GrayImage, Measurements};
use serde_json::Value;

fn main() {
    let dump_dir = std::env::args().nth(1).expect("dump dir");
    let pages: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(format!("{dump_dir}/pages.json")).unwrap(),
    )
    .unwrap();
    let images: Vec<GrayImage> = (0..pages.len())
        .map(|i| {
            let img = image::open(format!("{dump_dir}/page_{i}.png")).unwrap();
            GrayImage::from_dynamic(&img)
        })
        .collect();
    let gray = |pi: usize| images.get(pi).cloned();
    let mut measurements = Measurements::default();
    let heading = features::heading_features(&pages, &gray, Some(&mut measurements));
    let mut text_features: HashMap<String, Value> = HashMap::new();
    let mut label_features: HashMap<String, Value> = HashMap::new();
    features::line_features(
        &pages,
        &gray,
        &mut text_features,
        &mut label_features,
        Some(&measurements),
    )
    .unwrap();
    let mut keys: Vec<&String> = heading.keys().collect();
    keys.sort();
    for k in &keys {
        println!("H {k} {}", serde_json::to_string(&heading[*k]).unwrap());
    }
    for (name, map) in [("T", &text_features), ("L", &label_features)] {
        let mut keys: Vec<&String> = map.keys().collect();
        keys.sort();
        for k in &keys {
            let v = &map[*k];
            let slim = serde_json::json!({
                "font": v.get("font"),
                "lines": v.get("lines"),
                "first_left": v.get("first_left"),
                "first_right": v.get("first_right"),
                "last_left": v.get("last_left"),
                "last_right": v.get("last_right"),
                "median_left": v.get("median_left"),
                "median_right": v.get("median_right"),
                "extent": v.get("extent"),
                "crop_width": v.get("crop_width"),
                "crop_height": v.get("crop_height"),
                "rotated": v.get("rotated"),
            });
            println!("{name} {k} {}", serde_json::to_string(&slim).unwrap());
        }
    }
}
