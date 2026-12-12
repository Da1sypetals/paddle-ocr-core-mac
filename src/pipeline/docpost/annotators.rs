use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::textutil::{median_or, py_trim};

fn dlabel(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
fn dcontent(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}
fn dbbox(b: &Value) -> [i64; 4] {
    match b.get("block_bbox").and_then(|v| v.as_array()) {
        Some(a) => [0, 1, 2, 3].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0) as i64),
        None => [0; 4],
    }
}
fn dblocks(page: &Value) -> Vec<Value> {
    page.get("parsing_res_list")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default()
}
fn dblocks_mut(page: &mut Value) -> &mut Vec<Value> {
    match page.get_mut("parsing_res_list") {
        Some(v) => v.as_array_mut().unwrap(),
        None => panic!("parsing_res_list missing"),
    }
}
fn set_flag(block: &mut Value, key: &str) {
    if let Some(obj) = block.as_object_mut() {
        obj.insert(key.to_string(), Value::Bool(true));
    }
}

pub fn annotate_identity(raw_pages: &[Value], pre: &mut [Value], final_pages: &mut [Value]) {
    let mut source: HashMap<(usize, [i64; 4]), Value> = HashMap::new();
    for (pi, p) in raw_pages.iter().enumerate() {
        for b in dblocks(p) {
            source.insert((pi, dbbox(&b)), b);
        }
    }
    for pi in 0..final_pages.len() {
        for bi in 0..dblocks(&final_pages[pi]).len() {
            let fbbox = dbbox(&dblocks(&final_pages[pi])[bi]);
            let Some(original) = source.get(&(pi, fbbox)) else {
                continue;
            };
            let s = py_trim(dcontent(original));
            let target_label = dlabel(&dblocks(&final_pages[pi])[bi]).to_string();
            if matches!(dlabel(original), "doc_title" | "paragraph_title")
                && target_label == "text"
                && s.chars().count() <= 80
                && s.ends_with([':', '：'])
            {
                set_flag(&mut dblocks_mut(&mut final_pages[pi])[bi], "_standalone_source_label");
                set_flag(&mut dblocks_mut(&mut pre[pi])[bi], "_standalone_source_label");
            }
        }
    }
}

static RE_TERMINAL_END: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[。.!?！？][”’\"']?$"#).unwrap());

pub fn annotate_integrity(raw_pages: &[Value], pre: &mut [Value], final_pages: &mut [Value]) {
    let mut raw: HashMap<(usize, [i64; 4]), Value> = HashMap::new();
    for (pi, p) in raw_pages.iter().enumerate() {
        for b in dblocks(p) {
            raw.insert((pi, dbbox(&b)), b);
        }
    }
    let mut reference: HashMap<usize, Vec<[i64; 4]>> = HashMap::new();
    for (pi, p) in raw_pages.iter().enumerate() {
        let w = p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        reference.insert(
            pi,
            dblocks(p)
                .iter()
                .filter(|b| {
                    dlabel(b) == "text"
                        && dcontent(b).chars().count() >= 100
                        && (dbbox(b)[2] - dbbox(b)[0]) as f64 > 0.25 * w
                })
                .map(|b| dbbox(b))
                .collect(),
        );
    }
    for pi in 0..final_pages.len() {
        let w = raw_pages[pi]
            .get("width")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        for bi in 0..dblocks(&final_pages[pi]).len() {
            let fbbox = dbbox(&dblocks(&final_pages[pi])[bi]);
            let Some(source) = raw.get(&(pi, fbbox)).cloned() else {
                continue;
            };
            if dlabel(&dblocks(&final_pages[pi])[bi]) != "text" {
                continue;
            }
            let s = py_trim(dcontent(&source)).to_string();
            let box_ = dbbox(&source);
            if matches!(dlabel(&source), "doc_title" | "paragraph_title")
                && s.chars().count() <= 160
                && !RE_TERMINAL_END.is_match(&s).unwrap_or(false)
            {
                set_flag(&mut dblocks_mut(&mut final_pages[pi])[bi], "_standalone_demoted_heading");
                set_flag(&mut dblocks_mut(&mut pre[pi])[bi], "_standalone_demoted_heading");
            }
            let widths: Vec<f64> = reference[&pi]
                .iter()
                .filter(|q| ((q[0] - box_[0]) as f64).abs() < 0.06 * w)
                .map(|q| (q[2] - q[0]) as f64)
                .collect();
            if !widths.is_empty() {
                let ratio = (box_[2] - box_[0]) as f64 / median_or(&widths, 1.0).max(1.0);
                let v = json!(ratio);
                if let Some(obj) = dblocks_mut(&mut final_pages[pi])[bi].as_object_mut() {
                    obj.insert("_source_column_fraction".to_string(), v.clone());
                }
                if let Some(obj) = dblocks_mut(&mut pre[pi])[bi].as_object_mut() {
                    obj.insert("_source_column_fraction".to_string(), v);
                }
            }
        }
    }
}

static RE_ENUM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(?:\d+[.、．)]\s*|[（(]\d+[）)]\s*|[【\[]\d+[】\]]\s*|\d{1,4}\s+\S)").unwrap()
});
static RE_MONTH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d")
        .unwrap()
});
static RE_DOT_LEADER_LINES: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.{3,}|…{2,}").unwrap());
static RE_EXERCISE_MATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\(?:frac|xlongequal|xrightarrow|rightarrow|sqrt)|\$[^\n]*[=+^_][^\n]*\$")
        .unwrap()
});

fn describe(text: &str) -> (bool, bool) {
    let lines: Vec<&str> = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    let enumerated = lines
        .iter()
        .filter(|s| RE_ENUM.is_match(s).unwrap_or(false) || RE_MONTH.is_match(s).unwrap_or(false))
        .count();
    let dot_leaders = lines
        .iter()
        .filter(|s| RE_DOT_LEADER_LINES.is_match(s).unwrap_or(false))
        .count();
    let listlike = lines.len() >= 3 && (enumerated >= 2 || dot_leaders >= 2);
    let exercise = enumerated >= 2 && RE_EXERCISE_MATH.is_match(text).unwrap_or(false);
    (listlike, exercise)
}

pub fn annotate_source_text_structure(
    raw_pages: &[Value],
    pre: &mut [Value],
    final_pages: &mut [Value],
) {
    let mut flags: HashMap<(usize, [i64; 4]), (bool, bool)> = HashMap::new();
    for (pi, p) in raw_pages.iter().enumerate() {
        for b in dblocks(p) {
            if matches!(dlabel(&b), "text" | "abstract" | "reference_content" | "content") {
                flags.insert((pi, dbbox(&b)), describe(dcontent(&b)));
            }
        }
    }
    for pi in 0..pre.len().min(final_pages.len()) {
        let pre_boxes: Vec<[i64; 4]> = dblocks(&pre[pi]).iter().map(|b| dbbox(b)).collect();
        for (bi, &bb) in pre_boxes.iter().enumerate() {
            if let Some(&(list, exercise)) = flags.get(&(pi, bb)) {
                for page in [&mut pre[pi], &mut final_pages[pi]] {
                    let block = &mut dblocks_mut(page)[bi];
                    if let Some(obj) = block.as_object_mut() {
                        obj.insert("_source_list_column".to_string(), json!(list));
                        obj.insert("_source_exercise_lines".to_string(), json!(exercise));
                        obj.insert("_preserve_source_lines".to_string(), json!(exercise));
                    }
                }
            }
        }
    }
}
