use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::textutil::py_trim;

static RE_ISOLATED_MATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?m)^(?P<lead>[ \t]*)(?:\$\$(?P<double>[^\n]*?)\$\$|\$(?P<single>[^\n$]+)\$|\\\((?P<paren>[^\n]*?)\\\))(?P<trail>[ \t]*)$",
    )
    .unwrap()
});
static RE_MATH_EVIDENCE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"[=<>+*/^_]|\\(?:frac|dfrac|tfrac|sum|prod|int|sqrt|lim|xlongequal|xrightarrow|rightarrow|approx|equiv|leq|geq|neq)\b",
    )
    .unwrap()
});
static RE_BLANK_BEFORE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n[ \t]*\n[ \t]*$").unwrap());
static RE_BLANK_AFTER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[ \t]*\n[ \t]*\n").unwrap());

const TEXT_LABELS: &[&str] = &["text", "abstract", "reference_content", "content", "vertical_text"];

pub fn apply(pages: &mut [Value]) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    for (pi, page) in pages.iter_mut().enumerate() {
        let Some(blocks) = page
            .get_mut("parsing_res_list")
            .and_then(|v| v.as_array_mut())
        else {
            continue;
        };
        for (bi, b) in blocks.iter_mut().enumerate() {
            let label = b
                .get("block_label")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let old = b
                .get("block_content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if !TEXT_LABELS.contains(&label.as_str())
                || old.to_lowercase().contains("<table")
                || old.contains("```")
            {
                continue;
            }
            let mut count = 0usize;
            let mut out = String::new();
            let mut last = 0usize;
            for caps in RE_ISOLATED_MATH.captures_iter(&old).flatten() {
                let m = caps.get(0).unwrap();
                let payload = ["double", "single", "paren"]
                    .iter()
                    .find_map(|name| caps.name(name).map(|mm| mm.as_str().to_string()))
                    .unwrap_or_default();
                let before = &old[..m.start()];
                let after = &old[m.end()..];
                let separate_before = py_trim(before).is_empty()
                    || RE_BLANK_BEFORE.is_match(before).unwrap_or(false);
                let separate_after = py_trim(after).is_empty()
                    || RE_BLANK_AFTER.is_match(after).unwrap_or(false);
                out.push_str(&old[last..m.start()]);
                if separate_before
                    && separate_after
                    && RE_MATH_EVIDENCE.is_match(&payload).unwrap_or(false)
                {
                    count += 1;
                    let lead = caps.name("lead").map(|mm| mm.as_str()).unwrap_or("");
                    let trail = caps.name("trail").map(|mm| mm.as_str()).unwrap_or("");
                    out.push_str(&format!("{lead}\\[{payload}\\]{trail}"));
                } else {
                    out.push_str(m.as_str());
                }
                last = m.end();
            }
            out.push_str(&old[last..]);
            if out != old {
                if let Some(obj) = b.as_object_mut() {
                    obj.insert("block_content".to_string(), json!(out));
                }
                logs.push(json!({
                    "kind": "preserve_explicit_math_paragraph",
                    "page": pi + 1,
                    "block": bi,
                    "expressions": count,
                }));
            }
        }
    }
    logs
}
