use std::collections::HashSet;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::text_features::{block_of, Node};
use super::textutil::py_trim;

static RE_EMAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}").unwrap());
static RE_PHONE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\+?\d[\d() -]{6,}\d").unwrap());
static RE_PHONE_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*[+（(]?\d[\d ()（）-]{6,}").unwrap());
static RE_CONTACT_URL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:Fax|Workweek|Telephone|Tel|传真|傳真|电话|電話)\b[^\n]{0,60}?(?:[\w-]+@)?(?:[\w-]+\.)+(?:com|net|org|cn|io|co|edu|gov)\b",
    )
    .unwrap()
});
static RE_TRAILING_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*(?:[,，;；:：\-])\s*$").unwrap());

fn record_emails(text: &str) -> HashSet<String> {
    let emails: Vec<String> = RE_EMAIL
        .find_iter(text)
        .filter_map(|m| m.ok())
        .map(|m| m.as_str().to_string())
        .collect();
    if !emails.is_empty() && RE_PHONE.is_match(text).unwrap_or(false) {
        emails.into_iter().collect()
    } else {
        HashSet::new()
    }
}

fn has_phone(text: &str) -> bool {
    RE_PHONE.is_match(text).unwrap_or(false)
}
fn has_email(text: &str) -> bool {
    RE_EMAIL.is_match(text).unwrap_or(false)
}

fn contact_urls(text: &str) -> HashSet<String> {
    RE_CONTACT_URL
        .find_iter(text)
        .filter_map(|m| m.ok())
        .map(|m| m.as_str().to_lowercase().trim_matches(['.', ',', ';']).to_string())
        .collect()
}

fn additional_rejection(pages: &[Value], a: &Node, b: &Node) -> Option<&'static str> {
    if a.page != b.page {
        return None;
    }
    let ba = block_of(pages, a);
    let bb = block_of(pages, b);
    if super::text_features::block_truthy(ba, "_standalone_demoted_heading")
        || super::text_features::block_truthy(bb, "_standalone_demoted_heading")
    {
        return Some("independent_demoted_heading");
    }
    let x = &a.text;
    let y = &b.text;
    if RE_PHONE_START.is_match(y).unwrap_or(false)
        && x.chars().count() < 60
        && y.chars().count() < 100
        && !has_phone(x)
        && !has_email(x)
    {
        return Some("contact_method_after_name_or_label");
    }
    let frac = ba
        .get("_source_column_fraction")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    if frac < 0.65
        && x.chars().count() <= 80
        && y.chars().count() <= 80
        && !RE_TRAILING_PUNCT.is_match(x.trim_end()).unwrap_or(false)
        && !super::text_features::block_truthy(ba, "_code_region")
        && !super::text_features::block_truthy(bb, "_code_region")
    {
        return Some("short_line_does_not_fill_its_column");
    }
    None
}

fn rejection(pages: &[Value], a: &Node, b: &Node) -> Option<&'static str> {
    let ba = block_of(pages, a);
    let bb = block_of(pages, b);
    if has_phone(&a.text) && has_phone(&b.text) {
        let ua = contact_urls(&a.text);
        let ub = contact_urls(&b.text);
        if !ua.is_empty() && !ub.is_empty() && ua.is_disjoint(&ub) {
            return Some("independent_contact_locations");
        }
    }
    if super::text_features::block_truthy(ba, "_source_exercise_lines")
        || super::text_features::block_truthy(bb, "_source_exercise_lines")
    {
        return Some("independent_exercise_block");
    }
    if !super::text_features::block_truthy(ba, "_source_list_column")
        && !super::text_features::block_truthy(bb, "_source_list_column")
    {
        return None;
    }
    if a.page != b.page {
        return Some("independent_list_page");
    }
    let (ax, ay, ar, ab) = (a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]);
    let (bx, by, br, _bb) = (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]);
    if (bx >= ar - 0.025 && by < ab) || (ax >= br - 0.025 && ay < _bb) {
        return Some("independent_list_column");
    }
    None
}

pub fn reject_reason(pages: &[Value], a: &Node, b: &Node) -> Option<&'static str> {
    let ba = block_of(pages, a);
    let bb = block_of(pages, b);
    if super::text_features::block_truthy(ba, "_standalone_source_label")
        || super::text_features::block_truthy(bb, "_standalone_source_label")
    {
        return Some("standalone_source_label_boundary");
    }
    if super::text_features::block_truthy(bb, "_explicit_paragraph_start") {
        return Some("explicit_paragraph_start_boundary");
    }
    let ea = record_emails(&a.text);
    let eb = record_emails(&b.text);
    if !ea.is_empty() && !eb.is_empty() && ea != eb {
        return Some("distinct_complete_contact_records");
    }
    additional_rejection(pages, a, b).or_else(|| rejection(pages, a, b))
}

pub fn filter_links(
    pages: &[Value],
    nodes: &[Node],
    links: &[(usize, usize)],
) -> (Vec<(usize, usize)>, Vec<Value>) {
    let mut kept: Vec<(usize, usize)> = Vec::new();
    let mut logs: Vec<Value> = Vec::new();
    for &(i, j) in links {
        let (a, b) = (&nodes[i], &nodes[j]);
        match reject_reason(pages, a, b) {
            Some(kind) => logs.push(json!({
                "kind": kind,
                "from": [a.page + 1, a.index],
                "to": [b.page + 1, b.index],
            })),
            None => kept.push((i, j)),
        }
    }
    let _ = py_trim;
    (kept, logs)
}
