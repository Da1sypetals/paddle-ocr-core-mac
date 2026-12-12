use std::collections::HashSet;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::Value;

use super::regions_text;
use super::text_features::{dblocks, dcontent, dlabel};
use super::text_graph::is_text;
use super::textutil::py_trim;
use super::Ctx;

static RE_INDEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:general|subject|personal author|author|alphabetical)\s+)?i(?:nd|d)ex$")
        .unwrap()
});
static RE_SYNTAX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bmdb\.|\bfrom\s+\w+\s+import\s|\*\s*(?:End\s+(?:Part|Assembly|Instance|Step)|Nset\b|Elset\b|Instance\s*,|Element\s*,)|\b(?:def|class)\s+\w+\(")
        .unwrap()
});
static RE_PAGE_REF: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d\s*$|\bAD-[AB]\d+").unwrap());
static RE_HEADING_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*\*Heading\b").unwrap());
static RE_NUMERIC_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[-\d.,\s]+$").unwrap());

pub fn apply(ctx: &Ctx, pre: &mut [Value], final_pages: &mut [Value], mode: &str) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    if matches!(mode, "index" | "both") {
        let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut keys: Vec<(usize, usize)> = Vec::new();
        let mut active = false;
        for pi in 0..pre.len() {
            let bs = dblocks(&pre[pi]).to_vec();
            let heads: Vec<String> = bs
                .iter()
                .filter(|b| {
                    matches!(
                        dlabel(b),
                        "paragraph_title" | "doc_title" | "header" | "text"
                    ) && dcontent(b).chars().count() < 90
                })
                .map(|b| py_trim(&squash_ws(dcontent(b))).to_string())
                .collect();
            let explicit = heads.iter().any(|s| RE_INDEX.is_match(s).unwrap_or(false));
            let ll: Vec<String> = bs
                .iter()
                .filter(|b| is_text(dlabel(b)) || dlabel(b) == "table")
                .flat_map(|b| {
                    regions_text::plain(ctx, dcontent(b))
                        .lines()
                        .map(|l| l.trim().to_string())
                        .filter(|l| !l.is_empty())
                        .collect::<Vec<_>>()
                })
                .collect();
            let refs = ll.iter().filter(|s| RE_PAGE_REF.is_match(s).unwrap_or(false)).count();
            let listing = ll.len() > 15
                && ll.iter().filter(|s| s.chars().count() < 110).count() as f64
                    > 0.85 * ll.len() as f64
                && refs as f64 > ll.len() as f64 * 0.18;
            if explicit {
                if !keys.is_empty() {
                    groups.push(std::mem::take(&mut keys));
                }
                active = true;
            }
            if active && !explicit && !listing {
                if !keys.is_empty() {
                    groups.push(std::mem::take(&mut keys));
                }
                active = false;
            }
            if !active {
                continue;
            }
            for (bi, b) in bs.iter().enumerate() {
                if (is_text(dlabel(b))
                    || matches!(dlabel(b), "table" | "paragraph_title" | "doc_title"))
                    && !py_trim(dcontent(b)).is_empty()
                {
                    keys.push((pi, bi));
                }
            }
        }
        if !keys.is_empty() {
            groups.push(keys);
        }
        let groups: Vec<Vec<(usize, usize)>> = groups
            .into_iter()
            .filter(|keys| {
                keys.iter().map(|(pi, _)| *pi).collect::<HashSet<_>>().len() >= 2
            })
            .collect();
        logs.extend(regions_text::collapse(
            ctx,
            pre,
            final_pages,
            groups,
            "explicit_index_section",
        ));
    }
    if matches!(mode, "scripts" | "both") {
        let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut keys: Vec<(usize, usize)> = Vec::new();
        let mut active = false;
        for pi in 0..pre.len() {
            let bs = dblocks(&pre[pi]).to_vec();
            let s: String = bs
                .iter()
                .filter(|b| !matches!(dlabel(b), "header" | "footer" | "number"))
                .map(|b| regions_text::plain(ctx, dcontent(b)))
                .collect::<Vec<_>>()
                .join("\n");
            let count = RE_SYNTAX.find_iter(&s).filter_map(|m| m.ok()).count();
            let mut code = count >= 5;
            if !code && active && count < 2 {
                let ll: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
                code = ll.len() >= 10
                    && ll.iter()
                        .filter(|t| RE_NUMERIC_LINE.is_match(t.trim()).unwrap_or(false))
                        .count() as f64
                        > ll.len() as f64 * 0.6;
            } else if !code && active {
                code = true;
            }
            let has_heading = Regex::new(r"(?im)^\s*\*Heading\b")
                .map(|re| re.is_match(&s).unwrap_or(false))
                .unwrap_or(false);
            if !code || has_heading {
                if !keys.is_empty() {
                    groups.push(std::mem::take(&mut keys));
                }
            }
            active = code;
            if !active {
                continue;
            }
            for (bi, b) in bs.iter().enumerate() {
                if (is_text(dlabel(b))
                    || matches!(dlabel(b), "table" | "paragraph_title" | "doc_title"))
                    && !py_trim(dcontent(b)).is_empty()
                {
                    keys.push((pi, bi));
                }
            }
        }
        if !keys.is_empty() {
            groups.push(keys);
        }
        let groups: Vec<Vec<(usize, usize)>> = groups
            .into_iter()
            .filter(|keys| {
                keys.iter().map(|(pi, _)| *pi).collect::<HashSet<_>>().len() >= 2
            })
            .collect();
        logs.extend(regions_text::collapse(
            ctx,
            pre,
            final_pages,
            groups,
            "source_listing_section",
        ));
    }
    logs
}

fn squash_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
