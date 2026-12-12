use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::navigation_fast::page_number_suffix;
use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel};
use super::text_graph::is_text;
use super::textutil::py_trim;
use super::Ctx;

static RE_LEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)字串|字格|熟[语語]|引[号號]抽取|[词詞][汇彙]表|[词詞]表|[词詞][条條]|[简簡][称稱]|V\s*[+＋]\s*V")
        .unwrap()
});
static RE_APP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:附[录錄]|appendix)\s*([A-Z0-9一二三四五六七八九十]+)").unwrap()
});
static RE_STOP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:[参參]考文[献獻]|[后後]记|致[谢謝]|[结結][语語论論]|references|bibliography|acknowledg)")
        .unwrap()
});
static RE_WS_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static RE_NAV: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:section\s+)?table\s+of\s+contents|(?:section\s+)?contents|content|目录|目錄|目\s*次|list\s+of\s+(?:figures|tables|illustrations)|figures|tables|插图目录|表格目录)$")
        .unwrap()
});
static RE_INDEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:general\s+|subject\s+|alphabetical\s+)?index$").unwrap());
static RE_PAGE_TAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\dixvlcIVXLC .–—/-]+$").unwrap());
static RE_SINGLE_LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Z]$").unwrap());
static RE_SPECIAL_CHARS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^[A-Z]|Special characters").unwrap());
static RE_NAV_ENTRY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:Chapter|第.+[章节節篇]|附[图表录]|[一二三四五六七八九十]+、)").unwrap()
});
static RE_DIGIT_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d\s*$").unwrap());

pub fn plain(ctx: &Ctx, s: &str) -> String {
    if s.contains("<table") {
        ctx.readonly_soup(s).get_text(" ", true)
    } else {
        s.to_string()
    }
}

pub fn cells(ctx: &Ctx, s: &str) -> Vec<String> {
    let soup = ctx.readonly_soup(s);
    let mut out = Vec::new();
    for row in soup.find_all_tr() {
        for c in row.cells() {
            out.push(c.get_text(" ", true));
        }
    }
    out
}

fn squashed(s: &str) -> String {
    RE_WS_RUN.replace_all(s, " ").trim().to_string()
}

pub fn collapse(
    ctx: &Ctx,
    pre: &mut [Value],
    final_pages: &mut [Value],
    regions: Vec<Vec<(usize, usize)>>,
    reason: &str,
) -> Vec<Value> {
    let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut group_index: HashMap<String, usize> = HashMap::new();
    for pi in 0..final_pages.len() {
        for (bi, b) in dblocks(&final_pages[pi]).iter().enumerate() {
            if dlabel(b) == "table" {
                let key = match b.get("global_group_id") {
                    Some(v) => format!("{v:?}"),
                    None => format!("self:{pi}:{bi}"),
                };
                match group_index.get(&key) {
                    Some(&gi) => groups[gi].push((pi, bi)),
                    None => {
                        group_index.insert(key, groups.len());
                        groups.push(vec![(pi, bi)]);
                    }
                }
            }
        }
    }
    let mut logs: Vec<Value> = Vec::new();
    for keys_in in regions {
        let mut keys = keys_in.clone();
        keys.sort();
        keys.dedup();
        if keys.is_empty() {
            continue;
        }
        let key_set: std::collections::HashSet<(usize, usize)> = keys.iter().copied().collect();
        let blocked = groups.iter().any(|g| {
            let gs: std::collections::HashSet<(usize, usize)> = g.iter().copied().collect();
            !gs.is_subset(&key_set) && !gs.is_disjoint(&key_set)
        });
        if blocked {
            continue;
        }
        let mut pieces: Vec<String> = Vec::new();
        for &(pi, bi) in &keys {
            let s = dcontent(&dblocks(&pre[pi])[bi]).to_string();
            if s.contains("<table") {
                pieces.push(cells(ctx, &s).join(" "));
            } else {
                pieces.push(s);
            }
        }
        let text = pieces.join(" ");
        let char_count = text.chars().count();
        for &(pi, bi) in &keys {
            let is_anchor = (pi, bi) == keys[0];
            for pages in [&mut *pre, &mut *final_pages] {
                let blk = &mut dblocks_mut(&mut pages[pi])[bi];
                let has_id = blk.get("global_block_id").cloned();
                if let Some(obj) = blk.as_object_mut() {
                    obj.insert("block_label".to_string(), json!("text"));
                    obj.insert(
                        "block_content".to_string(),
                        json!(if is_anchor { text.clone() } else { String::new() }),
                    );
                    obj.insert("_text_region".to_string(), json!(reason));
                    if let Some(id) = &has_id {
                        obj.insert("global_group_id".to_string(), id.clone());
                    }
                }
            }
        }
        logs.push(json!({
            "kind": reason,
            "blocks": keys.iter().map(|(pi, bi)| json!([pi + 1, bi])).collect::<Vec<_>>(),
            "characters": char_count,
        }));
    }
    logs
}

pub fn lexical(ctx: &Ctx, pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut repeated: HashMap<String, usize> = HashMap::new();
    for p in pre.iter() {
        for b in dblocks(p) {
            if matches!(dlabel(b), "paragraph_title" | "doc_title" | "figure_title" | "header") {
                let k = RE_WS_RUN.replace_all(dcontent(b), "");
                *repeated.entry(k.into_owned()).or_insert(0) += 1;
            }
        }
    }
    let mut active: Option<String> = None;
    let mut startpage: i64 = -1;
    let mut enabled = false;
    let mut regions: Vec<(String, Vec<(usize, usize)>)> = Vec::new();
    let mut region_order: Vec<String> = Vec::new();
    for pi in 0..pre.len() {
        for bi in 0..dblocks(&pre[pi]).len() {
            let (lab, s) = {
                let b = &dblocks(&pre[pi])[bi];
                (dlabel(b).to_string(), py_trim(dcontent(b)).to_string())
            };
            let am = RE_APP.captures(&s).ok().flatten();
            if matches!(lab.as_str(), "paragraph_title" | "doc_title" | "figure_title")
                && s.chars().count() < 180
            {
                if let Some(caps) = &am {
                    let key = caps.get(1).unwrap().as_str().to_lowercase();
                    if active.as_deref() != Some(key.as_str()) {
                        if !region_order.contains(&key) {
                            region_order.push(key.clone());
                        }
                        active = Some(key);
                        startpage = pi as i64;
                        enabled = RE_LEX.is_match(&s).unwrap_or(false);
                    }
                    continue;
                }
                if RE_STOP.is_match(&s).unwrap_or(false) {
                    active = None;
                    enabled = false;
                }
                if active.is_some()
                    && (pi as i64 - startpage) <= 1
                    && RE_LEX.is_match(&s).unwrap_or(false)
                    && repeated
                        .get(&RE_WS_RUN.replace_all(&s, "").into_owned())
                        .copied()
                        .unwrap_or(0)
                        < 3
                {
                    enabled = true;
                    continue;
                }
            }
            if enabled && (is_text(&lab) || lab == "table") && !s.is_empty() {
                let key = active.clone().unwrap_or_default();
                if !region_order.contains(&key) {
                    region_order.push(key.clone());
                }
                match regions.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, v)) => v.push((pi, bi)),
                    None => regions.push((key, vec![(pi, bi)])),
                }
            }
        }
    }
    let mut accepted: Vec<Vec<(usize, usize)>> = Vec::new();
    for (_key, keys) in &regions {
        let mut vals: Vec<String> = Vec::new();
        let mut rich = 0usize;
        for &(pi, bi) in keys {
            let s = dcontent(&dblocks(&pre[pi])[bi]).to_string();
            if s.contains("<table") {
                let cc = cells(ctx, &s);
                if cc.len() > 10
                    && ((cc.iter().map(|x| x.chars().count()).sum::<usize>() as f64)
                        / (cc.len() as f64)
                        < 45.0)
                {
                    rich += 1;
                }
                vals.extend(cc);
            } else {
                let lines: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
                if lines.len() > 10 {
                    rich += 1;
                }
                vals.extend(lines.iter().map(|l| l.to_string()));
            }
        }
        if rich >= 2
            && vals.len() > 20
            && vals.iter().filter(|s| s.chars().count() < 60).count() as f64
                > 0.75 * vals.len() as f64
        {
            accepted.push(keys.clone());
        }
    }
    collapse(ctx, pre, final_pages, accepted, "lexical_appendix_region")
}

fn textlines(ctx: &Ctx, b: &Value) -> Vec<String> {
    let s = dcontent(b);
    if s.contains("<table") {
        cells(ctx, s)
    } else {
        s.lines().map(|l| l.to_string()).collect()
    }
}

fn navstrength(ctx: &Ctx, b: &Value) -> bool {
    let ll: Vec<String> = textlines(ctx, b)
        .iter()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    if ll.is_empty() {
        return false;
    }
    if dcontent(b).contains("<table") {
        let soup = ctx.readonly_soup(dcontent(b));
        let rows: Vec<Vec<String>> = soup
            .find_all_tr()
            .iter()
            .map(|row| row.cells().iter().map(|c| c.get_text(" ", true)).collect())
            .collect();
        if rows.len() >= 4
            && rows
                .iter()
                .filter(|row| {
                    !row.is_empty()
                        && RE_PAGE_TAIL
                            .is_match(row[row.len() - 1].trim())
                            .unwrap_or(false)
                })
                .count() as f64
                > 0.7 * rows.len() as f64
        {
            return true;
        }
    }
    let n = ll.iter().filter(|l| page_number_suffix(l)).count();
    dlabel(b) == "content" || (ll.len() >= 3 && (n as f64) / (ll.len() as f64) > 0.65)
}

pub fn navigation(ctx: &Ctx, pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut regions: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut active: Vec<(usize, usize)> = Vec::new();
    let mut kind: Option<String> = None;
    for pi in 0..pre.len() {
        let (lab, heads) = {
            let bs = dblocks(&pre[pi]);
            let lab: Vec<(usize, Value)> = bs
                .iter()
                .enumerate()
                .filter(|(_, b)| !py_trim(dcontent(b)).is_empty())
                .map(|(i, b)| (i, b.clone()))
                .collect();
            let heads: Vec<(usize, String)> = lab
                .iter()
                .filter(|(_, b)| {
                    matches!(
                        dlabel(b),
                        "paragraph_title" | "doc_title" | "header" | "figure_title"
                    )
                })
                .map(|(i, b)| (*i, squashed(dcontent(b))))
                .collect();
            (lab, heads)
        };
        let ix = heads.iter().any(|(_, s)| RE_INDEX.is_match(s).unwrap_or(false));
        let nav: Vec<String> = heads
            .iter()
            .filter(|(_, s)| RE_NAV.is_match(s).unwrap_or(false))
            .map(|(_, s)| s.to_lowercase())
            .collect();
        let content: Vec<(usize, Value)> = lab
            .iter()
            .filter(|(_, b)| is_text(dlabel(b)) || dlabel(b) == "table")
            .cloned()
            .collect();
        let strong = content.iter().filter(|(_, b)| navstrength(ctx, b)).count();
        let letters = heads
            .iter()
            .filter(|(_, s)| RE_SINGLE_LETTER.is_match(s).unwrap_or(false))
            .count();
        let mut index_page = false;
        if ix || letters >= 2 {
            if !active.is_empty() {
                regions.push(std::mem::take(&mut active));
            }
            kind = None;
            continue;
        }
        if kind.as_deref() == Some("index") && !index_page {
            index_page = letters >= 2 && strong > 0;
        }
        let nav_page = strong > 0
            && ((strong as f64) >= content.len() as f64 * 0.5
                || content.iter().any(|(_, b)| dlabel(b) == "content"))
            && ((pi as f64) < pre.len() as f64 * 0.2
                || kind.is_some()
                || !nav.is_empty());
        let candidate_kind: Option<String> = if index_page {
            Some("index".to_string())
        } else if nav_page {
            Some(if let Some(last) = nav.last() {
                format!("nav:{last}")
            } else if kind
                .as_ref()
                .map(|k| k.starts_with("nav:"))
                .unwrap_or(false)
            {
                kind.clone().unwrap()
            } else {
                "nav:contents".to_string()
            })
        } else {
            None
        };
        let Some(candidate_kind) = candidate_kind else {
            if !active.is_empty() {
                regions.push(std::mem::take(&mut active));
            }
            kind = None;
            continue;
        };
        if kind.is_some() && kind.as_deref() != Some(candidate_kind.as_str()) {
            if !active.is_empty() {
                regions.push(std::mem::take(&mut active));
            }
        }
        kind = Some(candidate_kind.clone());
        for (bi, b) in &lab {
            let s = py_trim(dcontent(b)).to_string();
            let l = dlabel(b).to_string();
            let norm = squashed(&s);
            if is_text(&l) || l == "table" {
                if candidate_kind == "index" || navstrength(ctx, b) || s.chars().count() < 100 {
                    active.push((pi, *bi));
                }
            } else if l == "paragraph_title" || l == "doc_title" {
                if candidate_kind == "index"
                    && ((s.chars().count() == 1
                        && s.chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false))
                        || s.eq_ignore_ascii_case("Special characters"))
                {
                    active.push((pi, *bi));
                } else if kind
                    .as_ref()
                    .map(|k| k.starts_with("nav:"))
                    .unwrap_or(false)
                    && !RE_NAV.is_match(&norm).unwrap_or(false)
                    && s.chars().count() < 160
                    && (RE_DIGIT_END.is_match(&s).unwrap_or(false)
                        || RE_NAV_ENTRY.is_match(&s).unwrap_or(false))
                {
                    active.push((pi, *bi));
                }
            }
        }
    }
    if !active.is_empty() {
        regions.push(active);
    }
    let regions: Vec<Vec<(usize, usize)>> = regions
        .into_iter()
        .map(|keys| {
            keys.into_iter()
                .filter(|(p, b)| {
                    dlabel(&dblocks(&pre[*p])[*b]) != "table"
                        && dlabel(&dblocks(&final_pages[*p])[*b]) != "table"
                })
                .collect()
        })
        .collect();
    let regions: Vec<Vec<(usize, usize)>> = regions
        .into_iter()
        .filter(|keys| {
            keys.len() >= 2
                && (keys.iter().map(|(p, _)| *p).collect::<std::collections::HashSet<_>>().len() >= 2
                    || keys.iter().all(|(p, b)| {
                        dlabel(&dblocks(&pre[*p])[*b]) == "content"
                    }))
        })
        .collect();
    collapse(ctx, pre, final_pages, regions, "navigation_region")
}
