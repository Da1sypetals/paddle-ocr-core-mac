use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::layout_text;
use super::paragraph_lines::glyph;
use super::text_features::{dblocks, dblocks_mut, dlabel, dbbox};
use super::text_graph::speaker_search;
use super::textutil::py_trim;
use super::Ctx;

static RE_MARK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:[A-Z][、.]\s*|[①-⑳]|【[^】]{1,12}】)").unwrap());
static RE_YEAR_FULL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^公元[〇一二三四五六七八九十百千零0-9]+年$").unwrap());
static RE_YEAR_HEAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^公元[〇一二三四五六七八九十百千零0-9]+年(?:\s|$)").unwrap());
static RE_END_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r##"[。.!?！？][”’"\u2019）)]*$"##).unwrap());
static RE_Y_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\u{4e00}-\u{9fff}A-Z“「『]").unwrap());
static RE_X_TAIL_BAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[-,;:]$").unwrap());
static RE_X_TRAIL_CONN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:[,、&]|\band)\s*$").unwrap());
static RE_DATE_PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[。！？.!?]").unwrap());
static RE_SECTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|\n)\s*(第[一二三四五六七八九十百0-9]+(?:部分|部|章|[节節]|篇)[^\n。！？.!?：:]{1,65}[：:])(?=\S)")
        .unwrap()
});
static RE_SECTION_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[（(][A-Za-z][^）)]{2,55}[）)]").unwrap());

fn bounds_of(v: &Value) -> Vec<(f64, f64)> {
    v.get("bounds")
        .and_then(|b| b.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|e| {
                    e.as_array().and_then(|pair| {
                        Some((
                            pair.first()?.as_f64()?,
                            pair.get(1)?.as_f64()?,
                        ))
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

pub fn apply(
    ctx: &Ctx,
    pre: &mut [Value],
    final_pages: &mut [Value],
    visual: &mut Map<String, Value>,
    mode: &str,
) -> Vec<Value> {
    let cfg = &ctx.config;
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        let mut aa: Vec<Value> = Vec::new();
        let mut bb: Vec<Value> = Vec::new();
        for bi in 0..dblocks(&pre[pi]).len() {
            let mut a = dblocks(&pre[pi])[bi].clone();
            let mut b = dblocks(&final_pages[pi])[bi].clone();
            let skip = !matches!(dlabel(&a), "text" | "abstract" | "reference_content")
                || !matches!(dlabel(&b), "text" | "abstract" | "reference_content")
                || a.get("_code_region").is_some()
                || a.get("_text_region").is_some()
                || a.get("_leading_continuation").is_some();
            if skip {
                aa.push(a);
                bb.push(b);
                continue;
            }
            let s = a.get("block_content").and_then(|x| x.as_str()).unwrap_or("").to_string();
            if RE_YEAR_FULL.is_match(py_trim(&s)).unwrap_or(false) {
                a.as_object_mut().unwrap().insert("_isolated_note".to_string(), json!(true));
                b.as_object_mut().unwrap().insert("_isolated_note".to_string(), json!(true));
            }
            let key = a
                .get("_visual_key")
                .and_then(|v| v.as_str())
                .map(|x| x.to_string())
                .unwrap_or_else(|| format!("{pi}:{bi}"));
            let v = visual.get(&key).cloned().unwrap_or_else(|| json!({}));
            let vfont = v.get("font").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let line_width = v
                .get("crop_width")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0)
                / vfont.max(1.0);
            let schars: Vec<char> = s.chars().collect();
            // [^\n]+  spans（字符索引）
            let mut ll: Vec<(usize, usize)> = Vec::new();
            {
                let mut start: Option<usize> = None;
                for (i, c) in schars.iter().enumerate() {
                    if *c == '\n' {
                        if let Some(st) = start.take() {
                            ll.push((st, i));
                        }
                    } else if start.is_none() {
                        start = Some(i);
                    }
                }
                if let Some(st) = start {
                    ll.push((st, schars.len()));
                }
            }
            let line_text = |span: (usize, usize)| -> String {
                schars[span.0..span.1].iter().collect()
            };
            let marked = ll
                .iter()
                .filter(|span| RE_MARK.is_match(py_trim(&line_text(**span))).unwrap_or(false))
                .count();
            let mut cuts: Vec<(usize, String)> = Vec::new();
            for li in 0..ll.len().saturating_sub(1) {
                let (left, right) = (ll[li], ll[li + 1]);
                let x = py_trim(&line_text(left)).to_string();
                let y = py_trim(&line_text(right)).to_string();
                if x.is_empty() || y.is_empty() {
                    continue;
                }
                let mut reason: Option<&str> = None;
                if matches!(mode, "markers" | "both" | "wideblank")
                    && marked >= 2
                    && RE_MARK.is_match(&y).unwrap_or(false)
                {
                    reason = Some("explicit_list_item");
                }
                if matches!(mode, "long" | "both" | "wideblank")
                    && RE_END_PUNCT.is_match(&layout_text::ending(&x)).unwrap_or(false)
                    && !speaker_search(&s)
                {
                    let newlines_between = schars[left.1..right.0]
                        .iter()
                        .filter(|c| **c == '\n')
                        .count();
                    let blank = newlines_between >= 2
                        && x.chars().count() > 80
                        && y.chars().count() > 80;
                    let long = line_width > 8.0
                        && x.chars().map(glyph).sum::<f64>() > line_width * 1.35
                        && y.chars().map(glyph).sum::<f64>() > line_width * 0.9;
                    if (blank || long) && RE_Y_START.is_match(&y).unwrap_or(false) {
                        reason = Some("source_semantic_newline");
                    }
                }
                if mode == "wideblank"
                    && schars[left.1..right.0].iter().filter(|c| **c == '\n').count() >= 2
                    && x.chars().count() > 80
                    && y.chars().count() > 80
                    && y.starts_with(|c: char| c.is_ascii_uppercase())
                    && !RE_X_TAIL_BAD.is_match(&x).unwrap_or(false)
                    && !speaker_search(&s)
                {
                    reason = Some("explicit_blank_paragraph");
                }
                if dlabel(&a) == "reference_content" {
                    reason = if cfg.layout_ref_mode == "split"
                        && layout_text::reference_start(&y)
                        && !RE_X_TRAIL_CONN.is_match(&x).unwrap_or(false)
                    {
                        Some("bibliography_entry")
                    } else {
                        None
                    };
                }
                if cfg.date_split
                    && li == 0
                    && RE_YEAR_HEAD.is_match(&x).unwrap_or(false)
                    && x.chars().count() < 70
                    && !RE_DATE_PUNCT.is_match(&x).unwrap_or(false)
                    && y.chars().count() > 15
                {
                    reason = Some("calendar_heading_boundary");
                }
                if let Some(r) = reason {
                    cuts.push((right.0, r.to_string()));
                }
            }
            if cfg.section_split {
                for caps in RE_SECTION.captures_iter(&s).filter_map(|c| c.ok()) {
                    let title = caps.get(1).unwrap().as_str();
                    let title_start = byte_to_char(&s, caps.get(1).unwrap().start());
                    let title_end = byte_to_char(&s, caps.get(1).unwrap().end());
                    if schars.len() - title_end < 15
                        || !RE_SECTION_PAREN.is_match(title).unwrap_or(false)
                    {
                        continue;
                    }
                    if title_start > 0 {
                        cuts.push((title_start, "inline_section_begin".to_string()));
                    }
                    cuts.push((title_end, "inline_section_body".to_string()));
                }
                let mut dedup: Vec<(usize, String)> = Vec::new();
                for (pos, why) in cuts {
                    if let Some(existing) = dedup.iter_mut().find(|(p, _)| *p == pos) {
                        existing.1 = why;
                    } else {
                        dedup.push((pos, why));
                    }
                }
                dedup.sort_by_key(|(p, _)| *p);
                cuts = dedup;
            }
            if cuts.is_empty() {
                aa.push(a);
                bb.push(b);
                continue;
            }
            let mut bounds: Vec<usize> = vec![0];
            bounds.extend(cuts.iter().map(|c| c.0));
            bounds.push(schars.len());
            let vbounds = bounds_of(&v);
            let mut rowcuts: Option<Vec<usize>> = None;
            if cfg.keep_visual && vbounds.len() >= bounds.len().saturating_sub(1) {
                let mut weights: Vec<f64> = vec![0.0];
                for c in &schars {
                    weights.push(weights.last().unwrap() + glyph(*c));
                }
                let mut rowweights: Vec<f64> = vec![0.0];
                for bd in &vbounds {
                    rowweights.push(rowweights.last().unwrap() + (bd.1 - bd.0));
                }
                let total_w = *weights.last().unwrap();
                let mut rc: Vec<usize> = vec![0];
                for (index, &at) in bounds[1..bounds.len() - 1].iter().enumerate() {
                    let target = weights[at] / total_w.max(1.0) * rowweights.last().copied().unwrap_or(0.0);
                    let lo = rc[rc.len() - 1] + 1;
                    let hi = (rowweights.len() - bounds.len() + index + 1).min(rowweights.len() - 1);
                    let mut best = lo;
                    let mut best_d = f64::INFINITY;
                    for cand in lo..=hi {
                        let d = (rowweights[cand] - target).abs();
                        if d < best_d {
                            best_d = d;
                            best = cand;
                        }
                    }
                    rc.push(best);
                }
                rc.push(vbounds.len());
                rowcuts = Some(rc);
            }
            let total: f64 = schars.iter().map(|c| glyph(*c)).sum::<f64>().max(1.0);
            let mut offset = 0.0f64;
            let first_reason = cuts[0].1.clone();
            for (k, w) in bounds.windows(2).enumerate() {
                let (start, end) = (w[0], w[1]);
                let content: String = schars[start..end].iter().collect::<String>().trim().to_string();
                let weight: f64 = schars[start..end].iter().map(|c| glyph(*c)).sum();
                let vk = format!("{key}:paragraph:{k}");
                visual.insert(vk.clone(), json!({}));
                if let Some(rc) = &rowcuts {
                    let vb = &vbounds[rc[k]..rc[k + 1]];
                    if !vb.is_empty() {
                        let mut vv = v.clone();
                        if let Some(obj) = vv.as_object_mut() {
                            obj.insert(
                                "bounds".to_string(),
                                json!(vb.iter().map(|b| json!([b.0, b.1])).collect::<Vec<_>>()),
                            );
                            obj.insert("lines".to_string(), json!(vb.len()));
                            obj.insert(
                                "first_left".to_string(),
                                json!(vb[0].0 / vfont),
                            );
                            let crop_w = v.get("crop_width").and_then(|x| x.as_f64()).unwrap_or(0.0);
                            obj.insert(
                                "last_right".to_string(),
                                json!((crop_w - vb[vb.len() - 1].1) / vfont),
                            );
                            obj.insert(
                                "extent".to_string(),
                                json!(vb.iter().map(|b| b.1 - b.0).sum::<f64>() / vfont),
                            );
                        }
                        visual.insert(vk.clone(), vv);
                    }
                }
                for (old, dest) in [(&a, &mut aa), (&b, &mut bb)] {
                    let mut c = old.clone();
                    let bx = dbbox(old);
                    let ident = format!("semantic-paragraph-{pi}-{bi}-{k}");
                    if let Some(obj) = c.as_object_mut() {
                        obj.insert("block_content".to_string(), json!(content.clone()));
                        obj.insert(
                            "block_bbox".to_string(),
                            json!([
                                bx[0],
                                bx[1] + (bx[3] - bx[1]) * offset / total,
                                bx[2],
                                bx[1] + (bx[3] - bx[1]) * (offset + weight) / total,
                            ]),
                        );
                        obj.insert("_visual_key".to_string(), json!(vk.clone()));
                        obj.insert("_explicit_paragraph_start".to_string(), json!(k > 0));
                        obj.insert("group_id".to_string(), json!(ident.clone()));
                        obj.insert("global_group_id".to_string(), json!(ident.clone()));
                        obj.insert("global_block_id".to_string(), json!(ident));
                        if k == 0 && first_reason == "calendar_heading_boundary" {
                            obj.insert("_isolated_note".to_string(), json!(true));
                        }
                    }
                    dest.push(c);
                }
                offset += weight;
            }
            logs.push(json!({
                "kind": "source_paragraph_boundaries",
                "page": pi + 1,
                "index": bi,
                "cuts": cuts.iter().map(|(p, r)| json!([p, r])).collect::<Vec<_>>(),
            }));
        }
        *dblocks_mut(&mut pre[pi]) = aa;
        *dblocks_mut(&mut final_pages[pi]) = bb;
    }
    logs
}

fn byte_to_char(s: &str, byte: usize) -> usize {
    s[..byte].chars().count()
}
