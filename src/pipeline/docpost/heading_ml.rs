use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::block::ResPage;
use super::heading_features;
use super::heading_ml_features::{fsize, norm, MlRecord};
use super::heading_span;
use super::layout_context;
use super::textutil::{nfkc, pairwise_mean};
use super::toc_anchors;
use super::Ctx;

static RE_COPYRIGHT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)copyright|©").unwrap());
static RE_RIGHTS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)all rights reserved|版权所有|版權所有").unwrap());
static RE_LINK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)https?://|www\.|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}").unwrap());
static RE_URL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)(?:https?://|www\.)").unwrap());
static RE_PHONE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\+?\d[\d() -]{5,}\d").unwrap());
static RE_CONTACT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)contact|kontakt|контакт|coordonn|連絡|联[络系]|聯[絡繫]|联系").unwrap()
});
static RE_NUM_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:\d+[.、)]|第[一二三四五六七八九十\d]+[章节節])").unwrap());
static RE_IDENTIFIER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Za-z0-9][A-Za-z0-9-]{2,23}\b").unwrap());
static RE_MATH_WS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\$[^$]*\$|\\\(.*?\\\)|_\{[^}]*\}|\^\{[^}]*\}").unwrap());
static RE_NONWORD_DIGIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\W\d_a-zA-Z]").unwrap());
static RE_WS_ALL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s").unwrap());
static RE_TWO_LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-zA-Z]{2,}").unwrap());

fn dict_label(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
fn dict_content(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}
fn dict_bbox(b: &Value) -> [f64; 4] {
    match b.get("block_bbox").and_then(|v| v.as_array()) {
        Some(a) => [0, 1, 2, 3].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0)),
        None => [0.0; 4],
    }
}

fn contact_excluded(meta: &[MlRecord], pages: &[Value]) -> HashSet<usize> {
    let mut result: HashSet<usize> = HashSet::new();
    let mut bypage: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, r) in meta.iter().enumerate() {
        bypage.entry(r.page).or_default().push(i);
        let s = &r.text;
        if s.chars().count() > 45
            && RE_COPYRIGHT.is_match(s).unwrap_or(false)
            && RE_RIGHTS.is_match(s).unwrap_or(false)
        {
            result.insert(i);
        }
    }
    for (pi, p) in pages.iter().enumerate() {
        let blocks = p
            .get("parsing_res_list")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let text: Vec<&str> = blocks
            .iter()
            .filter(|b| dict_label(b) != "table")
            .map(|b| dict_content(b))
            .collect();
        let text = text.join("\n");
        let links = if text.contains('@') {
            RE_LINK.find_iter(&text).filter_map(|m| m.ok()).count()
        } else {
            RE_URL.find_iter(&text).filter_map(|m| m.ok()).count()
        };
        if links < 2 {
            continue;
        }
        let phones: Vec<&str> = RE_PHONE
            .find_iter(&text)
            .filter_map(|m| m.ok())
            .map(|m| m.as_str())
            .filter(|s| s.chars().filter(|c| c.is_numeric()).count() >= 7)
            .collect();
        if phones.len() < 2 {
            continue;
        }
        let inds = bypage.get(&(pi + 1)).cloned().unwrap_or_default();
        let titles: Vec<usize> = inds
            .iter()
            .copied()
            .filter(|&i| {
                matches!(
                    meta[i].original_label.as_deref(),
                    Some("doc_title") | Some("paragraph_title")
                )
            })
            .collect();
        if titles.len() < 3 {
            continue;
        }
        let first = *titles
            .iter()
            .min_by(|&&a, &&b2| meta[a].bbox[1].partial_cmp(&meta[b2].bbox[1]).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        if !RE_CONTACT.is_match(&meta[first].text).unwrap_or(false) {
            continue;
        }
        for i in titles {
            if i == first || RE_NUM_START.is_match(&meta[i].text).unwrap_or(false) {
                continue;
            }
            if meta[i].bbox[1] >= meta[first].bbox[3] {
                result.insert(i);
            }
        }
    }
    result
}

fn identifiers(s: &str) -> HashSet<String> {
    RE_IDENTIFIER
        .find_iter(s)
        .filter_map(|m| m.ok())
        .map(|m| m.as_str().to_string())
        .filter(|t| {
            t.chars().any(|c| c.is_alphabetic()) && t.chars().any(|c| c.is_numeric())
        })
        .map(|t| t.to_uppercase())
        .collect()
}

fn cover_detect(meta: &[MlRecord], pages: &[Value]) -> Vec<usize> {
    let mut bypage: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, r) in meta.iter().enumerate() {
        bypage.entry(r.page).or_default().push(i);
    }
    let mut proposals: Vec<(usize, HashSet<String>, [f64; 4])> = Vec::new();
    for (pi, p) in pages.iter().enumerate() {
        let w = p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let h = p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let bs = p
            .get("parsing_res_list")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let visible: Vec<&Value> = bs
            .iter()
            .filter(|b| {
                !matches!(
                    dict_label(b),
                    "header" | "footer" | "number" | "aside_text"
                ) && !dict_content(b).trim().is_empty()
            })
            .collect();
        if visible.iter().map(|b| dict_content(b).chars().count()).sum::<usize>() > 300
            || visible.len() > 5
        {
            continue;
        }
        let images: Vec<&Value> = bs
            .iter()
            .filter(|b| {
                dict_label(b) == "image"
                    && {
                        let bb = dict_bbox(b);
                        (bb[2] - bb[0]) * (bb[3] - bb[1]) / w / h >= 0.07
                    }
            })
            .collect();
        if images.len() != 1 {
            continue;
        }
        let bb = dict_bbox(images[0]);
        let image = [bb[0] / w, bb[1] / h, bb[2] / w, bb[3] / h];
        let mut candidates: Vec<(usize, HashSet<String>)> = Vec::new();
        for &i in bypage.get(&(pi + 1)).map(|v| v.as_slice()).unwrap_or(&[]) {
            let r = &meta[i];
            let tokens = identifiers(&r.text);
            if !matches!(
                r.original_label.as_deref(),
                Some("doc_title") | Some("paragraph_title")
            ) || tokens.is_empty()
            {
                continue;
            }
            let (x, y, xx, yy) = (r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]);
            let tlen = r.text.chars().count();
            if !(8..=160).contains(&tlen) || !(0.10..=0.45).contains(&(y / h)) {
                continue;
            }
            if ((x + xx) / 2.0 / w - 0.5).abs() > 0.12 || (xx - x) / w < 0.35 {
                continue;
            }
            candidates.push((i, tokens));
        }
        if candidates.len() == 1 {
            proposals.push((candidates[0].0, candidates[0].1.clone(), image));
        }
    }
    let mut accepted: HashSet<usize> = HashSet::new();
    for (i, tokens, image) in &proposals {
        let _ = i;
        let peers: Vec<usize> = proposals
            .iter()
            .filter(|(_, tt, im)| {
                !tokens.is_disjoint(tt)
                    && (0..4).map(|k| (image[k] - im[k]).abs()).fold(0.0f64, f64::max) < 0.045
            })
            .map(|(j, _, _)| *j)
            .collect();
        if peers.len() < 3 || peers.iter().map(|&j| meta[j].page).min().unwrap_or(usize::MAX) > 3 {
            continue;
        }
        if peers.iter().map(|&j| norm(&meta[j].text)).collect::<HashSet<_>>().len() < 2 {
            continue;
        }
        let mut pages_sorted: Vec<usize> = peers.iter().map(|&j| meta[j].page).collect();
        pages_sorted.sort_unstable();
        if pages_sorted.windows(2).any(|w| w[1] - w[0] < 3) {
            continue;
        }
        accepted.extend(peers);
    }
    let mut out: Vec<usize> = accepted.into_iter().collect();
    out.sort_unstable();
    out
}

fn headword(text: &str) -> bool {
    let raw = RE_WS_ALL.replace_all(&nfkc(text), "").into_owned();
    let s = nfkc(text);
    let s = RE_MATH_WS.replace_all(&s, "");
    let core = RE_NONWORD_DIGIT.replace_all(&s, "");
    core.chars().count() == 1 && !RE_TWO_LETTER.is_match(&raw).unwrap_or(false)
}

/// heading_ml_apply.apply（mode=uniform, decoder=parent）。
pub fn apply(
    ctx: &Ctx,
    results: &mut [ResPage],
    log: &mut Vec<Value>,
    _name: &str,
    records: Vec<MlRecord>,
) {
    let cfg = &ctx.config;
    let base = heading_features::base_extract(&records);
    let (mut x, meta_idx, _texts) = if cfg.heading_features_v3 {
        heading_features::v3_extract(&records, base)
    } else {
        base
    };
    let meta: Vec<MlRecord> = meta_idx.iter().map(|&i| records[i].clone()).collect();
    if meta.is_empty() {
        return;
    }
    let (fold, fit) = ctx.heading_route();
    let headings_pkg = ctx
        .load_model(&ctx.heading_stem("headings", &fold))
        .expect("headings model");
    let binary = &headings_pkg.models["binary"];
    let depth = &headings_pkg.models["depth"];
    let pair_model = &headings_pkg.models["pair"];
    if std::env::var_os("DOCKIT_DEBUG_HEADING").is_some() {
        eprintln!(
            "heading_ml: x rows={} cols={:?} meta={}",
            x.len(),
            x.first().map(|r| r.len()),
            meta.len()
        );
    }
    let binary_x = if headings_pkg
        .extras
        .get("binary_features")
        .and_then(|v| v.as_str())
        == Some("layout_context_v4")
    {
        let input_pages = ctx
            .input_pages
            .borrow()
            .as_ref()
            .expect("input pages")
            .1
            .as_array()
            .cloned()
            .unwrap_or_default();
        layout_context::augment(&x, &meta, &input_pages)
    } else {
        x.clone()
    };
    x = binary_x;
    let mut p: Vec<f64> = binary
        .predict_proba_f32(&x)
        .iter()
        .map(|row| row[1])
        .collect();
    let depth_classes = depth.classes_kind();
    let probs = depth.predict_proba_f32(&x[..]);
    if cfg.heading_toc_page_anchors {
        let raw_pages = ctx
            .raw_pages
            .borrow()
            .as_ref()
            .cloned()
            .unwrap_or(Value::Null);
        let raw_arr = raw_pages.as_array().cloned().unwrap_or_default();
        toc_anchors::apply(&meta, &mut p, &raw_arr, log);
    }
    let mut selected: Vec<usize> = (0..meta.len())
        .filter(|&i| {
            let cut = if meta[i].level != 0 {
                cfg.heading_keep_old
            } else {
                cfg.heading_new_cut
            };
            p[i] >= cut
        })
        .collect();
    let mut excluded_set: HashSet<usize> = HashSet::new();
    if cfg.heading_contact_roles {
        let input_pages = ctx
            .input_pages
            .borrow()
            .as_ref()
            .expect("input pages")
            .1
            .as_array()
            .cloned()
            .unwrap_or_default();
        excluded_set = contact_excluded(&meta, &input_pages);
        selected.retain(|i| !excluded_set.contains(i));
    }
    let mut cover_anchors: Vec<usize> = Vec::new();
    if cfg.heading_cover_segments {
        let input_pages = ctx
            .input_pages
            .borrow()
            .as_ref()
            .expect("input pages")
            .1
            .as_array()
            .cloned()
            .unwrap_or_default();
        cover_anchors = cover_detect(&meta, &input_pages);
        for &a in &cover_anchors {
            if !selected.contains(&a) {
                selected.push(a);
            }
        }
        selected.sort_unstable();
    }
    // parent 解码器：分段解码的 levels。
    let span_weight = cfg.heading_span_weight;
    let mut targets: Vec<i64> = vec![0; meta.len()];
    if let Some(weight) = span_weight {
        let parents_pkg = ctx
            .load_model(&ctx.heading_stem("parents", &fold))
            .expect("parents model");
        let spans_pkg = ctx
            .load_model(&ctx.heading_stem("spans", &fold))
            .expect("spans model");
        let graph_pkg = ctx
            .load_model(&ctx.heading_stem("graph", &fold))
            .expect("graph model");
        let parent_model = &parents_pkg.models["parent"];
        let span_model = &spans_pkg.models["span"];
        let graph_model = &graph_pkg.models["relation"];
        // 分段边界。
        let mut bounds: Vec<usize> = vec![0, selected.len()];
        for &a in &cover_anchors {
            if let Some(pos) = selected.iter().position(|&s| s == a) {
                bounds.push(pos);
            }
        }
        bounds.sort_unstable();
        bounds.dedup();
        for w in bounds.windows(2) {
            let (s0, s1) = (w[0], w[1]);
            if s0 >= s1 {
                continue;
            }
            let seg_idx: Vec<usize> = selected[s0..s1].to_vec();
            let seg_meta: Vec<MlRecord> = seg_idx.iter().map(|&i| meta[i].clone()).collect();
            let seg_x: Vec<Vec<f32>> = seg_idx.iter().map(|&i| x[i].clone()).collect();
            let seg_probs: Vec<Vec<f64>> = seg_idx.iter().map(|&i| probs[i].clone()).collect();
            // span 特征只用前 171 列。
            let seg_x171: Vec<Vec<f32>> = seg_x
                .iter()
                .map(|row| row[..171.min(row.len())].to_vec())
                .collect();
            let levels = heading_span::decode(
                &seg_meta,
                &seg_x171,
                &seg_probs,
                &depth_classes,
                &pair_model,
                parent_model,
                span_model,
                if cfg.heading_graph_weight.is_some() {
                    None
                } else {
                    Some(graph_model)
                },
                weight,
                cfg.heading_joint_relation_weight,
            );
            for (k, &mi) in seg_idx.iter().enumerate() {
                targets[mi] = levels[k];
            }
        }
    } else {
        for &i in &selected {
            targets[i] = 2;
        }
    }
    if cfg.heading_index_entries {
        targets = index_filter(&meta, targets, log);
    }
    // 写回 blocks。
    for (i, r) in meta.iter().enumerate() {
        let block = &mut results[r.page - 1].blocks[r.index];
        debug_assert_eq!(block.content, r.text);
        let old_level = r.level;
        let new_level = if excluded_set.contains(&i) {
            if old_level != 0 {
                log.push(json!({
                    "kind": "contact_or_copyright_body",
                    "page": r.page,
                    "text": r.text,
                    "old": old_level,
                    "p_title": p[i],
                    "model_fold": fold,
                    "fit": fit,
                    "decoder": "parent",
                }));
            }
            0
        } else {
            targets[i]
        };
        if new_level == old_level {
            continue;
        }
        if new_level == 0 {
            block.label = "text".to_string();
            block.title_level = None;
            log.push(json!({
                "kind": "ml_nontitle_demoted",
                "page": r.page,
                "text": r.text,
                "old": old_level,
                "p_title": p[i],
                "model_fold": fold,
                "fit": fit,
                "decoder": "parent",
            }));
        } else if new_level == 1 {
            block.label = "doc_title".to_string();
            block.title_level = Some(0);
            log.push(json!({
                "kind": "ml_heading_recovered",
                "page": r.page,
                "text": r.text,
                "old": old_level,
                "new": 1,
                "p_title": p[i],
                "model_fold": fold,
                "fit": fit,
                "decoder": "parent",
            }));
        } else {
            block.label = "paragraph_title".to_string();
            block.title_level = Some(new_level - 1);
            let kind = if old_level == 0 {
                "ml_heading_recovered"
            } else {
                "ml_sequence_hierarchy"
            };
            log.push(json!({
                "kind": kind,
                "page": r.page,
                "text": r.text,
                "old": old_level,
                "new": new_level,
                "p_title": p[i],
                "model_fold": fold,
                "fit": fit,
                "decoder": "parent",
            }));
        }
    }
}

fn index_filter(meta: &[MlRecord], mut targets: Vec<i64>, log: &mut Vec<Value>) -> Vec<i64> {
    let entries: Vec<usize> = (0..meta.len())
        .filter(|&i| targets[i] != 0 && headword(&meta[i].text))
        .collect();
    let selected = targets.iter().filter(|&&l| l != 0).count();
    if entries.len() < 40 || (entries.len() as f64) < 0.5 * selected as f64 {
        return targets;
    }
    let mut pages: Vec<usize> = entries.iter().map(|&i| meta[i].page).collect();
    pages.sort_unstable();
    let (lo, hi) = (pages[0], pages[pages.len() - 1]);
    let font = {
        let mut fs: Vec<f64> = entries.iter().map(|&i| fsize(&meta[i])).collect();
        fs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = fs.len();
        if n % 2 == 1 {
            fs[n / 2]
        } else {
            (fs[n / 2 - 1] + fs[n / 2]) / 2.0
        }
    };
    let entry_set: HashSet<usize> = entries.iter().copied().collect();
    let mut demoted = 0usize;
    for i in 0..meta.len() {
        if targets[i] == 0 {
            continue;
        }
        if entry_set.contains(&i)
            || (meta[i].page >= lo && meta[i].page <= hi && fsize(&meta[i]) < 1.3 * font)
        {
            targets[i] = 0;
            demoted += 1;
        }
    }
    log.push(json!({
        "kind": "index_region_entries_demoted",
        "count": demoted,
        "headwords": entries.len(),
        "pages": [lo, hi],
        "selected_before": selected,
    }));
    let _ = pairwise_mean;
    targets
}
