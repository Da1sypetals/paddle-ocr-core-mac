use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::Value;

use super::heading_ml_features::{norm, MlRecord};
use super::textutil::nfkc;

static RE_PARSE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(.*?)\s*(?:[._·…]{2,}\s*|\s+)(\d{1,4})\s*$").unwrap());
static RE_NAMED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:table\s+of\s+contents|contents|目\s*[录錄])[.。:\s]*$").unwrap()
});
static RE_CAPTION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:Fig(?:ure)?\.?|Table|图|表)\s*\d").unwrap());
static RE_TRAIL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[,;]\s*\d+\s*$").unwrap());

fn block_label(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
fn block_content(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}

struct TocEntry {
    text: String,
    printed: i64,
    toc_page: usize,
}

fn parse_entry(s: &str) -> Option<(String, i64)> {
    let s = nfkc(s);
    let s = s.trim();
    let caps = RE_PARSE.captures(s).ok()??;
    let title = caps
        .get(1)
        .unwrap()
        .as_str()
        .trim_matches(|c| matches!(c, ' ' | '.' | '_' | '·' | '…'))
        .to_string();
    if title.chars().count() < 3 || RE_CAPTION.is_match(&title).unwrap_or(false) {
        return None;
    }
    if RE_TRAIL.is_match(&title).unwrap_or(false) {
        return None;
    }
    Some((title, caps.get(2).unwrap().as_str().parse().ok()?))
}

fn entries(pages: &[Value]) -> Vec<Vec<TocEntry>> {
    let mut output: Vec<TocEntry> = Vec::new();
    for (pi0, page) in pages.iter().enumerate() {
        let pi = pi0 + 1;
        let blocks = page
            .get("parsing_res_list")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let named = blocks
            .iter()
            .any(|b| RE_NAMED.is_match(block_content(b).trim()).unwrap_or(false));
        if (pi as f64) > pages.len() as f64 * 0.3 + 5.0 && !named {
            continue;
        }
        for b in &blocks {
            if block_label(b) != "content" {
                continue;
            }
            let raw: Vec<&str> = block_content(b)
                .lines()
                .map(|l| l.trim())
                .filter(|l| !l.is_empty())
                .collect();
            let parsed: Vec<Option<(String, i64)>> = raw.iter().map(|s| parse_entry(s)).collect();
            let n_parsed = parsed.iter().filter(|p| p.is_some()).count();
            if raw.len() < 5 || (n_parsed as f64) < raw.len() as f64 * 0.6 {
                continue;
            }
            for q in parsed.into_iter().flatten() {
                output.push(TocEntry {
                    text: q.0,
                    printed: q.1,
                    toc_page: pi,
                });
            }
        }
    }
    let mut groups: Vec<Vec<TocEntry>> = Vec::new();
    for entry in output {
        if groups
            .last()
            .map(|g: &Vec<TocEntry>| entry.toc_page - g.last().unwrap().toc_page > 2)
            .unwrap_or(true)
        {
            groups.push(Vec::new());
        }
        groups.last_mut().unwrap().push(entry);
    }
    groups
}

/// difflib SequenceMatcher.ratio（autojunk=False）。
pub fn sequence_ratio(a: &str, b: &str) -> f64 {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (j, &c) in b_chars.iter().enumerate() {
        b2j.entry(c).or_default().push(j);
    }
    fn longest_match(
        a: &[char],
        b2j: &HashMap<char, Vec<usize>>,
        alo: usize,
        ahi: usize,
        blo: usize,
        bhi: usize,
        j2len: &mut HashMap<usize, usize>,
    ) -> (usize, usize, usize) {
        let mut best_i = alo;
        let mut best_j = blo;
        let mut best_size = 0usize;
        j2len.clear();
        for i in alo..ahi {
            let mut new_j2len: HashMap<usize, usize> = HashMap::new();
            if let Some(js) = b2j.get(&a[i]) {
                for &j in js.iter() {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = j2len.get(&(j.wrapping_sub(1))).copied().unwrap_or(0) + 1;
                    new_j2len.insert(j, k);
                    if k > best_size {
                        best_i = i + 1 - k;
                        best_j = j + 1 - k;
                        best_size = k;
                    }
                }
            }
            *j2len = new_j2len;
        }
        (best_i, best_j, best_size)
    }
    fn matching_sum(
        a: &[char],
        b2j: &HashMap<char, Vec<usize>>,
        queue: &mut Vec<(usize, usize, usize, usize)>,
    ) -> usize {
        let mut total = 0usize;
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        while let Some((alo, ahi, blo, bhi)) = queue.pop() {
            let (i, j, k) = longest_match(a, b2j, alo, ahi, blo, bhi, &mut j2len);
            if k > 0 {
                total += k;
                if alo < i && blo < j {
                    queue.push((alo, i, blo, j));
                }
                if i + k < ahi && j + k < bhi {
                    queue.push((i + k, ahi, j + k, bhi));
                }
            }
        }
        total
    }
    let mut queue = vec![(0, a_chars.len(), 0, b_chars.len())];
    let matches = matching_sum(&a_chars, &b2j, &mut queue);
    let total = a_chars.len() + b_chars.len();
    if total == 0 {
        return 0.0;
    }
    2.0 * matches as f64 / total as f64
}

/// toc_bound.admissible 的 CPU 路径。
pub fn admissible(queries: &[String], candidates: &[String]) -> HashMap<String, Vec<String>> {
    let mut qlist: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for q in queries {
        if seen.insert(q.clone()) {
            qlist.push(q.clone());
        }
    }
    if qlist.is_empty() || candidates.is_empty() {
        return qlist.into_iter().map(|q| (q, Vec::new())).collect();
    }
    let char_counts = |s: &str| -> HashMap<char, usize> {
        let mut m: HashMap<char, usize> = HashMap::new();
        for c in s.chars() {
            *m.entry(c).or_insert(0) += 1;
        }
        m
    };
    let cc: Vec<HashMap<char, usize>> = candidates.iter().map(|c| char_counts(c)).collect();
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    for q in &qlist {
        let bag = char_counts(q);
        let qlen = q.chars().count() as f64;
        let mut hits: Vec<String> = Vec::new();
        for (c, h) in candidates.iter().zip(cc.iter()) {
            let clen = c.chars().count() as f64;
            let ratio = clen / qlen;
            if !(ratio > 0.85 && ratio < 1.15) {
                continue;
            }
            let inter: usize = bag.iter().map(|(ch, &n)| n.min(h.get(ch).copied().unwrap_or(0))).sum();
            if 2.0 * inter as f64 / (qlen + clen) >= 0.92 {
                hits.push(c.clone());
            }
        }
        out.insert(q.clone(), hits);
    }
    out
}

#[derive(Clone)]
struct Node {
    entry: usize,
    candidate: usize,
    weight: f64,
}

fn monotone(mut nodes: Vec<Node>) -> Vec<usize> {
    // 返回 nodes 的下标路径。
    if nodes.is_empty() {
        return Vec::new();
    }
    nodes.sort_by(|a, b| a.entry.cmp(&b.entry).then(a.candidate.cmp(&b.candidate)));
    let n = nodes.len();
    let mut scores = vec![0.0f64; n];
    let mut back = vec![-1i64; n];
    for k in 0..n {
        let mut best_j = -1i64;
        let mut best_score = f64::NEG_INFINITY;
        for j in 0..k {
            if nodes[j].entry < nodes[k].entry && nodes[j].candidate < nodes[k].candidate {
                if scores[j] > best_score {
                    best_score = scores[j];
                    best_j = j as i64;
                }
            }
        }
        scores[k] = nodes[k].weight + if best_j >= 0 { scores[best_j as usize] } else { 0.0 };
        back[k] = best_j;
    }
    let mut k = (0..n).max_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    let mut path = Vec::new();
    loop {
        path.push(k);
        let b = back[k];
        if b < 0 {
            break;
        }
        k = b as usize;
    }
    path.reverse();
    path
}

/// apply(meta, p, raw_pages, log)：返回调整后的概率（hits 的候选置为 ≥0.97）。
pub fn apply(meta: &[MlRecord], p: &mut [f64], raw_pages: &[Value], log: &mut Vec<Value>) {
    let groups = entries(raw_pages);
    let mut lookup: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, r) in meta.iter().enumerate() {
        let key = norm(&r.text);
        if r.label != "content"
            && r.label != "footer"
            && r.label != "figure_title"
            && r.original_label.as_deref() != Some("footer")
            && r.original_label.as_deref() != Some("figure_title")
        {
            let l = key.chars().count();
            if (3..=400).contains(&l) {
                lookup.entry(key).or_default().push(i);
            }
        }
    }
    let queries: Vec<String> = groups
        .iter()
        .flat_map(|g| g.iter().map(|e| norm(&e.text)))
        .filter(|k| k.chars().count() >= 10)
        .collect();
    let candidates: Vec<String> = lookup.keys().cloned().collect();
    let allowed = admissible(&queries, &candidates);
    let mut all_hits: Vec<(usize, i64, usize, usize)> = Vec::new(); // (candidate, printed_offset, toc_page, page)
    let mut summaries: Vec<Value> = Vec::new();
    for group in &groups {
        if group.len() < 6 {
            continue;
        }
        let begin = group.iter().map(|e| e.toc_page).max().unwrap_or(0);
        let end = 100000usize;
        let mut options: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
        let mut votes: HashMap<i64, i64> = HashMap::new();
        let mut votes_order: Vec<i64> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for (j, e) in group.iter().enumerate() {
            let key = norm(&e.text);
            let mut opts: Vec<(usize, f64)> = lookup
                .get(&key)
                .map(|inds| {
                    inds.iter()
                        .copied()
                        .filter(|&i| meta[i].page > begin && meta[i].page < end)
                        .map(|i| (i, 1.0))
                        .collect()
                })
                .unwrap_or_default();
            if opts.is_empty() && key.chars().count() >= 10 {
                for candidate in allowed.get(&key).cloned().unwrap_or_default() {
                    let inds = lookup.get(&candidate).cloned().unwrap_or_default();
                    let ratio = candidate.chars().count() as f64 / key.chars().count() as f64;
                    if !(ratio > 0.85 && ratio < 1.15) {
                        continue;
                    }
                    let sim = sequence_ratio(&key, &candidate);
                    if sim >= 0.92 {
                        for i in inds {
                            if meta[i].page > begin && meta[i].page < end {
                                opts.push((i, sim));
                            }
                        }
                    }
                }
            }
            if opts.is_empty() {
                continue;
            }
            // 投票：同一 key 只投一次。
            if !seen.contains(&key) {
                let mut unique_offsets: Vec<i64> = Vec::new();
                for &(i, _) in &opts {
                    let off = meta[i].page as i64 - e.printed;
                    if !unique_offsets.contains(&off) {
                        unique_offsets.push(off);
                    }
                }
                for off in unique_offsets {
                    let entry = votes.entry(off).or_insert_with(|| {
                        votes_order.push(off);
                        0
                    });
                    *entry += 1;
                }
                seen.insert(key.clone());
            }
            options.insert(j, opts);
        }
        if votes.is_empty() {
            continue;
        }
        // most_common(1)：最高票，平局取先遇到者。
        let mut offset = votes_order[0];
        let mut support = i64::MIN;
        for &off in &votes_order {
            if votes[&off] > support {
                support = votes[&off];
                offset = off;
            }
        }
        if support < 5 || (support as f64) < 0.55 * seen.len() as f64 {
            continue;
        }
        let mut nodes: Vec<Node> = Vec::new();
        for (j, opts) in options.iter() {
            for &(i, sim) in opts {
                if meta[i].page as i64 - group[*j].printed != offset {
                    continue;
                }
                let old = matches!(
                    meta[i].original_label.as_deref(),
                    Some("doc_title") | Some("paragraph_title")
                );
                let confidence = p[i];
                nodes.push(Node {
                    entry: *j,
                    candidate: i,
                    weight: 1.0 + sim + if old { 0.1 } else { 0.0 } + 0.35 * confidence,
                });
            }
        }
        nodes.sort_by(|a, b| a.entry.cmp(&b.entry).then(a.candidate.cmp(&b.candidate)));
        let path_idx = monotone(nodes.clone());
        let path_len = path_idx.len();
        if path_len < 5 || (path_len as f64) < support as f64 * 0.6 {
            continue;
        }
        for idx in path_idx {
            let node = &nodes[idx];
            all_hits.push((
                node.candidate,
                offset,
                group[node.entry].toc_page,
                meta[node.candidate].page,
            ));
        }
        let mut toc_pages: Vec<usize> = group.iter().map(|e| e.toc_page).collect();
        toc_pages.sort_unstable();
        toc_pages.dedup();
        summaries.push(serde_json::json!({
            "toc_pages": toc_pages,
            "offset": offset,
            "support": support,
            "anchors": path_len,
        }));
    }
    // hits 去重：每 candidate 最后一次出现者（python setdefault 取首次）。
    let mut unique: HashMap<usize, (usize, i64, usize, usize)> = HashMap::new();
    for hit in all_hits {
        unique.entry(hit.0).or_insert(hit);
    }
    let mut hits: Vec<(usize, i64, usize, usize)> = unique.into_values().collect();
    hits.sort_by_key(|h| h.0);
    for &(cand, offset, toc_page, page) in &hits {
        let old = p[cand];
        if old < 0.97 {
            p[cand] = p[cand].max(0.97);
            log.push(serde_json::json!({
                "kind": "toc_page_title_anchor",
                "page": page,
                "text": meta[cand].text,
                "source_label": meta[cand].original_label,
                "p_before": old,
                "p_after": p[cand],
                "toc_page": toc_page,
                "printed_offset": offset,
            }));
        }
    }
    if !hits.is_empty() {
        log.push(serde_json::json!({
            "kind": "toc_monotone_alignment",
            "groups": summaries,
            "anchors": hits.len(),
        }));
    }
}