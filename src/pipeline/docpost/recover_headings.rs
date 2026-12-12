use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::block::ResPage;
use super::textutil::{median_or, nfkc, py_isspace, py_trim};
use super::Ctx;

pub const MAJOR: &[&str] = &[
    "abstract",
    "summary",
    "introduction",
    "background",
    "relatedwork",
    "methods",
    "methodology",
    "materialsandmethods",
    "materialandmethods",
    "experimentalprocedures",
    "experimentalsection",
    "results",
    "discussion",
    "resultsanddiscussion",
    "conclusion",
    "conclusions",
    "references",
    "acknowledgments",
    "acknowledgements",
    "acknowledgement",
    "funding",
    "appendix",
    "contents",
    "tableofcontents",
    "摘要",
    "前言",
    "引言",
    "绪论",
    "緒論",
    "目录",
    "目錄",
    "序言",
    "参考文献",
    "參考文獻",
    "致谢",
    "致謝",
    "附录",
    "附錄",
];

const IGNORED: &[&str] = &[
    "header",
    "footer",
    "header_image",
    "footer_image",
    "number",
    "footnote",
    "aside_text",
    "vision_footnote",
    "formula_number",
];

const CN: &str = "一二三四五六七八九十百千零〇两兩";

static RE_UNWRAP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\(?:underline|textbf|textit|textrm|mathrm|text)\s*\{([^{}]*)\}").unwrap()
});
static RE_DOLLAR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\$\s*([^$\\{}^_]+?)\s*\$").unwrap());
static RE_NONWORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w]").unwrap());
static RE_REV: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\s*\(Rev\..*$").unwrap());
static RE_TOC_TAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\s*(?:\.{2,}|…+|·{2,})\s*[\divxlc]+\s*$").unwrap());
static RE_CJK: LazyLock<Regex> = LazyLock::new(|| Regex::new("[\u{4e00}-\u{9fff}]").unwrap());
static RE_FAM_CN_CHAPTER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^第[{CN}\d]+([篇部卷章节節])\s*")).unwrap());
static RE_FAM_EN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(PART|CHAPTER|SECTION)[.\s]+[\dIVXLCDM]+\b").unwrap());
static RE_FAM_CN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^[{CN}]+[、.．]\s*")).unwrap());
static RE_FAM_CN_UPPER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[壹贰貳叁參肆伍陆陸柒捌玖拾佰]+[、.．]\s*").unwrap());
static RE_FAM_CN_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^\\([{CN}]+\\)")).unwrap());
static RE_FAM_STEM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[甲乙丙丁戊己庚辛壬癸][、.]").unwrap());
static RE_FAM_NUM_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\(\d{1,3}\)[.、]?\s*\D").unwrap());
static RE_FAM_NUM_MULTI: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(\d{1,3}(?:[.\-]\d{1,3})+)[.、]?\s*(?:[-–—]\s*|(?=[A-Za-z\u{4e00}-\u{9fff}]))")
        .unwrap()
});
static RE_FAM_NUM_SINGLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\d{1,3}(?:[.、]\s*|\s+)(?=[A-Za-z\u{4e00}-\u{9fff}])").unwrap()
});
static RE_FAM_ROMAN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^[IVXLCDM]+[.)-]\s").unwrap());
static RE_FAM_LETTER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z][.)]\s|^\([A-Za-z]\)\s*").unwrap());
static RE_NUM_SPLIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.\-]").unwrap());
static RE_WORDCHAR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\W_]").unwrap());

pub fn visible(s: &str) -> String {
    let mut s = nfkc(s);
    s = py_trim(&s).to_string();
    if s.contains('\\') {
        for _ in 0..3 {
            s = RE_UNWRAP.replace_all(&s, "$1").into_owned();
        }
    }
    if s.contains('$') {
        s = RE_DOLLAR.replace_all(&s, "$1").into_owned();
    }
    let joined: Vec<&str> = s.split_whitespace().collect();
    joined.join(" ").trim_matches('*').trim_matches(py_isspace).to_string()
}

pub fn key(s: &str) -> String {
    RE_NONWORD.replace_all(&visible(s), "").to_lowercase()
}

pub fn toc_key(s: &str) -> String {
    let mut s = visible(s);
    s = RE_REV.replace_all(&s, "").into_owned();
    s = RE_TOC_TAIL.replace_all(&s, "").into_owned();
    key(&s)
}

pub fn family(s: &str) -> (String, i64) {
    let s = visible(s);
    if let Ok(Some(caps)) = RE_FAM_CN_CHAPTER.captures(&s) {
        let word = caps.get(1).unwrap().as_str().replace('節', "节");
        return (format!("cn_{word}"), 1);
    }
    if let Ok(Some(caps)) = RE_FAM_EN.captures(&s) {
        return (
            format!("en_{}", caps.get(1).unwrap().as_str().to_lowercase()),
            1,
        );
    }
    let is_match = |re: &Regex| re.is_match(&s).unwrap_or(false);
    if is_match(&RE_FAM_CN) {
        return ("cn".into(), 1);
    }
    if is_match(&RE_FAM_CN_UPPER) {
        return ("cn_upper".into(), 1);
    }
    if is_match(&RE_FAM_CN_PAREN) {
        return ("cn_paren".into(), 1);
    }
    if is_match(&RE_FAM_STEM) {
        return ("stem".into(), 1);
    }
    if is_match(&RE_FAM_NUM_PAREN) {
        return ("num_paren".into(), 1);
    }
    if let Ok(Some(caps)) = RE_FAM_NUM_MULTI.captures(&s) {
        let mut ns: Vec<&str> = RE_NUM_SPLIT
            .split(caps.get(1).unwrap().as_str())
            .filter_map(|p| p.ok())
            .collect();
        while ns.len() > 1 && *ns.last().unwrap() == "0" {
            ns.pop();
        }
        return ("num".into(), ns.len() as i64);
    }
    if is_match(&RE_FAM_NUM_SINGLE) {
        return ("num".into(), 1);
    }
    if is_match(&RE_FAM_ROMAN) {
        return ("roman".into(), 1);
    }
    if is_match(&RE_FAM_LETTER) {
        return ("letter".into(), 1);
    }
    if MAJOR.contains(&key(s.trim_end_matches([':', '：'])).as_str()) {
        return ("major".into(), 1);
    }
    let caps = !s.contains(|c: char| c.is_ascii_lowercase())
        && s.chars().filter(|c| c.is_ascii_uppercase()).count() >= 5;
    if caps {
        return ("caps".into(), 1);
    }
    ("plain".into(), 0)
}

pub fn font_value(content: &str, bbox: [i64; 4], width: f64) -> f64 {
    let s = visible(content);
    let h = (bbox[3] - bbox[1]).max(1) as f64;
    let w = (bbox[2] - bbox[0]).max(1) as f64;
    let cjk = s.chars().filter(|&c| ('\u{4e00}'..='\u{9fff}').contains(&c)).count() as f64;
    let spaces = s.chars().filter(|&c| py_isspace(c)).count() as f64;
    let other = s.chars().count() as f64 - spaces - cjk;
    let units = if other != 0.0 { cjk + 0.5 * other } else { cjk };
    let lines = (content.matches('\n').count() as f64 + 1.0).max(
        (1.0f64).max(h * units / w).sqrt().round_ties_even(),
    );
    h / lines / width * 1000.0
}

pub fn block_font(content: &str, bbox: [i64; 4], width: f64) -> f64 {
    font_value(content, bbox, width)
}

#[derive(Clone)]
pub struct Rec {
    pub page: usize,
    pub index: usize,
    pub text: String,
    pub key: String,
    pub family: (String, i64),
    pub font: f64,
    pub visual: Value,
    pub x: f64,
    pub y: f64,
    pub right: f64,
    pub bottom: f64,
    pub height: f64,
    pub width: f64,
    pub is_heading: bool,
}

pub fn blk<'a>(results: &'a [ResPage], r: &Rec) -> &'a super::block::Block {
    &results[r.page].blocks[r.index]
}
pub fn blk_mut<'a>(results: &'a mut [ResPage], r: &Rec) -> &'a mut super::block::Block {
    &mut results[r.page].blocks[r.index]
}

pub fn make_records(results: &[ResPage], headings_only: bool) -> Vec<Rec> {
    let mut records = Vec::new();
    for (pi, p) in results.iter().enumerate() {
        let width = p.width() as f64;
        let height = p.height() as f64;
        for (bi, b) in p.blocks.iter().enumerate() {
            if headings_only && b.label != "paragraph_title" && b.label != "doc_title" {
                continue;
            }
            if (IGNORED.contains(&b.label.as_str())
                && b.label != "header"
                && b.label != "aside_text")
                || b.content.is_empty()
                || b.content.chars().all(py_isspace)
            {
                continue;
            }
            let visual = b
                .extra
                .get("_visual_font")
                .cloned()
                .unwrap_or(Value::Null);
            let has_visual = !visual.is_null();
            let font_v = if has_visual {
                visual
                    .get("font")
                    .and_then(|v| v.as_f64())
                    .unwrap_or_else(|| block_font(&b.content, b.bbox, width))
            } else {
                block_font(&b.content, b.bbox, width)
            };
            let s = visible(&b.content);
            records.push(Rec {
                page: pi,
                index: bi,
                key: key(&s),
                family: family(&s),
                font: font_v,
                visual: if has_visual { visual } else { json!({}) },
                x: b.bbox[0] as f64 / width * 1000.0,
                y: b.bbox[1] as f64 / height,
                right: b.bbox[2] as f64 / width * 1000.0,
                bottom: b.bbox[3] as f64 / height,
                height: (b.bbox[3] - b.bbox[1]) as f64 / width * 1000.0,
                width,
                is_heading: b.label == "paragraph_title" || b.label == "doc_title",
                text: s,
            });
        }
    }
    records
}

pub fn text_len(s: &str) -> usize {
    s.chars().count()
}

/// recover() 的提案记录。
pub struct Proposal {
    pub rec: Rec,
    pub reason: String,
    pub body_font: f64,
    pub body_density: Option<f64>,
    pub peer_density: Option<f64>,
    pub original_label: String,
    pub peers: Vec<(usize, usize)>,
}

fn similar_close(
    peers: &[Rec],
    r: &Rec,
    peer_indices: &[(usize, usize)],
) -> (Vec<Rec>, Vec<Rec>, Vec<(usize, usize)>, Vec<(usize, usize)>) {
    if peers.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let rf = r.font.max(1.0);
    let mut similar_idx: Vec<usize> = Vec::new();
    for (k, p) in peers.iter().enumerate() {
        let ratio = rf / p.font.max(1.0);
        if (ratio.ln()).abs() < 0.21 && (r.x - p.x).abs() < 45.0 {
            similar_idx.push(k);
        }
    }
    let mut close_idx = similar_idx.clone();
    close_idx.sort_by(|&a, &b2| {
        let (pa, pb) = (&peers[a], &peers[b2]);
        (pa.page as i64 - r.page as i64)
            .abs()
            .cmp(&(pb.page as i64 - r.page as i64).abs())
            .then(
                (pa.index as i64 - r.index as i64)
                    .abs()
                    .cmp(&(pb.index as i64 - r.index as i64).abs()),
            )
    });
    close_idx.truncate(8);
    (
        similar_idx.iter().map(|&k| peers[k].clone()).collect(),
        close_idx.iter().map(|&k| peers[k].clone()).collect(),
        similar_idx.iter().map(|&k| peer_indices[k]).collect(),
        close_idx.iter().map(|&k| peer_indices[k]).collect(),
    )
}

static RE_TOC_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(.{3,180}?)\s*(?:\.{2,}|…+|·{2,})\s*[\divxlc]+\s*$").unwrap()
});
static RE_CONTENTS_TITLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:table\s+of\s+contents|contents|目\s*[录錄])(?:\b|\s|[(:：]|$)")
        .unwrap()
});
static RE_LETTER_WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z][A-Za-z'-]*").unwrap());
static RE_STATUS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"适用|適用|不适用|不適用|单位[:：]|單位[:：]|币种[:：]|幣種[:：]").unwrap()
});

pub fn propose(results: &mut [ResPage]) -> Vec<Proposal> {
    let records = make_records(results, false);
    let heads: Vec<&Rec> = records.iter().filter(|r| r.is_heading).collect();
    let mut header_repeats: HashMap<String, i64> = HashMap::new();
    for r in &records {
        if blk(results, r).label == "header" {
            *header_repeats.entry(r.key.clone()).or_insert(0) += 1;
        }
    }
    let mut byfamily: HashMap<(String, i64), Vec<usize>> = HashMap::new();
    let mut bykey: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, r) in records.iter().enumerate() {
        if r.is_heading {
            byfamily.entry(r.family.clone()).or_default().push(idx);
            bykey.entry(r.key.clone()).or_default().push(idx);
        }
    }
    let mut pagebody: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut bodydensity: HashMap<bool, Vec<f64>> = HashMap::new();
    for r in &records {
        if blk(results, r).label == "text" && text_len(&r.text) > 100 {
            pagebody.entry(r.page).or_default().push(r.font);
            if !r.visual.as_object().map(|o| o.is_empty()).unwrap_or(true) {
                let cjk = RE_CJK.is_match(&r.text).unwrap_or(false);
                if let Some(d) = r.visual.get("density").and_then(|v| v.as_f64()) {
                    bodydensity.entry(cjk).or_default().push(d);
                }
            }
        }
    }
    let allbody: Vec<f64> = pagebody.values().flat_map(|v| v.iter().copied()).collect();
    let bodymedian = if allbody.is_empty() {
        20.0
    } else {
        median_or(&allbody, 20.0)
    };
    let mut toc: HashMap<String, String> = HashMap::new();
    let mut tocpages: HashSet<usize> = HashSet::new();
    let mut page_records: HashMap<usize, Vec<usize>> = HashMap::new();
    for (idx, r) in records.iter().enumerate() {
        page_records.entry(r.page).or_default().push(idx);
    }
    let first_n = (records.len() / 5).max(80);
    for r in records.iter().take(first_n) {
        if blk(results, r).label != "content" {
            continue;
        }
        for line in blk(results, r).content.lines() {
            if let Ok(Some(caps)) = RE_TOC_LINE.captures(line) {
                let title = caps.get(1).unwrap().as_str().to_string();
                toc.insert(key(&title), title);
                tocpages.insert(r.page);
            }
        }
    }
    let explicit_limit = (results.len() / 4 + 3).min(40);
    for (&pi, rr) in &page_records {
        if pi > explicit_limit {
            continue;
        }
        let explicit = rr.iter().any(|&i| {
            let r = &records[i];
            text_len(&r.text) < 100
                && RE_CONTENTS_TITLE.is_match(&r.text).unwrap_or(false)
        });
        let dense = rr
            .iter()
            .filter(|&&i| !matches!(records[i].family.0.as_str(), "plain" | "caps" | "major"))
            .count()
            >= 6
            && rr.iter().filter(|&&i| text_len(&records[i].text) > 200).count() <= 1;
        if explicit || (tocpages.contains(&(pi.wrapping_sub(1))) && dense) {
            tocpages.insert(pi);
        }
    }
    for (&pi, rr) in &page_records {
        let numbered: Vec<usize> = rr
            .iter()
            .copied()
            .filter(|&i| records[i].family.0 == "num" && text_len(&records[i].text) < 180)
            .collect();
        let repeated = numbered
            .iter()
            .filter(|&&i| {
                bykey
                    .get(&records[i].key)
                    .map(|v| v.iter().any(|&j| records[j].page != pi))
                    .unwrap_or(false)
            })
            .count();
        if numbered.len() >= 8
            && (repeated as f64) >= numbered.len() as f64 * 0.6
            && rr.iter().all(|&i| text_len(&records[i].text) <= 200)
        {
            tocpages.insert(pi);
        }
    }
    for &pi in &tocpages {
        let Some(rr) = page_records.get(&pi) else {
            continue;
        };
        let numbered = rr
            .iter()
            .filter(|&&i| !matches!(records[i].family.0.as_str(), "plain" | "caps" | "major"))
            .count();
        let dotlines: usize = rr
            .iter()
            .map(|&i| {
                let content = &blk(results, &records[i]).content;
                let mut count = 0usize;
                let mut rest = content.as_str();
                while let Some(pos) = find_dot_leader_number(rest) {
                    count += 1;
                    rest = &rest[pos..];
                }
                count
            })
            .sum();
        let body_paragraph = rr.iter().any(|&i| {
            let r = &records[i];
            blk(results, r).label == "text"
                && text_len(&r.text) > 400
                && !blk(results, r).content.contains('\n')
                && !r.text.contains("...")
        });
        if numbered.max(dotlines) >= 5 && !body_paragraph {
            for &i in rr {
                let r = &records[i];
                if r.is_heading && !matches!(r.family.0.as_str(), "plain" | "caps" | "major") {
                    // 对应 b._toc_entry = True（通过块 extra 记录）。
                    results[r.page].blocks[r.index]
                        .extra
                        .insert("_toc_entry".to_string(), Value::Bool(true));
                }
            }
        }
        for &i in rr {
            let r = &records[i];
            if !matches!(r.family.0.as_str(), "plain" | "caps" | "major")
                && text_len(&r.text) <= 220
            {
                toc.insert(toc_key(&r.text), r.text.clone());
            }
        }
    }
    let mut proposals: Vec<Proposal> = Vec::new();
    let mut page_body: HashMap<usize, f64> = HashMap::new();
    let mut body_density: HashMap<bool, Option<f64>> = HashMap::new();
    for (i, r) in records.iter().enumerate() {
        let b = blk(results, r);
        let s = &r.text;
        let (k, depth) = (&r.family.0, r.family.1);
        let slen = text_len(s);
        if !matches!(
            b.label.as_str(),
            "text" | "header" | "figure_title" | "aside_text" | "vertical_text"
        ) || !(3..=260).contains(&slen)
            || b.content.matches('\n').count() > 3
        {
            continue;
        }
        if b.label == "header"
            && (*header_repeats.get(&r.key).unwrap_or(&0) > 3 || slen > 120)
        {
            continue;
        }
        if tocpages.contains(&r.page) && k != "major" {
            continue;
        }
        if !s.chars().any(|c| c.is_ascii_alphabetic() || ('\u{4e00}'..='\u{9fff}').contains(&c)) {
            continue;
        }
        if RE_FIGURE_PFX.is_match(s).unwrap_or(false) {
            continue;
        }
        if RE_BAD_WORDS.is_match(s).unwrap_or(false) {
            continue;
        }
        if RE_BAD_START.is_match(s).unwrap_or(false) {
            continue;
        }
        if RE_BAD_MID.is_match(s).unwrap_or(false) {
            continue;
        }
        if [
            "说明",
            "說明",
            "其他说明",
            "其他說明",
            "注意",
            "note",
            "notes",
            "example",
            "examples",
            "considerations",
        ]
        .contains(&key(s.trim_end_matches([':', '：'])).as_str())
        {
            continue;
        }
        if s.ends_with([';', '；', ',', '，']) {
            continue;
        }
        let stripped = s.trim_end_matches(['。', '.', ';', '；']);
        let sentence_marks = stripped.chars().filter(|&c| matches!(c, '。' | '；' | ';')).count();
        if sentence_marks > 0 || count_sentence_upper(s) > 1 {
            continue;
        }
        if RE_DOT_NUM_END.is_match(s).unwrap_or(false) {
            continue;
        }
        // following 语境。
        let mut nextrec: Option<&Rec> = None;
        let mut has_status_response = false;
        for nr in records.iter().skip(i + 1).take(8) {
            if nr.page > r.page + 1 {
                break;
            }
            let nlabel = blk(results, nr).label.clone();
            if IGNORED.contains(&nlabel.as_str()) {
                continue;
            }
            if text_len(&nr.text) < 70 && RE_STATUS.is_match(&nr.text).unwrap_or(false) {
                has_status_response = true;
                continue;
            }
            nextrec = Some(nr);
            break;
        }
        let following = has_status_response
            || nextrec.map(|nr| {
                nr.page <= r.page + 1
                    && (matches!(
                        blk(results, nr).label.as_str(),
                        "table" | "image" | "chart" | "figure"
                    ) || nr.is_heading
                        || (matches!(
                            blk(results, nr).label.as_str(),
                            "text" | "abstract" | "reference_content"
                        ) && text_len(&nr.text) >= 45))
            })
            .unwrap_or(false);
        if !following {
            continue;
        }
        if !page_body.contains_key(&r.page) {
            let v = pagebody.get(&r.page).cloned().unwrap_or_default();
            let median = if v.is_empty() {
                bodymedian
            } else {
                median_or(&v, bodymedian)
            };
            page_body.insert(r.page, median);
        }
        let body = page_body[&r.page];
        if b.label == "header" && r.font < body * 1.08 && k != "major" {
            continue;
        }
        let peer_idx = byfamily.get(&r.family).cloned().unwrap_or_default();
        let peers: Vec<Rec> = peer_idx.iter().map(|&j| records[j].clone()).collect();
        let peer_refs: Vec<(usize, usize)> =
            peer_idx.iter().map(|&j| (records[j].page, records[j].index)).collect();
        let (_similar, close, _sim_refs, close_refs) = similar_close(&peers, r, &peer_refs);
        let punctuation = RE_END_PUNCT.is_match(s).unwrap_or(false);
        let punct_ok = !punctuation
            || (close.len() >= 3
                && close.iter().filter(|p| RE_END_PUNCT.is_match(&p.text).unwrap_or(false)).count() as f64
                    >= close.len() as f64 * 0.4);
        let mut reason: Option<&str> = None;
        let cjk = RE_CJK.is_match(s).unwrap_or(false);
        let density = r.visual.get("density").and_then(|v| v.as_f64());
        let body_d = *body_density.entry(cjk).or_insert_with(|| {
            let v = bodydensity.get(&cjk).cloned().unwrap_or_default();
            if v.is_empty() {
                None
            } else {
                Some(median_or(&v, 0.0))
            }
        });
        let peer_ds: Vec<f64> = close
            .iter()
            .filter(|p| !p.visual.as_object().map(|o| o.is_empty()).unwrap_or(true))
            .filter_map(|p| p.visual.get("density").and_then(|v| v.as_f64()))
            .collect();
        let peer_d = if peer_ds.is_empty() {
            None
        } else {
            Some(median_or(&peer_ds, 0.0))
        };
        if toc.len() >= 4 && toc.contains_key(&toc_key(s)) && !tocpages.contains(&r.page) {
            reason = Some("toc_exact");
        } else if !matches!(k.as_str(), "plain" | "caps")
            && bykey.contains_key(&r.key)
            && r.font >= body * 1.2
            && bykey[&r.key].iter().any(|&j| {
                let p = &records[j];
                ((r.font.max(1.0)) / p.font.max(1.0)).ln().abs() < 0.18
            })
        {
            reason = Some("repeated_heading");
        } else if (k == "major"
            || MAJOR.contains(
                &key(&strip_number_prefix(s).trim_end_matches([':', '：'])).as_str(),
            ) && slen <= 60)
            && !punctuation
            && r.font >= body * 0.85
        {
            reason = Some("common_section");
        } else if k.starts_with("cn_章")
            || k.starts_with("cn_篇")
            || k.starts_with("cn_部")
            || k.starts_with("en_chapter")
            || k.starts_with("en_part")
        {
            if slen <= 90
                && !punctuation
                && r.font >= body * 1.15
                && !RE_INTRO_VERB.is_match(s).unwrap_or(false)
            {
                reason = Some("explicit_chapter_title");
            }
        } else if !matches!(k.as_str(), "plain" | "caps" | "major")
            && peers.len() >= 3
            && close.len() >= 2
            && punct_ok
        {
            let mut english_ok = cjk || (k == "num" && depth >= 2)
                || (r.font >= body * 1.2 && k != "letter" && k != "num_paren");
            if !cjk
                && (punctuation
                    || RE_MODAL.is_match(s).unwrap_or(false))
            {
                english_ok = false;
            }
            let runin = RE_RUNIN.is_match(s).unwrap_or(false);
            let statement = slen > 55 && RE_STATEMENT.is_match(s).unwrap_or(false);
            let lines = r
                .visual
                .get("lines")
                .and_then(|v| v.as_f64())
                .unwrap_or(r.height / r.font);
            if english_ok
                && !runin
                && !statement
                && slen <= 220
                && (lines <= 2.4 || k.starts_with("cn_") || k.starts_with("en_"))
            {
                reason = Some("numbered_siblings");
            }
        } else if matches!(k.as_str(), "caps" | "plain")
            && !punctuation
            && slen <= 150
        {
            let alpha: Vec<&str> = RE_LETTER_WORD
                .find_iter(s)
                .filter_map(|m| m.ok())
                .map(|m| m.as_str())
                .filter(|t| {
                    !matches!(
                        t.to_lowercase().as_str(),
                        "a" | "an" | "the" | "of" | "in" | "on" | "for" | "to" | "and" | "or"
                            | "with" | "by" | "as" | "at"
                    )
                })
                .collect();
            let titlecase = alpha.len() >= 2
                && alpha
                    .iter()
                    .filter(|t| t.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
                    .count() as f64
                    >= alpha.len() as f64 * 0.85;
            let strong = r.font >= body * 1.23
                && close.len() >= 3
                && alpha.len() >= 2
                && (k == "caps" || titlecase);
            let separated = match i.checked_sub(1).map(|j| &records[j]) {
                None => true,
                Some(prev) => prev.page != r.page || r.y - prev.bottom > 0.008,
            };
            if strong && separated {
                reason = Some("typographic_siblings");
            }
        }
        if let (Some(density_v), Some(body_d_v), Some(peer_d_v)) = (density, body_d, peer_d) {
            if peer_d_v > body_d_v * 1.22 {
                if !matches!(reason, Some("toc_exact") | Some("common_section"))
                    && density_v < (peer_d_v + body_d_v) / 2.0
                {
                    reason = None;
                }
                if reason.is_none()
                    && cjk
                    && slen <= 90
                    && punct_ok
                    && close.len() >= 3
                    && density_v >= peer_d_v * 0.9
                    && density_v >= body_d_v * 1.25
                    && r.font >= body * 0.9
                {
                    if !RE_VISUAL_BAD.is_match(s).unwrap_or(false) {
                        reason = Some("visual_bold_siblings");
                    }
                }
            }
        }
        if let Some(reason) = reason {
            let peers_field = if !close_refs.is_empty() {
                close_refs.clone()
            } else if let Some(bk) = bykey.get(&r.key) {
                bk.iter().map(|&j| (records[j].page, records[j].index)).collect()
            } else {
                peer_refs.clone()
            };
            proposals.push(Proposal {
                rec: r.clone(),
                reason: reason.to_string(),
                body_font: body,
                body_density: body_d,
                peer_density: peer_d,
                original_label: b.label.clone(),
                peers: peers_field,
            });
        }
    }
    proposals
}

macro_rules! static_re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}
static_re!(RE_FIGURE_PFX, r"(?i)^(?:Figure|Fig\.?|Table|Exhibit|Equation|图|圖|表)\s*[\d一二三四五六七八九十]+");
static_re!(RE_BAD_WORDS, r"(?i)https?://|www\.|\bISBN\b|©|copyright|all rights reserved|版权所有|版權所有|不适用|不適用|□|☐|☑|√|✓|=");
static_re!(RE_BAD_START, r"(?i)^(?:[•●▪■◆]|[-–—]\s|see\s+also\b|related\s+(?:tasks?|concepts?|references?)\b|for\s+example\b|where\b|dear\b|by\s+[A-Z]|edited\s+by\b)");
static_re!(RE_BAD_MID, r"\s[><]\s|\[.{1,20}\]|____|\b(?:REPORT BIBLIOGRAPHY|SEARCH CONTROL)\b");
static_re!(RE_END_PUNCT, r"[。.!?]$");
static_re!(RE_DOT_NUM_END, r"\.{3,}\s*\d+$");
static_re!(RE_INTRO_VERB, r"(?i)介绍了|介紹了|讲解了|講解了|讨论了|討論了|\b(?:describes|discusses|provides|presents)\b");
static_re!(RE_MODAL, r"(?i)\b(?:shall|will|should|must|may|is|are|was|were|have|has|can|cannot)\b");
static_re!(RE_RUNIN, r"[:：].{12}");
static_re!(RE_STATEMENT, r"[,，].*[,，]|(?:如本|如果|我们|我們|本公司将|本人将)");
static_re!(RE_VISUAL_BAD, r"[:：].{12}|[。;；].+|[,，].*[,，]|(?:如本|如果|我们|我們|本公司将|本人将)");

fn find_dot_leader_number(text: &str) -> Option<usize> {
    // findall 语义：返回匹配结束位置。
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?:\.{2,}|…+|·{2,})\s*\d+").unwrap());
    RE.find(text).ok().flatten().map(|m| m.end())
}

fn count_sentence_upper(s: &str) -> usize {
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.!?]\s+[A-Z]").unwrap());
    RE.find_iter(s).filter_map(|m| m.ok()).count()
}

fn strip_number_prefix(s: &str) -> String {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\d+(?:\.\d+)*[.)、]?\s*").unwrap());
    RE.replace(s, "").into_owned()
}

pub fn is_recovered(b: &super::block::Block) -> bool {
    b.extra.contains_key("_recovered_heading")
}

pub fn attach_visual_map(
    results: &mut [ResPage],
    visual: &HashMap<(usize, [i64; 4]), Value>,
) {
    for (pi, p) in results.iter_mut().enumerate() {
        for b in p.blocks.iter_mut() {
            if let Some(f) = visual.get(&(pi, b.bbox)) {
                b.extra.insert("_visual_font".to_string(), f.clone());
            }
        }
    }
}

static RE_METADATA: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:report\s+)?prepared\s+by|conducted\s+by|submitted\s+by|edited\s+by|reproductions?\s+supplied\s+by|permission\s+to\s+reproduce|this\s+document\s+has\s+been\s+reproduced)")
        .unwrap()
});
static RE_CHAPTER_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)^(?:(?:CHAPTER|SECTION|PART)[.\s]+[\dIVXLCDM]+(?:\.\d+)*[.:]?|第[{CN}\d]+[篇部卷章节節])$"
    ))
    .unwrap()
});
static RE_COVER_TITLE_PFX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:TITLE|AUTHOR|INSTITUTION|DOCUMENT|DEPARTMENT|COPYRIGHT)\b").unwrap());
static RE_REPORT_OF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:The\s+)?(?:Final|Technical|Annual)\s+Report\s+(?:of|on|for)\b").unwrap()
});
static RE_NONLETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^A-Za-z]").unwrap());
static RE_PART_COMPONENT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^第.+?部分").unwrap());

fn letters_only(s: &str) -> String {
    RE_NONLETTER.replace_all(s, "").into_owned()
}

fn py_isupper_str(s: &str) -> bool {
    let mut any = false;
    for c in s.chars() {
        if c.is_lowercase() {
            return false;
        }
        if c.is_uppercase() {
            any = true;
        }
    }
    any
}

pub fn recover(results: &mut [ResPage], log: &mut Vec<Value>) -> Vec<Proposal> {
    recover_cover_and_metadata(results, log);
    // 章节号与章节名分块合并。
    for pi in 0..results.len() {
        let width = results[pi].width() as f64;
        let height = results[pi].height() as f64;
        let blocks_idx: Vec<usize> = (0..results[pi].blocks.len()).collect();
        let kept: Vec<usize> = blocks_idx
            .iter()
            .copied()
            .filter(|&bi| {
                let b = &results[pi].blocks[bi];
                (!IGNORED.contains(&b.label.as_str())
                    || b.label == "header"
                    || b.label == "aside_text")
                    && !b.content.trim_matches(py_isspace).is_empty()
            })
            .collect();
        for w in kept.windows(2) {
            let (ai, bi2) = (w[0], w[1]);
            let (a_label_ok, b_label_ok) = {
                let a = &results[pi].blocks[ai];
                let b = &results[pi].blocks[bi2];
                let ok = |l: &str| {
                    matches!(
                        l,
                        "text" | "figure_title" | "paragraph_title" | "doc_title" | "header"
                            | "aside_text"
                    )
                };
                (ok(&a.label), ok(&b.label))
            };
            if !a_label_ok || !b_label_ok {
                continue;
            }
            let prefix = visible(&results[pi].blocks[ai].content.clone());
            let name = visible(&results[pi].blocks[bi2].content.clone());
            if !RE_CHAPTER_PREFIX.is_match(&prefix).unwrap_or(false) {
                continue;
            }
            let nlen = text_len(&name);
            if !(4..=180).contains(&nlen) || RE_END_PUNCT.is_match(&name).unwrap_or(false) {
                continue;
            }
            let letters = letters_only(&name);
            if !(py_isupper_str(&letters) && !letters.is_empty())
                && !RE_CJK.is_match(&name).unwrap_or(false)
            {
                continue;
            }
            let ah = block_font(
                &results[pi].blocks[ai].content.clone(),
                results[pi].blocks[ai].bbox,
                width,
            );
            let bh = block_font(
                &results[pi].blocks[bi2].content.clone(),
                results[pi].blocks[bi2].bbox,
                width,
            );
            let a_bbox = results[pi].blocks[ai].bbox;
            let b_bbox = results[pi].blocks[bi2].bbox;
            if bh < ah * 0.7
                || bh > ah * 2.6
                || b_bbox[1] < a_bbox[3]
                || (b_bbox[1] - a_bbox[3]) as f64 / height > 0.08
            {
                continue;
            }
            let old_b = results[pi].blocks[bi2].content.clone();
            let new_a = format!(
                "{}\n{}",
                py_trim(&results[pi].blocks[ai].content.clone()),
                py_trim(&old_b)
            );
            results[pi].blocks[ai].content = new_a;
            results[pi].blocks[bi2].content = String::new();
            results[pi].blocks[bi2].label = "text".to_string();
            if !matches!(
                results[pi].blocks[ai].label.as_str(),
                "paragraph_title" | "doc_title"
            ) {
                results[pi].blocks[ai].label = "paragraph_title".to_string();
                results[pi].blocks[ai].title_level = Some(1);
            }
            log.push(json!({
                "kind": "chapter_subtitle_joined",
                "page": pi + 1,
                "prefix": prefix,
                "subtitle": old_b,
            }));
        }
    }
    prepare_toc_anchors(results, log);
    let proposals = propose(results);
    for p in &proposals {
        let b = &mut results[p.rec.page].blocks[p.rec.index];
        b.label = "paragraph_title".to_string();
        b.title_level = Some(1);
        b.extra.insert(
            "_recovered_heading".to_string(),
            json!({ "reason": p.reason, "original_label": p.original_label }),
        );
        log.push(json!({
            "kind": "body_heading_recovered",
            "page": p.rec.page + 1,
            "block": p.rec.index,
            "text": b.content,
            "original_label": p.original_label,
            "reason": p.reason,
            "font": p.rec.font,
            "body_font": p.body_font,
            "visual": p.rec.visual,
            "body_density": p.body_density,
            "peer_density": p.peer_density,
        }));
    }
    proposals
}

pub fn recover_cover_and_metadata(results: &mut [ResPage], log: &mut Vec<Value>) {
    for pi in 0..results.len() {
        for bi in 0..results[pi].blocks.len() {
            if matches!(
                results[pi].blocks[bi].label.as_str(),
                "doc_title" | "paragraph_title"
            ) && RE_METADATA.is_match(py_trim_start_str(&visible(&results[pi].blocks[bi].content.clone())).trim_start_matches("* "))
                .unwrap_or(false)
            {
                let text = results[pi].blocks[bi].content.clone();
                results[pi].blocks[bi].label = "text".to_string();
                log.push(json!({
                    "kind": "publication_metadata_demoted",
                    "page": pi + 1,
                    "text": text,
                }));
            }
        }
    }
    for pi in 0..results.len().min(3) {
        let height = results[pi].height() as f64;
        let width = results[pi].width() as f64;
        let blocks: Vec<usize> = (0..results[pi].blocks.len())
            .filter(|&bi| {
                let b = &results[pi].blocks[bi];
                !b.content.chars().all(py_isspace)
                    && matches!(b.label.as_str(), "text" | "header" | "paragraph_title" | "doc_title")
            })
            .collect();
        if blocks.len() > 16
            || blocks.iter().map(|&bi| text_len(&results[pi].blocks[bi].content)).sum::<usize>() > 2500
        {
            continue;
        }
        for (pos, &bi) in blocks.iter().enumerate() {
            let b = &results[pi].blocks[bi];
            let s = visible(&b.content);
            let letters = letters_only(&s);
            if !matches!(b.label.as_str(), "text" | "header")
                || !(60..=220).contains(&text_len(&s))
                || b.content.matches('\n').count() < 1
                || !(py_isupper_str(&letters) && !letters.is_empty())
            {
                continue;
            }
            if b.bbox[1] as f64 / height > 0.35
                || ((b.bbox[0] + b.bbox[2]) as f64 / 2.0 / width - 0.5).abs() > 0.18
            {
                continue;
            }
            if RE_COVER_TITLE_PFX.is_match(&s).unwrap_or(false) {
                continue;
            }
            let visual_font = |results: &[ResPage], bi: usize| -> f64 {
                results[pi].blocks[bi]
                    .extra
                    .get("_visual_font")
                    .and_then(|v| v.get("font"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or_else(|| {
                        block_font(
                            &results[pi].blocks[bi].content,
                            results[pi].blocks[bi].bbox,
                            width,
                        )
                    })
            };
            let f = visual_font(results, bi);
            let has_bigger_doc = blocks.iter().any(|&a| {
                let ab = &results[pi].blocks[a];
                ab.label == "doc_title"
                    && ab.bbox[1] < results[pi].blocks[bi].bbox[1]
                    && visual_font(results, a) > f * 1.2
            });
            if has_bigger_doc {
                continue;
            }
            let mut target = bi;
            if pos > 0 {
                let ai = blocks[pos - 1];
                let prefix = visible(&results[pi].blocks[ai].content.clone());
                let pl = letters_only(&prefix);
                if text_len(&prefix) < 80
                    && py_isupper_str(&pl)
                    && !pl.is_empty()
                    && prefix.ends_with(':')
                    && {
                        let gap = (results[pi].blocks[bi].bbox[1]
                            - results[pi].blocks[ai].bbox[3])
                            as f64
                            / height;
                        gap > 0.0 && gap < 0.08
                    }
                {
                    let merged = format!(
                        "{}\n{}",
                        py_trim(&results[pi].blocks[ai].content.clone()),
                        py_trim(&results[pi].blocks[bi].content.clone())
                    );
                    results[pi].blocks[ai].content = merged;
                    results[pi].blocks[bi].content = String::new();
                    results[pi].blocks[bi].label = "text".to_string();
                    target = ai;
                }
            }
            results[pi].blocks[target].label = "doc_title".to_string();
            results[pi].blocks[target].title_level = Some(0);
            let target_text = results[pi].blocks[target].content.clone();
            log.push(json!({
                "kind": "cover_heading_recovered",
                "page": pi + 1,
                "text": target_text,
            }));
            for &a in &blocks {
                if a == target {
                    continue;
                }
                if matches!(
                    results[pi].blocks[a].label.as_str(),
                    "doc_title" | "paragraph_title"
                ) && RE_REPORT_OF.is_match(&visible(&results[pi].blocks[a].content.clone()))
                    .unwrap_or(false)
                {
                    let text = results[pi].blocks[a].content.clone();
                    results[pi].blocks[a].label = "text".to_string();
                    log.push(json!({
                        "kind": "cover_metadata_demoted",
                        "page": pi + 1,
                        "text": text,
                    }));
                }
            }
            break;
        }
    }
}

fn py_trim_start_str(s: &str) -> &str {
    s.trim_start_matches(py_isspace)
}

static RE_TOC_ANCHOR_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(.{3,220}?)\s*(?:\.{2,}|…+|·{2,})\s*([\divxlc]+)\s*$").unwrap()
});
static RE_TOC_CAPTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:fig(?:ure)?[.\s]*\d|table\s*\d|[图圖表]\s*[\d一二三四五六七八九十])")
        .unwrap()
});
static RE_TOC_SHORT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)^(?:(?:CHAPTER|SECTION|PART)[.\s]+[\dIVXLCDM]+\s*[-:—]?\s*|第[{CN}\d]+[篇部卷章节節]\s*|\d+(?:\.\d+)*[.、]?\s+)"
    ))
    .unwrap()
});

pub fn prepare_toc_anchors(results: &mut [ResPage], log: &mut Vec<Value>) {
    let limit = (results.len() / 5).max(10).min(40);
    let mut entries: Vec<(String, usize)> = Vec::new();
    for pi in 0..results.len().min(limit) {
        for b in &results[pi].blocks {
            if b.label != "content" {
                continue;
            }
            for line in b.content.lines() {
                if let Ok(Some(caps)) = RE_TOC_ANCHOR_LINE.captures(line) {
                    let title = caps.get(1).unwrap().as_str().trim().to_string();
                    if !RE_TOC_CAPTION.is_match(&title).unwrap_or(false) {
                        entries.push((title, pi));
                    }
                }
            }
        }
    }
    if entries.len() < 6 {
        return;
    }
    let mut kinds: HashMap<String, i64> = HashMap::new();
    for (s, _) in &entries {
        *kinds.entry(family(s).0).or_insert(0) += 1;
    }
    let has_chapters = ["cn_章", "en_chapter", "en_section"]
        .iter()
        .any(|k| kinds.get(*k).copied().unwrap_or(0) >= 2);
    let has_parts = kinds.get("en_part").copied().unwrap_or(0) >= 2
        || kinds.get("cn_篇").copied().unwrap_or(0) >= 2;
    let mut aliases: HashMap<String, Vec<(i64, usize)>> = HashMap::new();
    for (s, pi) in &entries {
        let (k, d) = family(s);
        let level: Option<i64> = match k.as_str() {
            "en_part" | "cn_篇" | "cn_部" => Some(2),
            "cn_章" | "en_chapter" | "en_section" => Some(2 + has_parts as i64),
            "cn_节" | "cn" => Some(2 + has_chapters as i64 + has_parts as i64),
            "cn_paren" => Some(3 + has_chapters as i64 + has_parts as i64),
            "num" => Some(1 + d + has_parts as i64),
            "caps" | "major" => Some(2),
            _ => None,
        };
        let Some(level) = level else { continue };
        aliases.entry(toc_key(s)).or_default().push((level, *pi));
        let short = RE_TOC_SHORT.replace(s, "").into_owned();
        if text_len(&key(&short)) >= 5 {
            aliases.entry(toc_key(&short)).or_default().push((level, *pi));
        }
    }
    let records = make_records(results, false);
    let mut repeated_headers: HashMap<String, i64> = HashMap::new();
    for r in &records {
        if blk(results, r).label == "header" {
            *repeated_headers.entry(r.key.clone()).or_insert(0) += 1;
        }
    }
    let toc_pages: HashSet<usize> = entries.iter().map(|(_, pi)| *pi).collect();
    let mut matches: Vec<(Rec, i64)> = Vec::new();
    for r in &records {
        let label = blk(results, r).label.clone();
        if !matches!(
            label.as_str(),
            "paragraph_title" | "doc_title" | "text" | "header" | "figure_title" | "aside_text"
        ) {
            continue;
        }
        if toc_pages.contains(&r.page) || RE_TOC_CAPTION.is_match(&r.text).unwrap_or(false) {
            continue;
        }
        if label == "header" && repeated_headers.get(&r.key).copied().unwrap_or(0) > 1 {
            continue;
        }
        let choices = aliases.get(&toc_key(&r.text)).cloned().unwrap_or_default();
        let levels: HashSet<i64> = choices
            .iter()
            .filter(|&&(_, pi)| pi < r.page)
            .map(|&(l, _)| l)
            .collect();
        if levels.len() != 1 {
            continue;
        }
        if r.family.0 == "major" && r.page < 2 && label == "doc_title" {
            continue;
        }
        matches.push((r.clone(), *levels.iter().next().unwrap()));
    }
    if matches.len() < 6
        || matches.iter().map(|(r, _)| r.page).collect::<HashSet<_>>().len() < 4
    {
        return;
    }
    for (r, level) in &matches {
        let hint = (*level).min(6);
        let b = &mut results[r.page].blocks[r.index];
        b.extra.insert("_toc_level_hint".to_string(), json!(hint));
        if !r.is_heading {
            let old = b.label.clone();
            b.label = "paragraph_title".to_string();
            b.title_level = Some(hint - 1);
            log.push(json!({
                "kind": "toc_named_heading_recovered",
                "page": r.page + 1,
                "text": b.content,
                "old_label": old,
                "new_level": level,
            }));
        }
    }
}

pub fn assign_levels(results: &mut [ResPage], proposals: &[Proposal], log: &mut Vec<Value>) {
    let original: Vec<Rec> = make_records(results, true)
        .into_iter()
        .filter(|r| r.is_heading && !is_recovered(blk(results, r)))
        .collect();
    for prop in proposals {
        let r = &prop.rec;
        let mut peers: Vec<&Rec> = original
            .iter()
            .filter(|p| p.family == r.family)
            .collect();
        let exact: Vec<&Rec> = original.iter().filter(|p| p.key == r.key).collect();
        if !exact.is_empty() {
            peers = exact;
        }
        let mut scored: Vec<(f64, i64, usize)> = Vec::new();
        for p in &peers {
            let style = ((r.font.max(1.0)) / (p.font.max(1.0))).ln().abs()
                + (r.x - p.x).abs() / 400.0;
            let score = style + ((r.page as i64 - p.page as i64).abs() as f64).min(50.0) * 0.015;
            let pb = blk(results, p);
            let level = if pb.label == "doc_title" {
                1
            } else {
                pb.title_level.unwrap_or(1) + 1
            };
            scored.push((score, level, p.page));
        }
        let level: i64 = if !scored.is_empty() {
            scored.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
                    .then(a.2.cmp(&b.2))
            });
            let mut weights: Vec<(i64, f64)> = Vec::new();
            for &(distance, level, _) in scored.iter().take(5) {
                let w = 1.0 / (distance + 0.05);
                if let Some(e) = weights.iter_mut().find(|(l, _)| *l == level) {
                    e.1 += w;
                } else {
                    weights.push((level, w));
                }
            }
            let mut best_level = weights[0].0;
            let mut best_w = f64::NEG_INFINITY;
            for &(l, w) in &weights {
                if w > best_w {
                    best_w = w;
                    best_level = l;
                }
            }
            best_level
        } else if r.family.0 == "major" || prop.reason == "common_section" {
            2
        } else {
            let prev = original
                .iter()
                .filter(|p| p.page < r.page || (p.page == r.page && p.index < r.index))
                .last();
            match prev {
                Some(near) => {
                    let nb = blk(results, near);
                    (if nb.label == "doc_title" {
                        1
                    } else {
                        nb.title_level.unwrap_or(1) + 1
                    }) + 1
                }
                None => 2,
            }
        };
        let level = level.clamp(2, 6);
        let b = &mut results[r.page].blocks[r.index];
        b.title_level = Some(level - 1);
        log.push(json!({
            "kind": "recovered_heading_level",
            "page": r.page + 1,
            "text": b.content,
            "new": level,
            "reason": prop.reason,
        }));
    }
}

static RE_NUM_SEQ: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\d+(?:[.\-]\d+)*)").unwrap());
static RE_CH_NUM_EN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:CHAPTER|SECTION|PART)[.\s]+(\d+)").unwrap());
static RE_CH_NUM_CN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^第([\d一二三四五六七八九十百]+)").unwrap());

fn seq_number(s_visible: &str) -> Option<Vec<i64>> {
    let caps = RE_NUM_SEQ.captures(s_visible).ok()??;
    let mut nums: Vec<i64> = caps
        .get(1)
        .unwrap()
        .as_str()
        .split(['.', '-'])
        .map(|p| p.parse().unwrap_or(0))
        .collect();
    while nums.len() > 1 && *nums.last().unwrap() == 0 {
        nums.pop();
    }
    Some(nums)
}

fn chapter_number(s_visible: &str) -> Option<i64> {
    if let Ok(Some(caps)) = RE_CH_NUM_EN.captures(s_visible) {
        return caps.get(1).unwrap().as_str().parse().ok();
    }
    let caps = RE_CH_NUM_CN.captures(s_visible).ok()??;
    let t = caps.get(1).unwrap().as_str();
    if t.chars().all(|c| c.is_ascii_digit()) {
        return t.parse().ok();
    }
    let digit = |c: char| -> Option<i64> {
        "零一二三四五六七八九".find(c).map(|i| i as i64)
    };
    if let Some(pos) = t.find('十') {
        let (a, b) = t.split_at(pos);
        let b = &b['十'.len_utf8()..];
        let av = a.chars().next().and_then(&digit).unwrap_or(1);
        let bv = b.chars().next().and_then(&digit).unwrap_or(0);
        return Some(av * 10 + bv);
    }
    t.chars().next().and_then(&digit)
}

struct HRec {
    rec: Rec,
    old_level: i64,
    new_level: Option<i64>,
}

impl HRec {
    fn level_now(&self, results: &[ResPage]) -> i64 {
        let b = blk(results, &self.rec);
        if b.label == "doc_title" {
            1
        } else {
            b.title_level.unwrap_or(1) + 1
        }
    }
    fn set_level(&mut self, results: &mut [ResPage], level: i64, reason: &str, log: &mut Vec<Value>) {
        let level = level.clamp(2, 6);
        let old = self.level_now(results);
        let b = blk_mut(results, &self.rec);
        b.label = "paragraph_title".to_string();
        b.title_level = Some(level - 1);
        self.new_level = Some(level);
        if old != level {
            log.push(json!({
                "kind": "contextual_heading_hierarchy",
                "page": self.rec.page + 1,
                "text": b.content,
                "old": old,
                "new": level,
                "reason": reason,
            }));
        }
    }
    fn cur_level(&self) -> i64 {
        self.new_level.unwrap_or(self.old_level)
    }
}

pub fn refine_hierarchy(results: &mut [ResPage], log: &mut Vec<Value>) {
    for pi in 0..results.len() {
        for bi in 0..results[pi].blocks.len() {
            let is_toc = results[pi].blocks[bi]
                .extra
                .get("_toc_entry")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if is_toc
                && matches!(
                    results[pi].blocks[bi].label.as_str(),
                    "paragraph_title" | "doc_title"
                )
            {
                let text = results[pi].blocks[bi].content.clone();
                results[pi].blocks[bi].label = "text".to_string();
                log.push(json!({
                    "kind": "toc_entry_demoted",
                    "page": pi + 1,
                    "text": text,
                }));
            }
        }
    }
    let mut heads: Vec<HRec> = make_records(results, true)
        .into_iter()
        .filter(|r| r.is_heading)
        .map(|rec| {
            let b = blk(results, &rec);
            let old_level = if b.label == "doc_title" {
                1
            } else {
                b.title_level.unwrap_or(1) + 1
            };
            HRec {
                rec,
                old_level,
                new_level: None,
            }
        })
        .collect();
    let mut counts: HashMap<String, i64> = HashMap::new();
    for r in &heads {
        *counts.entry(r.rec.family.0.clone()).or_insert(0) += 1;
    }
    let fonts_map: HashMap<String, f64> = counts
        .keys()
        .map(|k| {
            let vals: Vec<f64> = heads
                .iter()
                .filter(|r| &r.rec.family.0 == k)
                .map(|r| r.rec.font)
                .collect();
            (k.clone(), median_or(&vals, 0.0))
        })
        .collect();
    let chinese = counts.get("cn").copied().unwrap_or(0) >= 5
        && (counts.get("cn_paren").copied().unwrap_or(0) >= 3
            || counts.get("cn_upper").copied().unwrap_or(0) >= 3);
    let macro_order = ["cn_篇", "cn_部", "cn_卷", "cn_章", "cn_节"];
    let mut macros: Vec<String> = Vec::new();
    for k in macro_order {
        let rr: Vec<&HRec> = heads.iter().filter(|r| r.rec.family.0 == k).collect();
        let need = if matches!(k, "cn_章" | "cn_篇" | "cn_部") { 1 } else { 2 };
        if rr.len() < need {
            continue;
        }
        if k == "cn_部"
            && rr
                .iter()
                .filter(|r| RE_PART_COMPONENT.is_match(&r.rec.text).unwrap_or(false))
                .count() as f64
                > rr.len() as f64 * 0.7
        {
            continue;
        }
        if k == "cn_节"
            && counts.get("cn_upper").copied().unwrap_or(0) >= 3
            && fonts_map.get("cn").copied().unwrap_or(0.0)
                > fonts_map.get(k).copied().unwrap_or(0.0) * 1.15
        {
            continue;
        }
        macros.push(k.to_string());
    }
    let mut macro_base: i64 = 2;
    let cover_keys: Vec<String> = heads
        .iter()
        .filter(|r| {
            blk(results, &r.rec).label == "doc_title"
                && r.rec.page < 3
                && text_len(&r.rec.key) >= 6
        })
        .map(|r| r.rec.key.clone())
        .collect();
    // interior book titles（先于主循环）。
    let mut sets: Vec<(usize, i64)> = Vec::new();
    for (idx, r) in heads.iter().enumerate() {
        if r.rec.page < 3 || r.rec.page > 10 || r.rec.family.0 != "plain" {
            continue;
        }
        if cover_keys.iter().any(|ck| r.rec.key.starts_with(ck.as_str())) {
            sets.push((idx, 2));
            macro_base = 3;
        }
    }
    for (idx, level) in sets {
        heads[idx].set_level(results, level, "interior_book_title", log);
    }
    let macro_levels: HashMap<String, i64> = macros
        .iter()
        .enumerate()
        .map(|(i, k)| (k.clone(), i as i64 + macro_base))
        .collect();
    // component list demotion。
    let mut components: HashMap<usize, Vec<usize>> = HashMap::new();
    for (idx, r) in heads.iter().enumerate() {
        if r.rec.family.0 == "cn_部" && RE_PART_COMPONENT.is_match(&r.rec.text).unwrap_or(false) {
            components.entry(r.rec.page).or_default().push(idx);
        }
    }
    let mut demoted: HashSet<(usize, usize)> = HashSet::new();
    for (pi, rr) in &components {
        if rr.len() < 3 {
            continue;
        }
        let any_big = rr.iter().any(|&idx| {
            let r = &heads[idx];
            let chap = fonts_map.get("cn_章").copied().unwrap_or(r.rec.font);
            r.rec.font >= chap * 0.9
        });
        if any_big {
            continue;
        }
        for &idx in rr {
            let r = &heads[idx];
            let text = r.rec.text.clone();
            let b = blk_mut(results, &r.rec);
            b.label = "text".to_string();
            demoted.insert((r.rec.page, r.rec.index));
            log.push(json!({
                "kind": "component_list_demoted",
                "page": pi + 1,
                "text": text,
            }));
        }
    }
    // serial peers。
    let macro_heads_idx: Vec<usize> = heads
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            macro_levels.contains_key(&r.rec.family.0)
                && !RE_PART_COMPONENT.is_match(&r.rec.text).unwrap_or(false)
        })
        .map(|(i, _)| i)
        .collect();
    let mut serial_peer: HashMap<(usize, usize), String> = HashMap::new();
    for &hi in &macro_heads_idx {
        let rank = macros.iter().position(|k| k == &heads[hi].rec.family.0).unwrap();
        let peers: Vec<usize> = macro_heads_idx
            .iter()
            .copied()
            .filter(|&x| {
                macros.iter().position(|k| k == &heads[x].rec.family.0).unwrap() <= rank
            })
            .collect();
        let Some(pos) = peers.iter().position(|&x| x == hi) else {
            continue;
        };
        if pos == 0 || pos + 1 == peers.len() {
            continue;
        }
        let (a, b) = (peers[pos - 1], peers[pos + 1]);
        let an = chapter_number(&heads[a].rec.text);
        let rn = chapter_number(&heads[hi].rec.text);
        let bn = chapter_number(&heads[b].rec.text);
        let (Some(an), Some(rn), Some(bn)) = (an, rn, bn) else {
            continue;
        };
        if heads[a].rec.family == heads[b].rec.family
            && heads[a].rec.family != heads[hi].rec.family
            && rn == an + 1
            && bn == rn + 1
            && ((heads[hi].rec.font) / (heads[a].rec.font)).ln().abs() < 0.18
        {
            serial_peer.insert(
                (heads[hi].rec.page, heads[hi].rec.index),
                heads[a].rec.family.0.clone(),
            );
        }
    }
    let mut active: HashMap<String, usize> = HashMap::new();
    let mut macro_active: HashMap<String, usize> = HashMap::new();
    let mut paths: HashMap<Vec<i64>, (usize, i64)> = HashMap::new();
    let mut last_numbered: Option<usize> = None;
    let mut last_chapter: Option<(Option<i64>, i64)> = None;
    let cn_order = ["cn_upper", "cn", "cn_paren", "num", "num_paren", "letter"];
    for idx in 0..heads.len() {
        let (k, depth) = heads[idx].rec.family.clone();
        if demoted.contains(&(heads[idx].rec.page, heads[idx].rec.index)) {
            continue;
        }
        let s = heads[idx].rec.text.clone();
        let nums = if k == "num" {
            seq_number(&s)
        } else {
            None
        };
        let is_component = k == "cn_部" && RE_PART_COMPONENT.is_match(&s).unwrap_or(false);
        if macro_levels.contains_key(&k) && !is_component {
            let rank = macros.iter().position(|m| m == &k).unwrap();
            let parents: Vec<usize> = macros[..rank]
                .iter()
                .filter_map(|p| macro_active.get(p).copied())
                .collect();
            let mut level = if let Some(&pidx) = parents.last() {
                heads[pidx].cur_level() + 1
            } else {
                macro_base
            };
            if let Some(peer_fam) =
                serial_peer.get(&(heads[idx].rec.page, heads[idx].rec.index)).cloned()
            {
                if let Some(&pidx) = macro_active.get(&peer_fam) {
                    level = heads[pidx].cur_level();
                }
            }
            heads[idx].set_level(results, level, "explicit_chapter_family", log);
            active.clear();
            paths.clear();
            last_numbered = Some(idx);
            let new_level = heads[idx].new_level.unwrap();
            for lower in &macros[rank..] {
                macro_active.remove(lower);
            }
            macro_active.insert(k.clone(), idx);
            last_chapter = Some((chapter_number(&s), new_level));
            continue;
        }
        if k.starts_with("en_") {
            last_chapter = Some((chapter_number(&s), heads[idx].old_level));
            paths.clear();
        }
        if let Some(nums_v) = &nums {
            if nums_v.len() > 1 {
                let mut parent: Option<(usize, i64)> = None;
                for n in (1..nums_v.len()).rev() {
                    if let Some(&v) = paths.get(&nums_v[..n]) {
                        parent = Some(v);
                        break;
                    }
                }
                if let Some((pn, pl)) = parent {
                    let level = pl + nums_v.len() as i64 - pn as i64;
                    heads[idx].set_level(results, level, "decimal_prefix_parent", log);
                } else if let Some((Some(ch_num), ch_level)) = last_chapter {
                    if ch_num == nums_v[0] {
                        let level = ch_level + nums_v.len() as i64 - 1;
                        heads[idx].set_level(results, level, "decimal_matches_chapter", log);
                    }
                }
                let cur = heads[idx].cur_level();
                paths.insert(nums_v.clone(), (nums_v.len(), cur));
                last_numbered = Some(idx);
                continue;
            }
        }
        if chinese && cn_order.contains(&k.as_str()) && counts.get(&k).copied().unwrap_or(0) >= 3 {
            let rank = cn_order.iter().position(|&x| x == k.as_str()).unwrap();
            let level = if let Some(&aidx) = active.get(&k) {
                heads[aidx].cur_level()
            } else {
                let parents: Vec<usize> = cn_order[..rank]
                    .iter()
                    .filter_map(|p| active.get(*p).copied())
                    .collect();
                if let Some(&pidx) = parents.last() {
                    heads[pidx].cur_level() + 1
                } else {
                    let mx = macro_active
                        .values()
                        .map(|&midx| heads[midx].cur_level())
                        .max()
                        .unwrap_or(macro_base - 1);
                    mx + 1
                }
            };
            heads[idx].set_level(results, level, "active_numbered_parent", log);
            for lower in &cn_order[rank..] {
                active.remove(*lower);
            }
            active.insert(k.clone(), idx);
            last_numbered = Some(idx);
            if let Some(nums_v) = &nums {
                paths.insert(nums_v.clone(), (nums_v.len(), level));
            }
            continue;
        }
        if let Some(nums_v) = &nums {
            let cur = heads[idx].cur_level();
            paths.insert(nums_v.clone(), (nums_v.len(), cur));
        }
        if chinese
            && k == "cn_节"
            && !macro_levels.contains_key(&k)
            && last_numbered.is_some()
        {
            let ln_idx = last_numbered.unwrap();
            if heads[idx].rec.font <= heads[ln_idx].rec.font * 1.1 {
                let level = heads[ln_idx].cur_level() + 1;
                heads[idx].set_level(results, level, "local_minor_section", log);
            }
        }
        if chinese && k == "plain" && last_numbered.is_some() {
            let ln_idx = last_numbered.unwrap();
            if heads[idx].old_level >= 3
                && RE_CJK.is_match(&s).unwrap_or(false)
                && heads[idx].rec.font <= heads[ln_idx].rec.font * 1.1
                && text_len(&s) < 160
            {
                let parent_level = heads[ln_idx].cur_level();
                let level = (parent_level + 1).max(heads[idx].old_level);
                heads[idx].set_level(results, level, "unnumbered_subheading_context", log);
            }
        }
        let _ = depth;
    }
}

pub fn apply_toc_levels(results: &mut [ResPage], log: &mut Vec<Value>) {
    let heads = make_records(results, true);
    let anchors: Vec<usize> = heads
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            !r.family.0.starts_with("cn")
                && blk(results, r)
                    .extra
                    .contains_key("_toc_level_hint")
        })
        .map(|(i, _)| i)
        .collect();
    if anchors.len() < 6 {
        return;
    }
    let level_of = |results: &[ResPage], r: &Rec| -> i64 {
        let b = blk(results, r);
        if b.label == "doc_title" {
            1
        } else {
            b.title_level.unwrap_or(1) + 1
        }
    };
    for (n, &ai) in anchors.iter().enumerate() {
        let parent = blk(results, &heads[ai])
            .extra
            .get("_toc_level_hint")
            .and_then(|v| v.as_i64())
            .unwrap_or(2);
        let end = if n + 1 < anchors.len() {
            anchors[n + 1]
        } else {
            heads.len()
        };
        // setlevel(anchor)
        {
            let r = &heads[ai];
            let old = level_of(results, r);
            let new = parent.clamp(2, 6);
            let b = blk_mut(results, r);
            b.label = "paragraph_title".to_string();
            b.title_level = Some(new - 1);
            if old != new {
                log.push(json!({
                    "kind": "toc_context_hierarchy",
                    "page": r.page + 1,
                    "text": b.content,
                    "old": old,
                    "new": new,
                    "reason": "predicted_toc_anchor",
                }));
            }
        }
        if ai + 1 >= end {
            continue;
        }
        let deeper: Vec<i64> = heads[ai + 1..end]
            .iter()
            .map(|x| level_of(results, x))
            .filter(|&l| l > parent)
            .collect();
        let offset = if deeper.is_empty() {
            0
        } else {
            parent + 1 - *deeper.iter().min().unwrap()
        };
        for x in &heads[ai + 1..end] {
            if !matches!(x.family.0.as_str(), "plain" | "caps" | "major")
                || regex_is_match_static(&RE_APPENDIX_HEAD, &x.text)
            {
                break;
            }
            let lv = level_of(results, x);
            let new = (parent + 1).max(lv + offset);
            let old = lv;
            let new_c = new.clamp(2, 6);
            let b = blk_mut(results, x);
            b.label = "paragraph_title".to_string();
            b.title_level = Some(new_c - 1);
            if old != new_c {
                log.push(json!({
                    "kind": "toc_context_hierarchy",
                    "page": x.page + 1,
                    "text": b.content,
                    "old": old,
                    "new": new_c,
                    "reason": "within_toc_section",
                }));
            }
        }
    }
}

static RE_APPENDIX_HEAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:Appendix|Annex)\b").unwrap());

fn regex_is_match_static(re: &Regex, text: &str) -> bool {
    re.is_match(text).unwrap_or(false)
}

static RE_STYLE_CMD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\(?:underline|textbf|textit|textrm|mathrm|text)\s*\{([^{}]*)\}").unwrap()
});
static RE_MATH_SPAN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\$([^$]+)\$").unwrap());
static RE_MATH_BAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\\{}^_=+<>]|\\(?:frac|sum|int)").unwrap());

fn clean_math_value(value: &str) -> String {
    let mut value = value.to_string();
    for _ in 0..8 {
        let new = RE_STYLE_CMD.replace_all(&value, "$1").into_owned();
        if new == value {
            break;
        }
        value = new;
    }
    value
}

pub fn finalize_headings(results: &mut [ResPage], log: &mut Vec<Value>) {
    for pi in 0..results.len() {
        for bi in 0..results[pi].blocks.len() {
            if !matches!(
                results[pi].blocks[bi].label.as_str(),
                "doc_title" | "paragraph_title"
            ) {
                continue;
            }
            let plain = visible(&results[pi].blocks[bi].content.clone());
            let plain_stripped = plain.trim_start_matches("* ").trim_matches(py_isspace);
            if RE_METADATA.is_match(plain_stripped).unwrap_or(false)
                || !RE_WORDCHAR.is_match(&plain).unwrap_or(false)
            {
                let text = results[pi].blocks[bi].content.clone();
                results[pi].blocks[bi].label = "text".to_string();
                log.push(json!({
                    "kind": "final_nontitle_demoted",
                    "page": pi + 1,
                    "text": text,
                }));
                continue;
            }
            let old = results[pi].blocks[bi].content.clone();
            let mut out = String::new();
            let mut last = 0usize;
            let mut changed = false;
            {
                for caps in RE_MATH_SPAN.captures_iter(&old).flatten() {
                    let m = caps.get(0).unwrap();
                    let value = caps.get(1).unwrap().as_str();
                    let replacement = if !RE_STYLE_CMD.is_match(value).unwrap_or(false) {
                        m.as_str().to_string()
                    } else {
                        let cleaned = clean_math_value(value);
                        if RE_MATH_BAD.is_match(&cleaned).unwrap_or(false)
                            || !RE_WORDCHAR.is_match(&cleaned).unwrap_or(false)
                        {
                            m.as_str().to_string()
                        } else {
                            cleaned.trim().to_string()
                        }
                    };
                    if replacement != m.as_str() {
                        changed = true;
                    }
                    out.push_str(&old[last..m.start()]);
                    out.push_str(&replacement);
                    last = m.end();
                }
                out.push_str(&old[last..]);
            }
            if changed {
                results[pi].blocks[bi].content = out.clone();
                log.push(json!({
                    "kind": "nested_heading_style_normalized",
                    "page": pi + 1,
                    "before": old,
                    "after": out,
                }));
            }
        }
    }
}

