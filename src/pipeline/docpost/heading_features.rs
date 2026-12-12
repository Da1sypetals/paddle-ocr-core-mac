use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;

use super::heading_ml_features::{fsize, med, norm, number, sequence_of, MlRecord, FAMILIES, LABELS};
use super::textutil::{median_or, nfkc};

static RE_LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-zA-Z]").unwrap());
static RE_UPPER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Z]").unwrap());
static RE_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-zA-Z]+").unwrap());
static RE_UNDERSCORES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"_{2,}").unwrap());
static RE_FIGURE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:Figure|Fig\.|Table|图|表)\s*\d").unwrap());
static RE_COPYRIGHT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)copyright|all rights reserved|ISBN|EDRS|DOCUMENT RESUME").unwrap()
});
static RE_NOTE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:note[s]?|warning[s]?|caution|remark[s]?|tip[s]?|注|註|注意|说明|說明)[:：.\s]*$")
        .unwrap()
});
static RE_ROLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:Problem|Action|Solution|Recommendation|Definition|Qualifications)\b")
        .unwrap()
});
static RE_SECTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:Appendix|Annex|Abstract|Summary|Introduction|Preface|Contents|Conclusion|References)\b")
        .unwrap()
});

const PUNCT_CHARS: &[char] = &[
    '.', '。', '，', ',', ';', '；', ':', '：', '?', '!', '！', '？',
];

fn py_isdigit(c: char) -> bool {
    c.is_numeric()
}

fn text_len(s: &str) -> i64 {
    s.chars().count() as i64
}

/// heading_features_fast._base；返回不可达回退条件时 panic（快速失败）。
pub fn base_extract(records: &[MlRecord]) -> (Vec<Vec<f32>>, Vec<usize>, Vec<String>) {
    let mut pages: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut page_order: Vec<usize> = Vec::new();
    let mut keys: HashMap<String, Vec<usize>> = HashMap::new();
    let fonts: Vec<f64> = records.iter().map(fsize).collect();
    for (i, r) in records.iter().enumerate() {
        if !pages.contains_key(&r.page) {
            page_order.push(r.page);
        }
        pages.entry(r.page).or_default().push(i);
        keys.entry(norm(&r.text)).or_default().push(i);
    }
    let bodies: Vec<usize> = records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.label == "text" && text_len(&r.text) > 120)
        .map(|(i, _)| i)
        .collect();
    let body = med(
        &bodies.iter().map(|&i| fonts[i]).collect::<Vec<_>>(),
        20.0,
    );
    let bd = med(
        &bodies
            .iter()
            .map(|&i| records[i].visual_f64("density", 0.25))
            .collect::<Vec<_>>(),
        0.25,
    );
    let heads: Vec<usize> = records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.level != 0)
        .map(|(i, _)| i)
        .collect();
    let mut headfonts: Vec<f64> = heads.iter().map(|&i| fonts[i]).collect();
    headfonts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let maxp = page_order.iter().copied().max().unwrap_or(1) as f64;
    let mut families: HashMap<String, i64> = HashMap::new();
    let mut style: HashMap<(String, String), i64> = HashMap::new();
    for &i in &heads {
        *families.entry(records[i].family.0.clone()).or_insert(0) += 1;
        let key = (
            format!("{:.1}", fonts[i] / body),
            records[i].family.0.clone(),
        );
        *style.entry(key).or_insert(0) += 1;
    }
    let candidates: Vec<usize> = records
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            r.level != 0
                || (r.label != "content"
                    && r.label != "footer"
                    && (2..=320).contains(&text_len(&r.text)))
        })
        .map(|(i, _)| i)
        .collect();
    let mut page_stats: HashMap<usize, (f64, f64, i64, i64)> = HashMap::new();
    for &page in &page_order {
        let p = &pages[&page];
        let pb: Vec<usize> = p
            .iter()
            .copied()
            .filter(|&i| records[i].label == "text" && text_len(&records[i].text) > 120)
            .collect();
        page_stats.insert(
            page,
            (
                med(&pb.iter().map(|&i| fonts[i]).collect::<Vec<_>>(), body),
                med(
                    &pb.iter()
                        .map(|&i| records[i].visual_f64("density", bd))
                        .collect::<Vec<_>>(),
                    bd,
                ),
                p.iter().filter(|&&i| records[i].level != 0).count() as i64,
                p.iter().filter(|&&i| text_len(&records[i].text) > 120).count() as i64,
            ),
        );
    }
    let mut indices: HashMap<usize, usize> = HashMap::new();
    for &page in &page_order {
        for (pos, &ri) in pages[&page].iter().enumerate() {
            indices.insert(ri, pos);
        }
    }
    let label_id = |label: &Option<String>| -> i64 {
        match label {
            Some(l) => LABELS.iter().position(|x| x == l).map(|p| p as i64).unwrap_or(-1),
            None => -1,
        }
    };
    let nheads = (heads.len() as i64).max(1);
    let nheadfonts = (headfonts.len() as i64).max(1);
    let family_share: Vec<f64> = FAMILIES
        .iter()
        .map(|f| *families.get(*f).unwrap_or(&0) as f64 / nheads as f64)
        .collect();
    let mut same_stats: HashMap<String, (i64, i64, usize, usize, f64, f64, i64)> = HashMap::new();
    let mut raw: Vec<[f64; 62]> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    for &ri in &candidates {
        let r = &records[ri];
        let p = &pages[&r.page];
        let i = indices[&ri];
        let prev = &records[p[i.saturating_sub(1)]];
        let next = &records[p[(i + 1).min(p.len() - 1)]];
        let prev_idx = p[i.saturating_sub(1)];
        let next_idx = p[(i + 1).min(p.len() - 1)];
        let s = nfkc(&r.text);
        let key = norm(&s);
        let f = fonts[ri];
        let (x, y, xx, yy) = (r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]);
        let n = text_len(&s).max(1);
        let nletters = RE_LETTER.find_iter(&s).filter_map(|m| m.ok()).count() as i64;
        let words: Vec<&str> = RE_WORD
            .find_iter(&s)
            .filter_map(|m| m.ok())
            .map(|m| m.as_str())
            .collect();
        let (fam, depth) = (&r.family.0, r.family.1);
        let nums = number(&s);
        let st = same_stats.entry(key.clone()).or_insert_with(|| {
            let same = &keys[&key];
            let mut pages_set: HashSet<usize> = HashSet::new();
            let mut labels_set: HashSet<&str> = HashSet::new();
            let mut minpage = usize::MAX;
            let mut maxpage = 0usize;
            let mut maxfont = f64::NEG_INFINITY;
            for &a in same {
                pages_set.insert(records[a].page);
                labels_set.insert(records[a].label.as_str());
                minpage = minpage.min(records[a].page);
                maxpage = maxpage.max(records[a].page);
                if fonts[a] > maxfont {
                    maxfont = fonts[a];
                }
            }
            (
                same.len() as i64,
                pages_set.len() as i64,
                minpage,
                maxpage,
                med(
                    &same
                        .iter()
                        .map(|&a| records[a].bbox[1] / records[a].height)
                        .collect::<Vec<_>>(),
                    0.0,
                ),
                maxfont,
                labels_set.len() as i64,
            )
        });
        let (nsame, npages, minpage, maxpage, medy, maxfont, nlabels) = *st;
        let (pfont, pd, pheads, plong) = page_stats[&r.page];
        let nl = s.matches('\n').count() as i64;
        let tail = s.trim_end();
        let page = r.page;
        let label_id_of = |l: &str| -> i64 {
            LABELS.iter().position(|x| *x == l).map(|p| p as i64).unwrap_or(-1)
        };
        let tup: [f64; 62] = [
            x,
            y,
            xx,
            yy,
            r.width,
            r.height,
            f,
            pfont,
            r.estimated_font,
            r.visual_f64("font", f),
            r.visual_f64("density", bd),
            r.visual_f64("density", pd),
            pd,
            r.visual_f64("stroke", 0.0),
            r.visual_f64("lines", (nl + 1) as f64),
            (n as f64).ln_1p(),
            words.len() as f64,
            nl as f64,
            RE_UPPER.find_iter(&s).filter_map(|m| m.ok()).count() as f64,
            nletters as f64,
            words
                .iter()
                .filter(|w| w.chars().next().map(|c| c <= 'Z').unwrap_or(false))
                .count() as f64,
            s.chars().filter(|&c| ('\u{4e00}'..='\u{9fff}').contains(&c)).count() as f64,
            s.chars().filter(|&c| py_isdigit(c)).count() as f64,
            s.chars().filter(|c| PUNCT_CHARS.contains(c)).count() as f64,
            n as f64,
            if tail.ends_with(['.', '。', ';', '；']) { 1.0 } else { 0.0 },
            if tail.ends_with([':', '：']) { 1.0 } else { 0.0 },
            RE_UNDERSCORES.find_iter(&s).filter_map(|m| m.ok()).count() as f64,
            depth as f64,
            nums.first().copied().unwrap_or(-1) as f64,
            nums.len() as f64,
            r.level as f64,
            r.toc_hint.unwrap_or(0) as f64,
            page as f64,
            p.len() as f64,
            pheads as f64,
            plong as f64,
            nsame as f64,
            npages as f64,
            if minpage == page { 1.0 } else { 0.0 },
            if maxpage == page { 1.0 } else { 0.0 },
            medy,
            maxfont,
            nlabels as f64,
            *style
                .get(&(format!("{:.1}", f / body), fam.clone()))
                .unwrap_or(&0) as f64,
            bisect_right(&headfonts, f) as f64,
            fonts[prev_idx],
            fonts[next_idx],
            text_len(&prev.text) as f64,
            text_len(&next.text) as f64,
            if prev.page == page { 1.0 } else { 0.0 },
            if next.page == page { 1.0 } else { 0.0 },
            if RE_FIGURE.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
            if RE_COPYRIGHT.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
            if RE_NOTE.is_match(&s).unwrap_or(false) {
                1.0
            } else {
                0.0
            },
            if RE_ROLE.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
            if RE_SECTION.is_match(&s).unwrap_or(false) { 1.0 } else { 0.0 },
            label_id_of(&r.label) as f64,
            label_id(&r.original_label) as f64,
            label_id_of(&prev.label) as f64,
            label_id_of(&next.label) as f64,
            FAMILIES.iter().position(|x| *x == fam.as_str()).map(|p| p as i64).unwrap_or(-1) as f64,
        ];
        raw.push(tup);
        texts.push(s);
    }
    if raw.is_empty() {
        return (Vec::new(), candidates, texts);
    }
    let mut out_x: Vec<Vec<f32>> = Vec::with_capacity(raw.len());
    for t in &raw {
        let c = |k: usize| t[k];
        let (x, y, xx, yy, w, h, f, pfont, est) = (c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7), c(8));
        let cols: Vec<f64> = vec![
            x / w,
            y / h,
            xx / w,
            yy / h,
            (xx - x) / w,
            (yy - y) / h,
            ((x + xx) / 2.0 / w - 0.5).abs(),
            f,
            f / body,
            f / pfont,
            est / body,
            c(9) / est.max(0.1),
            c(10),
            c(10) / bd.max(0.01),
            c(11) / c(12).max(0.01),
            c(13),
            c(14),
            c(15),
            c(16),
            c(17),
            c(18) / c(19).max(1.0),
            c(20) / c(16).max(1.0),
            c(21) / c(24),
            c(22) / c(24),
            c(23) / c(24),
            c(25),
            c(26),
            c(27),
            c(28),
            c(29),
            c(30),
            c(31),
            c(32),
            c(33).min(15.0),
            c(33) / maxp,
            if c(33) < 4.0 { 1.0 } else { 0.0 },
            c(34),
            c(35),
            c(36),
            c(37),
            c(38),
            c(39),
            c(40),
            c(41),
            c(42) / f,
            c(43),
            c(44),
            c(45) / nheadfonts as f64,
            f / c(46),
            f / c(47),
            c(48),
            c(49),
            c(50),
            c(51),
            c(52),
            c(53),
            c(54),
            c(55),
            c(56),
        ];
        let mut row: Vec<f32> = cols.iter().map(|&v| v as f32).collect();
        // 标签与家族 one-hot + 家族占比（float32 转换与 numpy 一致）。
        for g in 0..4 {
            let id = t[57 + g] as i64;
            for lab in 0..8 {
                row.push(if id == lab as i64 { 1.0 } else { 0.0 });
            }
        }
        let fam_id = t[61] as i64;
        for fi in 0..19 {
            row.push(if fam_id == fi as i64 { 1.0 } else { 0.0 });
        }
        for &share in &family_share {
            row.push(share as f32);
        }
        out_x.push(row);
    }
    (out_x, candidates, texts)
}

fn bisect_right(sorted: &[f64], v: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = sorted.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if sorted[mid] <= v {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn bisect_left(sorted: &[f64], v: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = sorted.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if sorted[mid] < v {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

static V3_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"(?i)^(?:附[录錄]|Appendix|Annex)\s*[^\s]*",
        r"(?i)^(?:第[一二三四五六七八九十\d]+[部篇卷]|Part\s+[IVXLCDM\d]+)",
        r"(?i)^(?:第[一二三四五六七八九十\d]+章|Chapter\s+[IVXLCDM\d]+)",
        r"(?i)^(?:第[一二三四五六七八九十\d]+[节節]|Section\s+[IVXLCDM\d]+)",
        r"^\([A-Z]\)",
        r"^[A-Z][.)]",
        r"^\([a-z]\)",
        r"^[a-z][.)]",
        r"^[IVXLCDM]+[.)]",
        r"^[ivxlcdm]+[.)]",
        r"^[一二三四五六七八九十]",
    ]
    .iter()
    .map(|p| Regex::new(p).unwrap())
    .collect()
});

/// heading_features_fast._v3：base 特征后拼接 42 列。
pub fn v3_extract(
    records: &[MlRecord],
    base: (Vec<Vec<f32>>, Vec<usize>, Vec<String>),
) -> (Vec<Vec<f32>>, Vec<usize>, Vec<String>) {
    let (x, meta, texts) = base;
    let mut pages: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut styles: HashMap<(i64, i64, String), Vec<usize>> = HashMap::new();
    let mut families: HashMap<String, Vec<usize>> = HashMap::new();
    let fonts: Vec<f64> = records.iter().map(fsize).collect();
    let mut seqs: Vec<String> = Vec::with_capacity(records.len());
    let mut skeys: Vec<(i64, i64, String)> = Vec::with_capacity(records.len());
    for (i, r) in records.iter().enumerate() {
        let q = sequence_of(r);
        let f = fonts[i];
        let k = (
            (f.ln() * 6.0).round_ties_even() as i64,
            (r.bbox[0] / r.width * 20.0).round_ties_even() as i64,
            q.clone(),
        );
        seqs.push(q.clone());
        skeys.push(k.clone());
        pages.entry(r.page).or_default().push(i);
        styles.entry(k).or_default().push(i);
        families.entry(q).or_default().push(i);
    }
    let body = med(
        &records
            .iter()
            .enumerate()
            .filter(|(_, r)| r.label == "text" && text_len(&r.text) > 120)
            .map(|(i, _)| fonts[i])
            .collect::<Vec<_>>(),
        20.0,
    );
    let mut headingfonts_set: Vec<i64> = Vec::new();
    for (i, r) in records.iter().enumerate() {
        if matches!(
            r.original_label.as_deref(),
            Some("doc_title") | Some("paragraph_title")
        ) {
            headingfonts_set.push(((fonts[i] / body).ln() * 6.0).round_ties_even() as i64);
        }
    }
    headingfonts_set.sort_unstable();
    headingfonts_set.dedup();
    let headingfonts: Vec<f64> = headingfonts_set.iter().map(|&v| v as f64).collect();
    let nfonts = (headingfonts.len() as i64).max(1) as f64;
    let style_stats: HashMap<(i64, i64, String), (f64, f64, f64, i64)> = styles
        .iter()
        .map(|(k, v)| {
            let n = v.len() as f64;
            (
                k.clone(),
                (
                    v.iter()
                        .filter(|&&i| matches!(records[i].original_label.as_deref(), Some("doc_title") | Some("paragraph_title")))
                        .count() as f64
                        / n,
                    v.iter().filter(|&&i| records[i].label == "header").count() as f64 / n,
                    median_or(
                        &v.iter().map(|&i| text_len(&records[i].text) as f64).collect::<Vec<_>>(),
                        0.0,
                    ),
                    v.iter().map(|&i| records[i].page).collect::<HashSet<_>>().len() as i64,
                ),
            )
        })
        .collect();
    let family_stats: HashMap<String, (f64, f64, f64)> = families
        .iter()
        .map(|(k, v)| {
            let n = v.len() as f64;
            (
                k.clone(),
                (
                    v.iter()
                        .filter(|&&i| matches!(records[i].original_label.as_deref(), Some("doc_title") | Some("paragraph_title")))
                        .count() as f64
                        / n,
                    med(&v.iter().map(|&i| fonts[i]).collect::<Vec<_>>(), 1.0),
                    v.iter().filter(|&&i| records[i].level == 1).count() as f64 / n,
                ),
            )
        })
        .collect();
    let mut page_stats: HashMap<usize, (Vec<usize>, Vec<usize>, f64, f64, i64, f64)> =
        HashMap::new();
    for (&page, rr) in &pages {
        let pheads: Vec<usize> = rr
            .iter()
            .copied()
            .filter(|&i| matches!(records[i].original_label.as_deref(), Some("doc_title") | Some("paragraph_title")))
            .collect();
        let pbody: Vec<usize> = rr
            .iter()
            .copied()
            .filter(|&i| records[i].label == "text" && text_len(&records[i].text) > 120)
            .collect();
        page_stats.insert(
            page,
            (
                pheads,
                pbody.clone(),
                med(
                    &pbody.iter().map(|&i| records[i].bbox[0] / records[i].width).collect::<Vec<_>>(),
                    0.1,
                ),
                med(
                    &pbody.iter().map(|&i| records[i].bbox[2] / records[i].width).collect::<Vec<_>>(),
                    0.9,
                ),
                rr.iter().map(|&i| text_len(&records[i].text)).sum(),
                rr.iter().map(|&i| fonts[i]).fold(0.1f64, f64::max),
            ),
        );
    }
    let mut indices: HashMap<usize, usize> = HashMap::new();
    for rr in pages.values() {
        for (pos, &ri) in rr.iter().enumerate() {
            indices.insert(ri, pos);
        }
    }
    let mut level_stats: HashMap<(i64, i64, String), (f64, i64, i64)> = HashMap::new();
    let mut out_x: Vec<Vec<f32>> = Vec::with_capacity(meta.len());
    for (row_idx, &ri) in meta.iter().enumerate() {
        let r = &records[ri];
        let page_recs = &pages[&r.page];
        let i = indices[&ri];
        let prev = &records[page_recs[i.saturating_sub(1)]];
        let next = &records[page_recs[(i + 1).min(page_recs.len() - 1)]];
        let (w, h) = (r.width, r.height);
        let (a, b, c, d) = (r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]);
        let f = fonts[ri];
        let k = skeys[ri].clone();
        let style = &styles[&k];
        let numstyle = &seqs[ri];
        let family = &families[numstyle];
        let ls = *level_stats.entry(k.clone()).or_insert_with(|| {
            let lev: Vec<f64> = style
                .iter()
                .map(|&q| records[q].level)
                .filter(|&l| l != 0)
                .map(|l| l as f64)
                .collect();
            (
                median_or(&lev, 0.0),
                lev.iter().copied().map(|v| v as i64).min().unwrap_or(0),
                lev.iter().copied().map(|v| v as i64).max().unwrap_or(0),
            )
        });
        let (pheads, pbody, left, right, pagechars, pagemax) = &page_stats[&r.page];
        let ss = style_stats[&k];
        let fs = family_stats[numstyle];
        let isbare = numstyle == "cn_bare";
        let numbered = numstyle != "plain" && numstyle != "caps" && numstyle != "major";
        let s = &texts[row_idx];
        let mut feat: Vec<f32> = vec![
            ((b - prev.bbox[3]) / h) as f32,
            ((next.bbox[1] - d) / h) as f32,
            ((a - prev.bbox[0]) / w) as f32,
            ((next.bbox[0] - a) / w) as f32,
            if i == 0 { 1.0 } else { 0.0 },
            if i == page_recs.len() - 1 { 1.0 } else { 0.0 },
            if prev.level > 0 { 1.0 } else { 0.0 },
            if next.level > 0 { 1.0 } else { 0.0 },
            (a / w - left) as f32,
            (c / w - right) as f32,
            (((a + c) / w / 2.0) - ((left + right) / 2.0)) as f32,
            style.len() as f32,
            ss.0 as f32,
            ss.1 as f32,
            ls.0 as f32,
            ls.1 as f32,
            ls.2 as f32,
            ss.2 as f32,
            ss.3 as f32,
            family.len() as f32,
            fs.0 as f32,
            (fs.1 / f) as f32,
            fs.2 as f32,
            pheads.len() as f32,
            pbody.len() as f32,
            *pagechars as f32,
            if f >= pagemax * 0.9 { 1.0 } else { 0.0 },
            if isbare { 1.0 } else { 0.0 },
            if numbered { 1.0 } else { 0.0 },
        ];
        for m in V3_PATTERNS.iter() {
            feat.push(if m.is_match(s).unwrap_or(false) { 1.0 } else { 0.0 });
        }
        feat.push(headingfonts.len() as f32);
        feat.push((bisect_left(&headingfonts, (f / body).ln() * 6.0) as f64 / nfonts) as f32);
        let mut row = x[row_idx].clone();
        row.extend(feat);
        out_x.push(row);
    }
    (out_x, meta, texts)
}
