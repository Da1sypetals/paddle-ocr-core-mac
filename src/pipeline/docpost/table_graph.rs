use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::fast_html::Soup;
use super::postprocess::compact;
use super::structural_links;
use super::table_identity;
use super::textutil::py_trim;
use super::toc_anchors::sequence_ratio;
use super::trees::TreeClassifier;
use super::Ctx;

pub const SKIP: &[&str] = &[
    "header",
    "header_image",
    "footer",
    "footer_image",
    "number",
    "footnote",
    "aside_text",
    "vision_footnote",
    "formula_number",
];

static RE_CAPTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:table|tab\.?|表)\s*([A-Za-z]?\d+(?:[.\-－—]\d+)*|[一二三四五六七八九十]+)")
        .unwrap()
});
static RE_CONT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:续表|續表|接上表|[（(]续[）)]|\bcontinued\s*(?:[）)]|$)|\bcont[’']?d\s*(?:[）)]|$))")
        .unwrap()
});
static RE_NUMERIC_CELL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\d.,%()（）+−\-\s]+$").unwrap());
static RE_DIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d").unwrap());

pub fn norm(s: &str) -> String {
    compact(s)
}

pub fn similarity(a: &str, b: &str) -> f64 {
    if a == b {
        1.0
    } else if !a.is_empty() && !b.is_empty() {
        sequence_ratio(a, b)
    } else {
        0.0
    }
}

pub fn cells_of(row: &Soup) -> Vec<Rc<Soup>> {
    row.cells()
}

fn safe_int(s: Option<&str>) -> usize {
    match s.and_then(|v| v.trim().parse::<i64>().ok()) {
        Some(v) => v.clamp(1, 1000) as usize,
        None => 1,
    }
}

#[derive(Clone)]
pub struct Tab {
    pub soup: Rc<Soup>,
    pub trs: Vec<Rc<Soup>>,
    pub grid: Vec<Vec<(usize, usize, usize, String)>>,
    pub rows: Vec<Vec<String>>,
    pub ncols: usize,
    pub nrows: usize,
    pub ncell: usize,
    pub colspan_count: usize,
    pub rowspan_count: usize,
    pub text: String,
    pub head: String,
    pub tail: String,
}

pub fn parse_tab(ctx: &Ctx, text: &str) -> Rc<Tab> {
    let soup = ctx.readonly_soup(text);
    let trs = soup.find_all_tr();
    let mut occupied: HashMap<(usize, usize), String> = HashMap::new();
    let mut grid: Vec<Vec<(usize, usize, usize, String)>> = Vec::new();
    let mut width = 0usize;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (ri, row) in trs.iter().enumerate() {
        let mut cc: Vec<(usize, usize, usize, String)> = Vec::new();
        let mut ci = 0usize;
        for c in row.cells() {
            while occupied.contains_key(&(ri, ci)) {
                ci += 1;
            }
            let cs = safe_int(c.get("colspan"));
            let rs = safe_int(c.get("rowspan"));
            let val = c.get_text(" ", true);
            cc.push((ci, cs, rs, val.clone()));
            for dy in 0..rs {
                for dx in 0..cs {
                    occupied.insert((ri + dy, ci + dx), val.clone());
                }
            }
            ci += cs;
            width = width.max(ci);
            spans.push((cs, rs));
        }
        grid.push(cc);
    }
    let rows: Vec<Vec<String>> = grid
        .iter()
        .map(|row| row.iter().map(|v| v.3.clone()).collect())
        .collect();
    let alltext = rows.iter().flat_map(|r| r.iter()).cloned().collect::<Vec<_>>().join(" ");
    let head_src: Vec<&String> = rows.iter().take(2).flat_map(|r| r.iter()).collect();
    let tail_start = rows.len().saturating_sub(2);
    let tail_src: Vec<&String> = rows[tail_start..].iter().flat_map(|r| r.iter()).collect();
    let head = {
        let joined = head_src.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ");
        let n = norm(&joined);
        n.chars().take(600).collect()
    };
    let tail = {
        let joined = tail_src.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ");
        let n = norm(&joined);
        n.chars().take(600).collect()
    };
    Rc::new(Tab {
        ncell: spans.len(),
        colspan_count: spans.iter().filter(|&&(cs, _)| cs > 1).count(),
        rowspan_count: spans.iter().filter(|&&(_, rs)| rs > 1).count(),
        soup,
        trs,
        nrows: rows.len(),
        text: norm(&alltext),
        head,
        tail,
        grid,
        rows,
        ncols: width,
    })
}

pub fn scalar_stats(values: &[String]) -> Vec<f64> {
    let n = (values.len()).max(1) as f64;
    let joined: String = values.iter().map(|s| s.as_str()).collect();
    let length = (joined.chars().count()).max(1) as f64;
    vec![
        values.iter().filter(|v| v.is_empty()).count() as f64 / n,
        values
            .iter()
            .filter(|v| RE_NUMERIC_CELL.is_match(v).unwrap_or(false))
            .count() as f64
            / n,
        joined.chars().filter(|c| c.is_numeric()).count() as f64 / length,
        joined.chars().filter(|c| c.is_alphabetic()).count() as f64 / length,
        values.iter().filter(|v| v.chars().count() > 30).count() as f64 / n,
        (joined.chars().count() as f64 / n).ln_1p(),
    ]
}

pub fn fragment_features(tab: &Tab) -> Vec<f64> {
    let rows = &tab.rows;
    let values: Vec<String> = rows.iter().flat_map(|r| r.iter()).cloned().collect();
    let mut out = vec![
        tab.ncols as f64,
        (tab.nrows as f64).ln_1p(),
        (tab.ncell as f64).ln_1p(),
        tab.rowspan_count as f64 / (tab.ncell.max(1) as f64),
        tab.colspan_count as f64 / (tab.ncell.max(1) as f64),
    ];
    out.extend(scalar_stats(&values));
    out.extend(scalar_stats(rows.first().map(|v| v.as_slice()).unwrap_or(&[])));
    out.extend(scalar_stats(rows.last().map(|v| v.as_slice()).unwrap_or(&[])));
    out
}

pub struct Frag {
    pub page: usize,
    pub index: usize,
    pub bbox: [f64; 4],
    pub html: String,
    pub tab: Rc<Tab>,
    pub rank: usize,
    pub tables_on_page: usize,
    pub doc_top: f64,
    pub doc_bottom: f64,
    pub before: Vec<Value>,
    pub after: Vec<Value>,
    pub context: String,
    pub caption_id: String,
    pub continued: bool,
    pub group: Value,
    pub block_id: Value,
    pub page_blocks: Vec<Value>,
    pub page_width: Option<f64>,
    pub page_height: Option<f64>,
    pub recovered_table_schema: Option<Value>,
    pub body_before: Vec<Value>,
    pub body_after: Vec<Value>,
    pub summary: Vec<f64>,
    pub parallel_prose_schema: bool,
}

fn dlabel(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
fn dcontent(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}
fn dbbox(b: &Value) -> [f64; 4] {
    match b.get("block_bbox").and_then(|v| v.as_array()) {
        Some(a) => [0, 1, 2, 3].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0)),
        None => [0.0; 4],
    }
}
fn dblocks(page: &Value) -> Vec<Value> {
    page.get("parsing_res_list")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default()
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
    }
}

pub fn fragments(ctx: &Ctx, pages: &[Value], final_pages: Option<&[Value]>) -> Vec<Frag> {
    let mut out: Vec<Frag> = Vec::new();
    let mut tops: Vec<f64> = Vec::new();
    let mut bottoms: Vec<f64> = Vec::new();
    let mut running_map: HashMap<String, HashSet<usize>> = HashMap::new();
    for (pi, page) in pages.iter().enumerate() {
        let height = page.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        for b in dblocks(page) {
            let s = py_trim(dcontent(&b));
            let box_ = dbbox(&b);
            if dlabel(&b) != "table"
                && s.chars().count() > 4
                && s.chars().count() < 180
                && (((box_[1] + box_[3]) / 2.0 / height) < 0.16 || box_[1] / height > 0.9)
            {
                running_map.entry(norm(s)).or_default().insert(pi);
            }
        }
        let bb: Vec<[f64; 4]> = dblocks(page)
            .iter()
            .filter(|b| !SKIP.contains(&dlabel(b)) && !py_trim(dcontent(b)).is_empty())
            .map(|b| dbbox(b))
            .collect();
        if !bb.is_empty() {
            tops.push(bb.iter().map(|b| b[1]).fold(f64::INFINITY, f64::min) / height);
            bottoms.push(bb.iter().map(|b| b[3]).fold(f64::NEG_INFINITY, f64::max) / height);
        }
    }
    let threshold = ((pages.len() as f64 * 0.1).ceil() as usize).max(3).min(8);
    let running: HashSet<String> = running_map
        .into_iter()
        .filter(|(_, seen)| seen.len() >= threshold)
        .map(|(s, _)| s)
        .collect();
    let mut tops_sorted = tops.clone();
    tops_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut bottoms_sorted = bottoms.clone();
    bottoms_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let doc_top = if tops.is_empty() { 0.1 } else { quantile(&tops_sorted, 0.25) };
    let doc_bottom = if bottoms.is_empty() {
        0.9
    } else {
        quantile(&bottoms_sorted, 0.75)
    };
    for (pi, p) in pages.iter().enumerate() {
        let blocks = dblocks(p);
        let width = p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let height = p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let indices: Vec<usize> = blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                dlabel(b) == "table"
                    && dcontent(b).contains("<table")
                    && b.get("logical_table_handled").and_then(|v| v.as_bool()) != Some(true)
            })
            .map(|(i, _)| i)
            .collect();
        for (rank, &bi) in indices.iter().enumerate() {
            let b = &blocks[bi];
            let tab = parse_tab(ctx, dcontent(b));
            if tab.nrows == 0 {
                continue;
            }
            let before: Vec<Value> = blocks[..bi]
                .iter()
                .filter(|q| !SKIP.contains(&dlabel(q)) && !py_trim(dcontent(q)).is_empty())
                .cloned()
                .collect();
            let after: Vec<Value> = blocks[bi + 1..]
                .iter()
                .filter(|q| !SKIP.contains(&dlabel(q)) && !py_trim(dcontent(q)).is_empty())
                .cloned()
                .collect();
            let context_all: Vec<String> = before
                .iter()
                .rev()
                .take(2)
                .map(|q| dcontent(q).to_string())
                .collect();
            let mut context: Vec<String> = context_all;
            context.reverse();
            let context_joined = context.join(" ");
            let context_tail: String = {
                let chars: Vec<char> = context_joined.chars().collect();
                let start = chars.len().saturating_sub(600);
                chars[start..].iter().collect()
            };
            let mut cap_text: Option<String> = None;
            for q in before.iter().rev().take(3) {
                if let Ok(Some(caps)) = RE_CAPTION.captures(dcontent(q)) {
                    cap_text = Some(caps.get(1).unwrap().as_str().to_string());
                    break;
                }
            }
            let raw_box = dbbox(b);
            let bbox = [
                raw_box[0] / width,
                raw_box[1] / height,
                raw_box[2] / width,
                raw_box[3] / height,
            ];
            let mut f = Frag {
                page: pi,
                index: bi,
                bbox,
                html: dcontent(b).to_string(),
                tab: tab.clone(),
                rank,
                tables_on_page: indices.len(),
                doc_top,
                doc_bottom,
                before: before.clone(),
                after: after.clone(),
                context: context_tail.clone(),
                caption_id: cap_text.as_ref().map(|s| norm(s)).unwrap_or_default(),
                continued: RE_CONT.is_match(&context_tail).unwrap_or(false),
                group: Value::Null,
                block_id: Value::Null,
                page_blocks: blocks.clone(),
                page_width: Some(width),
                page_height: Some(height),
                recovered_table_schema: b.get("recovered_table_schema").cloned(),
                body_before: before
                    .iter()
                    .filter(|q| !running.contains(&norm(dcontent(q))))
                    .cloned()
                    .collect(),
                body_after: after
                    .iter()
                    .filter(|q| !running.contains(&norm(dcontent(q))))
                    .cloned()
                    .collect(),
                summary: Vec::new(),
                parallel_prose_schema: false,
            };
            if let Some(final_pages) = final_pages {
                let q = &dblocks(&final_pages[pi])[bi];
                f.group = q.get("global_group_id").cloned().unwrap_or(Value::Null);
                f.block_id = q.get("global_block_id").cloned().unwrap_or(Value::Null);
            }
            f.summary = fragment_features(&tab);
            out.push(f);
        }
    }
    if final_pages.is_some() {
        let parent: HashMap<Value, Value> = out
            .iter()
            .map(|f| (f.block_id.clone(), f.group.clone()))
            .collect();
        for f in out.iter_mut() {
            let mut g = f.group.clone();
            let mut seen: HashSet<Value> = HashSet::new();
            while let Some(next) = parent.get(&g) {
                if *next == g || seen.contains(&g) {
                    break;
                }
                seen.insert(g.clone());
                g = next.clone();
            }
            f.group = g;
        }
    }
    let mut parallel: HashMap<Vec<String>, HashSet<usize>> = HashMap::new();
    let prose_signature = |f: &Frag| -> Option<Vec<String>> {
        let rows = &f.tab.rows;
        if rows.len() < 2 || rows[0].len() < 2 || rows[0].iter().map(|s| s.chars().count()).max().unwrap_or(0) > 30 {
            return None;
        }
        let ok = (0..rows[0].len()).any(|k| {
            rows[1..]
                .iter()
                .filter(|r| r.len() > k)
                .map(|r| r[k].chars().count())
                .sum::<usize>() as f64
                / ((rows.len() - 1).max(1) as f64)
                > 45.0
        });
        if ok {
            Some(rows[0].iter().map(|s| norm(s)).collect())
        } else {
            None
        }
    };
    for w in out.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let (sa, sb) = (prose_signature(a), prose_signature(b));
        let overlap = ((a.bbox[3].min(b.bbox[3]) - a.bbox[1].max(b.bbox[1])).max(0.0))
            / (a.bbox[3] - a.bbox[1]).min(b.bbox[3] - b.bbox[1]).max(0.01);
        if let (Some(sa_v), Some(sb_v)) = (sa, sb) {
            if sa_v == sb_v && a.page == b.page && a.bbox[2] < b.bbox[0] + 0.03 && overlap > 0.65 {
                parallel.entry(sa_v).or_default().insert(a.page);
            }
        }
    }
    for f in out.iter_mut() {
        let signature: Vec<String> = if f.tab.rows.is_empty() {
            Vec::new()
        } else {
            f.tab.rows[0].iter().map(|s| norm(s)).collect()
        };
        f.parallel_prose_schema = parallel.get(&signature).map(|s| s.len()).unwrap_or(0) >= 2;
    }
    enrich_fragments(&mut out);
    out
}

fn enrich_fragments(fragments: &mut [Frag]) {
    for f in fragments.iter_mut() {
        let nearby = table_identity::nearby_caption_context(&f.before);
        f.context = nearby.iter().map(|q| dcontent(q)).collect::<Vec<_>>().join(" ");
        let mut cap: Option<String> = None;
        for q in nearby.iter().rev() {
            if let Ok(Some(caps)) = RE_CAPTION.captures(dcontent(q)) {
                cap = Some(caps.get(1).unwrap().as_str().to_string());
                break;
            }
        }
        f.caption_id = cap.map(|s| norm(&s)).unwrap_or_default();
        f.continued = RE_CONT.is_match(&f.context).unwrap_or(false);
    }
}

struct FragTerms {
    head: Vec<String>,
    head_digit: Vec<bool>,
    norm_rows5: Vec<Vec<String>>,
    ctx_norm: String,
}

fn fragment_terms(f: &Frag) -> FragTerms {
    let rows = &f.tab.rows;
    let head: Vec<String> = if rows.is_empty() {
        Vec::new()
    } else {
        rows[0].iter().map(|x| norm(x)).collect()
    };
    FragTerms {
        head_digit: head.iter().map(|x| RE_DIGIT.is_match(x).unwrap_or(false)).collect(),
        norm_rows5: rows
            .iter()
            .take(5)
            .map(|r| r.iter().map(|x| norm(x)).collect())
            .collect(),
        ctx_norm: norm(&f.context),
        head,
    }
}

pub fn pair_features(a: &Frag, b: &Frag, intervening: usize, v2: bool) -> Vec<f32> {
    let (ta, tb) = (&a.tab, &b.tab);
    let (ba, bb) = (a.bbox, b.bbox);
    let wa = ba[2] - ba[0];
    let wb = bb[2] - bb[0];
    let fa = fragment_terms(a);
    let fb = fragment_terms(b);
    let (ha, hb) = (&fa.head, &fb.head);
    let maxlen = (ha.len().max(hb.len()).max(1)) as f64;
    let equal = ha.iter().zip(hb.iter()).filter(|(x, y)| x == y).count() as f64 / maxlen;
    let header_sim = ha
        .iter()
        .zip(hb.iter())
        .map(|(x, y)| similarity(x, y))
        .sum::<f64>()
        / maxlen;
    let numerical_conflict = ha
        .iter()
        .zip(hb.iter())
        .zip(fa.head_digit.iter())
        .zip(fb.head_digit.iter())
        .filter(|(((x, y), p), q)| **p && **q && x != y)
        .count() as f64
        / maxlen;
    let mut repeat = 0usize;
    for (x, y) in fa.norm_rows5.iter().zip(fb.norm_rows5.iter()) {
        if x == y {
            repeat += 1;
        } else {
            break;
        }
    }
    let between: Vec<&Value> = if a.page != b.page {
        a.after.iter().chain(b.before.iter()).collect()
    } else {
        let take = (b.index as i64 - a.index as i64 - 1).max(0) as usize;
        a.after.iter().take(take).collect()
    };
    let titles = between
        .iter()
        .filter(|q| matches!(dlabel(q), "doc_title" | "paragraph_title" | "figure_title"))
        .count();
    let bodies: Vec<&&Value> = between
        .iter()
        .filter(|q| matches!(dlabel(q), "text" | "content" | "abstract"))
        .collect();
    let (ca, cb) = (&a.caption_id, &b.caption_id);
    let geometry: Vec<f64> = vec![
        (b.page as i64 - a.page as i64) as f64,
        intervening as f64,
        ba[1],
        ba[3],
        bb[1],
        bb[3],
        wa,
        wb,
        (wa - wb).abs() / wa.max(wb).max(0.01),
        (ba[0] - bb[0]).abs(),
        (ba[2] - bb[2]).abs(),
        ba[2].min(bb[2]) - ba[0].max(bb[0]),
        if a.rank + 1 == a.tables_on_page { 1.0 } else { 0.0 },
        if b.rank == 0 { 1.0 } else { 0.0 },
        a.tables_on_page as f64,
        b.tables_on_page as f64,
        a.rank as f64,
        b.rank as f64,
        titles as f64,
        bodies.len() as f64,
        (bodies.iter().map(|q| dcontent(q).chars().count()).sum::<usize>() as f64).ln_1p(),
        if !a.group.is_null() && a.group == b.group { 1.0 } else { 0.0 },
        if b.continued { 1.0 } else { 0.0 },
        if ca.is_empty() { 0.0 } else { 1.0 },
        if cb.is_empty() { 0.0 } else { 1.0 },
        if !ca.is_empty() && ca == cb { 1.0 } else { 0.0 },
        if !ca.is_empty() && !cb.is_empty() && ca != cb {
            1.0
        } else {
            0.0
        },
    ];
    let relations: Vec<f64> = vec![
        (ta.ncols as i64 - tb.ncols as i64).abs() as f64,
        ta.ncols.min(tb.ncols) as f64 / (ta.ncols.max(tb.ncols).max(1) as f64),
        repeat as f64,
        equal,
        header_sim,
        numerical_conflict,
        similarity(&ta.head, &tb.head),
        similarity(&ta.tail, &tb.head),
        similarity(&fa.ctx_norm, &fb.ctx_norm),
        (ha.len() as i64 - hb.len() as i64).abs() as f64,
    ];
    let (xa, xb) = (&a.summary, &b.summary);
    let mut base: Vec<f64> = Vec::new();
    base.extend(geometry);
    base.extend(relations);
    base.extend(xa.iter().copied());
    base.extend(xb.iter().copied());
    base.extend(xa.iter().zip(xb.iter()).map(|(x, y)| (x - y).abs()));
    let mut out: Vec<f32> = base.iter().map(|&v| v as f32).collect();
    if v2 {
        out.extend(super::table_features_v2::extras(a, b));
    }
    out
}

pub fn candidates(fs: &[Frag], v2: bool) -> (Vec<(usize, usize)>, Vec<Vec<f32>>) {
    let mut edges = Vec::new();
    let mut xx = Vec::new();
    for i in 0..fs.len() {
        for j in (i + 1)..(i + 8).min(fs.len()) {
            if fs[j].page - fs[i].page > 2 {
                break;
            }
            edges.push((i, j));
            xx.push(pair_features(&fs[i], &fs[j], j - i - 1, v2));
        }
    }
    (edges, xx)
}

/// 最大权指派（行数 n ≤ 列数 m），JV 增广路算法，返回每行的列编号。
fn hungarian_max(value: &[Vec<f64>]) -> Vec<usize> {
    let n = value.len();
    if n == 0 {
        return Vec::new();
    }
    let m = value[0].len();
    // cost[i][j]（1-indexed）= -value
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=m {
                if !used[j] {
                    let cur = -value[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut ans = vec![0usize; n];
    for j in 1..=m {
        if p[j] != 0 {
            ans[p[j] - 1] = j - 1;
        }
    }
    ans
}

pub fn path_cover(
    n: usize,
    edges: &[(usize, usize)],
    prob: &[f64],
    threshold: f64,
) -> Vec<(usize, usize)> {
    if edges.is_empty() || n == 0 {
        return Vec::new();
    }
    let mut value = vec![vec![-1e6f64; 2 * n]; n];
    for row in value.iter_mut() {
        for j in n..2 * n {
            row[j] = 0.0;
        }
    }
    let offset = (threshold / (1.0 - threshold)).ln();
    for (k, &(i, j)) in edges.iter().enumerate() {
        let p = prob[k].clamp(1e-6, 1.0 - 1e-6);
        value[i][j] = (p / (1.0 - p)).ln() - offset;
    }
    let assign = hungarian_max(&value);
    let mut out = Vec::new();
    for i in 0..n {
        let j = assign[i];
        if j < n && value[i][j] > 0.0 {
            out.push((i, j));
        }
    }
    out
}

static RE_CONT_STRIP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)[（(]?\s*(?:continued|cont[’']?d|续表|續表)\s*[）)]?").unwrap()
});

pub fn merge_chain(ctx: &Ctx, htmls: &[String]) -> (String, usize) {
    let clean = |s: &str| norm(&RE_CONT_STRIP.replace_all(s, ""));
    let mut result_rows: Vec<Rc<Soup>> = Vec::new();
    let mut first_rows: Option<Vec<Rc<Soup>>> = None;
    let mut removed = 0usize;
    for html in htmls {
        let soup = ctx.readonly_soup(html);
        let rows = soup.find_all_tr();
        let mut skip = 0usize;
        if let Some(first) = &first_rows {
            for (x, y) in first.iter().zip(rows.iter()).take(5) {
                let a: Vec<String> = x
                    .cells()
                    .iter()
                    .map(|c| clean(&c.get_text(" ", true)))
                    .collect();
                let b: Vec<String> = y
                    .cells()
                    .iter()
                    .map(|c| clean(&c.get_text(" ", true)))
                    .collect();
                if a.len() == b.len() && a == b {
                    skip += 1;
                } else {
                    break;
                }
            }
        }
        if first_rows.is_none() {
            first_rows = Some(rows.clone());
        }
        result_rows.extend(rows.iter().skip(skip).cloned());
        removed += skip;
    }
    let table = Soup::with_parts(
        "table",
        Vec::new(),
        result_rows
            .into_iter()
            .map(super::fast_html::Child::Elem)
            .collect(),
    );
    (table.to_html(), removed)
}

static RE_ORD_CN_ITEM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*[（(]?[一二三四五六七八九十]+[、．.）)]").unwrap());
static RE_ORD_ROW: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(\d{1,4})[.)、．]\s*[^\d]").unwrap());

pub fn ordinal_range(tab: &Tab) -> Option<(i64, i64)> {
    let mut values: Vec<i64> = Vec::new();
    for row in &tab.rows {
        if !row.is_empty() && RE_ORD_CN_ITEM.is_match(&row[0]).unwrap_or(false) {
            return None;
        }
        if !row.is_empty() {
            if let Ok(Some(caps)) = RE_ORD_ROW.captures(&row[0]) {
                if let Ok(v) = caps.get(1).unwrap().as_str().parse() {
                    values.push(v);
                }
            }
        }
    }
    if values.len() < 3
        || (values.windows(2).filter(|w| w[1] > w[0]).count() as f64)
            < 0.8 * (values.len() - 1) as f64
    {
        return None;
    }
    Some((values[0], values[values.len() - 1]))
}

fn signed_statement_killed(a: &Frag, b: &Frag) -> bool {
    if a.page == b.page {
        return false;
    }
    let clean = |s: &str| {
        let squashed: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        squashed.to_lowercase().trim_end_matches([':', '：']).to_string()
    };
    let (ar, br) = (&a.tab.rows, &b.tab.rows);
    if ar.is_empty() || br.is_empty() {
        return false;
    }
    let tail = if ar[ar.len() - 1].is_empty() {
        String::new()
    } else {
        clean(&ar[ar.len() - 1][0])
    };
    let head: Vec<String> = br
        .iter()
        .take(5)
        .filter(|r| !r.is_empty())
        .map(|r| clean(&r[0]))
        .collect();
    let head_joined = head.join(" ");
    let signature: String = a
        .after
        .iter()
        .map(|q| dcontent(q))
        .collect::<Vec<_>>()
        .join(" ");
    let signed = Regex::new(r"(?i)法定代表人|主管会计|会计机构负责人|authorized\s+signator|chief\s+financial\s+officer")

        .map(|re| re.is_match(&signature).unwrap_or(false))
        .unwrap_or(false);
    let assets = matches!(tail.as_str(), "资产总计" | "資產總計" | "totalassets");
    let liabilities = Regex::new(r"流动负债|流動負債|liabilit")
        .map(|re| re.is_match(&head_joined).unwrap_or(false))
        .unwrap_or(false);
    signed && assets && liabilities
}

pub fn identity_probability(
    ctx: &Ctx,
    a: &Frag,
    b: &Frag,
    p: f64,
) -> (f64, Option<String>) {
    let cfg = &ctx.config;
    if let Some(reason) = table_identity::reject_reason(
        &a.caption_id,
        &b.caption_id,
        &a.tab.rows,
        &a.before,
        &b.tab.rows,
        &b.before,
    ) {
        return (0.0, Some(reason));
    }
    if signed_statement_killed(a, b) {
        return (0.0, Some("closed_signed_statement_sections".into()));
    }
    let (ta, tb) = (&a.tab, &b.tab);
    let (ra, rb) = (&ta.rows, &tb.rows);
    let (ca, cb) = (&a.caption_id, &b.caption_id);
    if !ca.is_empty() && !cb.is_empty() && ca != cb && !b.continued {
        return (0.0, Some("new_caption".into()));
    }
    if cfg.table_new_caption_guard && !cb.is_empty() && ca.is_empty() && !b.continued {
        let same_old = !a.group.is_null() && a.group == b.group;
        if !same_old {
            return (0.0, Some("new_caption_after_uncaptioned_table".into()));
        }
    }
    if cfg.table_strict_identity {
        if structural_links::titled_number_reset(a, b) {
            return (0.0, Some("new_internal_title_and_number_reset".into()));
        }
        if structural_links::header_change(a, b) && !b.continued {
            return (0.0, Some("changed_column_labels".into()));
        }
    }
    let (oa, ob) = (ordinal_range(ta), ordinal_range(tb));
    if let (Some((_, a_end)), Some((b_start, _))) = (oa, ob) {
        if b_start <= a_end {
            return (0.0, Some("row_number_reset".into()));
        }
    }
    if ra.len() > 1 && rb.len() > 1 {
        let (ha, hb) = (&ra[0], &rb[0]);
        let (sa, sb) = (&ra[1], &rb[1]);
        if ha.len() == hb.len()
            && ha.len() > 2
            && ha.iter()
                .zip(hb.iter())
                .filter(|(x, y)| norm(x) == norm(y))
                .count() as f64
                / ha.len() as f64
                > 0.85
        {
            let bool_header = |row: &[String]| -> bool {
                row.len() > 2
                    && row[1..]
                        .iter()
                        .filter(|v| matches!(norm(v).as_str(), "y" | "n" | "yes" | "no" | "是" | "否"))
                        .count() as f64
                        >= 0.8 * (row.len() - 1) as f64
            };
            if bool_header(sa) && bool_header(sb) {
                let clean = |s: &str| {
                    norm(&Regex::new(r"(?i)[（(]?\s*(?:continued|cont[’']?d)\s*[）)]?")
                        .map(|re| re.replace_all(s, "").into_owned())
                        .unwrap_or_else(|_| s.to_string()))
                };
                if !sa.is_empty() && !sb.is_empty() && clean(&sa[0]) != clean(&sb[0]) {
                    return (0.0, Some("new_subtopic".into()));
                }
            }
        }
    }
    let continued = rb.iter().take(2).any(|row| row.iter().any(|v| RE_CONT.is_match(v).unwrap_or(false)))
        || b.continued;
    let boundary = (a.page + 1 == b.page
        && a.rank + 1 == a.tables_on_page
        && b.rank == 0)
        || (a.page == b.page && a.rank + 1 == b.rank);
    if continued && boundary && (a.bbox[0] - b.bbox[0]).abs() < 0.15 {
        if ta.ncols.min(tb.ncols) as f64 / (ta.ncols.max(tb.ncols).max(1) as f64) > 0.6 {
            return (0.999, Some("explicit_continuation".into()));
        }
    }
    if let (Some((_, a_end)), Some((b_start, _))) = (oa, ob) {
        if a_end + 1 == b_start && ta.ncols == tb.ncols && b.page == a.page + 1 {
            return (0.995, Some("row_number_continuation".into()));
        }
    }
    if !ra.is_empty() && !rb.is_empty() {
        let last = &ra[ra.len() - 1];
        let total = !last.is_empty()
            && Regex::new(r"(?i)^\s*(?:grand\s+total|total|合计|合計|总计|總計)\s*[:：]?\s*$")
                .map(|re| re.is_match(&last[0]).unwrap_or(false))
                .unwrap_or(false);
        let repeat = ra[0]
            .iter()
            .zip(rb[0].iter())
            .filter(|(x, y)| norm(x) == norm(y))
            .count() as f64
            / (ra[0].len().max(1) as f64);
        if total && repeat > 0.7 {
            return (0.01, Some("closed_total".into()));
        }
    }
    (p, None)
}

static RE_BARE_CN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:续表|續表|接上表|续上表|續上表)(?![\s\-—–:：]*[0-9０-９一二三四五六七八九十A-Za-z])")
        .unwrap()
});

pub fn bare_cn_continuation(f: &Frag) -> bool {
    let start = f.before.len().saturating_sub(2);
    let texts: Vec<String> = f.before[start..]
        .iter()
        .map(|q| py_trim(dcontent(q)).to_string())
        .collect();
    let marked: Vec<&String> = texts
        .iter()
        .filter(|t| RE_CONT.is_match(t).unwrap_or(false))
        .collect();
    !marked.is_empty()
        && marked
            .iter()
            .all(|t| t.chars().count() <= 12 && RE_BARE_CN.is_match(t).unwrap_or(false))
}

static RE_QUESTION_CODE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\d+(?:\.[\da-z]+)+$").unwrap());
static RE_QUESTION_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:Please|Describe|Indicate|Specify)\b").unwrap());

fn questionnaire_question(row: &Soup) -> Option<String> {
    let cc = row.cells();
    if cc.len() != 2 {
        return None;
    }
    let code = cc[0].get_text(" ", true);
    let text = cc[1].get_text(" ", true);
    if RE_QUESTION_CODE.is_match(&code).unwrap_or(false)
        && text.chars().count() > 20
        && (text.contains('?') || RE_QUESTION_START.is_match(&text).unwrap_or(false))
    {
        Some(code)
    } else {
        None
    }
}

pub fn split_questionnaires(ctx: &Ctx, final_pages: &mut [Value]) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..final_pages.len() {
        for bi in 0..dblocks(&final_pages[pi]).len() {
            let block_label = dlabel(&dblocks(&final_pages[pi])[bi]).to_string();
            let content = dcontent(&dblocks(&final_pages[pi])[bi]).to_string();
            if block_label != "table" || content.is_empty() {
                continue;
            }
            let soup = ctx.readonly_soup(&content);
            let rows = soup.find_all_tr();
            if rows.is_empty() {
                continue;
            }
            let marker = |row: &Soup| -> Option<String> {
                let cc = row.cells();
                if cc.len() != 2 {
                    return None;
                }
                let code = cc[0].get_text(" ", true);
                let text = cc[1].get_text(" ", true);
                if RE_QUESTION_CODE.is_match(&code).unwrap_or(false) && text.chars().count() > 20 {
                    Some(code)
                } else {
                    None
                }
            };
            let mut starts: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter(|(_, r)| marker(r).is_some())
                .map(|(i, _)| i)
                .collect();
            let mut bounds: Vec<usize> = starts.clone();
            bounds.push(rows.len());
            let mut cycles: Vec<HashSet<String>> = Vec::new();
            for w in bounds.windows(2) {
                let mut set: HashSet<String> = HashSet::new();
                for r in &rows[w[0] + 1..w[1]] {
                    let cc = r.cells();
                    if cc.len() == 2 {
                        let t = cc[0].get_text("", true);
                        if !t.is_empty() {
                            set.insert(norm(&t));
                        }
                    }
                }
                cycles.push(set);
            }
            let recurring = cycles
                .windows(2)
                .filter(|w| {
                    let inter = w[0].intersection(&w[1]).count();
                    inter >= 3
                        && (inter as f64) / (w[0].union(&w[1]).count().max(1) as f64) > 0.3
                })
                .count();
            if starts.is_empty()
                || starts[0] != 0
                || (recurring as f64) < ((starts.len() - 1) as f64 * 0.4).max(1.0)
            {
                if questionnaire_question(&rows[0]).is_none() {
                    continue;
                }
                starts = rows
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| questionnaire_question(r).is_some())
                    .map(|(i, _)| i)
                    .collect();
            }
            let distinct: HashSet<Option<String>> =
                starts.iter().map(|&i| marker(&rows[i])).collect();
            if distinct.len() < 2 {
                continue;
            }
            let mut chunks: Vec<String> = Vec::new();
            let mut bounds2 = starts.clone();
            bounds2.push(rows.len());
            for w in bounds2.windows(2) {
                let mut chunk = String::from("<table>");
                for r in &rows[w[0]..w[1]] {
                    chunk.push_str(&r.to_html());
                }
                chunk.push_str("</table>");
                chunks.push(chunk);
            }
            let ntables = starts.len();
            let joined = chunks.join("\n\n");
            if let Some(obj) = dblocks_mut(final_pages, pi)[bi].as_object_mut() {
                obj.insert("block_content".to_string(), json!(joined));
            }
            logs.push(json!({
                "kind": "independent_questionnaire_tables",
                "page": pi + 1,
                "block": bi,
                "tables": ntables,
            }));
        }
    }
    logs
}

fn dblocks_mut<'a>(pages: &'a mut [Value], pi: usize) -> &'a mut Vec<Value> {
    pages[pi]
        .get_mut("parsing_res_list")
        .and_then(|v| v.as_array_mut())
        .unwrap()
}

pub fn apply(
    ctx: &Ctx,
    pages: &mut [Value],
    final_pages: &mut [Value],
    model: &TreeClassifier,
) -> Vec<Value> {
    let fs = fragments(ctx, pages, Some(final_pages));
    let n = fs.len();
    let v2 = ctx.table_features_v2.get();
    let (edges, xx) = candidates(&fs, v2);
    let mut p: Vec<f64> = if edges.is_empty() {
        Vec::new()
    } else {
        model.predict_proba_f32(&xx).iter().map(|r| r[1]).collect()
    };
    let learned0 = p.clone();
    let mut decisions: Vec<Value> = Vec::new();
    let original: Vec<Value> = fs
        .iter()
        .map(|f| dblocks(&final_pages[f.page])[f.index].clone())
        .collect();
    let mut oldgroups: HashMap<Value, Vec<usize>> = HashMap::new();
    for (i, f) in fs.iter().enumerate() {
        oldgroups.entry(f.group.clone()).or_default().push(i);
    }
    let oldedges: HashSet<(usize, usize)> = oldgroups
        .values()
        .flat_map(|inds| inds.windows(2).map(|w| (w[0], w[1])))
        .collect();
    // header_mode == "structure" 分支。
    for (ei, &(i, j)) in edges.iter().enumerate() {
        let mut required = 0.5f64;
        if fs[i].summary[6].min(fs[j].summary[6]) < 0.15 {
            required = required.max(0.65);
        }
        let learned = learned0[ei];
        p[ei] = if oldedges.contains(&(i, j)) {
            0.99
        } else if j == i + 1 && learned > required {
            0.8
        } else {
            0.001
        };
    }
    for (ei, &(i, j)) in edges.iter().enumerate() {
        if p[ei] > 0.5 {
            continue;
        }
        if let Some((cost, pairs, cols)) = super::column_alignment::continuation(&fs[i], &fs[j]) {
            p[ei] = 0.9;
            decisions.push(json!({
                "kind": "schema_continuation",
                "left": [fs[i].page + 1, fs[i].index],
                "right": [fs[j].page + 1, fs[j].index],
                "cost": cost,
                "mapping": pairs.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>(),
                "columns": cols,
            }));
        }
    }
    for (ei, &(i, j)) in edges.iter().enumerate() {
        let old = p[ei];
        let (np, reason) = identity_probability(ctx, &fs[i], &fs[j], old);
        p[ei] = np;
        let mut reason = reason;
        if reason.is_none() {
            let (np2, r2) = structural_links::proposal(&fs[i], &fs[j], p[ei]);
            p[ei] = np2;
            reason = r2;
        }
        if let Some(reason) = reason {
            decisions.push(json!({
                "kind": reason,
                "left": [fs[i].page + 1, fs[i].index],
                "right": [fs[j].page + 1, fs[j].index],
                "before": old,
                "after": p[ei],
            }));
        }
    }
    let cfg = &ctx.config;
    if cfg.table_veto_continued || cfg.table_veto_learned != 0.0 {
        for (ei, &(i, j)) in edges.iter().enumerate() {
            if fs[i].page == fs[j].page || p[ei] <= 0.5 {
                continue;
            }
            let mut why: Option<&str> = None;
            if cfg.table_veto_continued && fs[j].continued {
                why = Some("continued_caption");
            } else if cfg.table_veto_learned != 0.0 && learned0[ei] < cfg.table_veto_learned {
                why = Some("low_learned");
            }
            if why == Some("continued_caption")
                && cfg.table_veto_bare_cn
                && bare_cn_continuation(&fs[j])
            {
                decisions.push(json!({
                    "kind": "bare_continuation_kept",
                    "left": [fs[i].page + 1, fs[i].index],
                    "right": [fs[j].page + 1, fs[j].index],
                    "learned": learned0[ei],
                    "before": p[ei],
                }));
                why = None;
            }
            if let Some(why) = why {
                decisions.push(json!({
                    "kind": "table_floor_veto",
                    "reason": why,
                    "left": [fs[i].page + 1, fs[i].index],
                    "right": [fs[j].page + 1, fs[j].index],
                    "learned": learned0[ei],
                    "before": p[ei],
                }));
                p[ei] = 0.001;
            }
        }
    }
    let selected = path_cover(n, &edges, &p, 0.5);
    let succ: HashMap<usize, usize> = selected.iter().copied().collect();
    let incoming: HashSet<usize> = selected.iter().map(|&(_, j)| j).collect();
    let mut chains: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        if incoming.contains(&i) {
            continue;
        }
        let mut chain = vec![i];
        while let Some(&nx) = succ.get(chain.last().unwrap()) {
            chain.push(nx);
        }
        chains.push(chain);
    }
    for f in &fs {
        let b = &mut dblocks_mut(final_pages, f.page)[f.index];
        if let Some(obj) = b.as_object_mut() {
            obj.insert("block_label".to_string(), json!("table"));
            obj.insert("block_content".to_string(), json!(""));
        }
    }
    let mut logs: Vec<Value> = Vec::new();
    for inds in &chains {
        let changed = inds.iter().any(|&i| {
            let f = &fs[i];
            dblocks(&pages[f.page])[f.index]
                .get("table_rebuild")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        });
        let same_old = oldgroups
            .get(&fs[inds[0]].group)
            .map(|g| g == inds)
            .unwrap_or(false);
        if same_old && !changed {
            for &i in inds {
                let f = &fs[i];
                dblocks_mut(final_pages, f.page)[f.index] = original[i].clone();
            }
            continue;
        }
        let chain_frags: Vec<&Frag> = inds.iter().map(|&i| &fs[i]).collect();
        let (revised_htmls, repairs) = super::table_row_repair::repair(ctx, &chain_frags);
        logs.extend(repairs);
        let (text, removed) = merge_chain(ctx, &revised_htmls);
        let f0 = chain_frags[0];
        if let Some(obj) = dblocks_mut(final_pages, f0.page)[f0.index].as_object_mut() {
            obj.insert("block_content".to_string(), json!(text));
        }
        if chain_frags.len() > 1 {
            logs.push(json!({
                "kind": "graph_table_chain",
                "fragments": chain_frags.iter().map(|f| json!([f.page + 1, f.index])).collect::<Vec<_>>(),
                "removed_header_rows": removed,
            }));
        }
    }
    logs.extend(decisions);
    logs
}

pub fn extra_map(items: Vec<(&str, Value)>) -> Map<String, Value> {
    let mut m = Map::new();
    for (k, v) in items {
        m.insert(k.to_string(), v);
    }
    m
}
