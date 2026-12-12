use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::charcount;
use super::text_features::{dblocks, dcontent, dlabel, dbbox};
use super::textutil::py_trim;

pub const VISUAL: &[&str] = &["image", "chart", "seal", "header_image", "footer_image"];
pub const TEXT: &[&str] = &["text", "doc_title", "paragraph_title", "header", "footer", "figure_title"];
pub const LABELS: &[&str] = &[
    "chart",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "header",
    "header_image",
    "image",
    "paragraph_title",
    "seal",
    "text",
];

static RE_NODE_MARK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)[。;；!?！？]|\b(?:report|annual|year|chapter)\b|年度|报告|報告|第.{1,4}[章節节]").unwrap()
});
static RE_COVER_BAD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:著|编著|編著|主编|主編|译|譯|编译|編譯|审校|審校)\s*$|^(?:by\s|written\s+by|edited\s+by|translated\s+by|author\s*:)")
        .unwrap()
});

pub fn union(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

pub fn area(a: [f64; 4]) -> f64 {
    (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0)
}

pub fn overlap(a: [f64; 4], b: [f64; 4]) -> f64 {
    (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0)
}

pub struct GNode {
    pub page_id: usize,
    pub block: usize,
    pub bbox: [f64; 4],
    pub label: String,
    pub text: String,
    pub visual: bool,
}

fn node_features(r: &GNode) -> Vec<f64> {
    let (a, b, c, d) = (r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]);
    let s = &r.text;
    let n = (s.chars().count()).max(1) as f64;
    let mut out: Vec<f64> = vec![
        a,
        b,
        c,
        d,
        c - a,
        d - b,
        area(r.bbox),
        (n).ln_1p(),
        s.matches('\n').count() as f64,
        s.chars().filter(|ch| ch.is_numeric()).count() as f64 / n,
        s.chars().filter(|ch| ch.is_uppercase()).count() as f64 / n,
        charcount::cjk(s) as f64 / n,
        if RE_NODE_MARK.is_match(s).unwrap_or(false) { 1.0 } else { 0.0 },
    ];
    for lab in LABELS {
        out.push(if r.label == *lab { 1.0 } else { 0.0 });
    }
    out
}

pub fn extract(pages: &[Value]) -> (Vec<GNode>, Vec<(usize, usize)>, Vec<Vec<f32>>) {
    let mut nodes: Vec<GNode> = Vec::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut features: Vec<Vec<f32>> = Vec::new();
    let total_pages = pages.len();
    for (pi, p) in pages.iter().enumerate() {
        let blocks = dblocks(p);
        let w = p.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let h = p.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let mut local: Vec<usize> = Vec::new();
        for (bi, b) in blocks.iter().enumerate() {
            let s = py_trim(dcontent(b)).to_string();
            let label = dlabel(b).to_string();
            if !VISUAL.contains(&label.as_str())
                && !(TEXT.contains(&label.as_str())
                    && (1..=120).contains(&s.chars().count()))
            {
                continue;
            }
            let raw = dbbox(b);
            let bx = [raw[0] / w, raw[1] / h, raw[2] / w, raw[3] / h];
            local.push(nodes.len());
            nodes.push(GNode {
                page_id: pi + 1,
                block: bi,
                bbox: bx,
                label: label.clone(),
                text: s,
                visual: VISUAL.contains(&label.as_str()),
            });
        }
        if !local.iter().any(|&i| nodes[i].visual) {
            continue;
        }
        let context: Vec<f64> = vec![
            blocks.len() as f64,
            blocks
                .iter()
                .filter(|q| VISUAL.contains(&dlabel(q)))
                .count() as f64,
            blocks.iter().filter(|q| dlabel(q) == "table").count() as f64,
            blocks.iter().filter(|q| dlabel(q) == "figure_title").count() as f64,
            blocks
                .iter()
                .filter(|q| dcontent(q).chars().count() > 120)
                .count() as f64,
            if pi == 0 { 1.0 } else { 0.0 },
            if pi < 3 { 1.0 } else { 0.0 },
            (total_pages as f64).ln_1p(),
        ];
        for (off, &i) in local.iter().enumerate() {
            let a = &nodes[i];
            for &j in &local[off + 1..] {
                let b = &nodes[j];
                if !a.visual && !b.visual {
                    continue;
                }
                let (aa, bb) = (a.bbox, b.bbox);
                let u = union(aa, bb);
                let xd = (aa[0].max(bb[0]) - aa[2].min(bb[2])).max(0.0);
                let yd = (aa[1].max(bb[1]) - aa[3].min(bb[3])).max(0.0);
                if (xd * xd + yd * yd).sqrt() > 0.075 || area(u) > 0.55 {
                    continue;
                }
                let (aw, ah) = (aa[2] - aa[0], aa[3] - aa[1]);
                let (bw, bh) = (bb[2] - bb[0], bb[3] - bb[1]);
                let xover = (aa[2].min(bb[2]) - aa[0].max(bb[0])).max(0.0);
                let yover = (aa[3].min(bb[3]) - aa[1].max(bb[1])).max(0.0);
                let inside = blocks
                    .iter()
                    .filter(|q| {
                        matches!(dlabel(q), "table" | "figure_title") && {
                            let raw = dbbox(q);
                            overlap(u, [raw[0] / w, raw[1] / h, raw[2] / w, raw[3] / h]) > 0.0
                        }
                    })
                    .count();
                let mut feat = node_features(a);
                feat.extend(node_features(b));
                feat.extend(context.iter().copied());
                feat.extend([
                    xd,
                    yd,
                    xover / aw.min(bw).max(0.001),
                    yover / ah.min(bh).max(0.001),
                    aw / bw.max(0.001),
                    ah / bh.max(0.001),
                    area(u),
                    area(u) / (area(aa) + area(bb)).max(0.0001),
                    inside as f64,
                    (a.block as f64 - b.block as f64).abs(),
                    ((aa[0] + aa[2] - bb[0] - bb[2]) / 2.0).abs(),
                    ((aa[1] + aa[3] - bb[1] - bb[3]) / 2.0).abs(),
                ]);
                edges.push((i, j));
                features.push(feat.iter().map(|&v| v as f32).collect());
            }
        }
    }
    (nodes, edges, features)
}

pub struct GraphicGroup {
    pub event: Value,
    pub page_id: usize,
    pub visual_members: Vec<usize>,
    pub bbox_norm: [f64; 4],
}

pub fn group(nodes: &[GNode], edges: &[(usize, usize)], prob: &[f64], threshold: f64) -> Vec<GraphicGroup> {
    let n = nodes.len();
    let mut parent: Vec<usize> = (0..n).collect();
    let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut boxes: Vec<[f64; 4]> = nodes.iter().map(|r| r.bbox).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut order: Vec<usize> = (0..edges.len()).collect();
    order.sort_by(|&x, &y| prob[y].partial_cmp(&prob[x]).unwrap_or(std::cmp::Ordering::Equal).then(x.cmp(&y)));
    for k in order {
        if prob[k] < threshold {
            break;
        }
        let (i, j) = edges[k];
        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
        if a == b {
            continue;
        }
        let u = union(boxes[a], boxes[b]);
        let members: Vec<usize> = groups[a].iter().chain(groups[b].iter()).copied().collect();
        if members.len() > 6 || area(u) > 0.55 {
            continue;
        }
        if members.iter().map(|&q| area(nodes[q].bbox)).sum::<f64>() < 0.25 * area(u) {
            continue;
        }
        parent[b] = a;
        groups[a] = members;
        boxes[a] = u;
        groups[b] = Vec::new();
    }
    let mut out: Vec<GraphicGroup> = Vec::new();
    for root in 0..n {
        let inds = &groups[root];
        if inds.len() > 1 && inds.iter().any(|&i| nodes[i].visual) {
            let visual_members: Vec<usize> = inds
                .iter()
                .filter(|&&i| nodes[i].visual)
                .map(|&i| nodes[i].block)
                .collect();
            let bbox_norm: [f64; 4] =
                boxes[root].map(|v| super::textutil::py_round(v * 1000.0));
            let bbox_rounded: Vec<i64> = bbox_norm.iter().map(|&v| v as i64).collect();
            out.push(GraphicGroup {
                event: json!({
                    "page_id": nodes[inds[0]].page_id,
                    "members": inds.iter().map(|&i| nodes[i].block).collect::<Vec<_>>(),
                    "visual_members": visual_members.clone(),
                    "bbox_norm": bbox_rounded,
                }),
                page_id: nodes[inds[0]].page_id,
                visual_members,
                bbox_norm,
            });
        }
    }
    out
}

pub fn cover_mark(page: &Value, members: &[usize], bbox_norm: &[f64; 4]) -> bool {
    let bs: Vec<&Value> = dblocks(page)
        .iter()
        .filter(|b| !matches!(dlabel(b), "header" | "footer" | "number"))
        .collect();
    if bs.len() > 12 || bs.iter().any(|b| matches!(dlabel(b), "table" | "figure_title")) {
        return false;
    }
    if !bs.iter().any(|b| matches!(dlabel(b), "doc_title" | "paragraph_title")) {
        return false;
    }
    if bs.iter().filter(|b| dcontent(b).chars().count() > 100).count() > 1 {
        return false;
    }
    for &i in members {
        let part = &dblocks(page)[i];
        if TEXT.contains(&dlabel(part))
            && RE_COVER_BAD.is_match(py_trim(dcontent(part))).unwrap_or(false)
        {
            return false;
        }
    }
    let (a, b, c, d) = (bbox_norm[0], bbox_norm[1], bbox_norm[2], bbox_norm[3]);
    (c - a) * (d - b) <= 120000.0 && c - a < 650.0 && d - b < 240.0
}
