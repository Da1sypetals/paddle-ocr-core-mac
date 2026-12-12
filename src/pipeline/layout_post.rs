use crate::models::layout_v3::RawLayoutBox;

/// 版面检测后处理后的检测框（对应 paddlex restructured_boxes 的 dict）。
#[derive(Debug, Clone)]
pub struct DetBox {
    pub cls_id: i32,
    pub label: String,
    pub score: f32,
    pub coordinate: [i32; 4],
    /// update_order_index 后的顺序；SKIP_ORDER_LABELS 中的标签为 0。
    pub order: i32,
}

pub const SKIP_ORDER_LABELS: &[&str] = &[
    "figure_title",
    "vision_footnote",
    "image",
    "chart",
    "table",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "footnote",
    "aside_text",
];

/// 1.0 版本 YAML layout_merge_bboxes_mode 中 "large" 的类别（按标签名，
/// 对应 V4 的 chart/display_formula/doc_title/inline_formula/paragraph_title）。
fn merge_mode_large(label: &str) -> bool {
    matches!(
        label,
        "chart" | "formula" | "display_formula" | "inline_formula" | "doc_title" | "paragraph_title"
    )
}

fn iou_rect(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1 + 1.0).max(0.0) * (y2 - y1 + 1.0).max(0.0);
    let area_a = (a[2] - a[0] + 1.0) * (a[3] - a[1] + 1.0);
    let area_b = (b[2] - b[0] + 1.0) * (b[3] - b[1] + 1.0);
    inter / (area_a + area_b - inter)
}

#[derive(Clone)]
struct WorkBox {
    cls_id: i32,
    label: String,
    score: f32,
    // 浮点像素坐标（unclip 之前为整数值）
    coord: [f32; 4],
    order: i32,
}

/// LayoutAnalysisProcess.apply 的矩形路径复刻（V3 无 quad/mask/polygon）。
/// raw 为 detect 的原始框（归一化坐标、已过阈值），labels 为 cls_id→label。
pub fn layout_postprocess(
    raw: Vec<RawLayoutBox>,
    labels: &dyn Fn(i32) -> String,
    page_w: i32,
    page_h: i32,
    threshold: f32,
) -> Vec<DetBox> {
    // boxes[:, 2:6] = np.round(...)：ties-even 四舍五入为整数像素。
    let mut boxes: Vec<WorkBox> = raw
        .into_iter()
        .map(|b| WorkBox {
            cls_id: b.cls_id,
            label: labels(b.cls_id),
            score: b.score,
            coord: [
                (b.bbox[0] * page_w as f32).round_ties_even(),
                (b.bbox[1] * page_h as f32).round_ties_even(),
                (b.bbox[2] * page_w as f32).round_ties_even(),
                (b.bbox[3] * page_h as f32).round_ties_even(),
            ],
            order: b.reading_order,
        })
        .filter(|b| b.score > threshold && b.cls_id > -1)
        .collect();
    if boxes.is_empty() {
        return Vec::new();
    }

    // layout_nms：iou_same=0.6, iou_diff=0.98，分数降序贪心。
    let mut idx: Vec<usize> = (0..boxes.len()).collect();
    idx.sort_by(|&a, &b| boxes[b].score.partial_cmp(&boxes[a].score).unwrap());
    let mut selected: Vec<usize> = Vec::new();
    while !idx.is_empty() {
        let cur = idx.remove(0);
        selected.push(cur);
        idx.retain(|&i| {
            let thr = if boxes[cur].cls_id == boxes[i].cls_id { 0.6 } else { 0.98 };
            iou_rect(&boxes[cur].coord, &boxes[i].coord) < thr
        });
    }
    boxes = selected.into_iter().map(|i| boxes[i].clone()).collect();

    // 丢弃覆盖近整页的 image 框（除非全部被丢弃）。
    if boxes.len() > 1 {
        let area_thres = if page_w > page_h { 0.82f32 } else { 0.93f32 };
        let page_area = (page_w * page_h) as f32;
        let is_large: Vec<bool> = boxes
            .iter()
            .map(|b| {
                if b.label != "image" {
                    return false;
                }
                let x1 = b.coord[0].clamp(0.0, page_w as f32);
                let y1 = b.coord[1].clamp(0.0, page_h as f32);
                let x2 = b.coord[2].clamp(0.0, page_w as f32);
                let y2 = b.coord[3].clamp(0.0, page_h as f32);
                (x2 - x1) * (y2 - y1) > area_thres * page_area
            })
            .collect();
        if !is_large.iter().all(|&x| x) {
            let mut it = is_large.into_iter();
            boxes.retain(|_| !it.next().unwrap_or(false));
        }
    }

    // layout_merge_bboxes_mode 包含过滤（large 类别：丢弃被其他框包含的框）。
    let formula_label = "formula";
    let mut keep_mask = vec![true; boxes.len()];
    let categories: Vec<i32> = {
        let mut v: Vec<i32> = boxes.iter().map(|b| b.cls_id).collect();
        v.sort();
        v.dedup();
        v
    };
    for cat in categories {
        let mode_large = boxes
            .iter()
            .find(|b| b.cls_id == cat)
            .map(|b| merge_mode_large(&b.label))
            .unwrap_or(false);
        if !mode_large {
            continue;
        }
        // check_containment(mode="large", category_index=cat)
        let mut contained = vec![false; boxes.len()];
        for i in 0..boxes.len() {
            for j in 0..boxes.len() {
                if i == j {
                    continue;
                }
                if boxes[i].label == formula_label && boxes[j].label != formula_label {
                    continue;
                }
                if boxes[j].cls_id != cat {
                    continue;
                }
                if is_contained(&boxes[i].coord, &boxes[j].coord) {
                    contained[i] = true;
                }
            }
        }
        for i in 0..boxes.len() {
            keep_mask[i] &= !contained[i];
        }
    }
    let mut it = keep_mask.into_iter();
    boxes.retain(|_| it.next().unwrap_or(false));
    if boxes.is_empty() {
        return Vec::new();
    }

    // 按几何阅读顺序（XY-cut）排序：V3 的 GlobalPointer 顺序在多栏页面会跨栏跳转。
    geometric_reading_order(&mut boxes);

    // unclip_boxes，ratio=(1.0, 1.0)：恒等，但保持公式完整。
    for b in boxes.iter_mut() {
        let (x1, y1, x2, y2) = (b.coord[0], b.coord[1], b.coord[2], b.coord[3]);
        let w = x2 - x1;
        let h = y2 - y1;
        let cx = x1 + w / 2.0;
        let cy = y1 + h / 2.0;
        b.coord = [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0];
    }

    // restructured_boxes：钳制到图像内并丢弃退化框。
    let mut out: Vec<DetBox> = Vec::new();
    for b in &boxes {
        let xmin = (b.coord[0].max(0.0)) as i32;
        let ymin = (b.coord[1].max(0.0)) as i32;
        let xmax = (b.coord[2].min(page_w as f32)) as i32;
        let ymax = (b.coord[3].min(page_h as f32)) as i32;
        if xmax <= xmin || ymax <= ymin {
            continue;
        }
        out.push(DetBox {
            cls_id: b.cls_id,
            label: b.label.clone(),
            score: b.score,
            coordinate: [xmin, ymin, xmax, ymax],
            order: 0,
        });
    }

    // update_order_index。
    let mut order_index = 1;
    for b in out.iter_mut() {
        if SKIP_ORDER_LABELS.contains(&b.label.as_str()) {
            b.order = 0;
        } else {
            b.order = order_index;
            order_index += 1;
        }
    }
    out
}

fn is_contained(box1: &[f32; 4], box2: &[f32; 4]) -> bool {
    let area1 = (box1[2] - box1[0]) * (box1[3] - box1[1]);
    let iw = (box1[2].min(box2[2]) - box1[0].max(box2[0])).max(0.0);
    let ih = (box1[3].min(box2[3]) - box1[1].max(box2[1])).max(0.0);
    let inter = iw * ih;
    let iou = if area1 > 0.0 { inter / area1 } else { 0.0 };
    iou >= 0.9
}

fn overlap_small(a: &[i32; 4], b: &[i32; 4]) -> f64 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0);
    let inter = iw as f64 * ih as f64;
    let area_a = ((a[2] - a[0]) * (a[3] - a[1])).unsigned_abs() as f64;
    let area_b = ((b[2] - b[0]) * (b[3] - b[1])).unsigned_abs() as f64;
    let small = area_a.min(area_b);
    if small > 0.0 {
        inter / small
    } else {
        0.0
    }
}

/// 几何阅读顺序（XY-cut）：在横向与纵向空白带中选择较宽的一条切分，递归排序。
/// axis=0 表示竖向切分（按 coord[0]/coord[2]，左右分组），axis=1 表示横向切分。
fn cut_band(idxs: &[usize], boxes: &[WorkBox], axis: usize) -> Option<(f32, f32)> {
    let lo = axis;
    let hi = axis + 2;
    let mut edges: Vec<f32> = Vec::with_capacity(idxs.len() * 2);
    for &i in idxs {
        edges.push(boxes[i].coord[lo]);
        edges.push(boxes[i].coord[hi]);
    }
    edges.sort_by(|a, b| a.partial_cmp(b).unwrap());
    edges.dedup();
    let mut best: Option<(f32, f32)> = None;
    for w in edges.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b - a <= 0.0 {
            continue;
        }
        let mid = (a + b) / 2.0;
        let mut left_count = 0usize;
        let mut crosses = false;
        for &i in idxs {
            let (x0, x1) = (boxes[i].coord[lo], boxes[i].coord[hi]);
            if x0 < mid && mid < x1 {
                crosses = true;
                break;
            }
            if x1 <= mid {
                left_count += 1;
            }
        }
        if crosses || left_count == 0 || left_count == idxs.len() {
            continue;
        }
        let width = b - a;
        if best.map_or(true, |(_, bw)| width > bw) {
            best = Some((mid, width));
        }
    }
    best
}

fn xy_sort(idxs: Vec<usize>, boxes: &[WorkBox]) -> Vec<usize> {
    if idxs.len() <= 1 {
        return idxs;
    }
    let v = cut_band(&idxs, boxes, 0);
    let h = cut_band(&idxs, boxes, 1);
    let chosen: Option<(usize, f32)> = match (v, h) {
        (Some((mv, wv)), Some((mh, wh))) => {
            if wv >= wh {
                Some((0, mv))
            } else {
                Some((1, mh))
            }
        }
        (Some((mv, _)), None) => Some((0, mv)),
        (None, Some((mh, _))) => Some((1, mh)),
        (None, None) => None,
    };
    match chosen {
        None => {
            let mut v = idxs;
            v.sort_by(|&a, &b| {
                boxes[a]
                    .coord[1]
                    .partial_cmp(&boxes[b].coord[1])
                    .unwrap()
                    .then(
                        boxes[a]
                            .coord[0]
                            .partial_cmp(&boxes[b].coord[0])
                            .unwrap(),
                    )
                    .then(a.cmp(&b))
            });
            v
        }
        Some((axis, mid)) => {
            let lo = axis;
            let (mut left, mut right): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
            for i in idxs {
                if boxes[i].coord[lo] >= mid {
                    right.push(i);
                } else {
                    left.push(i);
                }
            }
            let mut out = xy_sort(left, boxes);
            out.extend(xy_sort(right, boxes));
            out
        }
    }
}

fn geometric_reading_order(boxes: &mut Vec<WorkBox>) {
    if boxes.len() <= 1 {
        return;
    }
    let idxs: Vec<usize> = (0..boxes.len()).collect();
    let order = xy_sort(idxs, boxes);
    let old = boxes.clone();
    for (dst, &src) in order.iter().enumerate() {
        boxes[dst] = old[src].clone();
        boxes[dst].order = dst as i32;
    }
}

/// filter_boxes（layout_analysis/processors.py）的矩形路径复刻。
pub fn filter_boxes(src: &[DetBox]) -> Vec<DetBox> {
    let boxes: Vec<DetBox> = src
        .iter()
        .filter(|b| b.label != "reference")
        .cloned()
        .collect();
    let areas: Vec<f64> = boxes
        .iter()
        .map(|b| {
            ((b.coordinate[2] - b.coordinate[0]) * (b.coordinate[3] - b.coordinate[1]))
                .unsigned_abs() as f64
        })
        .collect();
    let mut dropped = vec![false; boxes.len()];
    for i in 0..boxes.len() {
        let w = boxes[i].coordinate[2] - boxes[i].coordinate[0];
        let h = boxes[i].coordinate[3] - boxes[i].coordinate[1];
        if w < 6 || h < 6 {
            dropped[i] = true;
        }
        for j in (i + 1)..boxes.len() {
            if dropped[i] || dropped[j] {
                continue;
            }
            let overlap = overlap_small(&boxes[i].coordinate, &boxes[j].coordinate);
            if boxes[i].label == "inline_formula" || boxes[j].label == "inline_formula" {
                if overlap > 0.5 {
                    if boxes[i].label == "inline_formula" {
                        dropped[i] = true;
                    }
                    if boxes[j].label == "inline_formula" {
                        dropped[j] = true;
                    }
                    continue;
                }
            }
            if overlap > 0.7 {
                let li = boxes[i].label.as_str();
                let lj = boxes[j].label.as_str();
                let special = ["image", "table", "seal", "chart"];
                if (special.contains(&li) || special.contains(&lj)) && li != lj {
                    if lj != "table" && li != "table"
                        || (special.contains(&li) && special.contains(&lj))
                    {
                        continue;
                    }
                }
                if areas[i] >= areas[j] {
                    dropped[j] = true;
                } else {
                    dropped[i] = true;
                }
            }
        }
    }
    boxes
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| !dropped[*idx])
        .map(|(_, b)| b)
        .collect()
}
