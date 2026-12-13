use crate::models::layout_v4::LayoutV4Raw;

/// 版面检测后处理后的检测框（对应 paddlex restructured_boxes 的 dict）。
#[derive(Debug, Clone)]
pub struct DetBox {
    pub cls_id: i32,
    pub label: String,
    pub score: f32,
    pub coordinate: [i32; 4],
    /// update_order_index 后的顺序；SKIP_ORDER_LABELS 中的标签为 0。
    pub order: i32,
    /// 四边形角点绝对像素坐标（x1,y1,...,x4,y4），V4 模型给出。
    pub quad: Option<[f32; 8]>,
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

struct WorkBox {
    cls_id: i32,
    label: String,
    score: f32,
    coord: [f32; 4],
    quad: [f32; 8],
    qi: i32,
    order: i32,
}

/// LayoutAnalysisProcess.apply 按 PaddleOCR-VL-1.8 管线配置复刻：
/// threshold=0.3、layout_nms=True（nms_quad）、layout_unclip_ratio=[1.0, 1.0]
/// （恒等）、layout_merge_bboxes_mode 按类 large/union、quad+qi+rel/roor 齐备。
pub fn layout_postprocess_v4(
    raw: LayoutV4Raw,
    labels: &dyn Fn(i32) -> String,
    page_w: i32,
    page_h: i32,
    threshold: f32,
) -> Vec<DetBox> {
    // boxes[:, 2:6] = np.round(...)：ties-even；aabb 由 quad 角点 min/max 得到。
    let mut boxes: Vec<WorkBox> = raw
        .boxes
        .into_iter()
        .map(|b| {
            let xs = [b.quad[0], b.quad[2], b.quad[4], b.quad[6]];
            let ys = [b.quad[1], b.quad[3], b.quad[5], b.quad[7]];
            let coord = [
                xs.iter().cloned().fold(f32::INFINITY, f32::min).round_ties_even(),
                ys.iter().cloned().fold(f32::INFINITY, f32::min).round_ties_even(),
                xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max).round_ties_even(),
                ys.iter().cloned().fold(f32::NEG_INFINITY, f32::max).round_ties_even(),
            ];
            WorkBox {
                cls_id: b.cls_id,
                label: labels(b.cls_id),
                score: b.score,
                coord,
                quad: b.quad,
                qi: b.qi,
                order: 0,
            }
        })
        .filter(|b| b.score > threshold && b.cls_id > -1)
        .collect();
    if boxes.is_empty() {
        return Vec::new();
    }

    // 阅读顺序在阈值过滤后立即计算（重复 qi 共享同一 rank）。
    let qis: Vec<i32> = boxes.iter().map(|b| b.qi).collect();
    let ranks = compute_reading_order(&qis, &raw.rel, &raw.roor);
    for (b, r) in boxes.iter_mut().zip(ranks.iter()) {
        b.order = *r;
    }

    // layout_nms=True（PaddleOCR-VL-1.8 管线配置）：nms_quad 四边形 IoU 贪心抑制，
    // 同类阈值 0.6、异类阈值 0.98。索引按分数降序（np.argsort 后逆序）。
    {
        let areas: Vec<f32> = boxes.iter().map(|b| repaired_polygon_area(&b.quad)).collect();
        let mut remaining: Vec<usize> = (0..boxes.len()).collect();
        remaining.sort_by(|&a, &b| {
            boxes[b]
                .score
                .partial_cmp(&boxes[a].score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.cmp(&a))
        });
        let mut keep_mask = vec![false; boxes.len()];
        while let Some(&cur) = remaining.first() {
            remaining.remove(0);
            keep_mask[cur] = true;
            let cur_quad = boxes[cur].quad;
            let cur_cls = boxes[cur].cls_id;
            remaining.retain(|&oi| {
                let inter = quad_intersection_area(&cur_quad, &boxes[oi].quad);
                let union = areas[cur] + areas[oi] - inter;
                let iou = if union > 0.0 { inter / union } else { 0.0 };
                let thresh = if cur_cls == boxes[oi].cls_id { 0.6 } else { 0.98 };
                iou < thresh
            });
        }
        let mut idx = 0;
        boxes.retain(|_| {
            let keep = keep_mask[idx];
            idx += 1;
            keep
        });
    }
    if boxes.is_empty() {
        return Vec::new();
    }

    // 丢弃覆盖近整页的 image 框（面积按 quad 鞋带公式，除非全部被丢弃）。
    if boxes.len() > 1 {
        let area_thres = if page_w > page_h { 0.82f32 } else { 0.93f32 };
        let page_area = (page_w * page_h) as f32;
        let is_large: Vec<bool> = boxes
            .iter()
            .map(|b| b.label == "image" && quad_area(&b.quad) > area_thres * page_area)
            .collect();
        if !is_large.iter().all(|&x| x) {
            let mut it = is_large.into_iter();
            boxes.retain(|_| !it.next().unwrap_or(false));
        }
    }
    if boxes.is_empty() {
        return Vec::new();
    }

    // layout_merge_bboxes_mode（PaddleOCR-VL-1.8 配置）：chart、display_formula、
    // doc_title、inline_formula、paragraph_title 五类为 "large" 模式——框面积被
    // 该类某框覆盖 ≥90% 的其他框丢弃；其余类别为 "union"（无操作）。
    // PP-DocLayoutV4 标签表无 "formula" 类，官方 formula_index 守卫不触发。
    {
        const LARGE_CLASSES: [&str; 5] = [
            "chart",
            "display_formula",
            "doc_title",
            "inline_formula",
            "paragraph_title",
        ];
        let areas: Vec<f32> = boxes.iter().map(|b| repaired_polygon_area(&b.quad)).collect();
        let mut contained = vec![false; boxes.len()];
        for cat in LARGE_CLASSES {
            for i in 0..boxes.len() {
                if areas[i] <= 0.0 {
                    continue;
                }
                for j in 0..boxes.len() {
                    if i == j || boxes[j].label != cat {
                        continue;
                    }
                    let inter = quad_intersection_area(&boxes[i].quad, &boxes[j].quad);
                    if inter / areas[i] >= 0.9 {
                        contained[i] = true;
                        break;
                    }
                }
            }
        }
        let mut idx = 0;
        boxes.retain(|_| {
            let keep = !contained[idx];
            idx += 1;
            keep
        });
    }
    if boxes.is_empty() {
        return Vec::new();
    }

    // 按阅读顺序排序（np.argsort；Rust 稳定排序在重复 qi 并列时保持输入次序）。
    boxes.sort_by(|a, b| a.order.cmp(&b.order));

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
            quad: Some(b.quad),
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

fn stable_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x.abs()).exp())
    } else {
        let e = (-x.abs()).exp();
        e / (1.0 + e)
    }
}

fn find_cycle(n: usize, edges: &[(usize, usize, f32)]) -> Option<Vec<usize>> {
    let mut graph: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(i, j, _) in edges {
        graph[i].push(j);
    }
    fn dfs(
        vertex: usize,
        graph: &[Vec<usize>],
        visited: &mut [bool],
        rec_stack: &mut [bool],
        path: &mut Vec<usize>,
    ) -> Option<Vec<usize>> {
        visited[vertex] = true;
        rec_stack[vertex] = true;
        path.push(vertex);
        for &neighbor in &graph[vertex] {
            if !visited[neighbor] {
                if let Some(cycle) = dfs(neighbor, graph, visited, rec_stack, path) {
                    return Some(cycle);
                }
            } else if rec_stack[neighbor] {
                let start = path.iter().position(|&v| v == neighbor).unwrap();
                return Some(path[start..].to_vec());
            }
        }
        path.pop();
        rec_stack[vertex] = false;
        None
    }
    let mut visited = vec![false; n];
    let mut rec_stack = vec![false; n];
    for node in 0..n {
        if !visited[node] {
            let mut path = Vec::new();
            if let Some(cycle) = dfs(node, &graph, &mut visited, &mut rec_stack, &mut path) {
                return Some(cycle);
            }
        }
    }
    None
}

fn remove_cycles(n: usize, edges: &[(usize, usize, f32)]) -> Vec<(usize, usize)> {
    let mut edges: Vec<(usize, usize, f32)> = edges.to_vec();
    loop {
        let cycle = match find_cycle(n, &edges) {
            Some(c) => c,
            None => break,
        };
        let mut min_edge: Option<(usize, usize)> = None;
        let mut min_conf = 1e8f32;
        for k in 0..cycle.len() {
            let i = cycle[k];
            let j = cycle[(k + 1) % cycle.len()];
            if let Some(e) = edges.iter().find(|&&(a, b, _)| a == i && b == j) {
                if e.2 < min_conf {
                    min_edge = Some((i, j));
                    min_conf = e.2;
                }
            }
        }
        if let Some((i, j)) = min_edge {
            edges.retain(|&(a, b, _)| !(a == i && b == j));
        }
    }
    edges.iter().map(|&(i, j, _)| (i, j)).collect()
}

fn topological_sort(m: usize, edges: &[(usize, usize)], rel: &[f32]) -> Vec<usize> {
    let mut in_degree = vec![0usize; m];
    let mut graph: Vec<Vec<usize>> = vec![Vec::new(); m];
    for &(i, j) in edges {
        graph[i].push(j);
        in_degree[j] += 1;
    }
    let mut candidates: Vec<usize> = (0..m).filter(|&i| in_degree[i] == 0).collect();
    let mut result = Vec::with_capacity(m);
    while !candidates.is_empty() {
        let best = if candidates.len() == 1 {
            candidates[0]
        } else {
            let mut best: Option<usize> = None;
            let mut best_score = -1.0f32;
            for &c in &candidates {
                let score: f32 = candidates
                    .iter()
                    .filter(|&&o| o != c)
                    .map(|&o| rel[c * m + o])
                    .sum();
                if score > best_score || (score == best_score && (best.is_none() || c < best.unwrap())) {
                    best_score = score;
                    best = Some(c);
                }
            }
            best.unwrap()
        };
        candidates.retain(|&c| c != best);
        result.push(best);
        for &neighbor in &graph[best].clone() {
            in_degree[neighbor] -= 1;
            if in_degree[neighbor] == 0 {
                candidates.push(neighbor);
            }
        }
    }
    result
}

fn find_connected_components(n: usize, edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for &(i, j) in edges {
        let ra = find(&mut parent, i);
        let rb = find(&mut parent, j);
        if ra != rb {
            parent[ra] = rb;
        }
    }
    let mut roots: Vec<usize> = Vec::new();
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        match roots.iter().position(|&x| x == r) {
            Some(pos) => comps[pos].push(i),
            None => {
                roots.push(r);
                comps.push(vec![i]);
            }
        }
    }
    comps
}

fn order_single_image(roor: &[f32], rel: &[f32], n: usize) -> Vec<i32> {
    // Step 1: 候选边（行主序插入）。
    let mut edges: Vec<(usize, usize, f32)> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j && roor[i * n + j] > 0.0 {
                edges.push((i, j, roor[i * n + j]));
            }
        }
    }
    // Step 2: 贪心去环。
    let dag_edges = remove_cycles(n, &edges);
    // Step 3: 连通分量。
    let components = find_connected_components(n, &dag_edges);
    // Step 4: rel 稳定 sigmoid 与节点投票（列和）。
    let mut rel_scores: Vec<f32> = rel.iter().map(|&v| stable_sigmoid(v)).collect();
    for i in 0..n {
        rel_scores[i * n + i] = 0.0;
    }
    let mut node_votes = vec![0f32; n];
    for i in 0..n {
        for j in 0..n {
            node_votes[j] += rel_scores[i * n + j];
        }
    }
    // Step 5: 分量内拓扑排序。
    let mut comp_sequences: Vec<Vec<usize>> = Vec::with_capacity(components.len());
    for comp in &components {
        if comp.len() == 1 {
            comp_sequences.push(comp.clone());
            continue;
        }
        let mut sorted_comp = comp.clone();
        sorted_comp.sort();
        let m = sorted_comp.len();
        let comp_set: std::collections::HashSet<usize> = comp.iter().cloned().collect();
        let mapped_edges: Vec<(usize, usize)> = dag_edges
            .iter()
            .filter(|&&(u, v)| comp_set.contains(&u) && comp_set.contains(&v))
            .map(|&(u, v)| {
                (
                    sorted_comp.iter().position(|&x| x == u).unwrap(),
                    sorted_comp.iter().position(|&x| x == v).unwrap(),
                )
            })
            .collect();
        let mut local_rel = vec![0f32; m * m];
        for (ai, &a) in sorted_comp.iter().enumerate() {
            for (bi, &b) in sorted_comp.iter().enumerate() {
                local_rel[ai * m + bi] = rel_scores[a * n + b];
            }
        }
        let local_order = topological_sort(m, &mapped_edges, &local_rel);
        comp_sequences.push(
            local_order
                .iter()
                .map(|&idx| sorted_comp[idx])
                .collect::<Vec<usize>>(),
        );
    }
    // Step 6: 按平均投票排序分量（稳定排序）。
    let mut comp_avg: Vec<(f32, usize)> = components
        .iter()
        .enumerate()
        .map(|(ci, comp)| {
            let avg: f32 =
                comp.iter().map(|&node| node_votes[node]).sum::<f32>() / comp.len() as f32;
            (avg, ci)
        })
        .collect();
    comp_avg.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // Step 7: 位置索引。
    let mut pos = vec![0i32; n];
    let mut rank = 0i32;
    for &(_, ci) in &comp_avg {
        for &node in &comp_sequences[ci] {
            pos[node] = rank;
            rank += 1;
        }
    }
    pos
}

/// compute_reading_order：重复 qi 共享 rank，返回与输入对齐的 0-based 秩。
pub fn compute_reading_order(qis: &[i32], rel: &[f32], roor: &[f32]) -> Vec<i32> {
    let k = qis.len();
    if k <= 1 {
        return vec![0; k];
    }
    let side = (rel.len() as f64).sqrt() as usize;
    let mut uniq: Vec<i32> = qis.to_vec();
    uniq.sort();
    uniq.dedup();
    let u = uniq.len();
    let mut sub_rel = vec![0f32; u * u];
    let mut sub_roor = vec![0f32; u * u];
    for (i, &a) in uniq.iter().enumerate() {
        for (j, &b) in uniq.iter().enumerate() {
            sub_rel[i * u + j] = rel[a as usize * side + b as usize];
            sub_roor[i * u + j] = roor[a as usize * side + b as usize];
        }
    }
    let sub_pos = order_single_image(&sub_roor, &sub_rel, u);
    qis.iter()
        .map(|q| {
            let idx = uniq.iter().position(|&x| x == *q).unwrap();
            sub_pos[idx]
        })
        .collect()
}

fn quad_area(quad: &[f32; 8]) -> f32 {
    let mut area = 0.0f32;
    for i in 0..4 {
        let j = (i + 1) % 4;
        area += quad[2 * i] * quad[2 * j + 1] - quad[2 * j] * quad[2 * i + 1];
    }
    area.abs() / 2.0
}

fn seg_intersect(
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    p4: (f32, f32),
) -> Option<(f32, f32)> {
    let d = (p2.0 - p1.0) * (p4.1 - p3.1) - (p2.1 - p1.1) * (p4.0 - p3.0);
    if d == 0.0 {
        return None;
    }
    let t = ((p3.0 - p1.0) * (p4.1 - p3.1) - (p3.1 - p1.1) * (p4.0 - p3.0)) / d;
    let u = ((p3.0 - p1.0) * (p2.1 - p1.1) - (p3.1 - p1.1) * (p2.0 - p1.0)) / d;
    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
        Some((p1.0 + t * (p2.0 - p1.0), p1.1 + t * (p2.1 - p1.1)))
    } else {
        None
    }
}

/// shapely make_valid(Polygon) 后面积的近似：简单多边形用鞋带公式，
/// 自交四边形按交点拆成两个三角形求面积和。
fn repaired_polygon_area(quad: &[f32; 8]) -> f32 {
    let p: Vec<(f32, f32)> = (0..4).map(|i| (quad[2 * i], quad[2 * i + 1])).collect();
    if let Some(x) = seg_intersect(p[0], p[1], p[2], p[3]) {
        let tri = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| {
            ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs() / 2.0
        };
        return tri(x, p[1], p[2]) + tri(x, p[3], p[0]);
    }
    if let Some(x) = seg_intersect(p[1], p[2], p[3], p[0]) {
        let tri = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| {
            ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs() / 2.0
        };
        return tri(p[0], p[1], x) + tri(x, p[2], p[3]);
    }
    quad_area(quad)
}

fn polygon_area2(pts: &[(f32, f32)]) -> f32 {
    let mut area = 0.0f32;
    for i in 0..pts.len() {
        let j = (i + 1) % pts.len();
        area += pts[i].0 * pts[j].1 - pts[j].0 * pts[i].1;
    }
    area
}

/// Sutherland-Hodgman：subject 按 clip 四边形的四条半平面裁剪后求面积。
fn clipped_intersection_area(subject: &[(f32, f32)], clip: &[(f32, f32)]) -> f32 {
    let orient = polygon_area2(clip).signum();
    if orient == 0.0 {
        return 0.0;
    }
    let mut poly: Vec<(f32, f32)> = subject.to_vec();
    for e in 0..4 {
        if poly.is_empty() {
            break;
        }
        let a = clip[e];
        let b = clip[(e + 1) % 4];
        let edge = (b.0 - a.0, b.1 - a.1);
        let inside = |p: (f32, f32)| {
            (edge.0 * (p.1 - a.1) - edge.1 * (p.0 - a.0)) * orient >= 0.0
        };
        let cross_pt = |p: (f32, f32), q: (f32, f32)| -> (f32, f32) {
            let d1 = edge.0 * (p.1 - a.1) - edge.1 * (p.0 - a.0);
            let d2 = edge.0 * (q.1 - a.1) - edge.1 * (q.0 - a.0);
            let t = d1 / (d1 - d2);
            (p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1))
        };
        let mut next: Vec<(f32, f32)> = Vec::new();
        for i in 0..poly.len() {
            let cur = poly[i];
            let prev = poly[(i + poly.len() - 1) % poly.len()];
            let cur_in = inside(cur);
            let prev_in = inside(prev);
            if cur_in {
                if !prev_in {
                    next.push(cross_pt(prev, cur));
                }
                next.push(cur);
            } else if prev_in {
                next.push(cross_pt(prev, cur));
            }
        }
        poly = next;
    }
    polygon_area2(&poly).abs() / 2.0
}

fn quad_intersection_area(qa: &[f32; 8], qb: &[f32; 8]) -> f32 {
    let pa: Vec<(f32, f32)> = (0..4).map(|i| (qa[2 * i], qa[2 * i + 1])).collect();
    let pb: Vec<(f32, f32)> = (0..4).map(|i| (qb[2 * i], qb[2 * i + 1])).collect();
    let (min_a, max_a) = (
        (pa.iter().map(|p| p.0).fold(f32::INFINITY, f32::min), pa.iter().map(|p| p.1).fold(f32::INFINITY, f32::min)),
        (pa.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max), pa.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max)),
    );
    let (min_b, max_b) = (
        (pb.iter().map(|p| p.0).fold(f32::INFINITY, f32::min), pb.iter().map(|p| p.1).fold(f32::INFINITY, f32::min)),
        (pb.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max), pb.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max)),
    );
    if max_a.0 <= min_b.0 || max_b.0 <= min_a.0 || max_a.1 <= min_b.1 || max_b.1 <= min_a.1 {
        return 0.0;
    }
    // 自交四边形按交点拆为两个三角形分别裁剪求和。
    let subject_tris: Vec<Vec<(f32, f32)>> =
        if let Some(x) = seg_intersect(pa[0], pa[1], pa[2], pa[3]) {
            vec![vec![x, pa[1], pa[2]], vec![x, pa[3], pa[0]]]
        } else if let Some(x) = seg_intersect(pa[1], pa[2], pa[3], pa[0]) {
            vec![vec![pa[0], pa[1], x], vec![x, pa[2], pa[3]]]
        } else {
            vec![pa.clone()]
        };
    let mut total = 0.0f32;
    for tri in &subject_tris {
        total += clipped_intersection_area(tri, &pb);
    }
    total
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

/// filter_boxes（layout_analysis/processors.py）：全部框带 quad 时走四边形重叠分支。
pub fn filter_boxes(src: &[DetBox]) -> Vec<DetBox> {
    let boxes: Vec<DetBox> = src
        .iter()
        .filter(|b| b.label != "reference")
        .cloned()
        .collect();
    let use_quad = !boxes.is_empty() && boxes.iter().all(|b| b.quad.is_some());
    let polygon_areas: Vec<f32> = if use_quad {
        boxes
            .iter()
            .map(|b| repaired_polygon_area(b.quad.as_ref().unwrap()))
            .collect()
    } else {
        Vec::new()
    };
    let areas: Vec<f32> = if use_quad {
        boxes
            .iter()
            .map(|b| quad_area(b.quad.as_ref().unwrap()))
            .collect()
    } else {
        boxes
            .iter()
            .map(|b| {
                ((b.coordinate[2] - b.coordinate[0]) * (b.coordinate[3] - b.coordinate[1]))
                    .unsigned_abs() as f32
            })
            .collect()
    };
    let overlap_ratio = |i: usize, j: usize| -> f32 {
        if use_quad {
            let small = polygon_areas[i].min(polygon_areas[j]);
            if small <= 0.0 {
                0.0
            } else {
                quad_intersection_area(
                    boxes[i].quad.as_ref().unwrap(),
                    boxes[j].quad.as_ref().unwrap(),
                ) / small
            }
        } else {
            overlap_small(&boxes[i].coordinate, &boxes[j].coordinate) as f32
        }
    };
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
            let overlap = overlap_ratio(i, j);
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
                let labels_special = special.contains(&li) || special.contains(&lj);
                let labels = [li, lj];
                if labels_special && li != lj {
                    let subset_special = labels.iter().all(|l| special.contains(l));
                    if !labels.contains(&"table") || subset_special {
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
