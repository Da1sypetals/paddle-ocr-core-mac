use super::layout_post::DetBox;
use image::{DynamicImage, ImageBuffer, Rgb};

#[derive(Debug, Clone)]
pub struct PageBlock {
    pub label: String,
    pub bbox: [i32; 4],
    pub img: Option<DynamicImage>,
    pub group_id: Option<i32>,
}

#[derive(Debug, Clone)]
pub struct DocImage {
    pub path: String,
    pub img: DynamicImage,
    pub label: String,
    pub coordinate: [i32; 4],
    pub score: f32,
}

pub fn construct_img_path(label: &str, coordinate: &[i32; 4]) -> String {
    format!(
        "imgs/img_in_{label}_box_{}_{}_{}_{}.jpg",
        coordinate[0], coordinate[1], coordinate[2], coordinate[3]
    )
}

fn crop_region(
    img: &DynamicImage,
    x_min: i32,
    y_min: i32,
    x_max: i32,
    y_max: i32,
) -> Option<DynamicImage> {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let x1 = x_min.clamp(0, w);
    let x2 = x_max.clamp(0, w);
    let y1 = y_min.clamp(0, h);
    let y2 = y_max.clamp(0, h);
    if x2 <= x1 || y2 <= y1 {
        return None;
    }
    Some(
        img.crop_imm(
            x1 as u32,
            y1 as u32,
            (x2 - x1) as u32,
            (y2 - y1) as u32,
        ),
    )
}

pub fn gather_imgs(page: &DynamicImage, boxes: &[DetBox]) -> Vec<DocImage> {
    let (w, h) = (page.width() as i32, page.height() as i32);
    let mut out = Vec::new();
    for b in boxes {
        if !matches!(b.label.as_str(), "image" | "figure" | "seal") {
            continue;
        }
        let (x_min, y_min, x_max, y_max) = (
            b.coordinate[0].clamp(0, w),
            b.coordinate[1].clamp(0, h),
            b.coordinate[2].clamp(0, w),
            b.coordinate[3].clamp(0, h),
        );
        if x_max <= x_min || y_max <= y_min {
            continue;
        }
        let Some(img) = crop_region(page, x_min, y_min, x_max, y_max) else {
            continue;
        };
        out.push(DocImage {
            path: construct_img_path(&b.label, &b.coordinate),
            img,
            label: b.label.clone(),
            coordinate: [x_min, y_min, x_max, y_max],
            score: b.score,
        });
    }
    out
}

pub fn crop_by_boxes(page: &DynamicImage, boxes: &[DetBox]) -> Vec<PageBlock> {
    boxes
        .iter()
        .map(|b| PageBlock {
            label: b.label.clone(),
            bbox: b.coordinate,
            img: crop_region(page, b.coordinate[0], b.coordinate[1], b.coordinate[2], b.coordinate[3]),
            group_id: None,
        })
        .collect()
}

/// calculate_overlap_ratio（union 模式）。
fn overlap_ratio_union(a: &[i32; 4], b: &[i32; 4]) -> f64 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0) as f64;
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0) as f64;
    let inter = ix * iy;
    let area = |b: &[i32; 4]| ((b[2] - b[0]) * (b[3] - b[1])).unsigned_abs() as f64;
    let union = area(a) + area(b) - inter;
    if union == 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// calculate_projection_overlap_ratio（horizontal, union）。
fn projection_overlap_h(a: &[i32; 4], b: &[i32; 4]) -> f64 {
    let start = a[0].max(b[0]);
    let end = a[2].min(b[2]);
    let overlap = end - start;
    if overlap <= 0 {
        return 0.0;
    }
    let ref_w = a[2].max(b[2]) - a[0].min(b[0]);
    if ref_w > 0 {
        overlap as f64 / ref_w as f64
    } else {
        0.0
    }
}

fn calc_merged_wh(images: &[DynamicImage]) -> (u32, u32) {
    let w = images.iter().map(|i| i.width()).max().unwrap_or(0);
    let h = images.iter().map(|i| i.height()).sum();
    (w, h)
}

fn merge_images(images: &[DynamicImage], aligns_src: &[String]) -> Option<DynamicImage> {
    if images.is_empty() {
        return None;
    }
    if images.len() == 1 {
        return Some(images[0].clone());
    }
    let mut aligns: Vec<String> = Vec::new();
    if aligns_src.len() == 1 && aligns_src.len() != images.len() - 1 {
        // 与 Python 相同：单独字符串会复制 len-1 次；此处长度不符则补齐（不会发生于调用点）。
        aligns = vec![aligns_src[0].clone(); images.len() - 1];
    } else {
        aligns = aligns_src.to_vec();
    }
    debug_assert_eq!(aligns.len(), images.len() - 1);

    // 先模拟迭代合并计算每个图像的 x 偏移（与 Python 相同）。
    let mut x_offsets = vec![0i32; images.len()];
    let mut merged_w = images[0].width() as i32;
    for i in 1..images.len() {
        let img2_w = images[i].width() as i32;
        let step_w = merged_w.max(img2_w);
        let (x1, x2) = match aligns[i - 1].as_str() {
            "center" => ((step_w - merged_w) / 2, (step_w - img2_w) / 2),
            "right" => (step_w - merged_w, step_w - img2_w),
            _ => (0, 0),
        };
        for k in 0..i {
            x_offsets[k] += x1;
        }
        x_offsets[i] = x2;
        merged_w = step_w;
    }

    let total_h: u32 = images.iter().map(|i| i.height()).sum();
    let mut canvas: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(merged_w as u32, total_h, Rgb([255, 255, 255]));
    let mut y_off = 0i64;
    for (i, img) in images.iter().enumerate() {
        let src = img.to_rgb8();
        image::imageops::overlay(&mut canvas, &src, x_offsets[i] as i64, y_off);
        y_off += img.height() as i64;
    }
    Some(DynamicImage::ImageRgb8(canvas))
}

fn is_aligned(a1: i32, a2: i32) -> bool {
    (a1 - a2).abs() <= 5
}

fn get_alignment(block_bbox: &[i32; 4], prev_bbox: &[i32; 4]) -> &'static str {
    if is_aligned(block_bbox[0], prev_bbox[0]) {
        "left"
    } else if is_aligned(block_bbox[2], prev_bbox[2]) {
        "right"
    } else {
        "center"
    }
}

/// merge_blocks（无 page_correction 路径）。
/// 文本段落重建：阅读顺序内相邻 text 行块按行距与水平重叠合并为段落。
/// 官方版式模型直接输出段落级框，行级输出需要重新合并才能与官方粒度一致。
pub fn merge_text_paragraphs(blocks: Vec<PageBlock>, page: &DynamicImage) -> Vec<PageBlock> {
    const MAX_UNION_HEIGHT: i32 = 1500;
    let mut out: Vec<PageBlock> = Vec::with_capacity(blocks.len());
    let mut it = blocks.into_iter().peekable();
    while let Some(block) = it.next() {
        if block.label != "text" {
            out.push(block);
            continue;
        }
        let mut group_bbox = block.bbox;
        let mut last_bbox = block.bbox;
        let mut group_first = block;
        let mut merged_any = false;
        while let Some(next) = it.peek() {
            if next.label != "text" {
                break;
            }
            let b = next.bbox;
            let gap = b[1] - last_bbox[3];
            let last_h = last_bbox[3] - last_bbox[1];
            let next_h = b[3] - b[1];
            let ref_h = last_h.max(next_h);
            let overlap_x = group_bbox[2].min(b[2]) - group_bbox[0].max(b[0]);
            let min_w = (group_bbox[2] - group_bbox[0]).min(b[2] - b[0]);
            let union_h = b[3].max(group_bbox[3]) - group_bbox[1];
            if (gap as f64) < 0.6 * ref_h as f64
                && gap >= -(0.2 * ref_h as f64) as i32
                && overlap_x as f64 > 0.3 * min_w as f64
                && union_h <= MAX_UNION_HEIGHT
            {
                group_bbox = [
                    group_bbox[0].min(b[0]),
                    group_bbox[1].min(b[1]),
                    group_bbox[2].max(b[2]),
                    group_bbox[3].max(b[3]),
                ];
                last_bbox = b;
                merged_any = true;
                it.next();
            } else {
                break;
            }
        }
        if merged_any {
            let (pw, ph) = (page.width() as i32, page.height() as i32);
            let x0 = group_bbox[0].clamp(0, pw).max(0) as u32;
            let y0 = group_bbox[1].clamp(0, ph).max(0) as u32;
            let x1 = group_bbox[2].clamp(0, pw) as u32;
            let y1 = group_bbox[3].clamp(0, ph) as u32;
            group_first.bbox = [x0 as i32, y0 as i32, x1 as i32, y1 as i32];
            group_first.img = Some(DynamicImage::ImageRgba8(
                image::imageops::crop_imm(page, x0, y0, x1 - x0, y1 - y0).to_image(),
            ));
            group_first.group_id = None;
        }
        out.push(group_first);
    }
    out
}

pub fn merge_blocks(blocks: Vec<PageBlock>, non_merge_labels: &[&str]) -> Vec<PageBlock> {
    let is_non_merge = |label: &str| non_merge_labels.contains(&label);

    let mut blocks_to_merge: Vec<usize> = Vec::new();
    let mut non_merge_blocks: std::collections::HashMap<usize, PageBlock> = Default::default();
    for (idx, block) in blocks.iter().enumerate() {
        if is_non_merge(&block.label) {
            non_merge_blocks.insert(idx, block.clone());
        } else {
            blocks_to_merge.push(idx);
        }
    }

    let overlap_with_other = |block_idx: usize, prev_idx: usize, blocks: &[PageBlock]| -> bool {
        let prev_bbox = &blocks[prev_idx].bbox;
        let block_bbox = &blocks[block_idx].bbox;
        let min_box = [
            prev_bbox[0].min(block_bbox[0]),
            prev_bbox[1].min(block_bbox[1]),
            prev_bbox[2].max(block_bbox[2]),
            prev_bbox[3].max(block_bbox[3]),
        ];
        for (idx, other) in blocks.iter().enumerate() {
            if idx == block_idx || idx == prev_idx || !is_non_merge(&other.label) {
                continue;
            }
            if overlap_ratio_union(&min_box, &other.bbox) > 0.0 {
                return true;
            }
        }
        false
    };

    let mut merged_groups: Vec<(Vec<usize>, Vec<String>)> = Vec::new();
    let mut current_group: Vec<usize> = Vec::new();
    let mut current_aligns: Vec<String> = Vec::new();
    for (i, &idx) in blocks_to_merge.iter().enumerate() {
        if current_group.is_empty() {
            current_group = vec![idx];
            current_aligns = Vec::new();
            continue;
        }
        let prev_idx = blocks_to_merge[i - 1];
        let prev_block = &blocks[prev_idx];
        let block = &blocks[idx];
        let iou_h = projection_overlap_h(&block.bbox, &prev_block.bbox);
        let is_cross = iou_h == 0.0
            && block.label == "text"
            && block.label == prev_block.label
            && block.bbox[0] > prev_block.bbox[2]
            && block.bbox[1] < prev_block.bbox[3]
            && ((block.bbox[0] - prev_block.bbox[2]) as f64)
                < ((prev_block.bbox[2] - prev_block.bbox[0])
                    .max(block.bbox[2] - block.bbox[0]) as f64
                    * 0.3);
        let is_updown_align = iou_h > 0.0
            && block.label == "text"
            && block.label == prev_block.label
            && block.bbox[3] >= prev_block.bbox[1]
            && ((block.bbox[1] - prev_block.bbox[3]).abs() as f64)
                < ((prev_block.bbox[3] - prev_block.bbox[1])
                    .max(block.bbox[3] - block.bbox[1]) as f64
                    * 0.5)
            && (is_aligned(block.bbox[0], prev_block.bbox[0])
                ^ is_aligned(block.bbox[2], prev_block.bbox[2]))
            && overlap_with_other(idx, prev_idx, &blocks);

        let align_mode: Option<String> = if is_cross {
            Some("center".to_string())
        } else if is_updown_align {
            Some(get_alignment(&block.bbox, &prev_block.bbox).to_string())
        } else {
            None
        };
        if let Some(mode) = align_mode {
            current_group.push(idx);
            current_aligns.push(mode);
        } else {
            merged_groups.push((current_group.clone(), std::mem::take(&mut current_aligns)));
            current_group = vec![idx];
            current_aligns = Vec::new();
        }
    }
    if !current_group.is_empty() {
        merged_groups.push((current_group, current_aligns));
    }

    let group_ranges: Vec<(usize, usize, Vec<usize>, Vec<String>)> = merged_groups
        .into_iter()
        .map(|(indices, aligns)| {
            let start = *indices.iter().min().unwrap();
            let end = *indices.iter().max().unwrap();
            (start, end, indices, aligns)
        })
        .collect();

    let mut result_blocks: Vec<PageBlock> = Vec::new();
    let mut used: std::collections::HashSet<usize> = Default::default();
    let mut idx = 0usize;
    while idx < blocks.len() {
        let mut group_found = false;
        for (start, end, group_indices, aligns) in &group_ranges {
            if idx == *start && group_indices.iter().all(|i| !used.contains(i)) {
                group_found = true;
                let imgs: Vec<DynamicImage> = group_indices
                    .iter()
                    .map(|&i| blocks[i].img.clone().unwrap_or_else(|| DynamicImage::new_rgb8(1, 1)))
                    .collect();
                let (w, h) = calc_merged_wh(&imgs);
                let aspect = if w != 0 { h as f64 / w as f64 } else { f64::INFINITY };
                if aspect >= 3.0 {
                    for &block_idx in group_indices {
                        let mut block = blocks[block_idx].clone();
                        block.img = blocks[block_idx].img.clone();
                        result_blocks.push(block);
                        used.insert(block_idx);
                    }
                } else {
                    let merged_img = merge_images(&imgs, aligns);
                    for (j, &block_idx) in group_indices.iter().enumerate() {
                        let mut block = blocks[block_idx].clone();
                        block.img = if j == 0 { merged_img.clone() } else { None };
                        block.group_id = Some(group_indices[0] as i32);
                        result_blocks.push(block);
                        used.insert(block_idx);
                    }
                }
                for n_idx in (*start + 1)..*end {
                    if let Some(b) = non_merge_blocks.get(&n_idx) {
                        result_blocks.push(b.clone());
                        used.insert(n_idx);
                    }
                }
                idx = end + 1;
                break;
            }
        }
        if group_found {
            continue;
        }
        if let Some(b) = non_merge_blocks.get(&idx) {
            if !used.contains(&idx) {
                result_blocks.push(b.clone());
                used.insert(idx);
            }
        }
        idx += 1;
    }
    result_blocks
}
