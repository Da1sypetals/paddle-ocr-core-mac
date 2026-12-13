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

pub fn crop_region(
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

/// quad 模式裁剪：多边形外像素涂白（基线 CropByBoxes 的 fillPoly 路径）。
/// 多边形点先截断为整数并减去裁剪原点；填充采用 OpenCV fillPoly 的整数
/// 扫描线规则：交点在整数行处计算，区间端点 ties-even 取整后两端包含。
fn white_out_outside_quad(img: &mut DynamicImage, quad: &[f32; 8], origin_x: i32, origin_y: i32) {
    let pts: Vec<(f32, f32)> = (0..4)
        .map(|i| {
            (
                quad[2 * i] as i32 as f32 - origin_x as f32,
                quad[2 * i + 1] as i32 as f32 - origin_y as f32,
            )
        })
        .collect();
    let (iw, ih) = (img.width() as i32, img.height() as i32);
    let mut mask = vec![false; (iw * ih).max(0) as usize];
    for yy in 0..ih {
        let py = yy as f32;
        let mut xs: Vec<f32> = Vec::new();
        for e in 0..4 {
            let (x1, y1) = pts[e];
            let (x2, y2) = pts[(e + 1) % 4];
            if y1 == y2 {
                continue;
            }
            let (lo, hi) = if y1 < y2 { (y1, y2) } else { (y2, y1) };
            if py >= lo && py < hi {
                xs.push(x1 + (py - y1) * (x2 - x1) / (y2 - y1));
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for pair in xs.chunks(2) {
            if pair.len() < 2 {
                break;
            }
            let xl = pair[0].round_ties_even() as i32;
            let xr = pair[1].round_ties_even() as i32;
            for xx in xl.max(0)..=xr.min(iw - 1) {
                mask[(yy * iw + xx) as usize] = true;
            }
        }
    }
    let point_in = |x: u32, y: u32| -> bool {
        mask.get((y * iw as u32 + x) as usize).copied().unwrap_or(false)
    };
    let (w, h) = (img.width(), img.height());
    let rgb = img.as_mut_rgb8();
    match rgb {
        Some(buf) => {
            for y in 0..h {
                for x in 0..w {
                    if !point_in(x, y) {
                        *buf.get_pixel_mut(x, y) = Rgb([255, 255, 255]);
                    }
                }
            }
        }
        None => {
            let converted = img.to_rgb8();
            let mut buf = converted;
            for y in 0..h {
                for x in 0..w {
                    if !point_in(x, y) {
                        *buf.get_pixel_mut(x, y) = Rgb([255, 255, 255]);
                    }
                }
            }
            *img = DynamicImage::ImageRgb8(buf);
        }
    }
}

pub fn crop_by_boxes(page: &DynamicImage, boxes: &[DetBox]) -> Vec<PageBlock> {
    boxes
        .iter()
        .map(|b| {
            let mut img = crop_region(
                page,
                b.coordinate[0],
                b.coordinate[1],
                b.coordinate[2],
                b.coordinate[3],
            );
            if let (Some(im), Some(quad)) = (img.as_mut(), b.quad) {
                white_out_outside_quad(im, &quad, b.coordinate[0], b.coordinate[1]);
            }
            PageBlock {
                label: b.label.clone(),
                bbox: b.coordinate,
                img,
                group_id: None,
            }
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
    let aligns: Vec<String> = if aligns_src.len() == 1 && aligns_src.len() != images.len() - 1 {
        // 与 Python 相同：单独字符串会复制 len-1 次；此处长度不符则补齐（不会发生于调用点）。
        vec![aligns_src[0].clone(); images.len() - 1]
    } else {
        aligns_src.to_vec()
    };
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
