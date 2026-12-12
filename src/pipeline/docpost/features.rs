use std::collections::HashMap;

use anyhow::Result;
use image::DynamicImage;
use serde_json::{json, Value};

use super::{block_bbox, block_content, block_label, page_blocks};

pub const FONT_LABELS: &[&str] = &[
    "text",
    "paragraph_title",
    "doc_title",
    "header",
    "figure_title",
    "aside_text",
    "vertical_text",
];
pub const LINE_LABELS: &[&str] = &[
    "text",
    "abstract",
    "reference_content",
    "vertical_text",
    "content",
    "paragraph_title",
    "doc_title",
    "algorithm",
    "code",
    "code_txt",
];
pub const LABEL_LABELS: &[&str] = &["figure_title", "vision_footnote", "footnote", "header", "footer"];
const LONG_BLOCKS_PER_PAGE: usize = 3;

#[derive(Clone)]
pub struct GrayImage {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl GrayImage {
    pub fn from_rgb8(rgb: &image::RgbImage) -> GrayImage {
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let mut px = vec![0u8; w * h];
        for (i, p) in rgb.pixels().enumerate() {
            let r = p[0] as u32;
            let g = p[1] as u32;
            let b = p[2] as u32;
            px[i] = ((r * 9797 + g * 19234 + b * 3737) >> 15) as u8;
        }
        GrayImage { w, h, px }
    }

    pub fn from_dynamic(img: &DynamicImage) -> GrayImage {
        match img {
            DynamicImage::ImageRgb8(rgb) => GrayImage::from_rgb8(rgb),
            DynamicImage::ImageLuma8(g) => GrayImage {
                w: g.width() as usize,
                h: g.height() as usize,
                px: g.as_raw().clone(),
            },
            other => GrayImage::from_rgb8(&other.to_rgb8()),
        }
    }
}

/// (y0, y1, x0, x1) 像素边界，对应 `_bounds`。
pub fn bounds(shape: (usize, usize), bbox: [f64; 4], ow: f64, oh: f64) -> (i32, i32, i32, i32) {
    let (h, w) = (shape.0 as f64, shape.1 as f64);
    let rnd = |v: f64, scale: f64| (v * scale).round_ties_even() as i32;
    let x = rnd(bbox[0], w / ow);
    let y = rnd(bbox[1], h / oh);
    let xx = rnd(bbox[2], w / ow);
    let yy = rnd(bbox[3], h / oh);
    (
        y.max(0),
        yy.min(shape.0 as i32),
        x.max(0),
        xx.min(shape.1 as i32),
    )
}

fn crop(gray: &GrayImage, bbox: [f64; 4], ow: f64, oh: f64) -> GrayImage {
    let (y0, y1, x0, x1) = bounds((gray.h, gray.w), bbox, ow, oh);
    let (y0, y1, x0, x1) = (
        y0.max(0) as usize,
        y1.max(0) as usize,
        x0.max(0) as usize,
        x1.max(0) as usize,
    );
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    let mut px = vec![0u8; w * h];
    for row in 0..h {
        let src = (y0 + row) * gray.w + x0;
        px[row * w..(row + 1) * w].copy_from_slice(&gray.px[src..src + w]);
    }
    GrayImage { w, h, px }
}

fn otsu_threshold(crop: &[u8]) -> u8 {
    let mut hist = [0u64; 256];
    for &v in crop {
        hist[v as usize] += 1;
    }
    let total: u64 = crop.len() as u64;
    let sum: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let (mut wb, mut sum_b, mut max_val, mut threshold) = (0u64, 0.0f64, 0.0f64, 0u8);
    for i in 0..256 {
        wb += hist[i];
        if wb == 0 {
            continue;
        }
        let wf = total - wb;
        if wf == 0 {
            break;
        }
        sum_b += i as f64 * hist[i] as f64;
        let mb = sum_b / wb as f64;
        let mf = (sum - sum_b) / wf as f64;
        let between = wb as f64 * wf as f64 * (mb - mf) * (mb - mf);
        if between > max_val {
            max_val = between;
            threshold = i as u8;
        }
    }
    threshold
}

/// 对应 `_ink`：Otsu 反二值 + 连通域过滤。
fn ink(crop: &GrayImage) -> GrayImage {
    let t = otsu_threshold(&crop.px);
    let (w, h) = (crop.w, crop.h);
    let mut mask = vec![0u8; w * h];
    for (i, &v) in crop.px.iter().enumerate() {
        mask[i] = if v > t { 0 } else { 1 };
    }
    // 8 连通域标记。
    let mut labels = vec![0i32; w * h];
    let mut stats: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    stats.push((0, 0, w, h, mask.iter().filter(|&&v| v == 0).count()));
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..w * h {
        if mask[start] == 0 || labels[start] != 0 {
            continue;
        }
        let label = stats.len() as i32;
        let mut area = 0usize;
        let (mut minx, mut miny) = (w, h);
        let (mut maxx, mut maxy) = (0usize, 0usize);
        labels[start] = label;
        stack.push(start);
        while let Some(p) = stack.pop() {
            let (x, y) = (p % w, p / w);
            area += 1;
            if x < minx {
                minx = x;
            }
            if y < miny {
                miny = y;
            }
            if x > maxx {
                maxx = x;
            }
            if y > maxy {
                maxy = y;
            }
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let np = ny as usize * w + nx as usize;
                    if mask[np] == 1 && labels[np] == 0 {
                        labels[np] = label;
                        stack.push(np);
                    }
                }
            }
        }
        stats.push((minx, miny, maxx - minx + 1, maxy - miny + 1, area));
    }
    let mut drop: Vec<bool> = stats
        .iter()
        .map(|&(_, _, cw, ch, area)| {
            area < 3 || ch < 2 || cw >= (16 * ch).max(30)
        })
        .collect();
    drop[0] = false;
    if drop.iter().any(|&d| d) {
        for i in 0..w * h {
            let l = labels[i] as usize;
            if mask[i] == 1 && drop[l] {
                mask[i] = 0;
            }
        }
    }
    GrayImage { w, h, px: mask }
}

fn median_i64(mut values: Vec<i64>) -> f64 {
    values.sort_unstable();
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2] as f64
    } else {
        (values[n / 2 - 1] as f64 + values[n / 2] as f64) / 2.0
    }
}

/// 对应 `_line_spans`。
fn line_spans(img: &GrayImage) -> Option<Vec<(usize, usize)>> {
    let (w, h) = (img.w, img.h);
    let min_count = (w as f64 * 0.003).max(2.0) as i64;
    let mut rows: Vec<i64> = Vec::new();
    for y in 0..h {
        let mut s: i64 = 0;
        for x in 0..w {
            s += img.px[y * w + x] as i64;
        }
        if s >= min_count {
            rows.push(y as i64);
        }
    }
    if rows.len() < 3 {
        return None;
    }
    let mut spans = Vec::new();
    let mut start = rows[0];
    let mut prev = rows[0];
    for &r in &rows[1..] {
        if r - prev > 2 {
            spans.push((start as usize, (prev + 1) as usize));
            start = r;
        }
        prev = r;
    }
    spans.push((start as usize, (prev + 1) as usize));
    let spans: Vec<(usize, usize)> = spans
        .into_iter()
        .filter(|&(a, b)| b - a >= 3)
        .collect();
    if spans.is_empty() {
        return None;
    }
    Some(spans)
}

/// 对应 `_line_bounds`。
fn line_bounds(img: &GrayImage, spans: &[(usize, usize)]) -> (Vec<[usize; 4]>, Vec<i64>) {
    let mut bounds = Vec::new();
    let mut counts = Vec::new();
    for &(a, b) in spans {
        let mut first: Option<usize> = None;
        let mut last = 0usize;
        let mut count: i64 = 0;
        for x in 0..img.w {
            let mut s: i64 = 0;
            for y in a..b {
                s += img.px[y * img.w + x] as i64;
            }
            if s > 0 {
                if first.is_none() {
                    first = Some(x);
                }
                last = x;
                count += s;
            }
        }
        if let Some(fx) = first {
            bounds.push([fx, last + 1, a, b]);
            counts.push(count);
        }
    }
    (bounds, counts)
}

/// 精确欧氏距离变换（到最近零像素），对应 cv2.distanceTransform 的 L2 距离。
fn distance_transform(img: &GrayImage) -> Vec<f32> {
    let (w, h) = (img.w, img.h);
    let inf = 1e12f64;
    let mut f: Vec<f64> = img
        .px
        .iter()
        .map(|&v| if v == 0 { 0.0 } else { inf })
        .collect();
    // 列方向 1D EDT。
    let mut tmp = vec![0.0f64; w * h];
    let mut d = vec![0.0f64; h.max(w).max(1)];
    let mut v = vec![0usize; h.max(w).max(1)];
    let mut z = vec![0.0f64; h.max(w).max(1) + 1];
    for x in 0..w {
        for y in 0..h {
            d[y] = f[y * w + x];
        }
        edt_1d(&mut d, &mut v, &mut z, h);
        for y in 0..h {
            tmp[y * w + x] = d[y];
        }
    }
    // 行方向 1D EDT。
    for y in 0..h {
        for x in 0..w {
            d[x] = tmp[y * w + x];
        }
        edt_1d(&mut d, &mut v, &mut z, w);
        for x in 0..w {
            f[y * w + x] = d[x].sqrt();
        }
    }
    f.iter().map(|&v| v as f32).collect()
}

fn edt_1d(f: &mut [f64], v: &mut [usize], z: &mut [f64], n: usize) {
    if n == 0 {
        return;
    }
    let inf = 1e12f64;
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let mut s = intersect(f, v[k], q);
        while s <= z[k] {
            k -= 1;
            s = intersect(f, v[k], q);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let dx = q as f64 - v[k] as f64;
        f[q] = dx * dx + f[v[k]];
        if f[q] > inf {
            f[q] = inf;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_small() {
        let img = GrayImage {
            w: 5,
            h: 5,
            px: vec![
                1, 1, 0, 1, 1,
                1, 1, 1, 1, 1,
                0, 1, 1, 1, 0,
                1, 1, 1, 1, 1,
                1, 1, 1, 1, 1,
            ],
        };
        let d = distance_transform(&img);
        for y in 0..5 {
            eprintln!("{:?}", &d[y * 5..(y + 1) * 5]);
        }
        assert!(d.iter().all(|&v| v < 10.0), "distance too large");
        assert!((d[6] - std::f32::consts::SQRT_2).abs() < 0.01);
    }
}

fn intersect(f: &[f64], p: usize, q: usize) -> f64 {
    ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64))
}

fn dilate3x3(dist: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut m = f32::NEG_INFINITY;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let v = dist[ny as usize * w + nx as usize];
                    if v > m {
                        m = v;
                    }
                }
            }
            out[y * w + x] = m;
        }
    }
    out
}

/// 对应 `_font_values`。
fn font_values(
    img: &GrayImage,
    spans: &[(usize, usize)],
    bounds: &[[usize; 4]],
    counts: &[i64],
    page_width: f64,
) -> Value {
    let runs: Vec<i64> = spans.iter().map(|&(a, b)| (b - a) as i64).collect();
    let font_px = median_i64(runs.clone());
    let dist = distance_transform(img);
    let dilated = dilate3x3(&dist, img.w, img.h);
    let mut ridge_sum = 0.0f64;
    let mut ridge_n = 0usize;
    for i in 0..img.w * img.h {
        if dist[i] >= dilated[i] - 0.001 && dist[i] > 0.0 {
            ridge_sum += dist[i] as f64;
            ridge_n += 1;
        }
    }
    let stroke = if ridge_n > 0 {
        ridge_sum / ridge_n as f64
    } else {
        0.0
    };
    let area: i64 = bounds
        .iter()
        .map(|bb| (bb[3] - bb[2]) as i64 * (bb[1] - bb[0]) as i64)
        .sum();
    let total_count: i64 = counts.iter().sum();
    json!({
        "font": font_px / page_width * 1000.0,
        "stroke": stroke / font_px,
        "density": total_count as f64 / area.max(1) as f64,
        "raw_density": img.px.iter().filter(|&&v| v != 0).count() as f64 / img.px.len().max(1) as f64,
        "lines": runs.len(),
        "font_pixels": font_px,
    })
}

/// 对应 `_line_values`。
fn line_values(
    img: &GrayImage,
    spans: &[(usize, usize)],
    bounds: &[[usize; 4]],
    rotated: bool,
) -> Option<Value> {
    if bounds.is_empty() {
        return None;
    }
    let font = median_i64(spans.iter().map(|&(a, b)| (b - a) as i64).collect());
    let widths: Vec<i64> = bounds.iter().map(|bb| (bb[1] - bb[0]) as i64).collect();
    let left: Vec<i64> = bounds.iter().map(|bb| bb[0] as i64).collect();
    let right: Vec<i64> = bounds.iter().map(|bb| bb[1] as i64).collect();
    let scale = font.max(1.0);
    let w = img.w as f64;
    Some(json!({
        "rotated": rotated,
        "font": font,
        "lines": bounds.len(),
        "first_left": left[0] as f64 / scale,
        "first_right": (w - right[0] as f64) / scale,
        "last_left": left[left.len() - 1] as f64 / scale,
        "last_right": (w - right[right.len() - 1] as f64) / scale,
        "median_left": median_i64(left.clone()) / scale,
        "median_right": (w - median_i64(right.clone())) / scale,
        "extent": widths.iter().sum::<i64>() as f64 / scale,
        "bounds": bounds.iter().map(|bb| json!([bb[0], bb[1], bb[2], bb[3]])).collect::<Vec<_>>(),
        "crop_width": img.w,
        "crop_height": img.h,
    }))
}

/// 行特征三态：Python 的 dict / False / None。
#[derive(Clone)]
pub enum LineMeasure {
    Missing,
    Skip,
    Value(Value),
}

/// 对应 `_measure_font`。
fn measure_font_inner(
    gray: &GrayImage,
    bbox: [f64; 4],
    ow: f64,
    oh: f64,
) -> (Option<Value>, LineMeasure) {
    let crop_img = crop(gray, bbox, ow, oh);
    if crop_img.w.min(crop_img.h) < 3 {
        return (None, LineMeasure::Missing);
    }
    let img = ink(&crop_img);
    let spans = line_spans(&img);
    let rotated = crop_img.h > crop_img.w * 3;
    let Some(spans) = spans else {
        return (
            None,
            if rotated {
                LineMeasure::Skip
            } else {
                LineMeasure::Missing
            },
        );
    };
    let (bnds, counts) = line_bounds(&img, &spans);
    let font = font_values(&img, &spans, &bnds, &counts, gray.w as f64);
    let lines = if rotated {
        LineMeasure::Skip
    } else {
        match line_values(&img, &spans, &bnds, false) {
            Some(v) => LineMeasure::Value(v),
            None => LineMeasure::Missing,
        }
    };
    (Some(font), lines)
}

pub fn measure_font(gray: &GrayImage, bbox: [f64; 4], ow: f64, oh: f64) -> Option<Value> {
    measure_font_inner(gray, bbox, ow, oh).0
}

fn rot90_clockwise(img: &GrayImage) -> GrayImage {
    let (w, h) = (img.w, img.h);
    let mut px = vec![0u8; w * h];
    for y in 0..w {
        for x in 0..h {
            px[y * h + x] = img.px[(h - 1 - x) * w + y];
        }
    }
    GrayImage { w: h, h: w, px }
}

/// 对应 `measure_lines`。
pub fn measure_lines(gray: &GrayImage, bbox: [f64; 4], ow: f64, oh: f64) -> Option<Value> {
    let crop_img = crop(gray, bbox, ow, oh);
    if crop_img.w.min(crop_img.h) < 3 {
        return None;
    }
    let rotated = crop_img.h > crop_img.w * 3;
    let base = if rotated {
        rot90_clockwise(&crop_img)
    } else {
        crop_img
    };
    let img = ink(&base);
    let spans = line_spans(&img)?;
    let (bnds, _counts) = line_bounds(&img, &spans);
    line_values(&img, &spans, &bnds, rotated)
}

/// 对应 `Measurements`。
#[derive(Default)]
pub struct Measurements {
    pub lines: HashMap<(usize, i32, i32, i32, i32), Value>,
}

fn heading_candidates(page: &Value) -> Vec<(usize, Value)> {
    let mut selected = Vec::new();
    let mut long_blocks = 0usize;
    for (bi, block) in page_blocks(page).iter().enumerate() {
        let content = block_content(block);
        if !FONT_LABELS.contains(&block_label(block)) || content.trim().is_empty() {
            continue;
        }
        if content.chars().count() > 350 {
            if long_blocks >= LONG_BLOCKS_PER_PAGE {
                continue;
            }
            long_blocks += 1;
        }
        selected.append(&mut vec![(bi, block.clone())]);
    }
    selected
}

/// 对应 `measure_page_headings`。
pub fn measure_page_headings(
    page: &Value,
    image: &GrayImage,
    candidates: Option<&[(usize, Value)]>,
) -> Vec<(usize, (i32, i32, i32, i32), Option<Value>, LineMeasure)> {
    let (ow, oh) = (
        page.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0),
        page.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0),
    );
    let owned: Vec<(usize, Value)>;
    let candidates: &[(usize, Value)] = match candidates {
        Some(c) => c,
        None => {
            owned = heading_candidates(page);
            &owned
        }
    };
    candidates
        .iter()
        .map(|(bi, block)| {
            let bbox = block_bbox(block);
            let b = bounds((image.h, image.w), bbox, ow, oh);
            let (font, lines) = measure_font_inner(image, bbox, ow, oh);
            (*bi, b, font, lines)
        })
        .collect()
}

/// 对应 `heading_features`（measured 恒 None 的基线路径）。
pub fn heading_features(
    pages: &[Value],
    gray: &dyn Fn(usize) -> Option<GrayImage>,
    mut measurements: Option<&mut Measurements>,
) -> HashMap<String, Value> {
    let mut features: HashMap<String, Value> = HashMap::new();
    for pi in 0..pages.len() {
        let candidates = heading_candidates(&pages[pi]);
        if candidates.is_empty() {
            continue;
        }
        let Some(image) = gray(pi) else {
            continue;
        };
        for (bi, b, value, lines) in measure_page_headings(&pages[pi], &image, Some(&candidates)) {
            if let (Some(m), LineMeasure::Value(v)) = (measurements.as_deref_mut(), &lines) {
                m.lines.insert((pi, b.0, b.1, b.2, b.3), v.clone());
            }
            if let Some(value) = value {
                features.insert(format!("{pi}:{bi}"), value);
            }
        }
    }
    features
}

/// 对应 `line_features`。
pub fn line_features(
    prepared: &[Value],
    gray: &dyn Fn(usize) -> Option<GrayImage>,
    text_features: &mut HashMap<String, Value>,
    label_features: &mut HashMap<String, Value>,
    measurements: Option<&Measurements>,
) -> Result<()> {
    for (pi, page) in prepared.iter().enumerate() {
        let selected: Vec<(usize, Value)> = page_blocks(page)
            .iter()
            .enumerate()
            .filter(|(_, block)| {
                LINE_LABELS.contains(&block_label(block))
                    || LABEL_LABELS.contains(&block_label(block))
            })
            .map(|(bi, block)| (bi, block.clone()))
            .collect();
        if selected.is_empty() {
            continue;
        }
        let Some(image) = gray(pi) else {
            continue;
        };
        let (ow, oh) = (
            page.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0),
            page.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0),
        );
        for (bi, block) in selected {
            let bbox = block_bbox(&block);
            let b = bounds((image.h, image.w), bbox, ow, oh);
            let value = match measurements {
                Some(m) => match m.lines.get(&(pi, b.0, b.1, b.2, b.3)) {
                    Some(v) => Some(v.clone()),
                    None => measure_lines(&image, bbox, ow, oh),
                },
                None => measure_lines(&image, bbox, ow, oh),
            };
            if let Some(value) = value {
                let label = block_label(&block).to_string();
                let target = if LINE_LABELS.contains(&label.as_str()) {
                    &mut *text_features
                } else {
                    &mut *label_features
                };
                target.insert(format!("{pi}:{bi}"), value);
            }
        }
    }
    Ok(())
}
