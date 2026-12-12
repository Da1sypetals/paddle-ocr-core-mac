use std::collections::HashMap;
use std::sync::LazyLock;

use image::{DynamicImage, Rgb};

const OTSL_NL: &str = "<nl>";
const OTSL_FCEL: &str = "<fcel>";
const OTSL_ECEL: &str = "<ecel>";
const OTSL_LCEL: &str = "<lcel>";
const OTSL_UCEL: &str = "<ucel>";
const OTSL_XCEL: &str = "<xcel>";
const OTSL_TAGS: [&str; 6] = [OTSL_NL, OTSL_FCEL, OTSL_ECEL, OTSL_LCEL, OTSL_UCEL, OTSL_XCEL];

static OTSL_FIND_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(
        r"(?s)(?:<fcel>|<ecel>|<nl>|<lcel>|<ucel>|<xcel>).*?(?=(?:<fcel>|<ecel>|<nl>|<lcel>|<ucel>|<xcel>)|$)",
    )
    .unwrap()
});

static OTSL_TOKEN_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r"(<nl>|<fcel>|<ecel>|<lcel>|<ucel>|<xcel>)").unwrap()
});

/// OTSL_FIND_PATTERN.findall 的等价实现。
fn find_cells(line: &str) -> Vec<String> {
    OTSL_FIND_RE
        .find_iter(line)
        .filter_map(|m| m.ok())
        .map(|m| m.as_str().to_string())
        .collect()
}

fn otsl_pad_to_sqr_v2(otsl_str: &str) -> String {
    let stripped = otsl_str.trim();
    if !stripped.contains(OTSL_NL) {
        return format!("{stripped}{OTSL_NL}");
    }
    struct Row {
        raw_cells: Vec<String>,
        total_len: usize,
        min_len: usize,
    }
    let mut row_data: Vec<Row> = Vec::new();
    for line in stripped.split(OTSL_NL) {
        if line.is_empty() {
            continue;
        }
        let raw_cells = find_cells(line);
        if raw_cells.is_empty() {
            continue;
        }
        let total_len = raw_cells.len();
        let mut min_len = 0;
        for (i, c) in raw_cells.iter().enumerate() {
            if c.starts_with(OTSL_FCEL) {
                min_len = i + 1;
            }
        }
        row_data.push(Row {
            raw_cells,
            total_len,
            min_len,
        });
    }
    if row_data.is_empty() {
        return OTSL_NL.to_string();
    }
    let global_min_width = row_data.iter().map(|r| r.min_len).max().unwrap_or(0);
    let max_total_len = row_data.iter().map(|r| r.total_len).max().unwrap_or(0);
    let search_start = global_min_width;
    let search_end = max_total_len.max(global_min_width);
    let mut min_total_cost = f64::INFINITY;
    let mut optimal_width = search_end;
    for width in search_start..=search_end {
        let cost: usize = row_data
            .iter()
            .map(|r| r.total_len.abs_diff(width))
            .sum();
        if (cost as f64) < min_total_cost {
            min_total_cost = cost as f64;
            optimal_width = width;
        }
    }
    let mut repaired: Vec<String> = Vec::new();
    for row in row_data {
        let mut cells = row.raw_cells;
        if cells.len() > optimal_width {
            cells.truncate(optimal_width);
        } else {
            while cells.len() < optimal_width {
                cells.push(OTSL_ECEL.to_string());
            }
        }
        repaired.push(cells.concat());
    }
    format!("{}{}", repaired.join(OTSL_NL), OTSL_NL)
}

/// (tokens, mixed_texts)：mixed 为标签与非空白文本片段按序交错的列表。
fn otsl_extract_tokens_and_text(s: &str) -> (Vec<String>, Vec<String>) {
    let mut tokens = Vec::new();
    let mut mixed = Vec::new();
    let mut last = 0usize;
    for m in OTSL_TOKEN_RE.find_iter(s) {
        let m = m.expect("OTSL token 匹配");
        let seg = &s[last..m.start()];
        if !seg.trim().is_empty() {
            mixed.push(seg.to_string());
        }
        tokens.push(m.as_str().to_string());
        mixed.push(m.as_str().to_string());
        last = m.end();
    }
    let seg = &s[last..];
    if !seg.trim().is_empty() {
        mixed.push(seg.to_string());
    }
    (tokens, mixed)
}

#[derive(Debug, Clone)]
struct TableCell {
    text: String,
    row_span: usize,
    col_span: usize,
    start_row: usize,
    end_row: usize,
    start_col: usize,
    end_col: usize,
}

fn count_right(rows: &[Vec<String>], mut c_idx: usize, r_idx: usize, which: &[&str]) -> usize {
    let mut span = 0;
    while which.contains(&rows[r_idx][c_idx].as_str()) {
        c_idx += 1;
        span += 1;
        if c_idx >= rows[r_idx].len() {
            return span;
        }
    }
    span
}

fn count_down(rows: &[Vec<String>], c_idx: usize, mut r_idx: usize, which: &[&str]) -> usize {
    let mut span = 0;
    while which.contains(&rows[r_idx][c_idx].as_str()) {
        r_idx += 1;
        span += 1;
        if r_idx >= rows.len() {
            return span;
        }
    }
    span
}

fn otsl_parse_texts(
    texts_in: &[String],
    tokens: &[String],
) -> (Vec<TableCell>, Vec<Vec<String>>) {
    // 按 <nl> 分组得到 split_row_tokens。
    let mut split_row_tokens: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for t in tokens {
        if t == OTSL_NL {
            if !cur.is_empty() {
                split_row_tokens.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(t.clone());
        }
    }
    if !cur.is_empty() {
        split_row_tokens.push(cur);
    }

    let mut texts: Vec<String> = texts_in.to_vec();
    if !split_row_tokens.is_empty() {
        let max_cols = split_row_tokens.iter().map(|r| r.len()).max().unwrap_or(0);
        for row in split_row_tokens.iter_mut() {
            while row.len() < max_cols {
                row.push(OTSL_ECEL.to_string());
            }
        }
        let mut new_texts: Vec<String> = Vec::new();
        let mut text_idx = 0usize;
        for row in split_row_tokens.clone() {
            for token in &row {
                new_texts.push(token.clone());
                if text_idx < texts.len() && texts[text_idx] == *token {
                    text_idx += 1;
                    if text_idx < texts.len() && !OTSL_TAGS.contains(&texts[text_idx].as_str()) {
                        new_texts.push(texts[text_idx].clone());
                        text_idx += 1;
                    }
                }
            }
            new_texts.push(OTSL_NL.to_string());
            if text_idx < texts.len() && texts[text_idx] == OTSL_NL {
                text_idx += 1;
            }
        }
        texts = new_texts;
    }

    let mut table_cells: Vec<TableCell> = Vec::new();
    let (mut r_idx, mut c_idx) = (0usize, 0usize);
    for i in 0..texts.len() {
        let text = texts[i].clone();
        if text == OTSL_FCEL || text == OTSL_ECEL {
            let (mut row_span, mut col_span) = (1usize, 1usize);
            let (cell_text, right_offset) = if text != OTSL_ECEL {
                (texts.get(i + 1).cloned().unwrap_or_default(), 2usize)
            } else {
                (String::new(), 1usize)
            };
            let next_right = texts.get(i + right_offset).cloned().unwrap_or_default();
            let next_bottom = if r_idx + 1 < split_row_tokens.len()
                && c_idx < split_row_tokens[r_idx + 1].len()
            {
                split_row_tokens[r_idx + 1][c_idx].clone()
            } else {
                String::new()
            };
            if next_right == OTSL_LCEL || next_right == OTSL_XCEL {
                col_span += count_right(&split_row_tokens, c_idx + 1, r_idx, &[OTSL_LCEL, OTSL_XCEL]);
            }
            if next_bottom == OTSL_UCEL || next_bottom == OTSL_XCEL {
                row_span += count_down(&split_row_tokens, c_idx, r_idx + 1, &[OTSL_UCEL, OTSL_XCEL]);
            }
            table_cells.push(TableCell {
                text: cell_text.trim().to_string(),
                row_span,
                col_span,
                start_row: r_idx,
                end_row: r_idx + row_span,
                start_col: c_idx,
                end_col: c_idx + col_span,
            });
        }
        if [OTSL_FCEL, OTSL_ECEL, OTSL_LCEL, OTSL_UCEL, OTSL_XCEL].contains(&text.as_str()) {
            c_idx += 1;
        }
        if text == OTSL_NL {
            r_idx += 1;
            c_idx = 0;
        }
    }
    (table_cells, split_row_tokens)
}

pub(crate) fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    ::html_escape::encode_quoted_attribute_to_string(s, &mut out);
    out
}

fn export_to_html(cells: &[TableCell], num_rows: usize, num_cols: usize, split_rows: &[Vec<String>]) -> String {
    let _ = split_rows;
    if cells.is_empty() {
        return String::new();
    }
    // grid：每个位置填空 cell，再按各 cell 的 span 覆盖。
    let empty = |i: usize, j: usize| TableCell {
        text: String::new(),
        row_span: 1,
        col_span: 1,
        start_row: i,
        end_row: i + 1,
        start_col: j,
        end_col: j + 1,
    };
    let mut grid: Vec<Vec<TableCell>> = (0..num_rows)
        .map(|i| (0..num_cols).map(|j| empty(i, j)).collect())
        .collect();
    for cell in cells {
        for i in cell.start_row..cell.end_row.min(num_rows) {
            for j in cell.start_col..cell.end_col.min(num_cols) {
                grid[i][j] = cell.clone();
            }
        }
    }
    let mut body = String::new();
    for i in 0..num_rows {
        body.push_str("<tr>");
        for j in 0..num_cols {
            let cell = &grid[i][j];
            if cell.start_row != i || cell.start_col != j {
                continue;
            }
            let content = html_escape(cell.text.trim());
            let mut tag = "<td".to_string();
            if cell.row_span > 1 {
                tag.push_str(&format!(" rowspan=\"{}\"", cell.row_span));
            }
            if cell.col_span > 1 {
                tag.push_str(&format!(" colspan=\"{}\"", cell.col_span));
            }
            body.push_str(&format!("{tag}>{content}</td>"));
        }
        body.push_str("</tr>");
    }
    format!("<table>{body}</table>")
}

pub fn convert_otsl_to_html(otsl_content: &str) -> String {
    let padded = otsl_pad_to_sqr_v2(otsl_content);
    let (tokens, mixed) = otsl_extract_tokens_and_text(&padded);
    let (cells, split_rows) = otsl_parse_texts(&mixed, &tokens);
    let num_cols = split_rows.iter().map(|r| r.len()).max().unwrap_or(0);
    export_to_html(&cells, split_rows.len(), num_cols, &split_rows)
}

fn find_shortest_repeating_substring(chars: &[char]) -> Option<Vec<char>> {
    let n = chars.len();
    for i in 1..=(n / 2) {
        if n % i == 0 {
            let sub = &chars[..i];
            if sub.repeat(n / i) == chars {
                return Some(sub.to_vec());
            }
        }
    }
    None
}

fn find_repeating_suffix(s: &[char], min_len: usize, min_repeats: usize) -> Option<(Vec<char>, Vec<char>, usize)> {
    let mut i = s.len() / min_repeats;
    while i > min_len - 1 {
        let unit: Vec<char> = s[s.len() - i..].to_vec();
        let needle: Vec<char> = unit.repeat(min_repeats);
        if s.ends_with(&needle[..]) {
            let mut count = 0;
            let mut temp_len = s.len();
            while temp_len >= i && s[temp_len - i..temp_len] == unit[..] {
                temp_len -= i;
                count += 1;
            }
            let start = s.len() - count * i;
            return Some((s[..start].to_vec(), unit, count));
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
    None
}

pub fn truncate_repetitive_content(content: &str, min_count: usize) -> String {
    if content.chars().count() < min_count {
        return content.to_string();
    }
    let stripped = content.trim();
    if stripped.is_empty() {
        return content.to_string();
    }
    let chars: Vec<char> = stripped.chars().collect();
    if !stripped.contains('\n') && chars.len() > 100 {
        if let Some((prefix, unit, count)) = find_repeating_suffix(&chars, 8, 5) {
            if unit.len() * count > chars.len() / 2 {
                // Python: len(unit)*count > len(s)*0.5（浮点比较）。
                if (unit.len() * count) as f64 > chars.len() as f64 * 0.5 {
                    return prefix.iter().collect();
                }
            }
        }
    }
    if !stripped.contains('\n') && chars.len() > 10 {
        if let Some(unit) = find_shortest_repeating_substring(&chars) {
            let count = chars.len() / unit.len();
            if count >= 10 {
                return unit.iter().collect();
            }
        }
    }
    let lines: Vec<&str> = content
        .split('\n')
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return content.to_string();
    }
    let total = lines.len();
    if total < 10 {
        return content.to_string();
    }
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for l in &lines {
        *counts.entry(*l).or_insert(0) += 1;
    }
    // Counter.most_common(1)：计数相同按首次出现顺序。
    let mut best: Option<(&str, usize)> = None;
    for l in &lines {
        let c = counts[*l];
        if best.map(|(_, bc)| c > bc).unwrap_or(true) {
            best = Some((l, c));
        }
    }
    if let Some((line, count)) = best {
        if count >= 10 && (count as f64 / total as f64) >= 0.8 {
            return line.to_string();
        }
    }
    content.to_string()
}

/// crop_margin（OpenCV 路径的等价实现）：灰度最小-最大拉伸后阈值反二值，取包围盒。
pub fn crop_margin(img: &DynamicImage) -> DynamicImage {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width(), rgb.height());
    let mut gray: Vec<u8> = Vec::with_capacity((w * h) as usize);
    for p in rgb.pixels() {
        // cv2 COLOR_BGR2GRAY 等价权重（整数定点近似与 OpenCV 一致量级）。
        let y = (19595u32 * p[0] as u32 + 38470u32 * p[1] as u32 + 7471u32 * p[2] as u32 + 32768) >> 16;
        gray.push(y.min(255) as u8);
    }
    let max_val = *gray.iter().max().unwrap_or(&0);
    let min_val = *gray.iter().min().unwrap_or(&0);
    if max_val == min_val {
        return img.clone();
    }
    let mut lut = [0u8; 256];
    for v in min_val..=max_val {
        lut[v as usize] = ((v - min_val) as u32 * 255 / (max_val - min_val) as u32) as u8;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
    for y in 0..h {
        for x in 0..w {
            let d = lut[gray[(y * w + x) as usize] as usize];
            if d <= 200 {
                if x < x0 { x0 = x; }
                if y < y0 { y0 = y; }
                if x > x1 { x1 = x; }
                if y > y1 { y1 = y; }
            }
        }
    }
    if x1 == 0 && x0 == w {
        // 无非零像素（findNonZero 为 None）。
        return img.clone();
    }
    img.crop_imm(x0, y0, x1 - x0 + 1, y1 - y0 + 1)
}

// -------- tokenize_figure_of_table 相关 --------

fn gen_random_map(num: usize) -> Vec<i32> {
    let exclude = ['0', '1', '9'];
    let mut seq = Vec::new();
    let mut i = 0i32;
    while seq.len() < num {
        if !i.to_string().chars().any(|c| exclude.contains(&c)) {
            seq.push(i);
        }
        i += 1;
    }
    seq
}

fn paint_token(image: &mut DynamicImage, draw_box: [i32; 4], token_str: &str) {
    use ab_glyph::{Font, PxScale, ScaleFont};

    static FONT: LazyLock<ab_glyph::FontArc> = LazyLock::new(|| {
        let data = std::fs::read("/System/Library/Fonts/Supplemental/Arial.ttf")
            .expect("读取系统字体 Arial.ttf");
        ab_glyph::FontArc::try_from_vec(data).expect("解析系统字体")
    });

    let (x1, y1, x2, y2) = (draw_box[0], draw_box[1], draw_box[2], draw_box[3]);
    let box_w = x2 - x1;
    let box_h = y2 - y1;
    let mut buf = image.to_rgb8();
    let (iw, ih) = (buf.width() as i32, buf.height() as i32);

    // cv2.rectangle FILLED（含端点），与图像范围求交后填充白色矩形。
    let rx0 = x1.max(0);
    let ry0 = y1.max(0);
    let rx1 = x2.min(iw - 1);
    let ry1 = y2.min(ih - 1);
    if rx1 >= rx0 && ry1 >= ry0 {
        let rect = imageproc::rect::Rect::at(rx0, ry0)
            .of_size((rx1 - rx0 + 1) as u32, (ry1 - ry0 + 1) as u32);
        imageproc::drawing::draw_filled_rect_mut(&mut buf, rect, Rgb([255, 255, 255]));
    }

    let font = &*FONT;
    let square = box_w.min(box_h) as f32;
    let text_size = |scale: f32| -> (f32, f32) {
        let scaled = font.as_scaled(PxScale::from(scale));
        let width: f32 = token_str
            .chars()
            .map(|c| scaled.h_advance(font.glyph_id(c)))
            .sum();
        (width, scaled.ascent() - scaled.descent())
    };
    // 与 get_optimal_font_scale 相同的二分搜索逻辑。
    let (mut left, mut right) = (0.2f32, 10.0f32);
    let mut scale = 0.2f32;
    while right - left > 1e-2 {
        let mid = (left + right) / 2.0;
        let (w, h) = text_size(mid);
        if w < square * 0.9 && h < square * 0.9 {
            scale = mid;
            left = mid;
        } else {
            right = mid;
        }
    }
    let (text_w, text_h) = text_size(scale);
    let text_x = x1 + ((box_w as f32 - text_w) / 2.0) as i32;
    let text_y = y1 + ((box_h as f32 - text_h) / 2.0) as i32;
    imageproc::drawing::draw_text_mut(
        &mut buf,
        Rgb([0, 0, 0]),
        text_x,
        text_y,
        PxScale::from(scale),
        font,
        token_str,
    );
    *image = DynamicImage::ImageRgb8(buf);
}

/// tokenize_figure_of_table：（新图，token→path，drop 路径列表）。
pub fn tokenize_figure_of_table(
    table_img: &DynamicImage,
    table_box: [i32; 4],
    figures: &[(String, [i32; 4])],
) -> (DynamicImage, HashMap<String, String>, Vec<String>) {
    use rand::SeedableRng;
    use rand::seq::SliceRandom;

    let mut rng = rand::rngs::StdRng::seed_from_u64(1024);
    let mut random_map = gen_random_map(figures.len());
    random_map.shuffle(&mut rng);
    let mut img = table_img.clone();
    let mut token_map: HashMap<String, String> = HashMap::new();
    let mut drop_idxes: Vec<usize> = Vec::new();
    let (tx0, ty0, tx1, ty1) = (table_box[0], table_box[1], table_box[2], table_box[3]);
    for (figure_id, (path, coord)) in figures.iter().enumerate() {
        let (fx0, fy0, fx1, fy1) = (coord[0], coord[1], coord[2], coord[3]);
        if fx0 >= tx0 && fy0 >= ty0 && fx1 <= tx1 && fy1 <= ty1 {
            drop_idxes.push(figure_id);
            if (fx1 - fx0).min(fy1 - fy0) < 25 {
                continue;
            }
            let draw_box = [fx0 - tx0, fy0 - ty0, fx1 - tx0, fy1 - ty0];
            let token_str = format!("[F{}]", random_map[figure_id]);
            paint_token(&mut img, draw_box, &token_str);
            token_map.insert(token_str, path.clone());
        }
    }
    let drop_figures: Vec<String> = drop_idxes.iter().map(|&i| figures[i].0.clone()).collect();
    (img, token_map, drop_figures)
}

pub fn untokenize_figure_of_table(
    table_res_str: &str,
    figure_token_map: &HashMap<String, String>,
    image_path_to_obj: &HashMap<String, String>,
) -> String {
    // image_path_to_obj：path → block content（与 Python image_path_to_obj_map 对应）。
    let re = regex::Regex::new(r"\[F(\d+)\]").unwrap();
    let mut out = String::with_capacity(table_res_str.len());
    let mut last = 0usize;
    for m in re.find_iter(table_res_str) {
        out.push_str(&table_res_str[last..m.start()]);
        let token_id = &m.as_str()[2..m.as_str().len() - 1];
        let token = format!("[F{token_id}]");
        let replacement = figure_token_map
            .get(&token)
            .and_then(|path| {
                image_path_to_obj.get(path).map(|content| {
                    let clean = path.replace("-\n", "").replace('\n', " ");
                    let mut s = format!("<img src=\"{}\" alt=\"Image\"\" />", clean);
                    if !content.is_empty() {
                        s.push_str(&format!("\n\n{content}\n\n"));
                    }
                    s
                })
            })
            .unwrap_or_else(|| m.as_str().to_string());
        out.push_str(&replacement);
        last = m.end();
    }
    out.push_str(&table_res_str[last..]);
    out
}
