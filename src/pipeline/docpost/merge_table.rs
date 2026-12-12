use std::rc::Rc;

use super::block::Block;
use super::fast_html::Soup;

pub fn full_to_half(text: &str) -> String {
    text.chars()
        .map(|c| {
            let code = c as u32;
            if (0xFF01..=0xFF5E).contains(&code) {
                char::from_u32(code - 0xFEE0).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

fn cell_span(cell: &Soup, attr: &str) -> i64 {
    cell.get(attr)
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(1)
}

pub fn calculate_table_total_columns(soup: &Soup) -> i64 {
    let rows = soup.find_all_tr();
    if rows.is_empty() {
        return 0;
    }
    let mut max_cols = 0i64;
    let mut occupied: Vec<Vec<bool>> = Vec::new();
    for (row_idx, row) in rows.iter().enumerate() {
        if occupied.len() <= row_idx {
            occupied.resize(row_idx + 1, Vec::new());
        }
        let mut col_idx = 0usize;
        for cell in row.find_all(&["td", "th"], true) {
            while col_idx < occupied[row_idx].len() && occupied[row_idx][col_idx] {
                col_idx += 1;
            }
            let colspan = cell_span(&cell, "colspan").max(0) as usize;
            let rowspan = cell_span(&cell, "rowspan").max(0) as usize;
            for r in row_idx..row_idx + rowspan {
                if occupied.len() <= r {
                    occupied.resize(r + 1, Vec::new());
                }
                if occupied[r].len() < col_idx + colspan {
                    occupied[r].resize(col_idx + colspan, false);
                }
                for c in col_idx..col_idx + colspan {
                    occupied[r][c] = true;
                }
            }
            col_idx += colspan;
            max_cols = max_cols.max(col_idx as i64);
        }
    }
    max_cols
}

pub fn calculate_row_columns(row: &Soup) -> i64 {
    row.find_all(&["td", "th"], true)
        .iter()
        .map(|c| cell_span(c, "colspan"))
        .sum()
}

pub fn calculate_visual_columns(row: &Soup) -> i64 {
    row.find_all(&["td", "th"], true).len() as i64
}

fn compact_text(text: &str) -> String {
    full_to_half(text).chars().filter(|c| !c.is_whitespace()).collect()
}

pub fn detect_table_headers(soup1: &Soup, soup2: &Soup) -> (usize, bool) {
    detect_table_headers_max(soup1, soup2, 5)
}

pub fn detect_table_headers_max(soup1: &Soup, soup2: &Soup, max_header_rows: usize) -> (usize, bool) {
    let rows1 = soup1.find_all_tr();
    let rows2 = soup2.find_all_tr();
    let min_rows = rows1.len().min(rows2.len()).min(max_header_rows);
    let mut header_rows = 0usize;
    let mut headers_match = true;
    for i in 0..min_rows {
        let cells1 = rows1[i].find_all(&["td", "th"], true);
        let cells2 = rows2[i].find_all(&["td", "th"], true);
        if cells1.len() != cells2.len() {
            headers_match = header_rows > 0;
            break;
        }
        let mut matched = true;
        for (c1, c2) in cells1.iter().zip(cells2.iter()) {
            if compact_text(&c1.get_text("", false)) != compact_text(&c2.get_text("", false))
                || cell_span(c1, "colspan") != cell_span(c2, "colspan")
            {
                matched = false;
                break;
            }
        }
        if matched {
            header_rows += 1;
        } else {
            headers_match = header_rows > 0;
            break;
        }
    }
    if header_rows == 0 {
        headers_match = false;
    }
    (header_rows, headers_match)
}

fn check_rows_match(soup1: &Soup, soup2: &Soup) -> bool {
    let rows1 = soup1.find_all_tr();
    let rows2 = soup2.find_all_tr();
    if rows1.is_empty() || rows2.is_empty() {
        return false;
    }
    let last_row = rows1.last().unwrap();
    let (header_count, _) = detect_table_headers(soup1, soup2);
    let Some(first_data_row) = rows2.get(header_count) else {
        return false;
    };
    calculate_row_columns(last_row) == calculate_row_columns(first_data_row)
        || calculate_visual_columns(last_row) == calculate_visual_columns(first_data_row)
}

fn is_skippable(block: &Block, allowed_labels: &[&str]) -> bool {
    if allowed_labels.contains(&block.label.as_str()) {
        return true;
    }
    let continue_keywords = ["continue", "continued", "cont'd", "续", "cont‘d", "續"];
    let full_content = "   ";
    continue_keywords.iter().any(|kw| full_content.contains(kw))
}

fn can_merge_tables(
    prev_page: &[Block],
    prev_idx: usize,
    curr_page: &[Block],
    curr_idx: usize,
    soup_factory: &dyn Fn(&str) -> Rc<Soup>,
) -> (bool, Option<Rc<Soup>>, Option<Rc<Soup>>) {
    let prev_block = &prev_page[prev_idx];
    let curr_block = &curr_page[curr_idx];
    let prev_width = prev_block.bbox[2] - prev_block.bbox[0];
    let curr_width = curr_block.bbox[2] - curr_block.bbox[0];
    if curr_width == 0 || prev_width == 0 {
        return (false, None, None);
    }
    if ((curr_width - prev_width).abs() as f64) / (curr_width.min(prev_width) as f64) >= 0.1 {
        return (false, None, None);
    }
    let allowed_follow = prev_page[prev_idx + 1..].iter().all(|b| {
        ["footer", "vision_footnote", "number", "footnote", "footer_image", "seal"]
            .contains(&b.label.as_str())
    });
    if !allowed_follow {
        return (false, None, None);
    }
    let curr_allowed = ["header", "header_image", "number", "seal"];
    let allowed_before = curr_page[..curr_idx]
        .iter()
        .all(|b| is_skippable(b, &curr_allowed));
    if !allowed_before {
        return (false, None, None);
    }
    if prev_block.content.is_empty() || curr_block.content.is_empty() {
        return (false, None, None);
    }
    let soup_prev = soup_factory(&prev_block.content);
    let soup_curr = soup_factory(&curr_block.content);
    let tables_match =
        calculate_table_total_columns(&soup_prev) == calculate_table_total_columns(&soup_curr);
    let rows_match = check_rows_match(&soup_prev, &soup_curr);
    (tables_match || rows_match, Some(soup_prev), Some(soup_curr))
}

/// engine 路径的 table_merger：detect_table_headers + append_rows + str()。
pub fn cached_table_merger(previous: &Rc<Soup>, current: &Rc<Soup>) -> String {
    let (skip, _) = detect_table_headers(previous, current);
    super::fast_html::append_rows(previous, current, skip).to_html()
}

pub fn merge_tables_across_pages(
    pages: &mut [Vec<Block>],
    soup_factory: &dyn Fn(&str) -> Rc<Soup>,
    table_merger: &dyn Fn(&Rc<Soup>, &Rc<Soup>) -> String,
) {
    if pages.len() < 2 {
        return;
    }
    for i in (1..pages.len()).rev() {
        let curr_idx = pages[i].iter().position(|b| b.label == "table");
        let prev_idx = pages[i - 1].iter().rposition(|b| b.label == "table");
        let (Some(ci), Some(pi)) = (curr_idx, prev_idx) else {
            continue;
        };
        let (can_merge, soup_prev, soup_curr) = {
            let (prev_page, curr_page) = split_pages(pages, i - 1, i);
            can_merge_tables(prev_page, pi, curr_page, ci, soup_factory)
        };
        if can_merge {
            if let (Some(sp), Some(sc)) = (soup_prev, soup_curr) {
                let merged = table_merger(&sp, &sc);
                let gid = pages[i - 1][pi].global_block_id;
                pages[i - 1][pi].content = merged;
                pages[i][ci].content = String::new();
                pages[i][ci].global_group_id = gid;
            }
        }
    }
    // 与 Python 相同的就地单步解析顺序。
    let flat_pos: Vec<(usize, usize)> = pages
        .iter()
        .enumerate()
        .flat_map(|(pi, page)| page.iter().enumerate().map(move |(bi, _)| (pi, bi)))
        .collect();
    for &(pi, bi) in &flat_pos {
        let (bid, gid) = {
            let b = &pages[pi][bi];
            (b.global_block_id, b.global_group_id)
        };
        if bid != gid {
            if let Some(g) = gid {
                let (tpi, tbi) = flat_pos[g as usize];
                let new_gid = pages[tpi][tbi].global_group_id;
                pages[pi][bi].global_group_id = new_gid;
            }
        }
    }
}

fn split_pages(pages: &[Vec<Block>], a: usize, b: usize) -> (&[Block], &[Block]) {
    let (left, right) = pages.split_at(a + 1);
    (&left[a], &right[b - a - 1])
}
