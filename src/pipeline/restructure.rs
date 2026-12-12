use std::collections::HashMap;
use std::sync::LazyLock;

use super::markdown::FinalBlock;

// ---------- merge_tables_across_pages ----------

fn full_to_half(text: &str) -> String {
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

#[derive(Debug, Clone)]
struct HtmlCell {
    colspan: usize,
    rowspan: usize,
    text: String,
}

/// 解析表格 HTML 为行/单元格结构。
fn parse_table(html: &str) -> Vec<Vec<HtmlCell>> {
    let frag = scraper::Html::parse_fragment(html);
    let tr_sel = scraper::Selector::parse("tr").expect("tr 选择器");
    let cell_sel = scraper::Selector::parse("td, th").expect("单元格选择器");
    frag.select(&tr_sel)
        .map(|tr| {
            tr.select(&cell_sel)
                .map(|cell| {
                    let v = cell.value();
                    HtmlCell {
                        colspan: v.attr("colspan").and_then(|a| a.parse().ok()).unwrap_or(1),
                        rowspan: v.attr("rowspan").and_then(|a| a.parse().ok()).unwrap_or(1),
                        text: cell.text().collect(),
                    }
                })
                .collect()
        })
        .collect()
}

fn serialize_table(rows: &[Vec<HtmlCell>]) -> String {
    let mut s = String::from("<table>");
    for row in rows {
        s.push_str("<tr>");
        for cell in row {
            s.push_str("<td");
            if cell.rowspan > 1 {
                s.push_str(&format!(" rowspan=\"{}\"", cell.rowspan));
            }
            if cell.colspan > 1 {
                s.push_str(&format!(" colspan=\"{}\"", cell.colspan));
            }
            s.push('>');
            s.push_str(&super::table::html_escape(&cell.text));
            s.push_str("</td>");
        }
        s.push_str("</tr>");
    }
    s.push_str("</table>");
    s
}

fn total_columns(rows: &[Vec<HtmlCell>]) -> usize {
    let mut max_cols = 0;
    let mut occupied: HashMap<(usize, usize), bool> = HashMap::new();
    for (row_idx, row) in rows.iter().enumerate() {
        let mut col_idx = 0;
        for cell in row {
            while occupied.contains_key(&(row_idx, col_idx)) {
                col_idx += 1;
            }
            for r in row_idx..row_idx + cell.rowspan {
                for c in col_idx..col_idx + cell.colspan {
                    occupied.insert((r, c), true);
                }
            }
            col_idx += cell.colspan;
            max_cols = max_cols.max(col_idx);
        }
    }
    max_cols
}

fn detect_headers(rows1: &[Vec<HtmlCell>], rows2: &[Vec<HtmlCell>]) -> (usize, bool) {
    let min_rows = rows1.len().min(rows2.len()).min(5);
    let mut header_rows = 0;
    let mut headers_match = true;
    for i in 0..min_rows {
        let (cells1, cells2) = (&rows1[i], &rows2[i]);
        if cells1.len() != cells2.len() {
            headers_match = header_rows > 0;
            break;
        }
        let mut m = true;
        for (c1, c2) in cells1.iter().zip(cells2.iter()) {
            let t1: String = full_to_half(&c1.text).chars().filter(|c| !c.is_whitespace()).collect();
            let t2: String = full_to_half(&c2.text).chars().filter(|c| !c.is_whitespace()).collect();
            if t1 != t2 || c1.colspan != c2.colspan {
                m = false;
                break;
            }
        }
        if m {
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

fn row_columns(row: &[HtmlCell]) -> usize {
    row.iter().map(|c| c.colspan).sum()
}

fn rows_match(prev: &[Vec<HtmlCell>], curr: &[Vec<HtmlCell>]) -> bool {
    if prev.is_empty() || curr.is_empty() {
        return false;
    }
    let (header_count, _) = detect_headers(prev, curr);
    let Some(first_data) = curr.get(header_count) else {
        return false;
    };
    let last = &prev[prev.len() - 1];
    row_columns(last) == row_columns(first_data) || last.len() == first_data.len()
}

fn is_skippable(block: &FinalBlock) -> bool {
    if ["header", "header_image", "number", "seal"].contains(&block.label.as_str()) {
        return true;
    }
    let keywords = ["continue", "continued", "cont'd", "续", "cont‘d", "續"];
    // Python 检查 block.text/figure_title/doc_title/paragraph_title 属性（不存在 → ""），
    // 故此处只按标签判定。
    let _ = keywords;
    false
}

pub fn merge_tables_across_pages(pages: &mut Vec<Vec<FinalBlock>>) {
    let np = pages.len();
    if np < 2 {
        return;
    }
    for i in (1..np).rev() {
        let curr_first_table = pages[i].iter().position(|b| b.label == "table");
        let prev_last_table = pages[i - 1].iter().rposition(|b| b.label == "table");
        let (Some(ci), Some(pi)) = (curr_first_table, prev_last_table) else {
            continue;
        };
        // can_merge_tables
        let (pw, cw) = {
            let p = &pages[i - 1][pi];
            let c = &pages[i][ci];
            (
                (p.bbox[2] - p.bbox[0]) as f64,
                (c.bbox[2] - c.bbox[0]) as f64,
            )
        };
        if pw == 0.0 || cw == 0.0 {
            continue;
        }
        if (cw - pw).abs() / pw.min(cw) >= 0.1 {
            continue;
        }
        let allowed_follow = pages[i - 1][pi + 1..]
            .iter()
            .all(|b| ["footer", "vision_footnote", "number", "footnote", "footer_image", "seal"].contains(&b.label.as_str()));
        if !allowed_follow {
            continue;
        }
        let allowed_before = pages[i][..ci].iter().all(is_skippable);
        if !allowed_before {
            continue;
        }
        let (html_prev, html_curr) = (pages[i - 1][pi].content.clone(), pages[i][ci].content.clone());
        if html_prev.is_empty() || html_curr.is_empty() {
            continue;
        }
        let rows_prev = parse_table(&html_prev);
        let rows_curr = parse_table(&html_curr);
        let tables_match = total_columns(&rows_prev) == total_columns(&rows_curr);
        if !(tables_match || rows_match(&rows_prev, &rows_curr)) {
            continue;
        }
        let (header_count, _) = detect_headers(&rows_prev, &rows_curr);
        let mut merged_rows = rows_prev.clone();
        merged_rows.extend(rows_curr.iter().skip(header_count).cloned());
        let merged = serialize_table(&merged_rows);
        let prev_gid = pages[i - 1][pi].global_block_id;
        pages[i - 1][pi].content = merged;
        pages[i][ci].content = String::new();
        pages[i][ci].global_group_id = prev_gid;
    }
    // global_group_id 单跳解析。
    let all: Vec<usize> = pages
        .iter()
        .flat_map(|p| p.iter().map(|b| b.global_group_id))
        .collect();
    let mut flat_idx = 0;
    for page in pages.iter_mut() {
        for block in page.iter_mut() {
            if block.global_block_id != block.global_group_id {
                let target = block.global_group_id;
                block.global_group_id = all[target];
            }
            flat_idx += 1;
            let _ = flat_idx;
        }
    }
}

// ---------- assign_levels_to_parsing_res ----------

fn get_title_height(block: &FinalBlock) -> i32 {
    if block.label == "doc_title" {
        return 0;
    }
    let x1 = block.bbox[0];
    let y1 = block.bbox[1];
    let x2 = block.bbox[2];
    let y2 = block.bbox[3];
    let (h, w) = (y2 - y1, x2 - x1);
    let lines_num = block.content.trim().matches('\n').count() as i32 + 1;
    if w as f64 / h as f64 >= 1.0 {
        h / lines_num
    } else {
        w / lines_num
    }
}

static NUM_LIST_WITH_BRACKET_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r"^\s*(?:[\(（])?(\d+(?:\.\d+)*)[\)）]").unwrap()
});
static ROMAN_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r"(?i)^\s*([IVX]+)(?:[\.．\)\s]|$)").unwrap()
});
static CHINESE_NUM_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(
        r"(?i)^\s*(?:第|[（\(])?([一二三四五六七八九十]{1,2})(?:[章节篇卷部条题讲课回）\)]|(?![a-zA-Z\u4e00-\u9fa5]))",
    )
    .unwrap()
});
static LETTER_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r"(?i)^\s*([A-Z])(?:[\.．\)\s])").unwrap()
});
static NUM_LIST_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r"^\s*(\d+(?:\.\d+)*)(?![）)])(?:[\.]?\s*|(?=[A-Z]))").unwrap()
});

fn get_symbol_and_level(content: &str) -> (Option<&'static str>, i32) {
    let txt = content.trim();
    if NUM_LIST_WITH_BRACKET_RE.is_match(txt).expect("符号正则匹配") {
        return (Some("NUM_LIST_BRACKET"), 4);
    }
    if ROMAN_RE.is_match(txt).expect("符号正则匹配") {
        return (Some("ROMAN"), 1);
    }
    if CHINESE_NUM_RE.is_match(txt).expect("符号正则匹配") {
        return (Some("CHINESE_NUM"), 1);
    }
    if LETTER_RE.is_match(txt).expect("符号正则匹配") {
        return (Some("LETTER"), 2);
    }
    if let Some(caps) = NUM_LIST_RE.captures(txt).expect("符号正则匹配") {
        let g = caps.get(1).unwrap().as_str();
        return (Some("NUM_LIST"), g.matches('.').count() as i32 + 1);
    }
    (None, -1)
}

const SPECIAL_KEYWORDS: &[&str] = &[
    "ABSTRACT", "SUMMARY", "RESUME", "绪论", "引言", "CONTENTS", "REFERENCES", "REFERENCE",
    "参考文献", "APPENDIX", "APPENDICES", "附录", "ACKNOWLEDGMENTS", "INTRODUCTION",
    "BACKGROUNDANDRELATEDWORK", "BACKGROUND", "RELATEDWORK", "THEORETICALMODELS", "DATA",
    "METHOD", "METHODS", "METHODOLOGY", "TOPICANALYSIS", "RESULT", "RESULTS", "DISCUSSION",
    "CONCLUSIONS", "CONCLUSION", "LIMITATIONS", "研究背景", "相关工作", "研究方法", "实验结果",
    "讨论", "结论", "致谢", "目录",
];

fn special_keyword(content: &str) -> Option<i32> {
    let key: String = content
        .to_uppercase()
        .trim()
        .trim_end_matches(['：', ':', ' '])
        .chars()
        .filter(|&c| c != ' ')
        .collect();
    if SPECIAL_KEYWORDS.contains(&key.as_str()) {
        Some(1)
    } else {
        None
    }
}

/// 一维 KMeans：高度映射到等级 1..k（中心按降序）。
fn cluster_heights(heights: &[i32]) -> HashMap<i32, i32> {
    let mut uniq: Vec<i32> = heights.to_vec();
    uniq.sort();
    uniq.dedup();
    if uniq.is_empty() {
        return HashMap::new();
    }
    let k = 4usize.min(uniq.len());

    use linfa::traits::Fit;
    use linfa_clustering::KMeans;
    use ndarray::Array2;

    let data: Vec<f64> = heights.iter().map(|&h| h as f64).collect();
    let observations = Array2::from_shape_vec((data.len(), 1), data).expect("观测矩阵");
    let dataset = linfa::DatasetBase::from(observations);
    let model = KMeans::params(k).fit(&dataset).expect("KMeans 拟合");
    let centers = model.centroids();
    let center_vals: Vec<f64> = (0..k).map(|i| centers[[i, 0]]).collect();

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| center_vals[b].partial_cmp(&center_vals[a]).unwrap());
    let mut level_of_center = vec![0i32; k];
    for (rank, &ci) in order.iter().enumerate() {
        level_of_center[ci] = rank as i32 + 1;
    }
    let mut mapping = HashMap::new();
    for &h in &uniq {
        let mut best = 0;
        let mut best_d = f64::INFINITY;
        for (ci, &c) in center_vals.iter().enumerate() {
            let d = (h as f64 - c).abs();
            if d < best_d {
                best_d = d;
                best = ci;
            }
        }
        mapping.insert(h, level_of_center[best]);
    }
    mapping
}

struct TitleEntry {
    page: usize,
    idx: usize,
    content: String,
    height: i32,
    level: i32,
    symbol: Option<&'static str>,
}

pub fn assign_levels(pages: &mut Vec<Vec<FinalBlock>>) {
    let mut entries: Vec<TitleEntry> = Vec::new();
    for (p, page) in pages.iter().enumerate() {
        for (i, block) in page.iter().enumerate() {
            if block.label == "paragraph_title" {
                entries.push(TitleEntry {
                    page: p,
                    idx: i,
                    content: block.content.clone(),
                    height: get_title_height(block),
                    level: -1,
                    symbol: None,
                });
            }
        }
    }
    if entries.is_empty() {
        return;
    }
    for e in entries.iter_mut() {
        let (sym, lvl) = get_symbol_and_level(&e.content);
        e.symbol = sym;
        e.level = lvl;
    }
    let heights: Vec<i32> = entries.iter().map(|e| e.height).collect();
    let cluster_map = cluster_heights(&heights);

    // global_seq：符号按首次出现顺序编号。
    let mut seq: HashMap<&'static str, i32> = HashMap::new();
    let mut counter = 1;
    for e in &entries {
        if e.level > 0 {
            if let Some(s) = e.symbol {
                seq.entry(s).or_insert_with(|| {
                    let v = counter;
                    counter += 1;
                    v
                });
            }
        }
    }

    let mut first_num_level = 0i32;
    let mut new_levels: Vec<i32> = vec![-1; entries.len()];
    for (i, e) in entries.iter().enumerate() {
        if e.level == 0 {
            continue;
        }
        let (symbol, level) = (e.symbol, e.level);
        let cluster_level = cluster_map[&e.height];
        let final_level;
        if level > 0 {
            let semantic_level = level;
            let relative = match symbol {
                Some("NUM_LIST") => {
                    if first_num_level != 0 {
                        seq[symbol.unwrap()] + (level - first_num_level)
                    } else {
                        first_num_level = level;
                        seq[symbol.unwrap()]
                    }
                }
                Some(s) => seq[s],
                None => 0,
            };
            let votes = [semantic_level, relative, cluster_level];
            // Counter.most_common(1)：计数最大者，同数按插入顺序。
            let mut best = votes[0];
            let mut best_count = 0;
            for v in votes {
                let c = votes.iter().filter(|&&x| x == v).count();
                if c > best_count {
                    best_count = c;
                    best = v;
                }
            }
            final_level = if best_count > 1 { best } else { relative };
        } else if let Some(kw) = special_keyword(&e.content) {
            final_level = kw;
        } else {
            final_level = cluster_level;
        }
        new_levels[i] = final_level;
    }
    for (i, e) in entries.iter().enumerate() {
        if new_levels[i] >= 0 {
            pages[e.page][e.idx].title_level = Some(new_levels[i]);
        }
    }
}
