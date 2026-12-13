use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::block::{block_to_dict, ResPage};
use super::fast_html::Soup;
use super::heading_ml_features::MlRecord;
use super::merge_table;
use super::textutil::{median_or, nfkc, py_isspace, py_round, py_trim};
use super::{narrative, recover_headings, Ctx};

pub const IGNORE: &[&str] = &[
    "header",
    "header_image",
    "footer",
    "footer_image",
    "number",
    "footnote",
    "aside_text",
];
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
const TEXT_LABELS: &[&str] = &["text", "abstract", "reference_content", "vertical_text", "content"];

static RE_TERMINAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[。！？.!?][”’\"'）)\]]*\s*$"#).unwrap());
static RE_LIST_START: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*(?:[•●▪■◆※]|\(?\d+[.)、]\s+|[（(][一二三四五六七八九十\d]+[）)]|[一二三四五六七八九十]+[、．])",
    )
    .unwrap()
});
static RE_CONTINUED: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:续表|續表|接上表|continued|cont[’']?d)").unwrap());
static RE_WS_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());

const MAJOR_RAW: &[&str] = &[
    "abstract",
    "summary",
    "introduction",
    "background",
    "relatedwork",
    "materials and methods",
    "material and methods",
    "methods",
    "methodology",
    "experimental procedures",
    "experimental section",
    "results",
    "discussion",
    "results and discussion",
    "conclusion",
    "conclusions",
    "references",
    "acknowledgments",
    "acknowledgements",
    "acknowledgement",
    "funding",
    "figure legends",
    "supplementary information",
    "supplemental information",
    "appendix",
    "contents",
    "table of contents",
    "摘要",
    "前言",
    "引言",
    "绪论",
    "目录",
    "目錄",
    "序言",
    "丛书序",
    "参考文献",
    "致谢",
    "附录",
];

pub fn compact(s: &str) -> String {
    let s = nfkc(s);
    RE_WS_RUN.replace_all(&s, "").to_lowercase()
}

pub fn major_set() -> HashSet<String> {
    MAJOR_RAW.iter().map(|s| compact(s)).collect()
}

fn log_change(log: &mut Vec<Value>, kind: &str, page0: usize, extra: Map<String, Value>) {
    let mut obj = Map::new();
    obj.insert("kind".to_string(), json!(kind));
    obj.insert("page".to_string(), json!(page0 + 1));
    for (k, v) in extra {
        obj.insert(k, v);
    }
    log.push(Value::Object(obj));
}

fn dlabel(b: &Value) -> String {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("").to_string()
}
fn dcontent(b: &Value) -> String {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("").to_string()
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
fn dwidth(page: &Value) -> f64 {
    page.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0)
}
fn set_dblocks(page: &mut Value, blocks: Vec<Value>) {
    if let Some(obj) = page.as_object_mut() {
        obj.insert("parsing_res_list".to_string(), Value::Array(blocks));
    }
}

pub fn cells_of(row: &Soup) -> Vec<Rc<Soup>> {
    row.cells()
}

pub fn table_columns(soup: &Soup) -> usize {
    let mut occupied: HashMap<(usize, usize), bool> = HashMap::new();
    let mut maximum = 0usize;
    for (ri, row) in soup.find_all_tr().iter().enumerate() {
        let mut ci = 0usize;
        for c in row.cells() {
            while occupied.get(&(ri, ci)).copied().unwrap_or(false) {
                ci += 1;
            }
            let cs = c
                .get("colspan")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(1)
                .max(1);
            let rs = c
                .get("rowspan")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(1)
                .max(1);
            for dy in 0..rs {
                for dx in 0..cs {
                    occupied.insert((ri + dy, ci + dx), true);
                }
            }
            ci += cs;
            maximum = maximum.max(ci);
        }
    }
    maximum
}

fn boundary_block_indices(page: &Value) -> Vec<usize> {
    dblocks(page)
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            !SKIP.contains(&dlabel(b).as_str())
                && !dcontent(b).trim_matches(py_isspace).is_empty()
                && !RE_CONTINUED.is_match(&dcontent(b)[..dcontent(b).char_indices().nth(80).map(|(i, _)| i).unwrap_or(dcontent(b).len())])
                    .unwrap_or(false)
        })
        .map(|(i, _)| i)
        .collect()
}

static RE_SPEAKER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:DR\.|MR\.|MS\.|MRS\.|CHAIRMAN|CHAIRWOMAN)\s+[A-Z][A-Z .\-]{1,35}:")
        .unwrap()
});
static RE_NUMERIC_CELL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\d.,%\s]+$").unwrap());

pub fn recover_prose_tables(ctx: &Ctx, pages: &mut [Value], log: &mut Vec<Value>) {
    let votes = pages
        .iter()
        .filter(|p| {
            dblocks(p).iter().any(|b| {
                dlabel(b) == "table"
                    && RE_SPEAKER.find_iter(&dcontent(b)).filter_map(|m| m.ok()).count() >= 2
            })
        })
        .count();
    if votes < 3 || (votes as f64) < pages.len() as f64 * 0.15 {
        return;
    }
    for pi in 0..pages.len() {
        let page = pages[pi].clone();
        let mut blocks: Vec<Value> = Vec::new();
        for b in dblocks(&page) {
            if dlabel(&b) != "table" {
                blocks.push(b);
                continue;
            }
            let soup = ctx.readonly_soup(&dcontent(&b));
            let ss: Vec<String> = soup
                .find_all_tr()
                .iter()
                .flat_map(|row| row.cells())
                .map(|c| c.get_text(" ", true).replace("\\n", "\n"))
                .collect();
            if table_columns(&soup) > 2
                || ss.iter().map(|s| s.chars().count()).sum::<usize>() < 150
                || ss.is_empty()
                || ss.iter().filter(|s| RE_NUMERIC_CELL.is_match(s).unwrap_or(false)).count()
                    as f64
                    > ss.len() as f64 * 0.2
            {
                blocks.push(b);
                continue;
            }
            let parts: Vec<String> = if ss.len() > 1
                && ss[0].starts_with(|c: char| c.is_ascii_lowercase())
            {
                vec![ss[0].clone(), ss[1..].join("\n")]
            } else {
                vec![ss.join("\n")]
            };
            let ncells = ss.len();
            for part in parts.iter() {
                let mut c = b.clone();
                if let Some(obj) = c.as_object_mut() {
                    obj.insert("block_label".to_string(), json!("text"));
                    obj.insert("block_content".to_string(), json!(part));
                }
                blocks.push(c);
            }
            let mut extra = Map::new();
            extra.insert("cells".to_string(), json!(ncells));
            extra.insert("text_blocks".to_string(), json!(parts.len()));
            log_change(log, "prose_table_recovered", pi, extra);
        }
        set_dblocks(&mut pages[pi], blocks);
    }
}

static RE_GLOSSARY_KEY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Z][A-Z0-9/&() .\-]{0,23}$").unwrap());
static RE_GLOSSARY_TITLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:acronyms?|initialisms?|abbreviations?|缩略语|縮略語|英文缩写)").unwrap()
});
static RE_GLOSSARY_PAIR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([A-Z][A-Z0-9/&()\-]{1,20})\s+(.+)$").unwrap());

pub fn recover_glossary_tables(pages: &mut [Value], log: &mut Vec<Value>) {
    let mut active = false;
    for pi in 0..pages.len() {
        let mut blocks = dblocks(&pages[pi]);
        for b in blocks.iter_mut() {
            let s = py_trim(&dcontent(b)).to_string();
            let label = dlabel(b);
            if label == "doc_title" || label == "paragraph_title" {
                active = RE_GLOSSARY_TITLE.is_match(&s).unwrap_or(false);
            }
            if !active || (label != "text" && label != "content") {
                continue;
            }
            let lines: Vec<String> = s
                .lines()
                .map(|l| py_trim(l).to_string())
                .filter(|l| !l.is_empty())
                .collect();
            if lines.len() < 8 {
                continue;
            }
            let mut pairs: Vec<(String, String)> = Vec::new();
            let mut i = 0usize;
            let mut failed = false;
            while i < lines.len() {
                let line = &lines[i];
                if RE_GLOSSARY_KEY.is_match(line).unwrap_or(false)
                    && i + 1 < lines.len()
                    && !RE_GLOSSARY_KEY.is_match(&lines[i + 1]).unwrap_or(false)
                {
                    pairs.push((line.clone(), lines[i + 1].clone()));
                    i += 2;
                    continue;
                }
                if let Ok(Some(caps)) = RE_GLOSSARY_PAIR.captures(line) {
                    let v = caps.get(2).unwrap().as_str().to_string();
                    if v.chars().count() >= 3 {
                        pairs.push((caps.get(1).unwrap().as_str().to_string(), v));
                        i += 1;
                        continue;
                    }
                }
                if line.chars().count() <= 24
                    && i + 1 < lines.len()
                    && lines[i + 1].chars().count() > line.chars().count() + 8
                {
                    pairs.push((line.clone(), lines[i + 1].clone()));
                    i += 2;
                    continue;
                }
                failed = true;
                break;
            }
            if failed || pairs.len() < 8 {
                continue;
            }
            let mut html = String::from("<table>");
            for (k, v) in &pairs {
                html.push_str("<tr><td>");
                html.push_str(&html_escape(k));
                html.push_str("</td><td>");
                html.push_str(&html_escape(v));
                html.push_str("</td></tr>");
            }
            html.push_str("</table>");
            if let Some(obj) = b.as_object_mut() {
                obj.insert("block_label".to_string(), json!("table"));
                obj.insert("block_content".to_string(), json!(html));
            }
            let mut extra = Map::new();
            extra.insert("rows".to_string(), json!(pairs.len()));
            log_change(log, "glossary_table_recovered", pi, extra);
        }
        set_dblocks(&mut pages[pi], blocks);
    }
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

pub fn repair_table_columns(ctx: &Ctx, pages: &mut [Value], log: &mut Vec<Value>) {
    for pi in 1..pages.len() {
        let prev_blocks = dblocks(&pages[pi - 1].clone());
        let curr_blocks = dblocks(&pages[pi].clone());
        let prev_idx = boundary_block_indices(&pages[pi - 1].clone());
        let curr_idx = boundary_block_indices(&pages[pi].clone());
        if prev_idx.is_empty() || curr_idx.is_empty() {
            continue;
        }
        let a = prev_blocks[*prev_idx.last().unwrap()].clone();
        let b = curr_blocks[curr_idx[0]].clone();
        if dlabel(&a) != "table" || dlabel(&b) != "table" {
            continue;
        }
        let aw = (dbbox(&a)[2] - dbbox(&a)[0]) / dwidth(&pages[pi - 1]);
        let bw = (dbbox(&b)[2] - dbbox(&b)[0]) / dwidth(&pages[pi]);
        if aw.min(bw) == 0.0 || (aw - bw).abs() / aw.min(bw) > 0.15 {
            continue;
        }
        let sa = ctx.readonly_soup(&dcontent(&a));
        let sb = ctx.readonly_soup(&dcontent(&b));
        let na = table_columns(&sa);
        let nb = table_columns(&sb);
        if !(2..=20).contains(&na) || na <= nb || na - nb > 2 {
            continue;
        }
        let rows = sb.find_all_tr();
        if rows.is_empty() || rows.iter().any(|r| r.cells().len() != nb) {
            continue;
        }
        let all_ok = rows.iter().all(|r| {
            let cells = r.cells();
            cells[..cells.len() - 1]
                .iter()
                .all(|c| c.get_text("", true).is_empty())
                && cells[cells.len() - 1].get_text("", true).chars().count() > 30
        });
        if !all_ok {
            continue;
        }
        let repaired = prepend_empty_cells(&sb, na - nb);
        let mut blocks = dblocks(&pages[pi]);
        let target = curr_idx[0];
        if let Some(obj) = blocks[target].as_object_mut() {
            obj.insert("block_content".to_string(), json!(repaired));
        }
        set_dblocks(&mut pages[pi], blocks);
        let mut extra = Map::new();
        extra.insert("before".to_string(), json!(nb));
        extra.insert("after".to_string(), json!(na));
        log_change(log, "restore_empty_table_columns", pi, extra);
    }
}

fn prepend_empty_cells(soup: &Soup, count: usize) -> String {
    use super::fast_html::Child;
    fn rebuild(node: &Soup, count: usize) -> Rc<Soup> {
        let children: Vec<Child> = node
            .children
            .iter()
            .map(|ch| match ch {
                Child::Elem(e) => Child::Elem(rebuild(e, count)),
                Child::Text(t) => Child::Text(t.clone()),
            })
            .collect();
        if node.name == "tr" {
            let mut new_children: Vec<Child> = Vec::new();
            for _ in 0..count {
                new_children.push(Child::Elem(Rc::new(Soup::new("td"))));
            }
            new_children.extend(children);
            return Rc::new(Soup::with_parts(&node.name, node.attrs.clone(), new_children));
        }
        Rc::new(Soup::with_parts(&node.name, node.attrs.clone(), children))
    }
    rebuild(soup, count).to_html()
}

fn rows_equal_text(a: &Soup, b: &Soup) -> bool {
    compact(&a.get_text("", false)) == compact(&b.get_text("", false))
        && a.cells().len() == b.cells().len()
}

pub fn extra_merge_tables(ctx: &Ctx, results: &mut [ResPage], log: &mut Vec<Value>) {
    for pi in (1..results.len()).rev() {
        let visible_idx = |page: &ResPage| -> Vec<usize> {
            page.blocks
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    !SKIP.contains(&b.label.as_str())
                        && (!py_trim(&b.content).is_empty() || b.label == "table")
                        && !RE_CONTINUED
                            .is_match(&b.content[..b.content.char_indices().nth(80).map(|(i, _)| i).unwrap_or(b.content.len())])
                            .unwrap_or(false)
                })
                .map(|(i, _)| i)
                .collect()
        };
        let aa = visible_idx(&results[pi - 1]);
        let bb = visible_idx(&results[pi]);
        if aa.is_empty() || bb.is_empty() {
            continue;
        }
        let (ai, bi) = (*aa.last().unwrap(), bb[0]);
        let a_label = results[pi - 1].blocks[ai].label.clone();
        let b_label = results[pi].blocks[bi].label.clone();
        let a_content = results[pi - 1].blocks[ai].content.clone();
        let b_content = results[pi].blocks[bi].content.clone();
        if a_label != "table"
            || b_label != "table"
            || py_trim(&a_content).is_empty()
            || py_trim(&b_content).is_empty()
        {
            continue;
        }
        let a_bb = results[pi - 1].blocks[ai].bbox;
        let b_bb = results[pi].blocks[bi].bbox;
        let aw = (a_bb[2] - a_bb[0]) as f64 / results[pi - 1].width() as f64;
        let bw = (b_bb[2] - b_bb[0]) as f64 / results[pi].width() as f64;
        if aw.min(bw) == 0.0 || (aw - bw).abs() / aw.min(bw) > 0.15 {
            continue;
        }
        let sa = ctx.readonly_soup(&a_content);
        let sb = ctx.readonly_soup(&b_content);
        if table_columns(&sa) != table_columns(&sb) {
            continue;
        }
        let ra = sa.find_all_tr();
        let rb = sb.find_all_tr();
        if ra.is_empty() || rb.is_empty() {
            continue;
        }
        let mut nh = 0usize;
        for (x, y) in ra.iter().zip(rb.iter()).take(5) {
            if rows_equal_text(x, y) {
                nh += 1;
            } else {
                break;
            }
        }
        let merged = super::fast_html::append_rows(&sa, &sb, nh).to_html();
        results[pi - 1].blocks[ai].content = merged;
        results[pi].blocks[bi].content = String::new();
        results[pi].blocks[bi].global_group_id = results[pi - 1].blocks[ai].global_group_id;
        let mut extra = Map::new();
        extra.insert("removed_repeated_header_rows".to_string(), json!(nh));
        log_change(log, "extra_table_join", pi, extra);
    }
    let _ = merge_table::cached_table_merger;
}

static RE_QUESTION_K: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\d+(?:\.[\da-z]+)+$").unwrap());
static RE_QUESTION_S: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:Please|Describe|Indicate|Specify)\b").unwrap());

fn question_key(row: &Soup) -> Option<String> {
    let cc = row.cells();
    if cc.len() != 2 {
        return None;
    }
    let k = cc[0].get_text(" ", true);
    let s = cc[1].get_text(" ", true);
    if !RE_QUESTION_K.is_match(&k).unwrap_or(false) {
        return None;
    }
    if s.chars().count() < 20 || !(s.contains('?') || RE_QUESTION_S.is_match(&s).unwrap_or(false)) {
        return None;
    }
    Some(k)
}

pub fn separate_questionnaire_tables(ctx: &Ctx, results: &mut [ResPage], log: &mut Vec<Value>) {
    for pi in 0..results.len() {
        for bi in 0..results[pi].blocks.len() {
            if results[pi].blocks[bi].label != "table"
                || results[pi].blocks[bi].content.is_empty()
            {
                continue;
            }
            let content = results[pi].blocks[bi].content.clone();
            let soup = ctx.readonly_soup(&content);
            let rows = soup.find_all_tr();
            if rows.is_empty() || question_key(&rows[0]).is_none() {
                continue;
            }
            let starts: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter(|(_, r)| question_key(r).is_some())
                .map(|(i, _)| i)
                .collect();
            let distinct: HashSet<String> = starts
                .iter()
                .filter_map(|&i| question_key(&rows[i]))
                .collect();
            if starts.len() < 2 || distinct.len() < 2 {
                continue;
            }
            let mut chunks: Vec<String> = Vec::new();
            let mut bounds: Vec<usize> = starts.clone();
            bounds.push(rows.len());
            for w in bounds.windows(2) {
                let a = w[0];
                let b_end = w[1];
                let mut chunk = String::from("<table>");
                for r in &rows[a..b_end] {
                    chunk.push_str(&r.to_html());
                }
                chunk.push_str("</table>");
                chunks.push(chunk);
            }
            let ntables = chunks.len();
            results[pi].blocks[bi].content = chunks.join("\n\n");
            let mut extra = Map::new();
            extra.insert("tables".to_string(), json!(ntables));
            log_change(log, "independent_questionnaire_tables", pi, extra);
        }
    }
}

fn continuation(a_label: &str, a_content: &str, b_label: &str, b_content: &str) -> bool {
    let x = py_trim(a_content);
    let y = py_trim(b_content);
    if x.is_empty()
        || y.is_empty()
        || !TEXT_LABELS.contains(&a_label)
        || !TEXT_LABELS.contains(&b_label)
    {
        return false;
    }
    if (a_label == "content" || b_label == "content") && a_label != b_label {
        return false;
    }
    if RE_LIST_START.is_match(y).unwrap_or(false) {
        return false;
    }
    if x.chars().count() < 15 || y.chars().count() < 2 {
        return false;
    }
    if x.ends_with([':', '：']) {
        return false;
    }
    // mode == "boundary"
    !RE_TERMINAL.is_match(x).unwrap_or(false)
        || y.starts_with(|c: char| matches!(c, 'a'..='z' | ',' | ';' | '，' | '；' | '）' | ')'))
}

static RE_HYPHEN_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-zA-Z]-$").unwrap());
static RE_LOWER_START: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z]").unwrap());
static RE_CJK_END: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\u{4e00}-\u{9fff}]$").unwrap());
static RE_CJK_PUNCT_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\u{4e00}-\u{9fff}，。；：！？]").unwrap());

pub fn join_text(x: &str, y: &str) -> String {
    let x = x.trim_end_matches(py_isspace);
    let y = y.trim_start_matches(py_isspace);
    if RE_HYPHEN_END.is_match(x).unwrap_or(false) && RE_LOWER_START.is_match(y).unwrap_or(false) {
        return format!("{}{}", &x[..x.len() - 1], y);
    }
    let sep = if RE_CJK_END.is_match(x).unwrap_or(false)
        || RE_CJK_PUNCT_START.is_match(y).unwrap_or(false)
    {
        ""
    } else {
        " "
    };
    format!("{x}{sep}{y}")
}

pub fn merge_text(results: &mut [ResPage], log: &mut Vec<Value>) {
    for pi in 0..results.len() {
        let height = results[pi].height() as f64;
        let width = results[pi].width() as f64;
        let visible: Vec<usize> = results[pi]
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| !SKIP.contains(&b.label.as_str()) && !py_trim(&b.content).is_empty())
            .map(|(i, _)| i)
            .collect();
        for w in visible.windows(2).rev() {
            let (ai, bi) = (w[0], w[1]);
            let a_bb = results[pi].blocks[ai].bbox;
            let b_bb = results[pi].blocks[bi].bbox;
            if (b_bb[1] as f64) < (a_bb[3] as f64) - height * 0.15
                && (b_bb[0] as f64) > (a_bb[0] as f64) + width * 0.2
            {
                let a_label = results[pi].blocks[ai].label.clone();
                let a_content = results[pi].blocks[ai].content.clone();
                let b_label = results[pi].blocks[bi].label.clone();
                let b_content = results[pi].blocks[bi].content.clone();
                if continuation(&a_label, &a_content, &b_label, &b_content) {
                    let joined = join_text(&a_content, &b_content);
                    results[pi].blocks[ai].content = joined;
                    results[pi].blocks[bi].content = String::new();
                    results[pi].blocks[bi].global_group_id =
                        results[pi].blocks[ai].global_group_id;
                    let mut extra = Map::new();
                    extra.insert("text".to_string(), json!(results[pi].blocks[ai].content));
                    log_change(log, "column_text_join", pi, extra);
                }
            }
        }
    }
    for pi in (1..results.len()).rev() {
        let vis = |page: &ResPage| -> Vec<usize> {
            page.blocks
                .iter()
                .enumerate()
                .filter(|(_, b)| !SKIP.contains(&b.label.as_str()) && !py_trim(&b.content).is_empty())
                .map(|(i, _)| i)
                .collect()
        };
        let aa = vis(&results[pi - 1]);
        let bb = vis(&results[pi]);
        if aa.is_empty() || bb.is_empty() {
            continue;
        }
        let (ai, bi) = (*aa.last().unwrap(), bb[0]);
        let a_label = results[pi - 1].blocks[ai].label.clone();
        let a_content = results[pi - 1].blocks[ai].content.clone();
        let b_label = results[pi].blocks[bi].label.clone();
        let b_content = results[pi].blocks[bi].content.clone();
        if continuation(&a_label, &a_content, &b_label, &b_content) {
            let left_tail: String = a_content.chars().skip(a_content.chars().count().saturating_sub(80)).collect();
            let right_head: String = b_content.chars().take(80).collect();
            let mut extra = Map::new();
            extra.insert("left_tail".to_string(), json!(left_tail));
            extra.insert("right_head".to_string(), json!(right_head));
            log_change(log, "text_join", pi, extra);
            let joined = join_text(&a_content, &b_content);
            results[pi - 1].blocks[ai].content = joined;
            results[pi].blocks[bi].content = String::new();
            results[pi].blocks[bi].global_group_id = results[pi - 1].blocks[ai].global_group_id;
        }
    }
}

pub fn estimate_height(content: &str, bbox: [i64; 4], width: f64) -> f64 {
    let h = (bbox[3] - bbox[1]).max(1) as f64;
    let w = (bbox[2] - bbox[0]).max(1) as f64;
    let text = py_trim(content);
    let units: f64 = text
        .chars()
        .filter(|&c| !py_isspace(c))
        .map(|c| if ('\u{4e00}'..='\u{9fff}').contains(&c) { 1.0 } else { 0.5 })
        .sum();
    let explicit = text.matches('\n').count() as f64 + 1.0;
    let lines = explicit.max((1.0f64).max(h * units / w).sqrt().round_ties_even());
    (h / lines) / width * 1000.0
}

static RE_HK_CHAPTER_CN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^第[一二三四五六七八九十百零〇\d]+[章节篇部卷]").unwrap());
static RE_HK_CHAPTER_EN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:CHAPTER|SECTION|PART)\s+[\dIVX]+").unwrap());
static RE_HK_CN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[一二三四五六七八九十百]+[、.．]").unwrap());
static RE_HK_CN_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\([一二三四五六七八九十百]+\)").unwrap());
static RE_HK_NUM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\d+(?:\.\d+)*)(?:[.、]\s*|\s+|(?=[\u{4e00}-\u{9fff}]))").unwrap());
static RE_HK_NUM_PAREN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\(\d+\)").unwrap());
static RE_HK_ROMAN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[IVX]+[.)]\s").unwrap());
static RE_HK_LETTER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Z][.)]\s").unwrap());
static RE_HASH_PREFIX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^#+\s*").unwrap());

pub fn heading_kind(text: &str) -> (String, i64) {
    let mut s = nfkc(text);
    s = py_trim(&s).to_string();
    s = RE_HASH_PREFIX.replace(&s, "").into_owned();
    let is_match = |re: &Regex| re.is_match(&s).unwrap_or(false);
    if is_match(&RE_HK_CHAPTER_CN) || is_match(&RE_HK_CHAPTER_EN) {
        return ("chapter".into(), 1);
    }
    if is_match(&RE_HK_CN) {
        return ("cn".into(), 1);
    }
    if is_match(&RE_HK_CN_PAREN) {
        return ("cn_paren".into(), 1);
    }
    if let Ok(Some(caps)) = RE_HK_NUM.captures(&s) {
        let first = caps.get(1).unwrap().as_str();
        if first.split('.').next().map(|x| x.len()).unwrap_or(9) < 3 {
            let mut ns: Vec<&str> = first.split('.').collect();
            while ns.len() > 1 && *ns.last().unwrap() == "0" {
                ns.pop();
            }
            return ("num".into(), ns.len() as i64);
        }
    }
    if is_match(&RE_HK_NUM_PAREN) {
        return ("num_paren".into(), 1);
    }
    if is_match(&RE_HK_ROMAN) {
        return ("roman".into(), 1);
    }
    if is_match(&RE_HK_LETTER) {
        return ("letter".into(), 1);
    }
    if major_set().contains(&compact(s.trim_end_matches([':', '：']))) {
        return ("major".into(), 1);
    }
    let letters: String = s.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    let is_upper = !letters.is_empty() && letters.chars().all(|c| c.is_ascii_uppercase());
    if letters.chars().count() >= 5 && is_upper && s.chars().count() < 130 {
        return ("caps".into(), 1);
    }
    ("unknown".into(), 0)
}

fn entry_visible(results: &[ResPage], skip_recovered: bool) -> Vec<Vec<usize>> {
    results
        .iter()
        .map(|p| {
            p.blocks
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    !skip_recovered
                        || !b.extra.contains_key("_recovered_heading")
                })
                .map(|(i, _)| i)
                .collect()
        })
        .collect()
}

pub fn relevel(results: &mut [ResPage], log: &mut Vec<Value>, mode: &str, skip_recovered: bool) {
    let view = entry_visible(results, skip_recovered);
    let mut entries: Vec<(usize, usize, (String, i64), f64)> = Vec::new();
    for (pi, bis) in view.iter().enumerate() {
        for &bi in bis {
            let b = &results[pi].blocks[bi];
            if b.label == "paragraph_title" {
                let kind = heading_kind(&b.content);
                let h = estimate_height(&b.content, b.bbox, results[pi].width() as f64);
                entries.push((pi, bi, kind, h));
            }
        }
    }
    let mut kinds: HashMap<String, i64> = HashMap::new();
    for e in &entries {
        *kinds.entry(e.2 .0.clone()).or_insert(0) += 1;
    }
    let title_compacts: HashSet<String> = entries
        .iter()
        .map(|e| compact(&results[e.0].blocks[e.1].content))
        .collect();
    let academic = title_compacts.iter().any(|t| {
        matches!(
            t.as_str(),
            "methods" | "methodology" | "materialandmethods" | "materialsandmethods"
                | "experimentalprocedures"
        )
    }) && title_compacts.iter().filter(|t| major_set().contains(*t)).count() >= 4;
    let has_chapter = kinds.get("chapter").copied().unwrap_or(0) > 1;
    let has_cn = kinds.get("cn").copied().unwrap_or(0) > 2;
    let cbase: i64 = 2 + has_chapter as i64;
    let nbase: i64 = if has_cn { cbase + 1 } else { 2 + has_chapter as i64 };
    let mut heights_sorted: Vec<f64> = entries.iter().map(|e| e.3).collect();
    heights_sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let mut centers: Vec<f64> = Vec::new();
    for h in heights_sorted {
        if centers.is_empty() || (centers[centers.len() - 1] - h) / centers[centers.len() - 1] > 0.16 {
            centers.push(h);
        }
    }
    let mut anchors: Vec<(f64, i64)> = Vec::new();
    let mut post_levels: Vec<Option<i64>> = vec![None; entries.len()];
    for (idx, e) in entries.iter().enumerate() {
        let (kind, depth) = (&e.2 .0, e.2 .1);
        let mut level: Option<i64> = None;
        match kind.as_str() {
            "chapter" => level = Some(2),
            "cn" => level = Some(cbase),
            "cn_paren" => level = Some(cbase + 1),
            "num" => level = Some(nbase + depth - 1),
            "num_paren" => level = Some(nbase + 1),
            "roman" => level = Some(2 + has_chapter as i64),
            "letter" => level = Some(3),
            "major" | "caps" => level = Some(2),
            _ => {}
        }
        if let Some(l) = level {
            anchors.push((e.3, l));
        }
        post_levels[idx] = level;
    }
    // unknown 子集的中位高度（academic 模式）。
    for (idx, e) in entries.iter().enumerate() {
        let (pi, bi) = (e.0, e.1);
        let kind = e.2 .0.clone();
        let height = e.3;
        let old = results[pi].blocks[bi].title_level.unwrap_or(1) + 1;
        let mut level = post_levels[idx];
        if mode == "hybrid" {
            if kind == "unknown" {
                if academic {
                    let peers: Vec<f64> = entries
                        .iter()
                        .filter(|x| x.2 .0 == "unknown")
                        .map(|x| x.3)
                        .collect();
                    let med = if peers.is_empty() {
                        height
                    } else {
                        median_or(&peers, height)
                    };
                    level = Some(if height < med * 0.77 { 4 } else { 3 });
                } else {
                    level = Some(old);
                }
            } else if (kind == "major" || kind == "caps") && !academic {
                level = Some(old);
            } else if kind == "num_paren"
                && has_cn
                && kinds.get("cn_paren").copied().unwrap_or(0) > 2
            {
                level = Some(nbase + 1);
            }
        }
        let level_v: i64 = match level {
            Some(l) => l,
            None => {
                if mode == "semantic"
                    && kinds.get("major").copied().unwrap_or(0)
                        + kinds.get("caps").copied().unwrap_or(0)
                        >= 3
                {
                    3
                } else if !anchors.is_empty() {
                    let mut close: Vec<(f64, i64)> = anchors.clone();
                    close.sort_by(|a, b| {
                        let ka = (height.max(0.01) / a.0.max(0.01)).ln().abs();
                        let kb = (height.max(0.01) / b.0.max(0.01)).ln().abs();
                        ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    close.truncate(5);
                    let med_levels: Vec<f64> = close.iter().map(|x| x.1 as f64).collect();
                    let mut lv = median_or(&med_levels, 0.0).round_ties_even() as i64;
                    let med_h: Vec<f64> = close.iter().map(|x| x.0).collect();
                    if height < median_or(&med_h, 0.0) * 0.84 {
                        lv += 1;
                    }
                    lv
                } else {
                    let rank = if centers.is_empty() {
                        0
                    } else {
                        centers
                            .iter()
                            .enumerate()
                            .min_by(|a, b| {
                                (a.1 - height)
                                    .abs()
                                    .partial_cmp(&(b.1 - height).abs())
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .map(|(i, _)| i as i64)
                            .unwrap_or(0)
                    };
                    (rank + 2).min(4)
                }
            }
        };
        let level_v = level_v.clamp(2, 6);
        let content = results[pi].blocks[bi].content.clone();
        let checkbox_only = !content.is_empty()
            && content.chars().all(|c| {
                c.is_whitespace()
                    || matches!(c, '✓' | '✔' | '□' | '☐' | '☑' | '√')
                    || "是否适用不适用".contains(c)
            });
        let digits_only = {
            let t = py_trim(&content);
            !t.is_empty()
                && t.chars().count() <= 4
                && t.chars().all(|c| c.is_ascii_digit())
        };
        if checkbox_only || digits_only {
            results[pi].blocks[bi].label = "text".to_string();
            let mut extra = Map::new();
            extra.insert("text".to_string(), json!(content));
            log_change(log, "demote_non_heading", pi, extra);
            continue;
        }
        results[pi].blocks[bi].title_level = Some(level_v - 1);
        if old != level_v {
            let mut extra = Map::new();
            extra.insert("text".to_string(), json!(content));
            extra.insert("old".to_string(), json!(old));
            extra.insert("new".to_string(), json!(level_v));
            log_change(log, "heading_level", pi, extra);
        }
    }
}

static RE_TOC_LINE_PP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(.*?)\s*(?:\.{2,}|…+|·{2,})\s*([\divxlc]+)\s*$").unwrap()
});
static RE_TOC_KEY_CLEAN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w\u{4e00}-\u{9fff}]").unwrap());
static RE_TOC_KEY_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(?:\d+(?:\.\d+)*[.、]?\s+|[一二三四五六七八九十]+[、.])").unwrap()
});
static RE_CAPTION_PP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:Figure|Fig\.|Table|图|表)\s*[\d一二三四五六七八九十]+[\s.\-:：]").unwrap()
});
static RE_COVER_BAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)copyright|all rights|\bversion\b").unwrap());

fn title_key(s: &str) -> String {
    let mut s = RE_HASH_PREFIX.replace(s, "").into_owned();
    s = RE_TOC_KEY_PREFIX.replace(&s, "").into_owned();
    RE_TOC_KEY_CLEAN.replace_all(&nfkc(&s), "").to_lowercase()
}

pub fn toc_relevel(results: &mut [ResPage], log: &mut Vec<Value>, skip_recovered: bool) {
    let limit = (results.len() / 5).max(10).min(40);
    let mut toc: Vec<(String, (String, i64))> = Vec::new();
    for p in results.iter().take(limit) {
        for b in &p.blocks {
            if b.label != "content" {
                continue;
            }
            for line in b.content.lines() {
                if let Ok(Some(caps)) = RE_TOC_LINE_PP.captures(line) {
                    let t1 = caps.get(1).unwrap().as_str();
                    if t1.chars().count() > 2 {
                        toc.push((py_trim(t1).to_string(), heading_kind(t1)));
                    }
                }
            }
        }
    }
    let mut bykey: HashMap<String, (String, (String, i64))> = HashMap::new();
    for (s, k) in &toc {
        bykey.insert(title_key(s), (s.clone(), k.clone()));
    }
    if bykey.len() < 12 {
        return;
    }
    let view = entry_visible(results, skip_recovered);
    // 首个 doc_title 恢复。
    let has_primary = view[0]
        .iter()
        .any(|&bi| results[0].blocks[bi].label == "doc_title");
    if !has_primary {
        let mut best: Option<(usize, f64)> = None;
        for &bi in &view[0] {
            let b = &results[0].blocks[bi];
            let trimmed = py_trim(&b.content);
            let tlen = trimmed.chars().count();
            if (b.label == "text" || b.label == "paragraph_title")
                && (8..=180).contains(&tlen)
                && !RE_COVER_BAD.is_match(&b.content).unwrap_or(false)
            {
                let h = estimate_height(&b.content, b.bbox, results[0].width() as f64);
                if best.map(|(_, bh)| h > bh).unwrap_or(true) {
                    best = Some((bi, h));
                }
            }
        }
        if let Some((bi, h)) = best {
            if h > 23.0 {
                results[0].blocks[bi].label = "doc_title".to_string();
                results[0].blocks[bi].title_level = Some(0);
                let mut extra = Map::new();
                extra.insert("text".to_string(), json!(results[0].blocks[bi].content));
                log_change(log, "cover_title_recovered", 0, extra);
            }
        }
    }
    let chapter = toc.iter().any(|(_, k)| k.0 == "chapter");
    let cn_flag = toc.iter().any(|(_, k)| k.0 == "cn");
    let toc_level = |kind: &(String, i64)| -> Option<i64> {
        match kind.0.as_str() {
            "chapter" => Some(2),
            "cn" => Some(if chapter { 3 } else { 2 }),
            "cn_paren" => Some(if chapter { 4 } else { 3 }),
            "num" => Some(1 + kind.1 + (chapter || cn_flag) as i64),
            _ => None,
        }
    };
    let mut anchors: Vec<(f64, i64)> = Vec::new();
    let mut matches: Vec<(usize, usize, Option<i64>, f64)> = Vec::new();
    for (pi, bis) in view.iter().enumerate() {
        for &bi in bis {
            let b = &results[pi].blocks[bi];
            if !matches!(b.label.as_str(), "paragraph_title" | "doc_title" | "text") {
                continue;
            }
            let key = title_key(&b.content);
            let Some((_, kind)) = bykey.get(&key) else {
                continue;
            };
            if b.content.chars().count() > 200 {
                continue;
            }
            let level = toc_level(kind);
            let h = estimate_height(&b.content, b.bbox, results[pi].width() as f64);
            matches.push((pi, bi, level, h));
            if let Some(l) = level {
                anchors.push((h, l));
            }
        }
    }
    if matches.len() < 8 || anchors.len() < 2 {
        return;
    }
    let plain_anchor_count = matches
        .iter()
        .filter(|(pi, bi, level, _)| {
            level.is_some()
                && heading_kind(&results[*pi].blocks[*bi].content).0 == "unknown"
        })
        .count();
    if chapter || cn_flag || (plain_anchor_count as f64) < anchors.len() as f64 * 0.7 {
        return;
    }
    let top = anchors.iter().map(|x| x.1).min().unwrap();
    let top_heights: Vec<f64> = anchors.iter().filter(|x| x.1 == top).map(|x| x.0).collect();
    let top_height = median_or(&top_heights, 0.0);
    for (pi, bi, level_opt, height) in &matches {
        let (pi, bi) = (*pi, *bi);
        let b_label = results[pi].blocks[bi].label.clone();
        let old = results[pi].blocks[bi]
            .title_level
            .unwrap_or(if b_label == "doc_title" { 0 } else { 1 })
            + 1;
        let level = match level_opt {
            Some(l) => *l,
            None => {
                if chapter || cn_flag {
                    continue;
                }
                top + ((height.max(0.01) / top_height).ln() / (0.76f64).ln()).round_ties_even()
                    as i64
            }
        };
        let level = level.clamp(2, 6);
        results[pi].blocks[bi].label = "paragraph_title".to_string();
        results[pi].blocks[bi].title_level = Some(level - 1);
        if old != level {
            let mut extra = Map::new();
            extra.insert("text".to_string(), json!(results[pi].blocks[bi].content));
            extra.insert("old".to_string(), json!(old));
            extra.insert("new".to_string(), json!(level));
            log_change(log, "toc_heading_level", pi, extra);
        }
    }
    let matched_keys: HashSet<String> = matches
        .iter()
        .map(|(pi, bi, _, _)| title_key(&results[*pi].blocks[*bi].content))
        .collect();
    for (pi, bis) in view.iter().enumerate() {
        for &bi in bis {
            let b = &results[pi].blocks[bi];
            if b.label == "paragraph_title"
                && !matched_keys.contains(&title_key(&b.content))
                && RE_CAPTION_PP.is_match(&b.content).unwrap_or(false)
            {
                let text = b.content.clone();
                results[pi].blocks[bi].label = "figure_title".to_string();
                let mut extra = Map::new();
                extra.insert("text".to_string(), json!(text));
                log_change(log, "caption_demoted", pi, extra);
            }
        }
    }
}

static RE_SIG_CN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^第[一二三四五六七八九十百零〇\d]+([篇部卷章节])").unwrap());
static RE_SIG_EN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(PART|CHAPTER|SECTION)\s+[\dIVX]+").unwrap());
static RE_SIG_NUM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\d+(?:[.\-]\d+)+)[.、]?\s+").unwrap());
static RE_SIG_CN_BARE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[一二三四五六七八九十]+\s+\S").unwrap());
static RE_SIG_BRACKET: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\[\d+\]\s*\S").unwrap());

pub fn signature(text: &str) -> (String, i64) {
    let s = py_trim(&nfkc(text)).to_string();
    if let Ok(Some(caps)) = RE_SIG_CN.captures(&s) {
        return (format!("cn_{}", caps.get(1).unwrap().as_str()), 1);
    }
    if let Ok(Some(caps)) = RE_SIG_EN.captures(&s) {
        return (
            format!("en_{}", caps.get(1).unwrap().as_str().to_lowercase()),
            1,
        );
    }
    if let Ok(Some(caps)) = RE_SIG_NUM.captures(&s) {
        let mut parts: Vec<&str> = caps.get(1).unwrap().as_str().split(['.', '-']).collect();
        while parts.len() > 1 && *parts.last().unwrap() == "0" {
            parts.pop();
        }
        return ("num".into(), parts.len() as i64);
    }
    let (kind, depth) = heading_kind(&s);
    if kind == "unknown" && RE_SIG_CN_BARE.is_match(&s).unwrap_or(false) {
        return ("cn".into(), 1);
    }
    if kind == "unknown" && RE_SIG_BRACKET.is_match(&s).unwrap_or(false) {
        return ("num_paren".into(), 1);
    }
    (kind, depth)
}

pub fn structural_headings(results: &mut [ResPage], log: &mut Vec<Value>, skip_recovered: bool) {
    let view = entry_visible(results, skip_recovered);
    let mut entries: Vec<(usize, usize, (String, i64), f64)> = Vec::new();
    for (pi, bis) in view.iter().enumerate() {
        for &bi in bis {
            let b = &results[pi].blocks[bi];
            if b.label == "doc_title" || b.label == "paragraph_title" {
                let sig = signature(&b.content);
                let h = estimate_height(&b.content, b.bbox, results[pi].width() as f64);
                entries.push((pi, bi, sig, h));
            }
        }
    }
    let mut counts: HashMap<String, i64> = HashMap::new();
    for e in &entries {
        *counts.entry(e.2 .0.clone()).or_insert(0) += 1;
    }
    let chinese: Vec<String> = ["cn_篇", "cn_部", "cn_卷", "cn_章", "cn_节"]
        .iter()
        .filter(|k| counts.get(**k).copied().unwrap_or(0) >= 2)
        .map(|s| s.to_string())
        .collect();
    let english: Vec<String> = ["en_part", "en_chapter", "en_section"]
        .iter()
        .filter(|k| counts.get(**k).copied().unwrap_or(0) >= 2)
        .map(|s| s.to_string())
        .collect();
    let chapter_kind_list = if chinese.is_empty() { english } else { chinese };
    let mut chapter_levels: HashMap<String, i64> = HashMap::new();
    for (i, k) in chapter_kind_list.iter().enumerate() {
        chapter_levels.insert(k.clone(), 2 + i as i64);
    }
    let has_chapter = !chapter_levels.is_empty();
    let base: i64 = 2 + chapter_levels.len() as i64;
    let has_cn = counts.get("cn").copied().unwrap_or(0) >= 3;
    let numbase: i64 = base + has_cn as i64;
    let level_for = |k: &str, d: i64| -> Option<i64> {
        if let Some(&l) = chapter_levels.get(k) {
            return Some(l);
        }
        let cnt = counts.get(k).copied().unwrap_or(0);
        match k {
            "cn" if has_cn => Some(base),
            "cn_paren" if cnt >= 3 => Some(base + 1),
            "num" if cnt >= 3 => Some(numbase + d - 1),
            "num_paren" if cnt >= 3 => Some(numbase + 1),
            "roman" if cnt >= 3 => Some(base),
            _ => None,
        }
    };
    let constrained = entries
        .iter()
        .filter(|e| level_for(&e.2 .0, e.2 .1).is_some())
        .count()
        >= 6;
    if !constrained {
        return;
    }
    let mut anchors: Vec<(f64, i64)> = Vec::new();
    for e in &entries {
        if let Some(level) = level_for(&e.2 .0, e.2 .1) {
            let (pi, bi) = (e.0, e.1);
            let old = if results[pi].blocks[bi].label == "doc_title" {
                1
            } else {
                results[pi].blocks[bi].title_level.unwrap_or(1) + 1
            };
            results[pi].blocks[bi].label = "paragraph_title".to_string();
            results[pi].blocks[bi].title_level = Some((level - 1).min(5));
            anchors.push((e.3, level));
            if old != level {
                let mut extra = Map::new();
                extra.insert("text".to_string(), json!(results[pi].blocks[bi].content));
                extra.insert("old".to_string(), json!(old));
                extra.insert("new".to_string(), json!(level));
                log_change(log, "numbering_hierarchy", pi, extra);
            }
        }
    }
    let median_h = median_or(
        &anchors.iter().map(|a| a.0).collect::<Vec<_>>(),
        0.0,
    );
    for (pi, bis) in view.iter().enumerate() {
        for &bi in bis {
            let b = &results[pi].blocks[bi];
            if b.label != "text" {
                continue;
            }
            let trimmed_len = py_trim(&b.content).chars().count();
            if !(3..=90).contains(&trimmed_len) {
                continue;
            }
            let (k, d) = signature(&b.content);
            let Some(level) = level_for(&k, d) else {
                continue;
            };
            if !chapter_levels.contains_key(&k)
                || RE_TERMINAL.is_match(&b.content).unwrap_or(false)
            {
                continue;
            }
            let h = estimate_height(&b.content, b.bbox, results[pi].width() as f64);
            if h < median_h * 0.85 {
                continue;
            }
            results[pi].blocks[bi].label = "paragraph_title".to_string();
            results[pi].blocks[bi].title_level = Some(level - 1);
            let mut extra = Map::new();
            extra.insert("text".to_string(), json!(results[pi].blocks[bi].content));
            extra.insert("new".to_string(), json!(level));
            log_change(log, "chapter_heading_recovered", pi, extra);
        }
    }
    let _ = has_chapter;
}

static RE_CLEAN_MARKUP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\$\s*\\(?:underline|textbf|textit|mathrm|textrm|text)\s*\{([^{}]+)\}\s*\$")
        .unwrap()
});

pub fn clean_heading_markup(results: &mut [ResPage], log: &mut Vec<Value>) {
    for pi in 0..results.len() {
        for bi in 0..results[pi].blocks.len() {
            if !matches!(
                results[pi].blocks[bi].label.as_str(),
                "doc_title" | "paragraph_title"
            ) {
                continue;
            }
            let old = results[pi].blocks[bi].content.clone();
            let new = RE_CLEAN_MARKUP.replace_all(&old, "$1").into_owned();
            if new != old {
                results[pi].blocks[bi].content = new;
                log_change(log, "heading_format_normalized", pi, Map::new());
            }
        }
    }
}

pub fn export_records(
    results: &[ResPage],
    original: &HashMap<(usize, [i64; 4]), Value>,
) -> Vec<MlRecord> {
    let mut records = Vec::new();
    for (pi, p) in results.iter().enumerate() {
        for (bi, b) in p.blocks.iter().enumerate() {
            if !matches!(
                b.label.as_str(),
                "doc_title" | "paragraph_title" | "text" | "header" | "aside_text"
                    | "figure_title" | "content" | "footer"
            ) || py_trim(&b.content).is_empty()
            {
                continue;
            }
            let source = original.get(&(pi, b.bbox));
            let level = if b.label == "doc_title" {
                1
            } else if b.label == "paragraph_title" {
                b.title_level.unwrap_or(1) + 1
            } else {
                0
            };
            // 官方记录 box 为像素坐标；引擎块坐标已归一化到 0..1000，此处转回像素，
            // 使特征提取中的 box/width 与官方一致（误用千分比值会整体错位）。
            let (pw, ph) = (p.width() as f64, p.height() as f64);
            let px_bbox = [
                py_round(b.bbox[0] as f64 * pw / 1000.0),
                py_round(b.bbox[1] as f64 * ph / 1000.0),
                py_round(b.bbox[2] as f64 * pw / 1000.0),
                py_round(b.bbox[3] as f64 * ph / 1000.0),
            ];
            records.push(MlRecord {
                page: pi + 1,
                index: bi,
                label: b.label.clone(),
                level,
                text: b.content.clone(),
                original_label: source
                    .and_then(|s| s.get("block_label"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                original_text: source
                    .and_then(|s| s.get("block_content"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                bbox: px_bbox,
                width: pw,
                height: ph,
                visual: b
                    .extra
                    .get("_visual_font")
                    .cloned()
                    .unwrap_or_else(|| json!({})),
                estimated_font: recover_headings::block_font(
                    &b.content,
                    [
                        px_bbox[0] as i64,
                        px_bbox[1] as i64,
                        px_bbox[2] as i64,
                        px_bbox[3] as i64,
                    ],
                    pw,
                ),
                family: recover_headings::family(&b.content),
                toc_hint: b
                    .extra
                    .get("_toc_level_hint")
                    .and_then(|v| v.as_i64()),
            });
        }
    }
    records
}

static RE_TABLE_LB: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\n(?=\s|\d|[A-Z\u{4e00}-\u{9fff}]|$)").unwrap());

/// process_in_memory：返回 (prepared, final, log)。
pub fn process_in_memory(
    ctx: &Ctx,
    _name: &str,
    pages: &mut [Value],
    visual_features: &Value,
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let mut log: Vec<Value> = Vec::new();
    // visual_map 在字典预处理之前计算（与 python 一致）。
    let mut visual: HashMap<(usize, [i64; 4]), Value> = HashMap::new();
    if let Some(features) = visual_features.get("features").and_then(|v| v.as_object()) {
        for (pi, p) in pages.iter().enumerate() {
            for (bi, b) in dblocks(p).iter().enumerate() {
                if let Some(f) = features.get(&format!("{pi}:{bi}")) {
                    if !f.is_null() {
                        visual.insert((pi, super::block::bbox_to_i64(
                            b.get("block_bbox").and_then(|v| v.as_array()).map(|a| a.clone()).unwrap_or_default().as_slice(),
                        )), f.clone());
                    }
                }
            }
        }
    }
    narrative::apply(ctx, pages, &mut log);
    recover_prose_tables(ctx, pages, &mut log);
    recover_glossary_tables(pages, &mut log);
    repair_table_columns(ctx, pages, &mut log);
    for pi in 0..pages.len() {
        let mut blocks = dblocks(&pages[pi]);
        let mut changed = false;
        for b in blocks.iter_mut() {
            if dlabel(b) == "table" {
                let old = dcontent(b);
                let new = RE_TABLE_LB.replace_all(&old, " ").into_owned();
                if new != old {
                    if let Some(obj) = b.as_object_mut() {
                        obj.insert("block_content".to_string(), json!(new));
                    }
                    changed = true;
                }
            }
        }
        if changed {
            set_dblocks(&mut pages[pi], blocks);
            log_change(&mut log, "table_linebreak_normalized", pi, Map::new());
        }
    }
    // prepared：{width,height,model_settings,parsing_res_list} 深拷贝。
    let prepared: Vec<Value> = pages
        .iter()
        .map(|p| {
            let mut obj = Map::new();
            for key in ["width", "height", "model_settings", "parsing_res_list"] {
                if let Some(v) = p.get(key) {
                    obj.insert(key.to_string(), v.clone());
                }
            }
            Value::Object(obj)
        })
        .collect();
    let mut original_blocks: HashMap<(usize, [i64; 4]), Value> = HashMap::new();
    for (pi, p) in pages.iter().enumerate() {
        for b in dblocks(p) {
            let bb = super::block::bbox_to_i64(
                b.get("block_bbox").and_then(|v| v.as_array()).map(|a| a.clone()).unwrap_or_default().as_slice(),
            );
            original_blocks.insert((pi, bb), b);
        }
    }
    let mut results = super::basic::basic_restructure_pages(ctx, pages);
    narrative::attach(&mut results, &original_blocks);
    recover_headings::attach_visual_map(&mut results, &visual);
    extra_merge_tables(ctx, &mut results, &mut log);
    separate_questionnaire_tables(ctx, &mut results, &mut log);
    let recovered = recover_headings::recover(&mut results, &mut log);
    merge_text(&mut results, &mut log);
    relevel(&mut results, &mut log, "hybrid", true);
    toc_relevel(&mut results, &mut log, true);
    structural_headings(&mut results, &mut log, true);
    recover_headings::assign_levels(&mut results, &recovered, &mut log);
    recover_headings::refine_hierarchy(&mut results, &mut log);
    recover_headings::apply_toc_levels(&mut results, &mut log);
    clean_heading_markup(&mut results, &mut log);
    recover_headings::finalize_headings(&mut results, &mut log);
    let records = export_records(&results, &original_blocks);
    super::heading_ml::apply(ctx, &mut results, &mut log, _name, records);
    narrative::finalize(&mut results, &mut log);
    let final_pages: Vec<Value> = results
        .iter()
        .map(|page| {
            let mut obj = Map::new();
            for key in ["width", "height", "model_settings"] {
                if let Some(v) = page.fields.get(key) {
                    obj.insert(key.to_string(), v.clone());
                }
            }
            obj.insert(
                "parsing_res_list".to_string(),
                Value::Array(page.blocks.iter().map(block_to_dict).collect()),
            );
            Value::Object(obj)
        })
        .collect();
    (prepared, final_pages, log)
}

