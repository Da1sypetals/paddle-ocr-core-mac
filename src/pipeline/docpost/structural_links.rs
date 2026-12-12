use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::Value;

use super::table_graph::{cells_of, Frag};
use super::toc_anchors::sequence_ratio;

static RE_CLEAN_CMD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\(?:text|mathrm|mathbf|textbf|overline|underline)").unwrap());
static RE_CLEAN_CHARS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\s${}_^\\()\[\]{}+*·•，,:：；;]+").unwrap());
static RE_NUM_CELL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\s\d.,%()（）/\-]+$").unwrap());
static RE_SERIAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?<![\d.])(\d{2,5})\.0(?=\D|$)").unwrap());
static RE_HEADER_WORD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:name|address|telephone|description|code|date|number|item|category|amount|balance|total|price|quantity|unit|type|field|format|component|document)\b|名称|项目|类别|期末|期初|发生额|金额|数量|单价|科目|编码|日期|说明|描述")
        .unwrap()
});
static RE_MULTILINGUAL_CONT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:continued\s*(?:\.*\)?$|on\s+(?:the\s+)?next\s+page)|cont[’']?d|续表|續表|下[页頁](?:[续續]|[继繼][续續])|接下[页頁]|下接|次ページに続|続き|\(続\)|계속|Продолжение|Fortsetzung|suite\s+(?:à|a|de|sur|du)|contin[uú]a\s+(?:en|na)|continua\s+a)")
        .unwrap()
});
static RE_SUBSECTION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*[（(][a-z0-9一二三四五六七八九十]+[）)]").unwrap());
static RE_FULL_INT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*\d{1,5}\s*$").unwrap());
static RE_MARGIN_CODE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Z]{1,4}\s*\d+(?:\.\d+){1,3}[a-z]?$").unwrap());
static RE_PAGE_MARKER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[A-Z]{1,3}[-–—]\d{1,4}|.{0,45}\bpage\s+\d{1,4}").unwrap()
});
static RE_CODEKEY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Z]{1,4}\d{1,4}[/\-]\d+").unwrap());
static RE_DIGITS_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+").unwrap());

pub fn clean(s: &str) -> String {
    let s = RE_CLEAN_CMD.replace_all(s, "");
    RE_CLEAN_CHARS.replace_all(&s, "").to_lowercase()
}

pub fn sim(a: &str, b: &str) -> f64 {
    let (ca, cb) = (clean(a), clean(b));
    if ca == cb {
        1.0
    } else {
        sequence_ratio(&ca, &cb)
    }
}

pub fn header_match(a: &[String], b: &[String]) -> f64 {
    let aa: Vec<&String> = a.iter().filter(|s| !clean(s).is_empty()).collect();
    let bb: Vec<&String> = b.iter().filter(|s| !clean(s).is_empty()).collect();
    if aa.len().min(bb.len()) < 2 {
        return 0.0;
    }
    let (n, m) = (aa.len(), bb.len());
    let mut dp = vec![vec![0.0f64; m + 1]; n + 1];
    for i in 0..n {
        for j in 0..m {
            let s = sim(aa[i], bb[j]);
            dp[i + 1][j + 1] = dp[i][j + 1]
                .max(dp[i + 1][j])
                .max(dp[i][j] + if s > 0.72 { s } else { 0.0 });
        }
    }
    dp[n][m] / (n.min(m) as f64)
}

pub fn is_header(row: &[String]) -> bool {
    let ss: Vec<&String> = row.iter().filter(|s| !s.trim().is_empty()).collect();
    if ss.len() < 2 || ss.iter().map(|s| s.chars().count()).max().unwrap_or(0) > 140 {
        return false;
    }
    let letters = ss
        .iter()
        .filter(|s| s.chars().filter(|c| c.is_alphabetic()).count() > 1)
        .count();
    let numeric = ss
        .iter()
        .filter(|s| RE_NUM_CELL.is_match(s).unwrap_or(false))
        .count();
    letters >= 2 && (numeric as f64) / (ss.len() as f64) < 0.4
}

pub fn serial_range(rows: &[Vec<String>]) -> Option<(i64, i64)> {
    let mut vv: Vec<i64> = Vec::new();
    for row in rows {
        for s in row {
            for caps in RE_SERIAL.captures_iter(s).flatten() {
                if let Ok(v) = caps.get(1).unwrap().as_str().parse() {
                    vv.push(v);
                }
            }
        }
    }
    if vv.len() < 12 {
        return None;
    }
    let steps: Vec<i64> = vv.windows(2).map(|w| w[1] - w[0]).collect();
    if (steps.iter().filter(|&&x| (1..=5).contains(&x)).count() as f64)
        < steps.len() as f64 * 0.75
    {
        return None;
    }
    Some((vv[0], vv[vv.len() - 1]))
}

pub fn label_header(row: &[String]) -> bool {
    row.iter()
        .filter(|s| RE_HEADER_WORD.is_match(s).unwrap_or(false))
        .count()
        >= 2
        && row.iter().map(|s| s.chars().count()).max().unwrap_or(0) < 120
}

pub fn header_change(a: &Frag, b: &Frag) -> bool {
    let ra = &a.tab.rows;
    let rb = &b.tab.rows;
    if ra.is_empty() || rb.is_empty() || ra[0].len() != rb[0].len() || ra[0].len() < 2 {
        return false;
    }
    if !label_header(&ra[0]) || !label_header(&rb[0]) {
        return false;
    }
    let ss: Vec<f64> = ra[0].iter().zip(rb[0].iter()).map(|(x, y)| sim(x, y)).collect();
    let mean = ss.iter().sum::<f64>() / ss.len() as f64;
    mean < 0.5
        || (ss.len() == 2
            && ss.iter().copied().reduce(f64::min).unwrap_or(0.0) < 0.45
            && ss.iter().copied().reduce(f64::max).unwrap_or(0.0) < 0.75)
}

pub fn titled_number_reset(a: &Frag, b: &Frag) -> bool {
    let ra = &a.tab.rows;
    let rb = &b.tab.rows;
    if ra.len().min(rb.len()) < 5 || ra[0].len() != 1 || rb[0].len() != 1 {
        return false;
    }
    let sa = clean(&ra[0][0]);
    let sb = clean(&rb[0][0]);
    if sa.is_empty() || sb.is_empty() || sa.contains(&sb) || sb.contains(&sa) || sim(&sa, &sb) > 0.55 {
        return false;
    }
    if header_match(&ra[1], &rb[1]) < 0.9 || !is_header(&ra[1]) {
        return false;
    }
    fn sequence(rows: &[Vec<String>]) -> Vec<i64> {
        let vv: Vec<i64> = rows
            .iter()
            .skip(2)
            .filter(|r| !r.is_empty() && RE_FULL_INT.is_match(&r[0]).unwrap_or(false))
            .filter_map(|r| r[0].trim().parse().ok())
            .collect();
        if vv.len() >= 3
            && vv.windows(2).filter(|w| w[1] > w[0]).count() as f64
                >= 0.9 * (vv.len() - 1) as f64
        {
            vv
        } else {
            Vec::new()
        }
    }
    let va = sequence(ra);
    let vb = sequence(rb);
    !va.is_empty() && !vb.is_empty() && vb[0] <= 2 && vb[0] < va[va.len() - 1]
}

fn block_content(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}
fn block_label(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
fn block_bbox(b: &Value) -> [f64; 4] {
    match b.get("block_bbox").and_then(|v| v.as_array()) {
        Some(a) => [0, 1, 2, 3].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0)),
        None => [0.0; 4],
    }
}

pub fn context_blocks<'a>(f: &'a Frag, side: &str) -> Vec<&'a Value> {
    let (all, body): (&Vec<Value>, &Vec<Value>) = if side == "before" {
        (&f.before, &f.body_before)
    } else {
        (&f.after, &f.body_after)
    };
    all.iter()
        .filter(|q| {
            body.iter().any(|b| std::ptr::eq(b, *q))
                || RE_MULTILINGUAL_CONT.is_match(block_content(q)).unwrap_or(false)
        })
        .collect()
}

pub fn proposal(a: &Frag, b: &Frag, p_in: f64) -> (f64, Option<String>) {
    let p = p_in;
    let ra = &a.tab.rows;
    let rb = &b.tab.rows;
    let (aa, bb) = (a.bbox, b.bbox);
    let wa = aa[2] - aa[0];
    let wb = bb[2] - bb[0];
    if ra.is_empty() || rb.is_empty() {
        return (p, None);
    }
    let same_page = a.page == b.page;
    let adjacent = if same_page {
        a.rank + 1 == b.rank
    } else {
        b.page == a.page + 1 && a.rank + 1 == a.tables_on_page && b.rank == 0
    };
    if !adjacent {
        return (p, None);
    }
    let head = header_match(&ra[0], &rb[0]);
    let width = (wa - wb).abs() / wa.max(wb).max(0.01) < 0.16;
    if a.parallel_prose_schema
        && b.parallel_prose_schema
        && (wa - wb).abs() / wa.max(wb).max(0.01) < 0.28
        && head > 0.995
        && a.tab.ncols == b.tab.ncols
    {
        if same_page {
            let overlap = (aa[3].min(bb[3]) - aa[1].max(bb[1])).max(0.0)
                / (aa[3] - aa[1]).min(bb[3] - bb[1]).max(0.01);
            if aa[2] < bb[0] + 0.03 && overlap > 0.65 {
                return (0.998, Some("repeated_parallel_prose_columns".into()));
            }
        } else {
            let pw = b.page_width.unwrap_or(1e9);
            let ph = b.page_height.unwrap_or(1e9);
            let mut preceding = 0usize;
            for q in &b.before {
                let bq = block_bbox(q);
                let x = (bq[0] + bq[2]) / (2.0 * pw);
                let bottom = bq[3] / ph;
                if bb[0] <= x
                    && x <= bb[2]
                    && (0.0..0.15).contains(&(bb[1] - bottom))
                    && !block_content(q).trim().is_empty()
                {
                    preceding += 1;
                }
            }
            if preceding == 0 && (aa[1] - bb[1]).abs() < 0.1 {
                return (0.995, Some("repeated_prose_column_wrap".into()));
            }
        }
    }
    if !same_page
        && a.recovered_table_schema.is_some()
        && a.recovered_table_schema == b.recovered_table_schema
        && width
        && context_blocks(a, "after").is_empty()
        && context_blocks(b, "before").is_empty()
    {
        return (0.995, Some("recovered_record_table_continuation".into()));
    }
    if same_page {
        let blocks: Vec<&Value> = a
            .page_blocks
            .iter()
            .skip(a.index + 1)
            .take(b.index.saturating_sub(a.index + 1))
            .collect();
        let subparts: Vec<&&Value> = blocks
            .iter()
            .filter(|q| {
                !block_content(q).trim().is_empty()
                    && !matches!(
                        block_label(q),
                        "number" | "header" | "footer" | "footnote" | "aside_text"
                    )
            })
            .collect();
        if !subparts.is_empty()
            && subparts
                .iter()
                .all(|q| RE_SUBSECTION.is_match(block_content(q)).unwrap_or(false))
            && width
            && a.summary[6].min(b.summary[6]) > 0.65
            && ra.len() == 2
            && rb.len() == 2
            && clean(&ra[ra.len() - 1][0]) == clean(&rb[rb.len() - 1][0])
        {
            return (0.998, Some("numbered_table_panels".into()));
        }
        if !subparts.is_empty() {
            return (p, None);
        }
        let vertical_overlap = (aa[3].min(bb[3]) - aa[1].max(bb[1])).max(0.0)
            / (aa[3] - aa[1]).min(bb[3] - bb[1]).max(0.01);
        if aa[2] < bb[0] + 0.03
            && vertical_overlap > 0.75
            && width
            && head > 0.86
            && a.tab.ncols == b.tab.ncols
            && a.summary[6].min(b.summary[6]) > 0.2
        {
            return (0.998, Some("parallel_table_columns".into()));
        }
        let gap = bb[1] - aa[3];
        if (-0.015..=0.035).contains(&gap)
            && (aa[0] - bb[0]).abs() < 0.04
            && width
            && ra.len() <= 3
            && label_header(&ra[0])
            && !label_header(&rb[0])
            && a.tab.ncols == b.tab.ncols
        {
            return (0.998, Some("detached_table_header".into()));
        }
        if (-0.015..=0.035).contains(&gap) && (aa[0] - bb[0]).abs() < 0.04 && width {
            if a.summary[6].min(b.summary[6]) > 0.65
                && !is_header(&rb[0])
                && !is_header(&ra[0])
                && a.tab.ncols == b.tab.ncols
            {
                return (0.995, Some("stacked_table_fragments".into()));
            }
        }
        return (p, None);
    }
    if ra[0].len() == 1
        && rb[0].len() == 1
        && Regex::new(r"(?i)^\s*(?:Table|表)\s*\d+")
            .map(|re| re.is_match(&ra[0][0]).unwrap_or(false))
            .unwrap_or(false)
        && clean(&ra[0][0]) == clean(&rb[0][0])
        && width
    {
        return (0.998, Some("repeated_internal_caption".into()));
    }
    let mut before: Vec<&Value> = context_blocks(b, "before");
    let after: Vec<&Value> = context_blocks(a, "after");
    let source_margin: std::collections::HashSet<String> = a
        .page_blocks
        .iter()
        .filter(|q| matches!(block_label(q), "header" | "header_image"))
        .map(|q| clean(block_content(q)))
        .collect();
    before.retain(|q| !source_margin.contains(&clean(block_content(q))));
    let pw_b = b.page_width.unwrap_or(1e9);
    let ph_b = b.page_height.unwrap_or(1e9);
    before.retain(|q| {
        let bq = block_bbox(q);
        let s = block_content(q).trim();
        !(RE_MARGIN_CODE.is_match(s).unwrap_or(false)
            && bq[0] > 0.65 * pw_b
            && bq[2] - bq[0] < 0.15 * pw_b
            && bq[3] < 0.25 * ph_b)
    });
    before.retain(|q| {
        let bq = block_bbox(q);
        let s = block_content(q).trim();
        let small = bq[3] - bq[1] < 0.04 * ph_b;
        !(small
            && bq[3] / ph_b <= (0.16f64).max(b.doc_top)
            && RE_PAGE_MARKER.is_match(s).unwrap_or(false))
    });
    let titles: std::collections::HashSet<String> = context_blocks(a, "before")
        .iter()
        .filter(|q| {
            matches!(
                block_label(q),
                "text" | "figure_title" | "paragraph_title" | "table_title"
            ) && (4..=100).contains(&block_content(q).chars().count())
        })
        .map(|q| clean(block_content(q)))
        .collect();
    if a.summary[6].min(b.summary[6]) > 0.35
        && !before.is_empty()
        && after.is_empty()
        && before.iter().all(|q| {
            (4..=100).contains(&block_content(q).chars().count())
                && titles.contains(&clean(block_content(q)))
        })
        && width
        && head > 0.85
        && (a.tab.ncols as i64 - b.tab.ncols as i64).abs() <= 3
    {
        return (0.998, Some("repeated_table_title".into()));
    }
    let repeated_title = !before.is_empty()
        && before.iter().all(|q| {
            (4..=100).contains(&block_content(q).chars().count())
                && titles.contains(&clean(block_content(q)))
        });
    if repeated_title && width && after.is_empty() {
        let long_prose = |rows: &[Vec<String>]| -> bool {
            rows.iter()
                .skip(1)
                .map(|r| r.iter().map(|s| s.chars().count()).sum::<usize>())
                .sum::<usize>() as f64
                / ((rows.len().saturating_sub(1)).max(1) as f64)
                > 100.0
        };
        let header_evidence = head > 0.98
            && is_header(&ra[0])
            && is_header(&rb[0])
            && a.tab.ncols == b.tab.ncols;
        let glossary_evidence = a.tab.ncols == 2
            && b.tab.ncols == 2
            && ra.len().min(rb.len()) >= 8
            && ra.iter().chain(rb.iter()).all(|row| row.len() == 2 && row[0].chars().count() < 40)
            && clean(&ra[ra.len() - 1][0])[..2.min(clean(&ra[ra.len() - 1][0]).len())]
                <= clean(&rb[0][0])[..2.min(clean(&rb[0][0]).len())];
        let glossary_prose = glossary_evidence
            && [ra, rb]
                .iter()
                .all(|rows| rows.iter().map(|r| r[1].chars().count()).sum::<usize>() as f64 / rows.len() as f64 > 30.0);
        if (long_prose(ra) && long_prose(rb) && header_evidence) || glossary_prose {
            return (0.985, Some("repeated_prose_table_title".into()));
        }
    }
    let cues: Vec<&str> = after
        .iter()
        .chain(before.iter())
        .map(|q| block_content(q))
        .filter(|s| s.chars().count() < 180)
        .collect();
    let continued = cues
        .iter()
        .any(|s| RE_MULTILINGUAL_CONT.is_match(s).unwrap_or(false));
    let is_ordinary = |q: &Value| -> bool {
        !block_content(q).trim().is_empty()
            && !RE_MULTILINGUAL_CONT.is_match(block_content(q)).unwrap_or(false)
            && !RE_SUBSECTION.is_match(block_content(q)).unwrap_or(false)
    };
    let clean_boundary =
        !after.iter().any(|q| is_ordinary(q)) && !before.iter().any(|q| is_ordinary(q));
    if continued
        && width
        && (a.tab.ncols as i64 - b.tab.ncols as i64).abs() <= 2
        && clean_boundary
    {
        return (0.998, Some("multilingual_continuation".into()));
    }
    if !clean_boundary {
        return (p, None);
    }
    if !width {
        let codekeys = |rows: &[Vec<String>]| -> Vec<String> {
            let mut keys = Vec::new();
            for row in rows {
                if !row.is_empty() && RE_CODEKEY.is_match(row[0].trim()).unwrap_or(false) {
                    let first = row[0].trim().split_whitespace().next().unwrap_or("");
                    keys.push(RE_DIGITS_RUN.replace_all(first, "#").into_owned());
                }
            }
            keys
        };
        let ka = codekeys(ra);
        let kb = codekeys(rb);
        let inter: std::collections::HashSet<&String> = ka.iter().filter(|k| kb.contains(k)).collect();
        if a.tab.ncols == b.tab.ncols
            && a.tab.ncols >= 4
            && !ka.is_empty()
            && !kb.is_empty()
            && !inter.is_empty()
            && (aa[0] - bb[0]).abs() < 0.07
            && wa.min(wb) / wa.max(wb) > 0.45
            && aa[3] >= a.doc_bottom - 0.05
            && bb[1] <= b.doc_top + 0.03
        {
            let (cost, _) = super::column_alignment::align(&a.tab, &b.tab);
            if cost < 0.22 && (!label_header(&rb[0]) || head > 0.8) {
                return (0.96, Some("partial_width_identifier_table".into()));
            }
        }
        return (p, None);
    }
    let boundary = aa[3] >= a.doc_bottom - 0.12 && bb[1] <= b.doc_top + 0.10;
    if !boundary {
        return (p, None);
    }
    if (4..=usize::MAX).contains(&a.tab.ncols.min(b.tab.ncols))
        && (a.tab.ncols as i64 - b.tab.ncols as i64).abs() <= 3
        && rb.len() <= 3
    {
        let (last, first) = (ra[ra.len() - 1].clone(), rb[0].clone());
        let long_a = last.iter().filter(|s| s.chars().count() > 100).count();
        let long_b = first.iter().filter(|s| s.chars().count() > 100).count();
        let narrow_schema = (wa - wb).abs() / wa.max(wb) < 0.05 && (aa[0] - bb[0]).abs() < 0.03;
        let page_boundary = aa[3] >= a.doc_bottom - 0.06 && bb[1] <= b.doc_top + 0.08;
        if narrow_schema
            && page_boundary
            && long_a >= 1
            && long_b >= 1
            && (long_b >= 2
                || first.iter().filter(|s| clean(s).is_empty()).count() as f64
                    >= first.len() as f64 * 0.5)
            && !is_header(&first)
        {
            let (cost, _) = super::column_alignment::align(&a.tab, &b.tab);
            if cost < 0.65 {
                return (0.97, Some("large_prose_cell_continuation".into()));
            }
        }
    }
    if ra.len() == rb.len()
        && (2..=5).contains(&ra.len())
        && a.tab.ncols == b.tab.ncols
        && a.tab.ncols >= 5
    {
        let row_labels = ra.iter().zip(rb.iter()).all(|(x, y)| {
            x.len() == a.tab.ncols
                && y.len() == a.tab.ncols
                && clean(&x[0]) == clean(&y[0])
                && !x[0].is_empty()
                && !super::numeric_grid_recovery::is_number(&x[0])
        });
        let numeric = ra
            .iter()
            .chain(rb.iter())
            .all(|row| row[1..].iter().all(|s| super::numeric_grid_recovery::is_number(s.trim())));
        if row_labels && numeric {
            let values: Vec<f64> = ra[0][1..]
                .iter()
                .chain(rb[0][1..].iter())
                .map(|s| {
                    s.trim_end_matches('%')
                        .replace(',', ".")
                        .trim()
                        .parse()
                        .unwrap_or(0.0)
                })
                .collect();
            if values.windows(2).all(|w| w[1] > w[0]) {
                return (0.995, Some("numeric_panel_continuation".into()));
            }
        }
    }
    let prose = |rows: &[Vec<String>]| -> bool {
        (0..rows[0].len().min(8)).any(|k| {
            rows.iter()
                .skip(1)
                .filter(|r| r.len() > k)
                .map(|r| r[k].chars().count())
                .sum::<usize>() as f64
                / ((rows.len() - 1).max(1) as f64)
                > 55.0
        })
    };
    if head > 0.96
        && is_header(&ra[0])
        && is_header(&rb[0])
        && (a.tab.ncols as i64 - b.tab.ncols as i64).abs() <= 1
        && prose(ra)
        && prose(rb)
    {
        return (0.985, Some("repeated_prose_table_header".into()));
    }
    if head > 0.92
        && rb.len() <= 3
        && bb[3] - bb[1] < 0.10
        && label_header(&rb[0])
        && a.tab.ncols == b.tab.ncols
    {
        return (0.998, Some("repeated_detached_header".into()));
    }
    let sub = before
        .iter()
        .any(|q| RE_SUBSECTION.is_match(block_content(q)).unwrap_or(false));
    if sub
        && a.summary[6].min(b.summary[6]) > 0.65
        && ra.len() == 2
        && rb.len() == 2
        && clean(&ra[ra.len() - 1][0]) == clean(&rb[rb.len() - 1][0])
    {
        return (0.998, Some("numbered_table_panels".into()));
    }
    if is_header(&ra[0])
        && is_header(&rb[0])
        && head > (if sub { 0.78 } else { 0.86 })
        && (a.tab.ncols as i64 - b.tab.ncols as i64).abs() <= 2
        && (sub || a.summary[6].min(b.summary[6]) > 0.15)
    {
        return (0.997, Some("aligned_repeated_header".into()));
    }
    let (sa, sb) = (serial_range(ra), serial_range(rb));
    if let (Some((_, a_end)), Some((b_start, _))) = (sa, sb) {
        if (1..=8).contains(&(b_start - a_end)) {
            return (0.997, Some("printed_serial_continuation".into()));
        }
    }
    if a.tab.ncols == 2
        && b.tab.ncols == 2
        && ra.len().min(rb.len()) >= 5
    {
        let valid = |rows: &[Vec<String>]| {
            rows.iter().filter(|r| r.len() == 2).filter(|r| super::text_table_recovery::acronym_key(&r[0])).count() as f64
                >= 0.8 * rows.len() as f64
        };
        if valid(ra)
            && valid(rb)
            && clean(&ra[ra.len() - 1][0])[..2.min(clean(&ra[ra.len() - 1][0]).len())]
                <= clean(&rb[0][0])[..2.min(clean(&rb[0][0]).len())]
        {
            return (0.97, Some("alphabetical_glossary_continuation".into()));
        }
    }
    if a.tab.ncols == 2 && b.tab.ncols == 2 && ra.len().min(rb.len()) >= 3 {
        let pairs: Vec<&Vec<String>> = ra[ra.len() - 6.min(ra.len())..]
            .iter()
            .chain(rb[..6.min(rb.len())].iter())
            .filter(|r| r.len() == 2)
            .collect();
        if pairs.len() >= 4 {
            let left = pairs.iter().map(|r| r[0].chars().count()).sum::<usize>() as f64 / pairs.len() as f64;
            let right = pairs.iter().map(|r| r[1].chars().count()).sum::<usize>() as f64 / pairs.len() as f64;
            if left < 32.0
                && right > (25.0f64).max(2.0 * left)
                && !label_header(&rb[0])
                && !Regex::new(r"(?i)^\d+(?:\.[\da-z]+)+$")
                    .map(|re| re.is_match(&rb[0][0]).unwrap_or(false))
                    .unwrap_or(false)
            {
                return (0.93, Some("definition_list_continuation".into()));
            }
        }
    }
    let _ = cells_of;
    (p, None)
}
