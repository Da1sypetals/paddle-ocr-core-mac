use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::Value;

use super::textutil::py_trim;

static RE_BALANCE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:合并|合併|母公司|公司)?资产负债表|^(?:合併)?資產負債表|^(?:consolidated\s+)?balance\s+sheets?")
        .unwrap()
});
static RE_INCOME: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:合并|合併|母公司|公司)?(?:利润表|利潤表|损益表|損益表)|^(?:consolidated\s+)?(?:income\s+statements?|statements?\s+of\s+(?:income|operations))")
        .unwrap()
});
static RE_CASHFLOW: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:合并|合併|母公司|公司)?(?:现金流量表|現金流量表)|^(?:consolidated\s+)?(?:cash\s+flow\s+statements?|statements?\s+of\s+cash\s+flows?)")
        .unwrap()
});
static RE_EQUITY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:合并|合併|母公司|公司)?(?:所有者|股东|股東)权益变动表|^(?:consolidated\s+)?statements?\s+of\s+(?:changes\s+in\s+)?(?:stockholders|shareholders|equity)")
        .unwrap()
});
static RE_VALUATION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:业绩和估值指标|主要估值指标|估值指标|valuation\s+(?:metrics|ratios))").unwrap());
static RE_FIN_METRICS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:主要|关键)?财务指标|^key\s+financial\s+(?:metrics|ratios)").unwrap());
static RE_ACCT_DATA: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:主要|关键)?会计数据|^key\s+accounting\s+data").unwrap());

pub fn dlabel(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
pub fn dcontent(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}

pub fn nearby_caption_context(before: &[Value]) -> Vec<Value> {
    let mut nearby: Vec<Value> = Vec::new();
    for block in before.iter().rev() {
        if matches!(dlabel(block), "table" | "image" | "chart") {
            break;
        }
        let text = py_trim(dcontent(block));
        if text.chars().count() > 200 {
            break;
        }
        nearby.push(block.clone());
        if nearby.len() == 3 {
            break;
        }
    }
    nearby.reverse();
    nearby
}

pub fn reject_reason(
    caption_a: &str,
    caption_b: &str,
    rows_a: &[Vec<String>],
    before_a: &[Value],
    rows_b: &[Vec<String>],
    before_b: &[Value],
) -> Option<String> {
    if !caption_a.is_empty() && !caption_b.is_empty() && caption_a != caption_b {
        return Some("different_explicit_table_numbers".to_string());
    }
    let ia = financial_identity(rows_a, before_a);
    let ib = financial_identity(rows_b, before_b);
    if let (Some(x), Some(y)) = (&ia, &ib) {
        if x != y {
            return Some("different_named_financial_tables".to_string());
        }
    }
    None
}

pub fn financial_identity(rows: &[Vec<String>], before: &[Value]) -> Option<String> {
    let mut titles: Vec<String> = rows
        .iter()
        .take(2)
        .filter_map(|r| r.first().cloned())
        .collect();
    for b in nearby_caption_context(before) {
        if matches!(
            dlabel(&b),
            "doc_title" | "paragraph_title" | "figure_title" | "table_title"
        ) {
            titles.push(dcontent(&b).to_string());
        }
    }
    let patterns: Vec<(&str, &Regex)> = vec![
        ("balance", &RE_BALANCE),
        ("income", &RE_INCOME),
        ("cashflow", &RE_CASHFLOW),
        ("equity", &RE_EQUITY),
        ("valuation", &RE_VALUATION),
        ("financial_metrics", &RE_FIN_METRICS),
        ("accounting_data", &RE_ACCT_DATA),
    ];
    let mut hits: Vec<&str> = Vec::new();
    for title in &titles {
        let squashed: String = title.split_whitespace().collect::<Vec<_>>().join(" ");
        for (identity, pattern) in &patterns {
            if pattern.is_match(&squashed).unwrap_or(false) && !hits.contains(identity) {
                hits.push(identity);
            }
        }
    }
    if hits.len() == 1 {
        Some(hits[0].to_string())
    } else {
        None
    }
}