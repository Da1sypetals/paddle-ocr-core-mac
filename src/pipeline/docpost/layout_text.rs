use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use super::charcount::cjk as cjk_count;
use super::panel_layout;
use super::text_features::{
    block_of, dblocks, dblocks_mut, dlabel, dbbox, initialize, obj_mut, Node,
};
use super::text_graph::{end_search, is_skip, is_text, list_match};
use super::textutil::py_trim;
use super::Ctx;

static RE_ENDING_MATH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*\$\s*\^\s*\{[^{}]{1,20}\}\s*\$\s*$").unwrap());
static RE_ENDING_NUM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?<=[。.!?！？”」])\s*[①-⑳⁰¹²³⁴⁵⁶⁷⁸⁹]+$").unwrap());
static RE_REF_START1: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*[\u{4e00}-\u{9fff}·‧．、，,\s]{2,65}(?:[（(](?:[编編译譯著主修订訂]+)[）)])?\s*[（(]\d{4}[a-z]?[）)]\s*[:：]")
        .unwrap()
});
static RE_REF_START2: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*[A-Z][A-Za-z’'-]+,\s*(?:[A-Z]\.\s*){1,3}.*[（(]\d{4}[a-z]?[）)]").unwrap()
});
static RE_REF_END: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:→|⇒)\s*(?:[①-⑳\d]+[\s·・.,、/～~–—－\-]*)+$").unwrap()
});
static RE_REF_END_CIRCLED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[①-⑳]").unwrap());
static RE_NUM_ITEM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*\d{1,3}(?:[．、]\s*|[，,]\s*(?=[\u{4e00}-\u{9fff}]))").unwrap()
});
static RE_LETTER_ITEM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*[a-zA-Z]\s+[\u{4e00}-\u{9fff}]").unwrap());
static RE_ROMAN_ITEM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*[(（](?:[ivxlcdmIVXLCDM]+|[a-zA-Z])[)）]\s*").unwrap());
static RE_BRACKET_ITEM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:[【〔〖][^】〕〗]{1,16}[】〕〗]|[①-⑳])").unwrap());
static RE_CN_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*[\u{4e00}-\u{9fff}·‧．]{2,24}\s*[（(]\d{4}[a-z]?[）)]\s*[:：]").unwrap()
});
static RE_LISTNUM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:\((\d+)\)|(\d+)[.)])\s*").unwrap());
static RE_CODE_START: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:recursive\s+)?(?:subroutine|(?:real|double precision|integer)\s+function)\b")
        .unwrap()
});
static RE_END_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bend\s*$").unwrap());
static RE_TILDE_START: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[~～—－]").unwrap());
static RE_LOWER_CONT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z,;，；）)]").unwrap());
static RE_SEMI_AND: LazyLock<Regex> = LazyLock::new(|| Regex::new(r";(?:\s*and)?$").unwrap());
static RE_ATTR_DASH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[—～~－-]\s*[^\d]").unwrap());

pub fn ending(s: &str) -> String {
    let s = py_trim(s);
    let s = RE_ENDING_MATH.replace_all(s, "");
    let s = RE_ENDING_NUM.replace_all(&s, "");
    py_trim(&s).to_string()
}

pub fn reference_start(s: &str) -> bool {
    RE_REF_START1.is_match(s).unwrap_or(false) || RE_REF_START2.is_match(s).unwrap_or(false)
}

pub fn reference_end(ctx: &Ctx, s: &str) -> bool {
    let mode = &ctx.config.reference_end;
    if mode == "off" {
        return false;
    }
    match RE_REF_END.find(s) {
        Ok(Some(m)) => {
            mode == "all" || RE_REF_END_CIRCLED.is_match(m.as_str()).unwrap_or(false)
        }
        _ => false,
    }
}

pub fn new_item(ctx: &Ctx, s: &str) -> bool {
    let cfg = &ctx.config;
    if cfg.layout_numeric_items && RE_NUM_ITEM.is_match(s).unwrap_or(false) {
        return true;
    }
    if cfg.layout_letter_items && RE_LETTER_ITEM.is_match(s).unwrap_or(false) {
        return true;
    }
    if cfg.layout_ref_mode != "base" && reference_start(s) {
        return true;
    }
    if (cfg.layout_item_mode == "roman" || cfg.layout_item_mode == "both")
        && RE_ROMAN_ITEM.is_match(s).unwrap_or(false)
    {
        return true;
    }
    if (cfg.layout_item_mode == "brackets" || cfg.layout_item_mode == "both")
        && RE_BRACKET_ITEM.is_match(s).unwrap_or(false)
    {
        return true;
    }
    if RE_CN_REF.is_match(s).unwrap_or(false) {
        return true;
    }
    if RE_REF_START2.is_match(s).unwrap_or(false) {
        return true;
    }
    list_match(s)
        || Regex::new(r"^\s*(?:\[\d+\]|[-–—]\s+|[a-zA-Z][.)]\s+|[ivxlcdm]+[.)]\s+)")
            .map(|re| re.is_match(s).unwrap_or(false))
            .unwrap_or(false)
}

static CJK_NONALPHA: LazyLock<HashSet<char>> = LazyLock::new(|| {
    (0x4E00u32..0xA000)
        .filter_map(char::from_u32)
        .filter(|c| !c.is_alphabetic())
        .collect()
});

pub fn chars(s: &str) -> [f64; 4] {
    let c0 = cjk_count(s) as f64;
    let c1 = s.chars().filter(|c| c.is_numeric()).count() as f64;
    let alpha = s.chars().filter(|c| c.is_alphabetic()).count() as f64;
    let nonalpha = s.chars().filter(|c| CJK_NONALPHA.contains(c)).count() as f64;
    let c2 = alpha - (c0 - nonalpha);
    let spaces = s.chars().filter(|c| c.is_whitespace()).count() as f64;
    let c3 = s.chars().count() as f64 - spaces - c0 - c1 - c2;
    [c0, c1, c2, c3]
}

fn solve_ls(a: &[Vec<f64>], b: &[f64], cols: &[usize]) -> Vec<f64> {
    // 正规方程 + 高斯消元（列子集最小二乘）。
    let k = cols.len();
    let mut ata = vec![vec![0.0f64; k]; k];
    let mut atb = vec![0.0f64; k];
    for (r, row) in a.iter().enumerate() {
        for (ii, &ci) in cols.iter().enumerate() {
            atb[ii] += row[ci] * b[r];
            for (jj, &cj) in cols.iter().enumerate() {
                ata[ii][jj] += row[ci] * row[cj];
            }
        }
    }
    for i in 0..k {
        let mut piv = i;
        for r in i + 1..k {
            if ata[r][i].abs() > ata[piv][i].abs() {
                piv = r;
            }
        }
        ata.swap(i, piv);
        atb.swap(i, piv);
        let d = ata[i][i];
        if d.abs() < 1e-300 {
            continue;
        }
        for r in i + 1..k {
            let f = ata[r][i] / d;
            for c in i..k {
                ata[r][c] -= f * ata[i][c];
            }
            atb[r] -= f * atb[i];
        }
    }
    let mut x = vec![0.0f64; k];
    for i in (0..k).rev() {
        let mut sum = atb[i];
        for c in i + 1..k {
            sum -= ata[i][c] * x[c];
        }
        x[i] = if ata[i][i].abs() > 1e-300 { sum / ata[i][i] } else { 0.0 };
    }
    x
}

fn nnls4(a: &[Vec<f64>], b: &[f64]) -> [f64; 4] {
    let n = 4usize;
    let mut passive = vec![false; n];
    let mut x = vec![0.0f64; n];
    let grad = |x: &[f64]| -> Vec<f64> {
        let mut w = vec![0.0f64; n];
        for (r, row) in a.iter().enumerate() {
            let mut pred = 0.0f64;
            for j in 0..n {
                pred += row[j] * x[j];
            }
            let res = b[r] - pred;
            for j in 0..n {
                w[j] += row[j] * res;
            }
        }
        w
    };
    for _ in 0..100 {
        let w = grad(&x);
        let mut pick: Option<usize> = None;
        let mut best = 1e-12f64;
        for j in 0..n {
            if !passive[j] && w[j] > best {
                best = w[j];
                pick = Some(j);
            }
        }
        let Some(j) = pick else { break };
        passive[j] = true;
        loop {
            let cols: Vec<usize> = (0..n).filter(|&i| passive[i]).collect();
            let svals = solve_ls(a, b, &cols);
            let mut s = vec![0.0f64; n];
            for (idx, &ci) in cols.iter().enumerate() {
                s[ci] = svals[idx];
            }
            if cols.iter().all(|&ci| s[ci] > 0.0) {
                x = s;
                break;
            }
            let mut alpha = 1.0f64;
            for &ci in &cols {
                if s[ci] <= 0.0 && x[ci] > 0.0 {
                    alpha = alpha.min(x[ci] / (x[ci] - s[ci]));
                }
            }
            for j in 0..n {
                x[j] += alpha * (s[j] - x[j]);
                if passive[j] && x[j] < 1e-14 {
                    x[j] = 0.0;
                    passive[j] = false;
                }
            }
        }
    }
    [x[0], x[1], x[2], x[3]]
}

fn truthy_value(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

pub fn repair_source(
    ctx: &Ctx,
    pre: &mut [Value],
    final_pages: &mut [Value],
    visual: &Map<String, Value>,
) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        for bi in 0..dblocks(&pre[pi]).len() {
            let key = format!("{pi}:{bi}");
            if let Some(obj) = dblocks_mut(&mut pre[pi])[bi].as_object_mut() {
                obj.insert("_visual_key".to_string(), json!(key));
            }
            if let Some(obj) = dblocks_mut(&mut final_pages[pi])[bi].as_object_mut() {
                obj.insert("_visual_key".to_string(), json!(key));
            }
        }
        let panels = panel_layout::detect(&pre[pi]);
        let mut group_order: Vec<Value> = Vec::new();
        let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
        let group_key = |v: &Value| -> String {
            match v {
                Value::String(s) => format!("s:{s}"),
                Value::Number(n) => format!("n:{n}"),
                Value::Bool(b) => format!("b:{b}"),
                _ => "null".to_string(),
            }
        };
        for (bi, b) in dblocks(&pre[pi]).iter().enumerate() {
            if is_text(dlabel(b)) {
                if let Some(gid) = b.get("group_id") {
                    let k = group_key(gid);
                    if !groups.contains_key(&k) {
                        group_order.push(gid.clone());
                    }
                    groups.entry(k).or_default().push(bi);
                }
            }
        }
        let mut design: Vec<[f64; 4]> = Vec::new();
        let mut target: Vec<f64> = Vec::new();
        for (bi, b) in dblocks(&pre[pi]).iter().enumerate() {
            let v = visual.get(&format!("{pi}:{bi}"));
            let s = b.get("block_content").and_then(|x| x.as_str()).unwrap_or("");
            let gcount = b
                .get("group_id")
                .and_then(|g| groups.get(&group_key(g)))
                .map(|v| v.len())
                .unwrap_or(0);
            if is_text(dlabel(b))
                && v.map(truthy_value).unwrap_or(false)
                && s.chars().count() > 25
                && !s.contains('$')
                && gcount <= 1
            {
                design.push(chars(s));
                target.push(v.unwrap().get("extent").and_then(|x| x.as_f64()).unwrap_or(0.0));
            }
        }
        let mut coeff = [1.25f64, 0.65, 0.58, 0.6];
        if design.len() >= 4 {
            let mut a: Vec<Vec<f64>> = design.iter().map(|r| r.to_vec()).collect();
            let mut yv: Vec<f64> = target.clone();
            for i in 0..4 {
                let mut row = vec![0.0; 4];
                row[i] = 6.0;
                a.push(row);
                yv.push(coeff[i] * 6.0);
            }
            coeff = nnls4(&a, &yv);
            coeff = coeff.map(|c| c.clamp(0.3, 2.0));
        }
        let page_w = pre[pi].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let page_h = pre[pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let mut moved: Vec<(String, String)> = Vec::new();
        for gid in &group_order {
            let idxs = groups[&group_key(gid)].clone();
            if !(2..=4).contains(&idxs.len()) {
                continue;
            }
            let bb: Vec<Value> = idxs.iter().map(|&i| dblocks(&pre[pi])[i].clone()).collect();
            let non: Vec<usize> = bb
                .iter()
                .enumerate()
                .filter(|(_, b)| !py_trim(b.get("block_content").and_then(|x| x.as_str()).unwrap_or("")).is_empty())
                .map(|(k, _)| k)
                .collect();
            if non != vec![0] || bb[0].get("block_content").and_then(|x| x.as_str()).unwrap_or("").contains('$') {
                continue;
            }
            if idxs
                .iter()
                .any(|&i| !is_text(dlabel(&dblocks(&final_pages[pi])[i])))
            {
                continue;
            }
            let mut bad = false;
            if let Some(panels) = &panels {
                let first_band = panels.bands.get(&idxs[0]).copied().unwrap_or(0);
                if idxs[1..]
                    .iter()
                    .any(|&i| panels.bands.get(&i).copied().unwrap_or(0) != first_band)
                {
                    bad = true;
                }
            }
            let a_box = dbbox(&bb[0]);
            for b in &bb[1..] {
                let bx = dbbox(b);
                if bx[0] > a_box[0] + page_w * 0.15 {
                    let hit = dblocks(&pre[pi]).iter().any(|c| {
                        is_text(dlabel(c))
                            && !py_trim(c.get("block_content").and_then(|x| x.as_str()).unwrap_or("")).is_empty()
                            && (dbbox(c)[0] - bx[0]).abs() < page_w * 0.06
                            && dbbox(c)[1] < bx[1] - page_h * 0.05
                    });
                    if hit {
                        bad = true;
                    }
                }
            }
            let vv: Vec<Option<Value>> = idxs
                .iter()
                .map(|&i| visual.get(&format!("{pi}:{i}")).cloned())
                .collect();
            if !bad || vv.iter().any(|v| !v.as_ref().map(truthy_value).unwrap_or(false)) {
                continue;
            }
            let s = bb[0].get("block_content").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let schars: Vec<char> = s.chars().collect();
            let mut weights: Vec<f64> = vv
                .iter()
                .map(|v| v.as_ref().unwrap().get("extent").and_then(|x| x.as_f64()).unwrap_or(0.0))
                .collect();
            let weight_sum: f64 = weights.iter().sum();
            if weight_sum <= 0.0 {
                continue;
            }
            let total: f64 = chars(&s).iter().zip(coeff.iter()).map(|(a, b)| a * b).sum();
            for w in weights.iter_mut() {
                *w *= total / weight_sum;
            }
            let mut prefix: Vec<f64> = vec![0.0];
            for c in &schars {
                let cv = chars(&c.to_string());
                let mut one = [0.0f64; 4];
                one[0] = cv[0];
                one[1] = cv[1];
                one[2] = cv[2];
                one[3] = cv[3];
                let v: f64 = one.iter().zip(coeff.iter()).map(|(a, b)| a * b).sum();
                prefix.push(prefix.last().unwrap() + v);
            }
            let mut cuts: Vec<usize> = vec![0];
            let mut failed = false;
            let mut cum = 0.0f64;
            for wi in 0..weights.len().saturating_sub(1) {
                cum += weights[wi];
                let expected = cum;
                let mut best: Option<usize> = None;
                let mut best_dist = f64::INFINITY;
                for i in (cuts[cuts.len() - 1] + 1)..schars.len() {
                    let (p, c) = (schars[i - 1], schars[i]);
                    if p.is_ascii_alphanumeric() && c.is_ascii_alphanumeric() {
                        continue;
                    }
                    let d = (prefix[i] - expected).abs();
                    if d < best_dist {
                        best_dist = d;
                        best = Some(i);
                    }
                }
                match best {
                    Some(cut) => cuts.push(cut),
                    None => {
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                continue;
            }
            cuts.push(schars.len());
            let byte_at = |ci: usize| -> usize {
                if ci == 0 {
                    0
                } else if ci >= schars.len() {
                    s.len()
                } else {
                    s.char_indices().nth(ci).map(|(b, _)| b).unwrap_or(s.len())
                }
            };
            for (k, &bi) in idxs.iter().enumerate() {
                let seg = s[byte_at(cuts[k])..byte_at(cuts[k + 1])].to_string();
                let gid_val = dblocks(&pre[pi])[bi]
                    .get("block_id")
                    .cloned()
                    .unwrap_or_else(|| json!(bi));
                if let Some(obj) = dblocks_mut(&mut pre[pi])[bi].as_object_mut() {
                    obj.insert("block_content".to_string(), json!(seg));
                    obj.insert("group_id".to_string(), gid_val.clone());
                }
                let fbid = dblocks(&final_pages[pi])[bi]
                    .get("global_block_id")
                    .cloned()
                    .unwrap_or(Value::Null);
                if let Some(obj) = dblocks_mut(&mut final_pages[pi])[bi].as_object_mut() {
                    obj.insert("block_content".to_string(), json!(seg));
                    obj.insert("global_group_id".to_string(), fbid);
                }
            }
            for &bi in &idxs[1..] {
                let key = dblocks(&pre[pi])[bi]
                    .get("_visual_key")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let sourcekey = bb[0]
                    .get("_visual_key")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                moved.push((key, sourcekey));
            }
            logs.push(json!({
                "kind": "source_column_unjoin",
                "page": pi + 1,
                "blocks": idxs,
                "cuts": cuts,
                "coefficients": coeff,
            }));
        }
        let mut order: Vec<usize> = (0..dblocks(&pre[pi]).len()).collect();
        let vb_of = |key: &str, pages: &[Value], pi: usize| -> usize {
            dblocks(&pages[pi])
                .iter()
                .position(|b| b.get("_visual_key").and_then(|v| v.as_str()) == Some(key))
                .expect("visual key must exist")
        };
        for (key, sourcekey) in &moved {
            let bi = vb_of(key, &pre, pi);
            let bx = dbbox(&dblocks(&pre[pi])[bi]);
            let (x, y) = (bx[0], bx[1]);
            order.retain(|&i| i != bi);
            let same: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&i| {
                    let b = &dblocks(&pre[pi])[i];
                    (dbbox(b)[0] - x).abs() < page_w * 0.08
                        && dbbox(b)[1] < y
                        && !is_skip(dlabel(b))
                })
                .collect();
            let mut pos = if !same.is_empty() {
                same.iter().map(|i| order.iter().position(|o| o == i).unwrap()).max().unwrap() + 1
            } else {
                bi.min(order.len())
            };
            if ctx.config.keep_source_order {
                let origin = vb_of(sourcekey, &pre, pi);
                let opos = order.iter().position(|o| o == &origin).unwrap() + 1;
                pos = pos.max(opos);
            }
            order.insert(pos, bi);
        }
        if let Some(panels) = &panels {
            order = panel_layout::order(&pre[pi], panels);
            logs.push(json!({
                "kind": "horizontal_panel_order",
                "page": pi + 1,
                "bands": panels.cuts.len() + 1,
                "order": order,
            }));
        }
        {
            let old_pre = dblocks(&pre[pi]).to_vec();
            let old_final = dblocks(&final_pages[pi]).to_vec();
            *dblocks_mut(&mut pre[pi]) = order.iter().map(|&i| old_pre[i].clone()).collect();
            *dblocks_mut(&mut final_pages[pi]) =
                order.iter().map(|&i| old_final[i].clone()).collect();
        }
        for bi in 0..dblocks(&pre[pi]).len() {
            let (a_label, b_label) = (
                dlabel(&dblocks(&pre[pi])[bi]).to_string(),
                dlabel(&dblocks(&final_pages[pi])[bi]).to_string(),
            );
            let _ = a_label;
            if !is_text(&b_label) {
                continue;
            }
            let b = dblocks(&final_pages[pi])[bi].clone();
            let raw = dbbox(&b);
            let (x, y, r, _bt) = (raw[0] / page_w, raw[1] / page_h, raw[2] / page_w, raw[3] / page_h);
            let content = b.get("block_content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            if content.trim().chars().count() <= 2
                && y < 0.15
                && r - x < 0.06
                && (0.3..0.7).contains(&((x + r) / 2.0))
            {
                if let Some(obj) = dblocks_mut(&mut pre[pi])[bi].as_object_mut() {
                    obj.insert("block_label".to_string(), json!("header"));
                }
                if let Some(obj) = dblocks_mut(&mut final_pages[pi])[bi].as_object_mut() {
                    obj.insert("block_label".to_string(), json!("header"));
                }
                logs.push(json!({
                    "kind": "isolated_running_marker",
                    "page": pi + 1,
                    "text": content,
                }));
            }
        }
    }
    logs
}

fn block_flag(n: &Node, pages: &[Value], key: &str) -> bool {
    block_of(pages, n)
        .get(key)
        .map(truthy_value)
        .unwrap_or(false)
}

fn cont(
    ctx: &Ctx,
    pages: &[Value],
    a: &Node,
    b: &Node,
    cross: bool,
) -> bool {
    let x = ending(&a.text);
    let y = py_trim(&b.text).to_string();
    if x.is_empty() || y.is_empty() || block_flag(b, pages, "_explicit_paragraph_start") {
        return false;
    }
    if block_flag(a, pages, "_code_region") && block_flag(b, pages, "_code_region") {
        return !block_flag(b, pages, "_code_start")
            && !RE_END_WORD.is_match(&x).unwrap_or(false)
            && !RE_CODE_START.is_match(&y).unwrap_or(false);
    }
    if RE_TILDE_START.is_match(&x).unwrap_or(false) {
        return false;
    }
    if block_flag(a, pages, "_text_region") || block_flag(b, pages, "_text_region") {
        return false;
    }
    let (la, lb) = (
        dlabel(block_of(pages, a)),
        dlabel(block_of(pages, b)),
    );
    if (la == "content" || lb == "content") && la != lb {
        return false;
    }
    if a.transcript {
        return cross
            && block_flag(b, pages, "_leading_continuation")
            && !end_search(&x);
    }
    if reference_end(ctx, &x) {
        return false;
    }
    if x.chars().count() < 2 || y.chars().count() < 2 || new_item(ctx, &y) || x.ends_with(':') || x.ends_with('：') {
        return false;
    }
    !end_search(&x) || RE_LOWER_CONT.is_match(&y).unwrap_or(false)
}

pub fn apply(
    ctx: &Ctx,
    pre: &mut [Value],
    final_pages: &mut [Value],
    visual: &mut Map<String, Value>,
) -> (Vec<Value>, Vec<Node>, Vec<(usize, usize, String)>, Vec<(usize, usize)>) {
    let mut logs = repair_source(ctx, pre, final_pages, visual);
    logs.extend(super::source_paragraphs::apply(ctx, pre, final_pages, visual, "wideblank"));
    logs.extend(super::paragraph_lines::apply(pre, final_pages, visual, true));
    let (mut nodes, visible) = initialize(pre, final_pages, visual);
    let mut by: HashMap<usize, Vec<usize>> = HashMap::new();
    for idx in 0..nodes.len() {
        let vkey = block_of(final_pages, &nodes[idx])
            .get("_visual_key")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        nodes[idx].visual = visual.get(&vkey).cloned().unwrap_or_else(|| json!({}));
        let page = nodes[idx].page;
        by.entry(page).or_default().push(idx);
        if nodes[idx].transcript
            && nodes[idx].first
            && nodes[idx].text.trim_start().starts_with(|c: char| c.is_ascii_lowercase())
        {
            let b = block_of(final_pages, &nodes[idx]).clone();
            let mut b = b;
            obj_mut(&mut b).insert("_leading_continuation".to_string(), json!(true));
            *block_of_mut(final_pages, &nodes[idx]) = b;
        }
    }
    let mut proposals: Vec<(usize, usize, i64, String)> = Vec::new();
    let add = |proposals: &mut Vec<(usize, usize, i64, String)>, a: &Node, b: &Node, reason: &str, weight: i64| {
        if a.id < b.id {
            if let Some(existing) = proposals.iter_mut().find(|(i, j, _, _)| *i == a.id && *j == b.id) {
                if weight > existing.2 {
                    existing.2 = weight;
                    existing.3 = reason.to_string();
                }
            } else if weight > 0 {
                proposals.push((a.id, b.id, weight, reason.to_string()));
            }
        }
    };
    let headings_between = |a: &Node, b: &Node, visible: &[(usize, usize, String)]| -> bool {
        visible[a.vindex + 1..b.vindex]
            .iter()
            .any(|(_, _, l)| l == "paragraph_title" || l == "doc_title")
    };
    let pages_ref: &[Value] = final_pages;
    for pi_key in 0..final_pages.len() {
        let Some(nn) = by.get(&pi_key) else { continue };
        for w in nn.windows(2) {
            let (a, b) = (&nodes[w[0]], &nodes[w[1]]);
            if headings_between(a, b, &visible) {
                continue;
            }
            let (ax, _ay, ar, ab) = (a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]);
            let (bx, by0, br, _bb) = (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]);
            let x = py_trim(&a.text).to_string();
            let y = py_trim(&b.text).to_string();
            let mid = &visible[a.vindex + 1..b.vindex];
            let same = (ax - bx).abs() < 0.065 && (ar - br).abs() < 0.13;
            let column = by0 < ab - 0.15 && bx > ax + 0.2;
            if column && mid.is_empty() && cont(ctx, pages_ref, a, b, false) {
                add(&mut proposals, a, b, "column", 5);
            }
            if a.transcript
                && !block_flag(b, pages_ref, "_leading_continuation")
                && !block_flag(a, pages_ref, "_leading_continuation")
            {
                add(&mut proposals, a, b, "transcript_region", 8);
                continue;
            }
            let floats = !mid.is_empty()
                && mid.iter().all(|(_, _, l)| {
                    matches!(
                        l.as_str(),
                        "table" | "image" | "chart" | "figure_title" | "display_formula" | "formula_number" | "vision_footnote"
                    )
                });
            if same
                && by0 > ab - 0.005
                && cont(ctx, pages_ref, a, b, false)
                && floats
                && (super::text_features::visual_f64(&b.visual, "first_left", 3.0) < 1.5
                    || y.starts_with(|c: char| c.is_ascii_lowercase()))
            {
                add(&mut proposals, a, b, "around_float", 7);
            }
            let font = super::text_features::visual_f64(&a.visual, "font", 0.0);
            let bfont = super::text_features::visual_f64(&b.visual, "font", 0.0);
            let similar = font != 0.0 && bfont != 0.0 && (0.8..1.25).contains(&(font / bfont));
            if mid.is_empty()
                && same
                && (-0.005..=0.025).contains(&(by0 - ab))
                && similar
                && super::text_features::visual_f64(&b.visual, "first_left", 3.0) < 1.5
                && super::text_features::visual_f64(&a.visual, "last_right", 9.0) < 2.0
                && cont(ctx, pages_ref, a, b, false)
            {
                add(&mut proposals, a, b, "visual_fragment", 6);
            }
            let ma = RE_LISTNUM.captures(&x).ok().flatten();
            let mb = RE_LISTNUM.captures(&y).ok().flatten();
            if ma.is_some() && mb.is_some() {
                let (ma, mb) = (ma.unwrap(), mb.unwrap());
                let g1a = ma.get(1).map(|m| m.as_str());
                let g1b = mb.get(1).map(|m| m.as_str());
                if g1a.is_some()
                    && same
                    && by0 >= ab - 0.01
                    && RE_SEMI_AND.is_match(&x).unwrap_or(false)
                    && x.chars().filter(|c| c.is_ascii_alphabetic()).count() as f64
                        > x.chars().count() as f64 * 0.4
                {
                    let na: i64 = g1a.unwrap().parse().unwrap_or(0);
                    let nb: i64 = mb
                        .get(1)
                        .or_else(|| mb.get(2))
                        .unwrap()
                        .as_str()
                        .parse()
                        .unwrap_or(0);
                    if nb == na + 1 && g1a.is_some() == g1b.is_some() {
                        add(&mut proposals, a, b, "enumerated_region", 7);
                    }
                }
            }
            if RE_ATTR_DASH.is_match(&y).unwrap_or(false)
                && y.chars().count() < 90
                && by0 >= ab - 0.005
                && by0 - ab < 0.025
                && bx > ax + 0.15
            {
                add(&mut proposals, a, b, "attribution", 6);
            }
        }
    }
    for pi in 1..final_pages.len() {
        let (aa, bb) = (by.get(&(pi - 1)), by.get(&pi));
        let (Some(aa), Some(bb)) = (aa, bb) else { continue };
        if aa.is_empty() || bb.is_empty() {
            continue;
        }
        let a = &nodes[*aa.last().unwrap()];
        let b = &nodes[bb[0]];
        let between = &visible[a.vindex + 1..b.vindex];
        if between
            .iter()
            .any(|(_, _, l)| l == "paragraph_title" || l == "doc_title")
        {
            continue;
        }
        if cont(ctx, pages_ref, a, b, true) {
            add(&mut proposals, a, b, "cross_page", 5);
        }
        let ma = RE_LISTNUM.captures(&a.text).ok().flatten();
        let mb = RE_LISTNUM.captures(&b.text).ok().flatten();
        if let (Some(ma), Some(mb)) = (ma, mb) {
            let g1a = ma.get(1).map(|m| m.as_str());
            let g1b = mb.get(1).map(|m| m.as_str());
            let at = py_trim(&a.text).to_string();
            if g1a.is_some()
                && RE_SEMI_AND.is_match(&at).unwrap_or(false)
                && at.chars().filter(|c| c.is_ascii_alphabetic()).count() as f64
                    > a.text.chars().count() as f64 * 0.4
                && mb
                    .get(1)
                    .or_else(|| mb.get(2))
                    .unwrap()
                    .as_str()
                    .parse::<i64>()
                    .unwrap_or(0)
                    == g1a.unwrap().parse::<i64>().unwrap_or(0) + 1
                && g1a.is_some() == g1b.is_some()
            {
                add(&mut proposals, a, b, "cross_page_list", 7);
            }
        }
        if dlabel(block_of(pages_ref, a)) == "content"
            && dlabel(block_of(pages_ref, b)) == "content"
        {
            add(&mut proposals, a, b, "contents_sequence", 7);
        }
        if a.text.trim_end().ends_with("……")
            || a.text.trim_end().ends_with('…')
        {
            let bt = b.text.trim_start();
            if bt.starts_with("……") || bt.starts_with('…') {
                add(&mut proposals, a, b, "quote_continuation", 6);
            }
        }
    }
    let mut sorted = proposals.clone();
    sorted.sort_by(|x, y| {
        y.2.cmp(&x.2).then((x.1 - x.0).cmp(&(y.1 - y.0)))
    });
    let mut outgoing: HashSet<usize> = HashSet::new();
    let mut incoming: HashSet<usize> = HashSet::new();
    let mut selected: Vec<(usize, usize)> = Vec::new();
    for (i, j, _w, reason) in &sorted {
        if outgoing.contains(i) || incoming.contains(j) {
            continue;
        }
        outgoing.insert(*i);
        incoming.insert(*j);
        selected.push((*i, *j));
        logs.push(json!({
            "kind": reason,
            "from": [nodes[*i].page + 1, nodes[*i].index],
            "to": [nodes[*j].page + 1, nodes[*j].index],
        }));
    }
    (logs, nodes, visible, selected)
}

pub fn block_of_mut<'a>(pages: &'a mut [Value], n: &Node) -> &'a mut Value {
    &mut dblocks_mut(&mut pages[n.page])[n.index]
}
