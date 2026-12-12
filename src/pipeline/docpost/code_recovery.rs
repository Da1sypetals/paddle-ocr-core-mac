use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{json, Value};

use super::charcount;
use super::code_regions;
use super::regions_text;
use super::text_features::{dblocks, dblocks_mut, dcontent, dlabel, dbbox};
use super::textutil::py_trim;
use super::Ctx;

static RE_BANNER1: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:[cC!]\s*)?(?:\*{3,}|★{2,})\s*\w").unwrap());
static RE_BANNER2: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\*{4,}\s*[A-Z][A-Z ]{8,}").unwrap());
static RE_LETTERS4: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z]{4}").unwrap());
static RE_STAR_TAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:[cC!]\s*)?[A-Za-z][^=]*\*{4,}\s*$").unwrap());
static RE_STAR_HEAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:[cC!]\s*)?(?:\*{3,}|★{2,})\s*[A-Z]").unwrap());
static RE_DECL_HEAD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:Declarations?|General Comments|Populating the subsystem databases)$")
        .unwrap()
});
static RE_DECLARATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:implicit|dimension|common|parameter|integer|double precision|real|logical|character|external|save|equivalence|data)\b")
        .unwrap()
});
static RE_EXECUTABLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:[A-Za-z]\w*(?:\([^)]*\))?\s*(?:=|[-—]{2,})|call\s|do\s+\d|if\s*\(|print\s*\*|write\s*\()")
        .unwrap()
});
static RE_COMMENT_CHANGE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[!！]\s*(?:changing|converting)\s+(?:back|from|to)\b").unwrap()
});
static RE_CALL_PRINT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bcall\s+\w|\b(?:print|read)\s*\*|[a-zA-Z]\w*\([^)]*\)\s*=").unwrap()
});
static RE_CODE_START: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:recursive\s+)?(?:subroutine|(?:real|double precision|integer)\s+function)\b")
        .unwrap()
});
static RE_STRIP_C: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[cC]\s+").unwrap());
static RE_C_ONLY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[cC!* ]+$").unwrap());

fn lines(ctx: &Ctx, s: &str) -> Vec<String> {
    if s.contains("<table") {
        let soup = ctx.readonly_soup(s);
        let mut out = Vec::new();
        for row in soup.find_all_tr() {
            let joined = row
                .cells()
                .iter()
                .map(|c| c.get_text(" ", true))
                .collect::<Vec<_>>()
                .join(" ");
            for line in joined.replace("\\n", "\n").lines() {
                out.push(line.to_string());
            }
        }
        out
    } else {
        s.lines().map(|l| l.to_string()).collect()
    }
}

fn start(s: &str) -> bool {
    RE_CODE_START.is_match(s.trim()).unwrap_or(false)
}

fn banner(s: &str) -> bool {
    let t = s.trim();
    t.chars().count() < 220
        && RE_LETTERS4.is_match(t).unwrap_or(false)
        && (RE_BANNER1.is_match(t).unwrap_or(false) || RE_BANNER2.is_match(t).unwrap_or(false))
}

pub fn apply(ctx: &Ctx, pre: &mut [Value], final_pages: &mut [Value], mode: &str) -> Vec<Value> {
    let npages = pre.len();
    let mut active: Vec<bool> = Vec::new();
    let mut weak: Vec<bool> = Vec::new();
    for p in pre.iter() {
        let bs: Vec<&Value> = dblocks(p)
            .iter()
            .filter(|b| !dcontent(b).trim().is_empty())
            .collect();
        let text: String = bs
            .iter()
            .map(|b| code_regions::plain(ctx, dcontent(b)))
            .collect::<Vec<_>>()
            .join(" ");
        let count = code_regions::code_re()
            .find_iter(&text)
            .filter_map(|m| m.ok())
            .count();
        let vertical = bs
            .iter()
            .filter(|b| code_regions::ALLOW.contains(&dlabel(b)))
            .filter(|b| dbbox(b)[3] - dbbox(b)[1] > 3.0 * (dbbox(b)[2] - dbbox(b)[0]))
            .count();
        let n = bs
            .iter()
            .filter(|b| code_regions::ALLOW.contains(&dlabel(b)))
            .count();
        active.push(
            count >= 3 && (vertical as f64) >= (2.0f64).max(n as f64 * 0.3),
        );
        weak.push(
            ((vertical as f64) >= (2.0f64).max(n as f64 * 0.4)
                || count >= 3
                || RE_CALL_PRINT.find_iter(&text).filter_map(|m| m.ok()).count() >= 3
                || bs.iter().any(|b| dlabel(b) == "table"))
                && (charcount::cjk(&text) as f64) < text.chars().count() as f64 * 0.03,
        );
    }
    if active.iter().filter(|a| **a).count() < 5 {
        return code_regions::apply(ctx, pre, final_pages);
    }
    for _ in 0..npages {
        let prev = active.clone();
        for i in 0..npages {
            if !prev[i] && weak[i] {
                let neigh = (i > 0 && prev[i - 1]) || (i + 1 < npages && prev[i + 1]);
                if neigh {
                    active[i] = true;
                }
            }
        }
    }
    let mut groups: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    let mut group_order: Vec<String> = Vec::new();
    for pi in 0..final_pages.len() {
        for (bi, b) in dblocks(&final_pages[pi]).iter().enumerate() {
            if dlabel(b) == "table" {
                let key = match b.get("global_group_id") {
                    Some(v) => format!("{v:?}"),
                    None => format!("self:{pi}:{bi}"),
                };
                if !groups.contains_key(&key) {
                    group_order.push(key.clone());
                }
                groups.entry(key).or_default().push((pi, bi));
            }
        }
    }
    let mut convertible: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    for key in &group_order {
        let keys = &groups[key];
        if keys.iter().all(|&(pi, bi)| {
            active[pi] && dlabel(&dblocks(&pre[pi])[bi]) == "table"
        }) {
            convertible.extend(keys.iter().copied());
        }
    }
    let mut logs: Vec<Value> = Vec::new();
    let mut decl_count = 0usize;
    let mut decl_chars = 0usize;
    for pi in 0..pre.len() {
        if !active[pi] {
            continue;
        }
        let mut selected: Vec<(usize, Value)> = Vec::new();
        for (bi, b) in dblocks(&pre[pi]).iter().enumerate() {
            if !dcontent(b).trim().is_empty()
                && (code_regions::ALLOW.contains(&dlabel(b)) || convertible.contains(&(pi, bi)))
            {
                selected.push((bi, b.clone()));
            }
        }
        if selected.is_empty() {
            continue;
        }
        selected.sort_by(|x, y| {
            let bx = dbbox(&x.1);
            let by = dbbox(&y.1);
            bx[0]
                .partial_cmp(&by[0])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(by[3].partial_cmp(&bx[3]).unwrap_or(std::cmp::Ordering::Equal))
        });
        let mut chunks: Vec<(Vec<(usize, String)>, bool)> = Vec::new();
        let mut current: Vec<(usize, String)> = Vec::new();
        let mut current_start = false;
        for (bi, b) in &selected {
            for raw_line in lines(ctx, dcontent(b)) {
                let mut s = py_trim(&raw_line).to_string();
                if s.is_empty() {
                    continue;
                }
                let mut major = (banner(&s)
                    && (mode == "banners"
                        || s.contains("*****") || Regex::new(r"★{3,}").map(|re| re.is_match(&s).unwrap_or(false)).unwrap_or(false)))
                    || (s.chars().count() < 180 && RE_STAR_TAIL.is_match(&s).unwrap_or(false));
                if matches!(mode, "capital" | "phases" | "comments") {
                    major = major || RE_STAR_HEAD.is_match(&s).unwrap_or(false);
                }
                let mut isstart = start(&s)
                    || (matches!(
                        mode,
                        "banners" | "major" | "capital" | "canonical" | "phases" | "comments"
                    ) && (major || RE_DECL_HEAD.is_match(&s).unwrap_or(false)));
                if matches!(mode, "phases" | "comments") {
                    if isstart {
                        decl_count = 0;
                        decl_chars = 0;
                    }
                    let statement = py_trim(&RE_STRIP_C.replace_all(&s, "")).to_string();
                    let declaration = RE_DECLARATION.is_match(&statement).unwrap_or(false);
                    let executable = RE_EXECUTABLE.is_match(&statement).unwrap_or(false);
                    if decl_count >= 6 && decl_chars > 500 && executable {
                        isstart = true;
                        decl_count = 0;
                        decl_chars = 0;
                    }
                    if declaration {
                        decl_count += 1;
                        decl_chars += s.chars().count();
                    }
                    if mode == "comments" && RE_COMMENT_CHANGE.is_match(&s).unwrap_or(false) {
                        isstart = true;
                    }
                }
                if mode == "canonical" {
                    s = Regex::new(r"^[cC]\s+(?=[A-Za-z*!])")
                        .map(|re| re.replace_all(&s, "! ").into_owned())
                        .unwrap_or(s);
                }
                if !current.is_empty() && major {
                    let recent: Vec<&String> = current
                        .iter()
                        .rev()
                        .take(4)
                        .map(|(_, t)| t)
                        .filter(|t| !RE_C_ONLY.is_match(t).unwrap_or(false))
                        .collect();
                    if recent.len() == 1 && start(recent[0]) {
                        isstart = false;
                    }
                }
                if !current.is_empty()
                    && (isstart
                        || Regex::new(r"(?i)^end$")
                            .map(|re| re.is_match(&current[current.len() - 1].1).unwrap_or(false))
                            .unwrap_or(false))
                {
                    chunks.push((std::mem::take(&mut current), current_start));
                }
                if current.is_empty() {
                    current_start = isstart;
                }
                current.push((*bi, s));
            }
        }
        if !current.is_empty() {
            chunks.push((current, current_start));
        }
        let selected_ids: std::collections::HashSet<usize> =
            selected.iter().map(|(i, _)| *i).collect();
        let anchor = selected[0].0;
        let mut new_blocks: Vec<Value> = Vec::new();
        for (ci, (parts, head)) in chunks.iter().enumerate() {
            let mut b = dblocks(&pre[pi])[parts[0].0].clone();
            let joined: String = parts.iter().map(|(_, t)| t.as_str()).collect::<Vec<_>>().join(" ");
            let ident = format!("code-{pi}-{ci}");
            if let Some(obj) = b.as_object_mut() {
                obj.insert("block_label".to_string(), json!("text"));
                obj.insert("block_content".to_string(), json!(joined));
                obj.insert("_code_region".to_string(), json!(true));
                obj.insert("_code_start".to_string(), json!(head));
                obj.insert("group_id".to_string(), json!(ident.clone()));
                obj.insert("global_group_id".to_string(), json!(ident.clone()));
                obj.insert("global_block_id".to_string(), json!(ident));
            }
            new_blocks.push(b);
        }
        for pages in [&mut *pre, &mut *final_pages] {
            let mut result: Vec<Value> = Vec::new();
            for (bi, b) in dblocks(&pages[pi]).iter().enumerate() {
                if bi == anchor {
                    result.extend(new_blocks.iter().cloned());
                } else if !selected_ids.contains(&bi) {
                    result.push(b.clone());
                }
            }
            *dblocks_mut(&mut pages[pi]) = result;
        }
        logs.push(json!({
            "kind": "code_semantic_recovery",
            "page": pi + 1,
            "chunks": chunks.len(),
            "tables": selected_ids.iter().filter(|i| convertible.contains(&(pi, **i))).count(),
            "mode": mode,
        }));
    }
    logs
}
