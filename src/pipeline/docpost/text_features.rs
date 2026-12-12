use serde_json::{json, Map, Value};

use super::text_graph::{is_skip, is_text, speaker_re, squash};

pub struct Node {
    pub id: usize,
    pub page: usize,
    pub index: usize,
    pub source_index: i64,
    pub bbox: [f64; 4],
    pub text: String,
    pub vindex: usize,
    pub transcript: bool,
    pub first: bool,
    pub last: bool,
    pub visual: Value,
}

pub fn py_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Bool(true)) => true,
    }
}

pub fn block_truthy(b: &Value, key: &str) -> bool {
    py_truthy(b.get(key))
}

pub fn dlabel(b: &Value) -> &str {
    b.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}
pub fn dcontent(b: &Value) -> &str {
    b.get("block_content").and_then(|v| v.as_str()).unwrap_or("")
}
pub fn dbbox(b: &Value) -> [f64; 4] {
    match b.get("block_bbox").and_then(|v| v.as_array()) {
        Some(a) => [0, 1, 2, 3].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0)),
        None => [0.0; 4],
    }
}
pub fn dblocks(page: &Value) -> &[Value] {
    page.get("parsing_res_list").and_then(|v| v.as_array()).map(|a| a.as_slice()).unwrap_or(&[])
}
pub fn dblocks_mut<'a>(page: &'a mut Value) -> &'a mut Vec<Value> {
    page.get_mut("parsing_res_list").and_then(|v| v.as_array_mut()).unwrap()
}
pub fn block_of<'a>(pages: &'a [Value], n: &Node) -> &'a Value {
    &dblocks(&pages[n.page])[n.index]
}
pub fn block_mut<'a>(pages: &'a mut [Value], n: &Node) -> &'a mut Value {
    &mut dblocks_mut(&mut pages[n.page])[n.index]
}
pub fn obj_mut(b: &mut Value) -> &mut Map<String, Value> {
    b.as_object_mut().expect("block must be an object")
}

pub fn visual_f64(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or(default)
}
pub fn visual_i64(v: &Value, key: &str, default: i64) -> i64 {
    v.get(key).and_then(|x| x.as_i64()).unwrap_or(default)
}
pub fn visual_truthy(v: &Value, key: &str) -> bool {
    match v.get(key) {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Some(_) => true,
        None => false,
    }
}

pub fn initialize(
    pre: &[Value],
    final_pages: &mut [Value],
    visual: &Map<String, Value>,
) -> (Vec<Node>, Vec<(usize, usize, String)>) {
    let speaker_count = pre
        .iter()
        .flat_map(|p| dblocks(p).iter())
        .filter(|b| speaker_re().is_match(dcontent(b)).unwrap_or(false))
        .count();
    let transcript = (speaker_count as f64) >= (5.0f64).max(pre.len() as f64 * 0.3);
    let mut nodes: Vec<Node> = Vec::new();
    let mut visible: Vec<(usize, usize, String)> = Vec::new();
    for pi in 0..pre.len() {
        assert_eq!(
            dblocks(&pre[pi]).len(),
            dblocks(&final_pages[pi]).len(),
            "prepared/final block counts must match"
        );
        let mut blocks: Vec<Value> = Vec::new();
        for bi in 0..dblocks(&pre[pi]).len() {
            let a = dblocks(&pre[pi])[bi].clone();
            let b = &mut dblocks_mut(&mut final_pages[pi])[bi];
            {
                let obj = obj_mut(b);
                obj.insert(
                    "_old_group".to_string(),
                    obj.get("global_group_id").cloned().unwrap_or(Value::Null),
                );
                obj.insert("_source_index".to_string(), json!(bi));
            }
            if is_text(dlabel(b)) && is_text(dlabel(&a)) {
                let preserve = a.get("_preserve_source_lines").and_then(|v| v.as_bool()).unwrap_or(false);
                let content = if preserve {
                    dcontent(&a).to_string()
                } else {
                    squash(dcontent(&a))
                };
                let fallback = b.get("global_block_id").cloned().unwrap_or_else(|| json!(10000 * pi + bi));
                let obj = obj_mut(b);
                obj.insert("block_content".to_string(), json!(content));
                obj.insert("global_group_id".to_string(), fallback);
            }
            let s = dcontent(b).to_string();
            let m = speaker_re().find(&s).ok().flatten();
            if transcript
                && is_text(dlabel(b))
                && m.map(|mm| mm.start() > 2).unwrap_or(false)
                && s.trim_start().starts_with(|c: char| c.is_ascii_lowercase())
            {
                let mm = m.unwrap();
                let mut c = b.clone();
                {
                    let obj = obj_mut(&mut c);
                    obj.insert("block_content".to_string(), json!(s[..mm.start()].trim()));
                    obj.insert("_leading_continuation".to_string(), json!(true));
                }
                obj_mut(b).insert("block_content".to_string(), json!(s[mm.start()..].trim()));
                blocks.push(c);
            }
            blocks.push(b.clone());
        }
        *dblocks_mut(&mut final_pages[pi]) = blocks;
        let qw = final_pages[pi].get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let qh = final_pages[pi].get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        for bi in 0..dblocks(&final_pages[pi]).len() {
            let b = &dblocks(&final_pages[pi])[bi];
            let lab = dlabel(b).to_string();
            let content = dcontent(b);
            if is_skip(&lab)
                || (content.trim().is_empty() && lab != "image" && lab != "chart")
            {
                continue;
            }
            let isolated = b.get("_isolated_note").and_then(|v| v.as_bool()).unwrap_or(false);
            visible.push((
                pi,
                bi,
                if isolated { "vision_footnote".to_string() } else { lab.clone() },
            ));
            if !is_text(&lab) || isolated {
                continue;
            }
            let raw = dbbox(b);
            let bbox = [raw[0] / qw, raw[1] / qh, raw[2] / qw, raw[3] / qh];
            let vkey = b
                .get("_visual_key")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{pi}:{bi}"));
            nodes.push(Node {
                id: 0,
                page: pi,
                index: bi,
                source_index: b.get("_source_index").and_then(|v| v.as_i64()).unwrap_or(bi as i64),
                bbox,
                text: content.to_string(),
                vindex: visible.len() - 1,
                transcript,
                first: false,
                last: false,
                visual: visual.get(&vkey).cloned().unwrap_or_else(|| json!({})),
            });
        }
    }
    let n = nodes.len();
    for i in 0..n {
        nodes[i].id = i;
        nodes[i].first = i == 0 || nodes[i - 1].page != nodes[i].page;
        nodes[i].last = i + 1 == n || nodes[i + 1].page != nodes[i].page;
    }
    (nodes, visible)
}

pub fn merge_nodes(nodes: &[Node], links: &[(usize, usize)], final_pages: &mut [Value]) -> Vec<Value> {
    let mut sorted_links: Vec<(usize, usize)> = links.to_vec();
    sorted_links.sort_by(|a, b| b.cmp(a));
    let mut logs = Vec::new();
    for (i, j) in sorted_links {
        let (a_page, a_index) = (nodes[i].page, nodes[i].index);
        let (b_page, b_index) = (nodes[j].page, nodes[j].index);
        let a_content = dcontent(&dblocks(&final_pages[a_page])[a_index]).to_string();
        let b_content = dcontent(&dblocks(&final_pages[b_page])[b_index]).to_string();
        let joined = super::text_graph::join(&a_content, &b_content);
        let a_group = dblocks(&final_pages[a_page])[a_index]
            .get("global_group_id")
            .cloned()
            .unwrap_or(Value::Null);
        obj_mut(&mut dblocks_mut(&mut final_pages[a_page])[a_index])
            .insert("block_content".to_string(), json!(joined));
        let bobj = obj_mut(&mut dblocks_mut(&mut final_pages[b_page])[b_index]);
        bobj.insert("block_content".to_string(), json!(""));
        bobj.insert("global_group_id".to_string(), a_group);
        logs.push(json!({
            "from": [a_page, a_index],
            "to": [b_page, b_index],
        }));
    }
    logs
}
