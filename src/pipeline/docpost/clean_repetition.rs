use serde_json::{json, Value};

use super::text_features::{dblocks_mut, dcontent, dlabel, obj_mut};

pub fn clean(s_in: &str) -> String {
    let schars: Vec<char> = s_in.chars().collect();
    if schars.len() < 150 {
        return s_in.to_string();
    }
    let tail_start = schars.len().saturating_sub(24000);
    let mut r: Vec<char> = schars[tail_start..].to_vec();
    r.reverse();
    let n = r.len();
    let mut z = vec![0usize; n];
    let (mut l, mut rr) = (0usize, 0usize);
    for i in 1..n.min(101) {
        if i < rr {
            z[i] = (rr - i).min(z[i - l]);
        }
        while i + z[i] < n && r[z[i]] == r[i + z[i]] {
            z[i] += 1;
        }
        if i + z[i] > rr {
            l = i;
            rr = i + z[i];
        }
        if (2..=100).contains(&i)
            && z[i] >= 5 * i
            && z[i] + i >= 120
            && r[..i].iter().any(|c| c.is_alphabetic())
        {
            let cut_chars = schars.len() - z[i];
            let kept: String = schars[..cut_chars].iter().collect();
            let rest: String = schars[cut_chars..].iter().collect();
            let kept_t = kept.trim_end();
            let rest_t = rest.trim_end();
            let suffix = &rest[..rest.len() - (rest_t.len())];
            let _ = suffix;
            // python: s[:len(s)-z[i]].rstrip() + s[len(s.rstrip()):]
            let char_at = |ci: usize| -> usize {
                if ci >= schars.len() {
                    s_in.len()
                } else {
                    s_in.char_indices().nth(ci).map(|(b, _)| b).unwrap_or(s_in.len())
                }
            };
            let stripped_len_chars = {
                let st: String = schars.iter().collect();
                st.trim_end().chars().count()
            };
            let mut out = kept_t.to_string();
            out.push_str(&s_in[char_at(stripped_len_chars)..]);
            return out;
        }
    }
    s_in.to_string()
}

pub fn apply(pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut logs: Vec<Value> = Vec::new();
    for pi in 0..pre.len() {
        for bi in 0..super::text_features::dblocks(&pre[pi]).len() {
            let a_label = dlabel(&super::text_features::dblocks(&pre[pi])[bi]).to_string();
            if !matches!(a_label.as_str(), "text" | "content" | "abstract" | "reference_content") {
                continue;
            }
            let s = dcontent(&super::text_features::dblocks(&pre[pi])[bi]).to_string();
            let t = clean(&s);
            if s != t {
                obj_mut(&mut dblocks_mut(&mut pre[pi])[bi])
                    .insert("block_content".to_string(), json!(t.clone()));
                let b_content = dcontent(&super::text_features::dblocks(&final_pages[pi])[bi]).to_string();
                if b_content == s {
                    obj_mut(&mut dblocks_mut(&mut final_pages[pi])[bi])
                        .insert("block_content".to_string(), json!(t.clone()));
                }
                logs.push(json!({
                    "kind": "decoding_loop",
                    "page": pi + 1,
                    "index": bi,
                    "characters_removed": s
                        .chars()
                        .count()
                        .saturating_sub(t.chars().count()),
                }));
            }
        }
    }
    logs
}
