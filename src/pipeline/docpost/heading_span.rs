use std::collections::HashMap;

use super::grammar;
use super::heading_joint::{factor_arrays, RelFactors};
use super::heading_ml_features::{fsize, number, pair_features, MlRecord};
use super::textutil::pairwise_mean;
use super::trees::TreeClassifier;

fn number_of(r: &MlRecord) -> Vec<i64> {
    number(&r.text)
}

pub fn span_row(meta: &[MlRecord], x: &[Vec<f32>], start: usize, end: usize) -> Vec<f32> {
    let n = meta.len();
    let a = &meta[start];
    let last = &meta[end];
    let nxt: Option<&MlRecord> = if end + 1 < n { Some(&meta[end + 1]) } else { None };
    let first = if start < end { start + 1 } else { start };
    let fs_a = fsize(a);
    let fonts: Vec<f64> = meta.iter().map(fsize).collect();
    let fs_slice: Vec<f64> = if start < end {
        fonts[start + 1..=end].to_vec()
    } else {
        Vec::new()
    };
    let nums_a = number_of(a);
    let mut same = 0usize;
    let mut pref = 0usize;
    for j in (start + 1)..=end {
        if meta[j].family == a.family {
            same += 1;
        }
        if !nums_a.is_empty() {
            let q = number_of(&meta[j]);
            if q.len() >= nums_a.len() && q[..nums_a.len()] == nums_a[..] {
                pref += 1;
            }
        }
    }
    let ln = (end - start) as f64;
    let denom = ln.max(1.0);
    let extra: Vec<f32> = vec![
        if end == n - 1 { 1.0 } else { 0.0 },
        if start == 0 { 1.0 } else { 0.0 },
        ln as f32,
        ln.ln_1p() as f32,
        (ln / (n as f64).max(1.0)) as f32,
        (last.page as i64 - a.page as i64) as f32,
        if fs_slice.is_empty() {
            1.0
        } else {
            (fs_slice.iter().copied().fold(f64::NEG_INFINITY, f64::max) / fs_a) as f32
        },
        if fs_slice.is_empty() {
            1.0
        } else {
            (pairwise_mean(&fs_slice) / fs_a) as f32
        },
        if fs_slice.is_empty() {
            1.0
        } else {
            (fs_slice.iter().copied().fold(f64::INFINITY, f64::min) / fs_a) as f32
        },
        (same as f64 / denom) as f32,
        (pref as f64 / denom) as f32,
        (fonts[first] / fs_a) as f32,
        match nxt {
            Some(nx) => (fsize(nx) / fs_a) as f32,
            None => 1.0,
        },
        match nxt {
            Some(nx) => {
                if nx.family == a.family {
                    1.0
                } else {
                    0.0
                }
            }
            None => 0.0,
        },
        match nxt {
            Some(nx) => {
                if nx.page == last.page {
                    1.0
                } else {
                    0.0
                }
            }
            None => 0.0,
        },
    ];
    let mut row: Vec<f32> = Vec::with_capacity(x[0].len() * 3 + 15);
    row.extend_from_slice(&x[start]);
    row.extend_from_slice(&x[end]);
    if end + 1 < n {
        row.extend_from_slice(&x[end + 1]);
    } else {
        row.resize(row.len() + x[0].len(), 0.0);
    }
    row.extend(extra);
    row
}

fn parent_row(
    meta: &[MlRecord],
    x: &[Vec<f32>],
    parent: Option<usize>,
    i: usize,
) -> Vec<f32> {
    let (a_rec, fa, gap) = match parent {
        Some(j) => (&meta[j], x[j].as_slice(), i - j),
        None => (&meta[i], &[][..], i),
    };
    let zeros;
    let fa_slice: &[f32] = if parent.is_some() {
        fa
    } else {
        zeros = vec![0.0f32; x[i].len()];
        &zeros
    };
    let mut row = pair_features(a_rec, &meta[i], fa_slice, &x[i]);
    row.push(if parent.is_none() { 1.0 } else { 0.0 });
    row.push(gap.min(500) as f32);
    row.push((gap as f64).ln_1p() as f32);
    row
}

/// heading_span._decode 的 CPU 复刻（beam_width=48）。
pub fn decode(
    meta: &[MlRecord],
    x: &[Vec<f32>],
    probs: &[Vec<f64>],
    classes: &[i64],
    pair_model: &TreeClassifier,
    parent_model: &TreeClassifier,
    span_model: &TreeClassifier,
    graph_model: Option<&TreeClassifier>,
    weight: f64,
    rel_weight: f64,
) -> Vec<i64> {
    let n = meta.len();
    if n == 0 {
        return Vec::new();
    }
    let beam_width = 48usize;
    // unary 对数。
    let mut lu: Vec<[f64; 6]> = vec![[0.0; 6]; n];
    for i in 0..n {
        let mut unary = [1e-5f64; 6];
        for (j, &c) in classes.iter().enumerate() {
            if (1..=6).contains(&c) {
                unary[(c - 1) as usize] = probs[i][j];
            }
        }
        for k in 0..6 {
            lu[i][k] = 0.3 * unary[k].max(1e-5).ln();
        }
    }
    // pairp[i] 为 records[i]→records[i+1] 的转移概率行。
    let pair_classes = pair_model.classes_kind();
    let delta_idx: HashMap<i64, usize> = pair_classes
        .iter()
        .enumerate()
        .map(|(k, &c)| (c, k))
        .collect();
    let pairp: Vec<Vec<f64>> = if n > 1 {
        let rows: Vec<Vec<f32>> = (1..n)
            .map(|i| pair_features(&meta[i - 1], &meta[i], &x[i - 1], &x[i]))
            .collect();
        pair_model.predict_proba_f32(&rows)
    } else {
        Vec::new()
    };
    let rel: Vec<Option<RelFactors>> = match graph_model {
        Some(model) => factor_arrays(meta, x, model),
        None => vec![None; n],
    };
    let hints = grammar::induce(meta);
    if n == 1 {
        // 与 python 一致地走完整循环（含 span closing 终步）。
    }
    let mut scores: Vec<f64> = vec![0.0];
    let mut stacks: Vec<Vec<usize>> = vec![Vec::new()];
    let mut paths: Vec<Vec<i64>> = vec![Vec::new()];
    for i in 0..n {
        let mut starts: Vec<usize> = Vec::new();
        for stack in &stacks {
            for &j in stack {
                if !starts.contains(&j) {
                    starts.push(j);
                }
            }
        }
        starts.sort_unstable();
        // parent 概率（i>0 时才需要 closing）。
        let mut parents: Vec<Option<usize>> = vec![None];
        parents.extend(starts.iter().copied().map(Some));
        let prow: Vec<Vec<f32>> = parents
            .iter()
            .map(|&p| parent_row(meta, x, p, i))
            .collect();
        let pprobs = parent_model.predict_proba_f32(&prow);
        let mut logp_of: HashMap<Option<usize>, f64> = HashMap::new();
        for (idx, &p) in parents.iter().enumerate() {
            logp_of.insert(p, pprobs[idx][1].max(1e-6).ln());
        }
        let none_lp = logp_of[&None];
        // span closing（end=i-1）。
        let mut closing: HashMap<usize, f64> = HashMap::new();
        if i > 0 {
            let srows: Vec<Vec<f32>> = starts
                .iter()
                .map(|&s| span_row(meta, x, s, i - 1))
                .collect();
            if !srows.is_empty() {
                let sprobs = span_model.predict_proba_f32(&srows);
                for (idx, &s) in starts.iter().enumerate() {
                    let p = sprobs[idx][1].clamp(1e-5, 1.0 - 1e-5);
                    closing.insert(s, weight * (p / (1.0 - p)).ln());
                }
            }
        }
        // 每状态每 k 的候选值。
        let mut best: Vec<(f64, Vec<usize>, Vec<i64>)> = Vec::new();
        let mut best_pos: HashMap<Vec<usize>, usize> = HashMap::new();
        for si in 0..scores.len() {
            let score = scores[si];
            let stack = stacks[si].clone();
            let path = paths[si].clone();
            let c = stack.len().min(5);
            // lp 与 sc 行。
            let mut lp_row = [0.0f64; 6];
            for k in 1..=c {
                lp_row[k] = logp_of[&Some(stack[k - 1])];
            }
            let mut cvt = [0.0f64; 6];
            for (t, &j) in stack.iter().enumerate() {
                cvt[t] = *closing.get(&j).unwrap_or(&0.0);
            }
            let mut sc = [0.0f64; 6];
            for k in 0..6 {
                let mut acc = 0.0f64;
                for t in k..6 {
                    acc += cvt[t];
                }
                sc[k] = acc;
            }
            // grammar 罚分行。
            let mut pen = [0.0f64; 6];
            for (kind, j, w) in &hints[i] {
                if kind == "equal" {
                    let pj = path[*j] as f64;
                    for k in 0..6 {
                        let level = (k + 1) as f64;
                        pen[k] -= (3.0 * w) * (level - pj).abs().min(2.0);
                    }
                } else if kind == "parent" {
                    for k in 0..6 {
                        let par: i64 = if k == 0 {
                            -1
                        } else if k - 1 < stack.len() {
                            stack[k - 1] as i64
                        } else {
                            -1
                        };
                        if par != *j as i64 {
                            pen[k] -= 3.0 * w;
                        }
                    }
                }
            }
            // 转移项。
            let mut trans = [0.0f64; 6];
            if i > 0 {
                let prev_level = path[i - 1];
                for k in 0..6 {
                    let delta = (k + 1) as i64 - prev_level;
                    let p = delta_idx
                        .get(&delta)
                        .map(|&col| pairp[i - 1][col])
                        .unwrap_or(1e-5);
                    trans[k] = 0.35 * p.max(1e-5).ln();
                }
            }
            for k in 0..=c {
                let mut value = score + if k == 0 { none_lp } else { lp_row[k] };
                value += lu[i][k];
                value += sc[k];
                value += pen[k];
                if i > 0 {
                    value += trans[k];
                }
                // 联合关系项。
                if let Some(r) = &rel[i] {
                    let level = (k + 1) as i64;
                    let mut total = 0.0f64;
                    for f in 0..r.jidx.len() {
                        let pv = path[r.jidx[f]];
                        let term = if pv > level {
                            r.vm[f]
                        } else if pv == level {
                            r.v0[f]
                        } else {
                            r.vp[f]
                        };
                        total += term;
                    }
                    value += rel_weight * (total / r.jidx.len() as f64);
                }
                let mut new_stack: Vec<usize> = stack[..k].to_vec();
                new_stack.push(i);
                let mut new_path = path.clone();
                new_path.push((k + 1) as i64);
                match best_pos.get(&new_stack) {
                    Some(&pos) => {
                        if value > best[pos].0 {
                            best[pos] = (value, new_stack, new_path);
                        }
                    }
                    None => {
                        best_pos.insert(new_stack.clone(), best.len());
                        best.push((value, new_stack, new_path));
                    }
                }
            }
        }
        // 稳定地按值降序，保留前 beam_width。
        best.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        best.truncate(beam_width);
        scores = best.iter().map(|b| b.0).collect();
        stacks = best.iter().map(|b| b.1.clone()).collect();
        paths = best.iter().map(|b| b.2.clone()).collect();
    }
    // 终步 closing（end=n-1）。
    let mut all_starts: Vec<usize> = Vec::new();
    for stack in &stacks {
        for &j in stack {
            if !all_starts.contains(&j) {
                all_starts.push(j);
            }
        }
    }
    all_starts.sort_unstable();
    let mut closing: HashMap<usize, f64> = HashMap::new();
    if !all_starts.is_empty() {
        let srows: Vec<Vec<f32>> = all_starts
            .iter()
            .map(|&s| span_row(meta, x, s, n - 1))
            .collect();
        let sprobs = span_model.predict_proba_f32(&srows);
        for (idx, &s) in all_starts.iter().enumerate() {
            let p = sprobs[idx][1].clamp(1e-5, 1.0 - 1e-5);
            closing.insert(s, weight * (p / (1.0 - p)).ln());
        }
    }
    let mut best_key = f64::NEG_INFINITY;
    let mut best_idx = 0usize;
    for si in 0..scores.len() {
        let mut key = scores[si];
        for &j in &stacks[si] {
            key += closing.get(&j).copied().unwrap_or(0.0);
        }
        if key > best_key {
            best_key = key;
            best_idx = si;
        }
    }
    paths[best_idx].clone()
}