use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

pub enum RawTensor {
    I32(Vec<i32>),
    F64(Vec<f64>),
    U8(Vec<u8>),
}

fn sigmoid_list(values: &[f64], scale: f64) -> Vec<f64> {
    values
        .iter()
        .map(|&r| {
            let x = -scale * r;
            if x > 709.782712893384 {
                0.0
            } else {
                1.0 / (1.0 + x.exp())
            }
        })
        .collect()
}

fn softmax_rows(raw: &[Vec<f64>]) -> Vec<Vec<f64>> {
    raw.iter()
        .map(|row| {
            let wmax = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row.iter().map(|&v| (v - wmax).exp()).collect();
            let wsum: f64 = exps.iter().sum();
            exps.iter().map(|&v| v / wsum).collect()
        })
        .collect()
}

pub struct TreeClassifier {
    pub kind: String,
    pub classes: Vec<i64>,
    // sklearn (extra/hgb) 字段
    pub outputs: usize,
    pub trees: usize,
    roots: Vec<i32>,
    left: Vec<i32>,
    right: Vec<i32>,
    feature: Vec<i32>,
    threshold: Vec<f64>,
    missing_left: Vec<bool>,
    leaf_values: Vec<f64>,
    base_plus_const: Vec<f64>,
    active_roots: Vec<i32>,
    // lgbm 字段
    pub k: usize,
    pub n_features: usize,
    sigmoid: f64,
    const_bias: Vec<f64>,
    g_left: Vec<i32>,
    g_right: Vec<i32>,
    default_left: Vec<bool>,
    mt_is_zero: Vec<bool>,
    mt_is_nan: Vec<bool>,
    lgbm_active: Vec<usize>,
    class_slices: Vec<(usize, usize, usize)>,
    lgbm_base: Vec<i32>,
}

fn tensor_i32(tensors: &HashMap<String, RawTensor>, key: &str) -> Result<Vec<i32>> {
    match tensors.get(key).with_context(|| format!("missing tensor {key}"))? {
        RawTensor::I32(v) => Ok(v.clone()),
        _ => anyhow::bail!("tensor {key} is not I32"),
    }
}

fn tensor_f64(tensors: &HashMap<String, RawTensor>, key: &str) -> Result<Vec<f64>> {
    match tensors.get(key).with_context(|| format!("missing tensor {key}"))? {
        RawTensor::F64(v) => Ok(v.clone()),
        _ => anyhow::bail!("tensor {key} is not F64"),
    }
}

fn tensor_u8(tensors: &HashMap<String, RawTensor>, key: &str) -> Result<Vec<u8>> {
    match tensors.get(key).with_context(|| format!("missing tensor {key}"))? {
        RawTensor::U8(v) => Ok(v.clone()),
        _ => anyhow::bail!("tensor {key} is not U8"),
    }
}

impl TreeClassifier {
    pub fn classes_kind(&self) -> Vec<i64> {
        self.classes.clone()
    }

    pub fn predict_proba_f32(&self, x: &[Vec<f32>]) -> Vec<Vec<f64>> {
        let rows: Vec<Vec<f64>> = x
            .iter()
            .map(|r| r.iter().map(|&v| v as f64).collect())
            .collect();
        self.predict_proba(&rows)
    }

    pub fn new(meta: &Value, tensors: &HashMap<String, RawTensor>) -> Result<Self> {
        let kind = meta["kind"].as_str().unwrap_or_default().to_string();
        let classes: Vec<i64> = meta["classes"]
            .as_array()
            .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(0)).collect())
            .unwrap_or_default();
        let mut clf = TreeClassifier {
            kind: kind.clone(),
            classes,
            outputs: 0,
            trees: 0,
            roots: Vec::new(),
            left: Vec::new(),
            right: Vec::new(),
            feature: Vec::new(),
            threshold: Vec::new(),
            missing_left: Vec::new(),
            leaf_values: Vec::new(),
            base_plus_const: Vec::new(),
            active_roots: Vec::new(),
            k: 0,
            n_features: 0,
            sigmoid: 0.0,
            const_bias: Vec::new(),
            g_left: Vec::new(),
            g_right: Vec::new(),
            default_left: Vec::new(),
            mt_is_zero: Vec::new(),
            mt_is_nan: Vec::new(),
            lgbm_active: Vec::new(),
            class_slices: Vec::new(),
            lgbm_base: Vec::new(),
        };
        if kind == "extra" || kind == "hgb" {
            clf.outputs = meta["outputs"].as_u64().unwrap_or(0) as usize;
            clf.roots = tensor_i32(tensors, "roots")?;
            clf.left = tensor_i32(tensors, "left")?;
            clf.right = tensor_i32(tensors, "right")?;
            clf.feature = tensor_i32(tensors, "feature")?;
            clf.threshold = tensor_f64(tensors, "threshold")?;
            clf.missing_left = match tensors.get("missing_left") {
                Some(RawTensor::I32(v)) => v.iter().map(|&x| x != 0).collect(),
                Some(RawTensor::U8(v)) => v.iter().map(|&x| x != 0).collect(),
                _ => tensor_i32(tensors, "missing_left")?
                    .iter()
                    .map(|&x| x != 0)
                    .collect(),
            };
            clf.leaf_values = tensor_f64(tensors, "leaf_values")?;
            let base = tensor_f64(tensors, "base")?;
            clf.trees = clf.roots.len();
            clf.init_sklearn(&base);
        } else {
            clf.k = meta["k"].as_u64().unwrap_or(0) as usize;
            clf.n_features = meta["n_features"].as_u64().unwrap_or(0) as usize;
            clf.sigmoid = meta["sigmoid"].as_f64().unwrap_or(1.0);
            let nleaf = tensor_i32(tensors, "nleaf")?;
            let base = tensor_i32(tensors, "base")?;
            let leafoff = tensor_i32(tensors, "leafoff")?;
            clf.feature = tensor_i32(tensors, "feature")?;
            clf.threshold = tensor_f64(tensors, "threshold")?;
            let decision_type = tensor_u8(tensors, "decision_type")?;
            clf.left = tensor_i32(tensors, "left")?;
            clf.right = tensor_i32(tensors, "right")?;
            clf.leaf_values = tensor_f64(tensors, "leaf_values")?;
            clf.trees = base.len();
            clf.lgbm_base = base.clone();
            clf.init_lgbm(&nleaf, &base, &leafoff, &decision_type);
        }
        Ok(clf)
    }

    fn init_sklearn(&mut self, base: &[f64]) {
        self.base_plus_const = base.to_vec();
        if self.trees == 0 {
            self.active_roots = Vec::new();
            return;
        }
        let mut active = Vec::new();
        for &root in &self.roots {
            if self.feature[root as usize] < 0 {
                for o in 0..self.outputs {
                    self.base_plus_const[o] += self.leaf_values[root as usize * self.outputs + o];
                }
            } else {
                active.push(root);
            }
        }
        self.active_roots = active;
    }

    fn init_lgbm(&mut self, nleaf: &[i32], base: &[i32], leafoff: &[i32], decision_type: &[u8]) {
        self.const_bias = vec![0.0; self.k];
        if self.trees == 0 {
            self.lgbm_active = Vec::new();
            self.class_slices = Vec::new();
            return;
        }
        let mut active_t: Vec<usize> = Vec::new();
        for t in 0..self.trees {
            if nleaf[t] <= 1 {
                self.const_bias[t % self.k] += self.leaf_values[leafoff[t] as usize];
            } else {
                active_t.push(t);
            }
        }
        let node_count: usize = active_t.iter().map(|&t| (nleaf[t] - 1).max(0) as usize).sum();
        self.g_left = vec![0; node_count];
        self.g_right = vec![0; node_count];
        let mut node_base = Vec::with_capacity(node_count);
        for &t in &active_t {
            for _ in 0..(nleaf[t] - 1).max(0) {
                node_base.push(base[t]);
            }
        }
        let mut node_leafoff = Vec::with_capacity(node_count);
        for &t in &active_t {
            for _ in 0..(nleaf[t] - 1).max(0) {
                node_leafoff.push(leafoff[t]);
            }
        }
        for i in 0..node_count {
            let l = self.left[i];
            self.g_left[i] = if l >= 0 {
                node_base[i] + l
            } else {
                !(node_leafoff[i] + !l)
            };
            let r = self.right[i];
            self.g_right[i] = if r >= 0 {
                node_base[i] + r
            } else {
                !(node_leafoff[i] + !r)
            };
        }
        self.default_left = decision_type.iter().map(|&dt| (dt & 2) != 0).collect();
        self.mt_is_zero = decision_type.iter().map(|&dt| ((dt >> 2) & 3) == 1).collect();
        self.mt_is_nan = decision_type.iter().map(|&dt| ((dt >> 2) & 3) == 2).collect();
        let mut slices = Vec::new();
        let mut offset = 0usize;
        for c in 0..self.k {
            let cnt = active_t.iter().filter(|&&t| t % self.k == c).count();
            if cnt > 0 {
                slices.push((c, offset, offset + cnt));
                offset += cnt;
            }
        }
        self.lgbm_active = active_t;
        self.class_slices = slices;
    }

    fn predict_sklearn(&self, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = x.len();
        if n == 0 {
            return Vec::new();
        }
        let is_extra = self.kind == "extra";
        let mut acc = vec![vec![0.0; self.outputs]; n];
        for row in acc.iter_mut() {
            row.copy_from_slice(&self.base_plus_const);
        }
        for (ri, xrow) in x.iter().enumerate() {
            let xrow_f64: Vec<f64> = if is_extra {
                xrow.iter().map(|&v| v as f32 as f64).collect()
            } else {
                xrow.clone()
            };
            for &root in &self.active_roots {
                let mut node = root;
                loop {
                    let f = self.feature[node as usize];
                    if f < 0 {
                        break;
                    }
                    let v = xrow_f64[f as usize];
                    let go_left = if v.is_nan() {
                        self.missing_left[node as usize]
                    } else {
                        v <= self.threshold[node as usize]
                    };
                    node = if go_left {
                        self.left[node as usize]
                    } else {
                        self.right[node as usize]
                    };
                }
                for o in 0..self.outputs {
                    acc[ri][o] += self.leaf_values[node as usize * self.outputs + o];
                }
            }
        }
        if is_extra {
            let trees = self.trees as f64;
            for row in acc.iter_mut() {
                for v in row.iter_mut() {
                    *v /= trees;
                }
            }
            acc
        } else if self.outputs == 1 {
            let col: Vec<f64> = acc.iter().map(|r| r[0]).collect();
            let p = sigmoid_list(&col, 1.0);
            p.iter().map(|&p| vec![1.0 - p, p]).collect()
        } else {
            softmax_rows(&acc)
        }
    }

    fn lgbm_raw(&self, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = x.len();
        let mut raw = vec![vec![0.0; self.k]; n];
        for row in raw.iter_mut() {
            row.copy_from_slice(&self.const_bias);
        }
        if self.lgbm_active.is_empty() {
            return raw;
        }
        let kzero = (1e-35f32) as f64;
        // 按类别重排的活动树序：t_act 的顺序即 Python _active_roots 顺序。
        let ordered_active: Vec<usize> = {
            let mut v: Vec<usize> = Vec::with_capacity(self.lgbm_active.len());
            for &(c, cs, ce) in &self.class_slices {
                for &t in &self.lgbm_active {
                    if t % self.k == c {
                        let _ = (cs, ce);
                        v.push(t);
                    }
                }
            }
            v
        };
        let t_act = ordered_active.len();
        for (ri, xrow) in x.iter().enumerate() {
            let x_clean: Vec<f64> = xrow
                .iter()
                .map(|&v| if v.abs() <= kzero { 0.0 } else { v })
                .collect();
            let mut leaf_sums = vec![0.0; t_act];
            // 逐树遍历（活动根即 base[t]，节点为全局索引）。
            for (ti, &t) in ordered_active.iter().enumerate() {
                let mut node = self.lgbm_root(t);
                loop {
                    let f = self.feature[node as usize];
                    let v = x_clean[f as usize];
                    let go_left = if v.is_nan() {
                        if self.mt_is_nan[node as usize] || self.mt_is_zero[node as usize] {
                            self.default_left[node as usize]
                        } else {
                            0.0 <= self.threshold[node as usize]
                        }
                    } else if self.mt_is_zero[node as usize] && v == 0.0 {
                        self.default_left[node as usize]
                    } else {
                        v <= self.threshold[node as usize]
                    };
                    let nxt = if go_left {
                        self.g_left[node as usize]
                    } else {
                        self.g_right[node as usize]
                    };
                    if nxt < 0 {
                        leaf_sums[ti] = self.leaf_values[(!nxt) as usize];
                        break;
                    }
                    node = nxt;
                }
            }
            for &(c, cs, ce) in &self.class_slices {
                let mut s = 0.0;
                for v in &leaf_sums[cs..ce] {
                    s += *v;
                }
                raw[ri][c] += s;
            }
        }
        raw
    }

    fn lgbm_root(&self, t: usize) -> i32 {
        // base[t] 即该树的全局根节点索引（_active_roots 由 base[cls_trees] 构成）。
        self.lgbm_base[t]
    }

    fn lgbm_predict(&self, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let raw = self.lgbm_raw(x);
        if self.kind == "lgbm_binary" {
            let col: Vec<f64> = raw.iter().map(|r| r[0]).collect();
            sigmoid_list(&col, self.sigmoid)
                .iter()
                .map(|&p| vec![p])
                .collect()
        } else {
            softmax_rows(&raw)
        }
    }

    pub fn predict_proba(&self, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        if self.kind == "extra" || self.kind == "hgb" {
            self.predict_sklearn(x)
        } else {
            let pred = self.lgbm_predict(x);
            if self.kind == "lgbm_binary" {
                if x.is_empty() {
                    return Vec::new();
                }
                pred.iter().map(|r| vec![1.0 - r[0], r[0]]).collect()
            } else {
                pred
            }
        }
    }
}

pub struct Package {
    pub extras: HashMap<String, Value>,
    pub models: HashMap<String, TreeClassifier>,
}

/// 对应 Python `load_portable_package`。
pub fn load_portable_package(safetensors_path: &Path) -> Result<Package> {
    let js_path = safetensors_path.with_extension("json");
    let meta_doc: Value = serde_json::from_str(
        &std::fs::read_to_string(&js_path)
            .with_context(|| format!("read model metadata {js_path:?}"))?,
    )?;
    let bytes = std::fs::read(safetensors_path)
        .with_context(|| format!("read safetensors {safetensors_path:?}"))?;
    let parsed = safetensors::SafeTensors::deserialize(&bytes)
        .with_context(|| format!("parse safetensors {safetensors_path:?}"))?;
    let mut all: HashMap<String, RawTensor> = HashMap::new();
    for (name, view) in parsed.tensors() {
        use safetensors::Dtype;
        let data = view.data();
        let raw = match view.dtype() {
            Dtype::I32 => RawTensor::I32(
                data.chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            Dtype::F64 => RawTensor::F64(
                data.chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            Dtype::U8 => RawTensor::U8(data.to_vec()),
            other => anyhow::bail!("unsupported dtype {other:?} for tensor {name}"),
        };
        all.insert(name, raw);
    }
    let mut extras: HashMap<String, Value> = HashMap::new();
    if let Some(obj) = meta_doc.get("extras").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            extras.insert(k.clone(), v.clone());
        }
    }
    let mut models: HashMap<String, TreeClassifier> = HashMap::new();
    if let Some(obj) = meta_doc.get("models").and_then(|v| v.as_object()) {
        for (key, m_meta) in obj {
            let prefix = format!("{key}.");
            let mut m_tensors: HashMap<String, RawTensor> = HashMap::new();
            for (k, v) in &all {
                if let Some(stripped) = k.strip_prefix(&prefix) {
                    let raw = match v {
                        RawTensor::I32(x) => RawTensor::I32(x.clone()),
                        RawTensor::F64(x) => RawTensor::F64(x.clone()),
                        RawTensor::U8(x) => RawTensor::U8(x.clone()),
                    };
                    m_tensors.insert(stripped.to_string(), raw);
                }
            }
            models.insert(
                key.clone(),
                TreeClassifier::new(m_meta, &m_tensors)
                    .with_context(|| format!("build tree classifier {key}"))?,
            );
        }
    }
    Ok(Package { extras, models })
}
