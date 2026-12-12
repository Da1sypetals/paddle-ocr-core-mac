use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use mlx_rs::{
    builder::Builder,
    macros::ModuleParameters,
    module::{Module, ModuleParameters, ModuleParametersExt, Param},
    nn,
    ops::{self, indexing::IndexOp},
    Array, StreamOrDevice,
};

use super::layout_v3::{
    inverse_sigmoid, upsample_nearest2x, Act, Aifi, CspRep, DecoderLayer, EncOutput, HgBackbone,
    LayoutBox, LayoutConfigFile, MResult, MlpHead, Proj,
};
use super::paddleocr_vl::{debug_stats_enabled, print_stats};

/// PP-DocLayoutV4 输入边长（paddlex 预处理 resize 到 800x800 拉伸）。
pub const LAYOUT_INPUT_SIZE: i32 = 800;
const NUM_QUERIES: usize = 300;
const NUM_LABELS: usize = 25;
const NUM_COORDS: usize = 10;

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct HybridEncoderV4 {
    #[param]
    pub aifi: Vec<Aifi>,
    #[param]
    pub lateral_convs: Vec<Proj>,
    #[param]
    pub fpn_blocks: Vec<CspRep>,
    #[param]
    pub downsample_convs: Vec<Proj>,
    #[param]
    pub pan_blocks: Vec<CspRep>,
}

impl HybridEncoderV4 {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            aifi: vec![Aifi::new()?],
            lateral_convs: vec![
                Proj::new(256, 256, 1, 1, Act::Silu)?,
                Proj::new(256, 256, 1, 1, Act::Silu)?,
            ],
            fpn_blocks: vec![
                CspRep::new(512, 256, 3, Act::Silu)?,
                CspRep::new(512, 256, 3, Act::Silu)?,
            ],
            downsample_convs: vec![
                Proj::new(256, 256, 3, 2, Act::Silu)?,
                Proj::new(256, 256, 3, 2, Act::Silu)?,
            ],
            pan_blocks: vec![
                CspRep::new(512, 256, 3, Act::Silu)?,
                CspRep::new(512, 256, 3, Act::Silu)?,
            ],
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        for p in self.lateral_convs.iter_mut() {
            p.set_training(mode);
        }
        for b in self.fpn_blocks.iter_mut() {
            b.set_training(mode);
        }
        for p in self.downsample_convs.iter_mut() {
            p.set_training(mode);
        }
        for b in self.pan_blocks.iter_mut() {
            b.set_training(mode);
        }
    }

    pub fn call(&mut self, feats_in: &mut [Array]) -> MResult<Vec<Array>> {
        let mut feats: Vec<Array> = feats_in.to_vec();
        feats[2] = self.aifi[0].call(&feats[2].clone())?;

        let mut fpn: Vec<Array> = vec![feats[2].clone()];
        for idx in 0..self.lateral_convs.len() {
            let top = self.lateral_convs[idx].call(fpn.last().unwrap())?;
            *fpn.last_mut().unwrap() = top.clone();
            let up = upsample_nearest2x(&top)?;
            let fused = ops::concatenate_axis(&[up, feats[feats.len() - 2 - idx].clone()], -1)?;
            let block_out = self.fpn_blocks[idx].call(&fused)?;
            fpn.push(block_out);
        }
        fpn.reverse();

        let mut pan: Vec<Array> = vec![fpn[0].clone()];
        for idx in 0..self.downsample_convs.len() {
            let down_f = self.downsample_convs[idx].call(pan.last().unwrap())?;
            let fused = ops::concatenate_axis(&[down_f, fpn[idx + 1].clone()], -1)?;
            let block_out = self.pan_blocks[idx].call(&fused)?;
            pan.push(block_out);
        }
        Ok(pan)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct GlobalPointerV4 {
    pub head_size: i32,
    pub antisymmetric: bool,
    #[param]
    pub q_proj: nn::Linear,
    #[param]
    pub k_proj: nn::Linear,
}

impl GlobalPointerV4 {
    pub fn new(antisymmetric: bool) -> MResult<Self> {
        Ok(Self {
            head_size: 64,
            antisymmetric,
            q_proj: nn::LinearBuilder::new(256, 64).build()?,
            k_proj: nn::LinearBuilder::new(256, 64).build()?,
        })
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let scores = ops::matmul(&q, &k.transpose_axes(&[0, 2, 1])?)?
            .divide(&Array::from_f32((self.head_size as f32).sqrt()))?;
        if self.antisymmetric {
            let t = scores.transpose_axes(&[0, 2, 1])?;
            scores.subtract(&t)
        } else {
            let n = scores.shape()[1];
            let eye = Array::eye_device::<f32>(n, None, None, StreamOrDevice::default())?
                .expand_dims(0)?;
            scores.subtract(&eye.multiply(&Array::from_f32(1e4))?)
        }
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct S2RFusion {
    #[param]
    pub a: Param<Array>,
}

impl S2RFusion {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            a: Param::new(Array::from_slice::<f32>(&[0.0], &[1])),
        })
    }

    pub fn call(&self, rel_dir: &Array, roor_logits: &Array) -> MResult<Array> {
        let n = roor_logits.shape()[2];
        let eye = Array::eye_device::<f32>(n, None, None, StreamOrDevice::default())?
            .expand_dims(0)?;
        let adjacency = ops::sigmoid(roor_logits)?
            .multiply(&Array::from_f32(1.0).subtract(&eye)?)?;
        let row_sum = adjacency.sum_axis(-1, true)?;
        let clipped = ops::clip(row_sum, (1.0f32, f32::MAX))?;
        let adjacency = adjacency.divide(&clipped)?;
        let mut closure = adjacency.clone();
        let mut power = adjacency.clone();
        for _ in 0..2 {
            power = ops::matmul(&adjacency, &power)?.multiply(&Array::from_f32(0.5))?;
            closure = closure.add(&power)?;
        }
        let prop = closure.subtract(&closure.transpose_axes(&[0, 2, 1])?)?;
        let a_val: &Array = &self.a;
        a_val.multiply(&prop)?.add(rel_dir)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct DecoderV4 {
    #[param]
    pub layers: Vec<DecoderLayer>,
    #[param]
    pub query_pos_head: MlpHead,
    #[param]
    pub bbox_embed: Vec<MlpHead>,
    #[param]
    pub class_embed: Vec<nn::Linear>,
}

impl DecoderV4 {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            layers: (0..6).map(|_| DecoderLayer::new()).collect::<MResult<Vec<_>>>()?,
            query_pos_head: MlpHead::new(10, 512, 256, 2)?,
            bbox_embed: (0..6)
                .map(|_| MlpHead::new(256, 256, 10, 3))
                .collect::<MResult<Vec<_>>>()?,
            class_embed: (0..6)
                .map(|_| nn::LinearBuilder::new(256, NUM_LABELS as i32).build())
                .collect::<MResult<Vec<_>>>()?,
        })
    }
}

/// quad10d_to_rect：[cx, cy, 角点偏移...] -> [cx, cy, w, h]（预测中心）。
pub fn quad10d_to_rect(x: &Array) -> MResult<Array> {
    let cx = x.index((.., .., 0..1));
    let cy = x.index((.., .., 1..2));
    let offs = x.index((.., .., 2..10)).reshape(&[x.shape()[0], x.shape()[1], 4, 2])?;
    let dx = offs.index((.., .., .., 0));
    let dy = offs.index((.., .., .., 1));
    let dx = dx.subtract(&Array::from_f32(0.5))?;
    let dy = dy.subtract(&Array::from_f32(0.5))?;
    let w = dx.max_axis(-1, true)?.subtract(&dx.min_axis(-1, true)?)?;
    let h = dy.max_axis(-1, true)?.subtract(&dy.min_axis(-1, true)?)?;
    ops::concatenate_axis(&[cx, cy, w, h], -1)
}

/// PPDocLayoutV4Model.generate_anchors 的 10 维版本（逆 sigmoid 空间）。
pub fn generate_anchors_v4(spatial_shapes: &[(i32, i32)]) -> MResult<(Array, Array)> {
    let eps = 0.01f32;
    let mut parts: Vec<Array> = Vec::new();
    for (level, &(h, w)) in spatial_shapes.iter().enumerate() {
        let gx = ops::arange::<f32, f32>(None, w as f32, None)?
            .add(&Array::from_f32(0.5))?
            .divide(&Array::from_f32(w as f32))?
            .reshape(&[1, 1, w])?;
        let gy = ops::arange::<f32, f32>(None, h as f32, None)?
            .add(&Array::from_f32(0.5))?
            .divide(&Array::from_f32(h as f32))?
            .reshape(&[1, h, 1])?;
        let cx = ops::broadcast_to(&gx, &[1, h, w])?.reshape(&[1, h * w, 1])?;
        let cy = ops::broadcast_to(&gy, &[1, h, w])?.reshape(&[1, h * w, 1])?;
        let grid_xy = ops::concatenate_axis(&[cx, cy], -1)?;
        let half = 0.05f32 * (2.0f32).powi(level as i32) / 2.0;
        let offs_data = [
            0.5 - half,
            0.5 - half,
            0.5 + half,
            0.5 - half,
            0.5 + half,
            0.5 + half,
            0.5 - half,
            0.5 + half,
        ];
        let offs = ops::broadcast_to(
            &Array::from_slice::<f32>(&offs_data, &[1, 1, 8]),
            &[1, h * w, 8],
        )?;
        parts.push(ops::concatenate_axis(&[grid_xy, offs], -1)?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    let anchors = ops::concatenate_axis(&refs, 1)?;
    let min_all = anchors.min_axis(-1, false)?;
    let max_all = anchors.max_axis(-1, false)?;
    let valid_f = min_all
        .gt(&Array::from_f32(eps))?
        .as_type::<f32>()?
        .multiply(&max_all.lt(&Array::from_f32(1.0 - eps))?.as_type::<f32>()?)?;
    let valid_keep = valid_f.gt(&Array::from_f32(0.5))?.expand_dims(-1)?;
    let denom = anchors.multiply(&Array::from_f32(-1.0))?.add(&Array::from_f32(1.0))?;
    let logit = anchors.divide(&denom)?.log()?;
    let big = Array::from_f32(f32::MAX);
    let anchors_logit = ops::r#where(&valid_keep, &logit, &big)?;
    Ok((anchors_logit, valid_f.expand_dims(-1)?))
}

/// PostProcess 输出的一行：类别、分数、四边形角点绝对像素坐标、查询序号。
#[derive(Debug, Clone)]
pub struct RawV4Box {
    pub cls_id: i32,
    pub score: f32,
    pub quad: [f32; 8],
    pub qi: i32,
}

/// 前向原始输出：300 行候选框与阅读顺序矩阵（rel、roor 均为 300x300 行主序）。
#[derive(Debug, Clone)]
pub struct LayoutV4Raw {
    pub boxes: Vec<RawV4Box>,
    pub rel: Vec<f32>,
    pub roor: Vec<f32>,
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct LayoutV4Model {
    pub config_id2label: HashMap<i32, String>,
    #[param]
    pub backbone: HgBackbone,
    #[param]
    pub encoder_input_proj: Vec<Proj>,
    #[param]
    pub encoder: HybridEncoderV4,
    #[param]
    pub enc_output: EncOutput,
    #[param]
    pub enc_score_head: nn::Linear,
    #[param]
    pub enc_bbox_head: MlpHead,
    #[param]
    pub decoder_input_proj: Vec<Proj>,
    #[param]
    pub decoder: DecoderV4,
    #[param]
    pub decoder_order_head: Vec<nn::Linear>,
    #[param]
    pub decoder_global_pointer: GlobalPointerV4,
    #[param]
    pub decoder_roor_order_head: Vec<nn::Linear>,
    #[param]
    pub decoder_roor_global_pointer: GlobalPointerV4,
    #[param]
    pub s2r_fusion: S2RFusion,
}

impl LayoutV4Model {
    pub fn new(id2label: HashMap<i32, String>) -> MResult<Self> {
        Ok(Self {
            config_id2label: id2label,
            backbone: HgBackbone::new()?,
            encoder_input_proj: vec![
                Proj::new(512, 256, 1, 1, Act::None)?,
                Proj::new(1024, 256, 1, 1, Act::None)?,
                Proj::new(2048, 256, 1, 1, Act::None)?,
            ],
            encoder: HybridEncoderV4::new()?,
            enc_output: EncOutput::new()?,
            enc_score_head: nn::LinearBuilder::new(256, NUM_LABELS as i32).build()?,
            enc_bbox_head: MlpHead::new(256, 256, NUM_COORDS as i32, 3)?,
            decoder_input_proj: vec![
                Proj::new(256, 256, 1, 1, Act::None)?,
                Proj::new(256, 256, 1, 1, Act::None)?,
                Proj::new(256, 256, 1, 1, Act::None)?,
            ],
            decoder: DecoderV4::new()?,
            decoder_order_head: (0..6)
                .map(|_| nn::LinearBuilder::new(256, 256).build())
                .collect::<MResult<Vec<_>>>()?,
            decoder_global_pointer: GlobalPointerV4::new(true)?,
            decoder_roor_order_head: (0..6)
                .map(|_| nn::LinearBuilder::new(256, 256).build())
                .collect::<MResult<Vec<_>>>()?,
            decoder_roor_global_pointer: GlobalPointerV4::new(false)?,
            s2r_fusion: S2RFusion::new()?,
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        self.backbone.set_training(mode);
        for p in self.encoder_input_proj.iter_mut() {
            p.set_training(mode);
        }
        self.encoder.set_training(mode);
        for p in self.decoder_input_proj.iter_mut() {
            p.set_training(mode);
        }
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_file = std::fs::File::open(dir.join("config.json"))?;
        let cfg: LayoutConfigFile = serde_json::from_reader(cfg_file)?;
        let id2label: HashMap<i32, String> = cfg
            .id2label
            .into_iter()
            .map(|(k, v)| (k.parse::<i32>().unwrap_or(-1), v))
            .collect();
        let mut model = Self::new(id2label).map_err(anyhow::Error::from)?;
        let weights = dir.join("model.safetensors");
        model
            .load_safetensors(&weights)
            .with_context(|| format!("load safetensors {weights:?}"))?;
        if std::env::var_os("DOCKIT_DEBUG_PARAMS").is_some() {
            use mlx_rs::module::ModuleParameters as _;
            let loaded = Array::load_safetensors(&weights)?;
            let params = model.parameters().flatten();
            let param_keys: std::collections::HashSet<String> =
                params.keys().map(|k| k.to_string()).collect();
            let loaded_keys: std::collections::HashSet<String> =
                loaded.keys().map(|k| k.to_string()).collect();
            let missing: Vec<&String> = param_keys.difference(&loaded_keys).collect();
            let extra: Vec<&String> = loaded_keys.difference(&param_keys).collect();
            tracing::debug!(
                "[params] model={} loaded={} missing={} extra={}",
                params.len(),
                loaded.len(),
                missing.len(),
                extra.len()
            );
            for k in missing.iter().take(20) {
                tracing::debug!("[params] MISSING {k}");
            }
            for k in extra.iter().take(20) {
                tracing::debug!("[params] EXTRA {k}");
            }
        }
        model.set_training(false);
        Ok(model)
    }

    fn forward(&mut self, pixel_values: &Array) -> MResult<(Array, Array, Array, Array)> {
        let feats = self.backbone.call(pixel_values)?;
        let mut proj_feats: Vec<Array> = Vec::new();
        for (i, p) in self.encoder_input_proj.iter_mut().enumerate() {
            proj_feats.push(p.call(&feats[i + 1])?);
        }
        let pan = self.encoder.call(&mut proj_feats)?;
        if debug_stats_enabled() {
            for (i, f) in pan.iter().enumerate() {
                print_stats(&format!("layout.pan.{i}"), f);
            }
        }
        let mut sources: Vec<Array> = Vec::new();
        for (i, p) in self.decoder_input_proj.iter_mut().enumerate() {
            sources.push(p.call(&pan[i])?);
        }
        let spatial_shapes: Vec<(i32, i32)> = sources
            .iter()
            .map(|s| (s.shape()[1], s.shape()[2]))
            .collect();
        let b = sources[0].shape()[0];
        let flat_parts: Vec<Array> = sources
            .iter()
            .map(|s| s.reshape(&[b, -1, s.shape()[3]]))
            .collect::<MResult<Vec<_>>>()?;
        let flat_refs: Vec<&Array> = flat_parts.iter().collect();
        let flat = ops::concatenate_axis(&flat_refs, 1)?;
        let (anchors, valid_mask) = generate_anchors_v4(&spatial_shapes)?;
        let anchors = anchors.as_dtype(flat.dtype())?;
        let memory = valid_mask.multiply(&flat)?;
        let output_memory = self.enc_output.call(&memory)?;
        let enc_class = self.enc_score_head.forward(&output_memory)?;
        let enc_bbox = self.enc_bbox_head.call(&output_memory)?;
        let enc_coord = enc_bbox.add(&anchors)?;
        let neg_max = enc_class
            .max_axis(-1, false)?
            .multiply(&Array::from_f32(-1.0))?;
        let sorted = mlx_rs::argsort_axis!(&neg_max, 1)?;
        let topk = sorted.index((.., 0..300));
        let gather10 = ops::broadcast_to(&topk.expand_dims(-1)?, &[b, 300, 10])?;
        let mut ref_unact = enc_coord.take_along_axis(&gather10, 1)?;
        let gather_d = ops::broadcast_to(&topk.expand_dims(-1)?, &[b, 300, 256])?;
        let target = output_memory.take_along_axis(&gather_d, 1)?;
        if debug_stats_enabled() {
            print_stats("layout.flat", &flat);
            print_stats("layout.output_memory", &output_memory);
            print_stats("layout.target", &target);
        }

        let mut reference = ops::sigmoid(&ref_unact)?;
        let mut tgt = target;
        let mut last_logits = Array::from_f32(0.0);
        let mut last_refs = reference.clone();
        let mut last_rel = Array::from_f32(0.0);
        let mut last_roor = Array::from_f32(0.0);
        for idx in 0..self.decoder.layers.len() {
            let pos = self.decoder.query_pos_head.call(&reference)?;
            let ref_rect = quad10d_to_rect(&reference)?.expand_dims(2)?;
            let hidden = self.decoder.layers[idx].call(
                &tgt,
                &pos,
                &flat,
                &ref_rect,
                &spatial_shapes,
            )?;
            tgt = hidden.clone();
            let new_ref = ops::sigmoid(
                &self.decoder.bbox_embed[idx]
                    .call(&hidden)?
                    .add(&inverse_sigmoid(&reference)?)?,
            )?;
            reference = new_ref;
            if idx + 1 == self.decoder.layers.len() {
                last_logits = self.decoder.class_embed[idx].forward(&hidden)?;
                last_refs = reference.clone();
                let rel_dir = self
                    .decoder_global_pointer
                    .call(&self.decoder_order_head[idx].forward(&hidden)?)?;
                let roor = self.decoder_roor_global_pointer.call(
                    &self.decoder_roor_order_head[idx].forward(&hidden)?,
                )?;
                last_rel = self.s2r_fusion.call(&rel_dir, &roor)?;
                last_roor = roor;
            }
            if debug_stats_enabled() {
                print_stats(&format!("layout.dec_layers.{idx}"), &hidden);
            }
        }
        print_stats("layout.logits", &last_logits);
        print_stats("layout.boxes", &last_refs);
        print_stats("layout.rel", &last_rel);
        print_stats("layout.roor", &last_roor);
        Ok((last_logits, last_refs, last_rel, last_roor))
    }

    /// paddlex 预处理：cv2 INTER_CUBIC 拉伸到 800x800，归一化 x/255。
    pub fn raw_boxes(&mut self, image: &image::DynamicImage) -> Result<LayoutV4Raw> {
        let (orig_w, orig_h) = (image.width(), image.height());
        let rgb = image.to_rgb8();
        let resized = resize_cv2_cubic(&rgb, LAYOUT_INPUT_SIZE as u32, LAYOUT_INPUT_SIZE as u32);
        let x = Array::from_slice::<u8>(&resized, &[LAYOUT_INPUT_SIZE, LAYOUT_INPUT_SIZE, 3])
            .as_type::<f32>()?
            .divide(&Array::from_f32(255.0))?
            .expand_dims(0)?;
        let (mut logits, mut boxes, mut rel, mut roor) = self.forward(&x)?;
        logits.eval()?;
        boxes.eval()?;
        rel.eval()?;
        roor.eval()?;
        let logits_data = logits.as_type::<f32>()?.as_slice::<f32>().to_vec();
        let boxes_data = boxes.as_type::<f32>()?.as_slice::<f32>().to_vec();
        let rel_data = rel.as_type::<f32>()?.as_slice::<f32>().to_vec();
        let roor_data = roor.as_type::<f32>()?.as_slice::<f32>().to_vec();
        drop(&mut logits);
        drop(&mut boxes);
        drop(&mut rel);
        drop(&mut roor);

        // PostProcess：sigmoid 后在 query x 类别上取 topk 300。
        let flat_scores: Vec<f32> = logits_data
            .iter()
            .map(|v| 1.0 / (1.0 + (-v).exp()))
            .collect();
        let mut idxs: Vec<usize> = (0..flat_scores.len()).collect();
        idxs.sort_by(|&a, &b| {
            flat_scores[b]
                .partial_cmp(&flat_scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let wf = orig_w as f32;
        let hf = orig_h as f32;
        let mut rows: Vec<RawV4Box> = Vec::with_capacity(NUM_QUERIES);
        for &fi in idxs.iter().take(NUM_QUERIES) {
            let qi = fi / NUM_LABELS;
            let ci = fi % NUM_LABELS;
            let base = qi * NUM_COORDS;
            let cx = boxes_data[base];
            let cy = boxes_data[base + 1];
            let mut quad = [0f32; 8];
            for k in 0..4 {
                let comp_x = boxes_data[base + 2 + 2 * k];
                let comp_y = boxes_data[base + 2 + 2 * k + 1];
                quad[2 * k] = (cx + comp_x - 0.5) * wf;
                quad[2 * k + 1] = (cy + comp_y - 0.5) * hf;
            }
            rows.push(RawV4Box {
                cls_id: ci as i32,
                score: flat_scores[fi],
                quad,
                qi: qi as i32,
            });
        }
        Ok(LayoutV4Raw {
            boxes: rows,
            rel: rel_data,
            roor: roor_data,
        })
    }

    pub fn detect(&mut self, image: &image::DynamicImage, conf: f32) -> Result<Vec<LayoutBox>> {
        let (w, h) = (image.width() as i32, image.height() as i32);
        let raw = self.raw_boxes(image)?;
        let dets = crate::pipeline::layout_post::layout_postprocess_v4(
            raw,
            &|id| {
                self.config_id2label
                    .get(&id)
                    .cloned()
                    .unwrap_or_else(|| id.to_string())
            },
            w,
            h,
            conf,
        );
        let round1 = |v: f32| (v * 10000.0).round_ties_even() / 10.0;
        let round3 = |v: f32| (v * 1000.0).round_ties_even() / 1000.0;
        Ok(dets
            .into_iter()
            .map(|b| LayoutBox {
                bbox: [
                    round1(b.coordinate[1] as f32 / h as f32),
                    round1(b.coordinate[0] as f32 / w as f32),
                    round1(b.coordinate[3] as f32 / h as f32),
                    round1(b.coordinate[2] as f32 / w as f32),
                ],
                label: b.label,
                reading_order: b.order,
                score: round3(b.score),
            })
            .collect())
    }
}

/// OpenCV INTER_CUBIC（A=-0.75 可分离三次卷积，边缘复制，四舍五入饱和到 u8）。
pub fn resize_cv2_cubic(
    src: &image::RgbImage,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    fn kernel(t: f32) -> f32 {
        const A: f32 = -0.75;
        let at = t.abs();
        if at <= 1.0 {
            (A + 2.0) * at.powi(3) - (A + 3.0) * at.powi(2) + 1.0
        } else if at < 2.0 {
            A * at.powi(3) - 5.0 * A * at.powi(2) + 8.0 * A * at - 4.0 * A
        } else {
            0.0
        }
    }
    fn taps(src_len: i32, dst_len: i32) -> Vec<([i32; 4], [f32; 4])> {
        let scale = src_len as f32 / dst_len as f32;
        (0..dst_len)
            .map(|d| {
                let center = (d as f32 + 0.5) * scale - 0.5;
                let base = center.floor() as i32;
                let mut idx = [0i32; 4];
                let mut wts = [0f32; 4];
                for (k, slot) in idx.iter_mut().enumerate() {
                    let p = base - 1 + k as i32;
                    *slot = p.clamp(0, src_len - 1);
                    wts[k] = kernel(center - p as f32);
                }
                (idx, wts)
            })
            .collect()
    }
    fn sat(v: f32) -> u8 {
        v.round_ties_even().clamp(0.0, 255.0) as u8
    }
    let (sw, sh) = (src.width() as i32, src.height() as i32);
    let xt = taps(sw, dst_w as i32);
    let mut tmp: Vec<u8> = vec![0; (dst_w * src.height()) as usize * 3];
    for y in 0..sh {
        for x in 0..dst_w as i32 {
            let (idx, wts) = &xt[x as usize];
            for c in 0..3 {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += wts[k] * src.get_pixel(idx[k] as u32, y as u32)[c] as f32;
                }
                tmp[((y as u32 * dst_w + x as u32) * 3) as usize + c] = sat(acc);
            }
        }
    }
    let yt = taps(sh, dst_h as i32);
    let mut out: Vec<u8> = vec![0; (dst_w * dst_h * 3) as usize];
    for y in 0..dst_h as i32 {
        let (idx, wts) = &yt[y as usize];
        for x in 0..dst_w {
            for c in 0..3 {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += wts[k]
                        * tmp[((idx[k] as u32 * dst_w + x) * 3) as usize + c] as f32;
                }
                out[((y as u32 * dst_w + x) * 3) as usize + c] = sat(acc);
            }
        }
    }
    out
}
