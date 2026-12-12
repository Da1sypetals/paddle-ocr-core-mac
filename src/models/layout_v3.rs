use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use mlx_rs::{
    builder::Builder,
    error::Exception,
    macros::ModuleParameters,
    module::{Module, ModuleParamMut, ModuleParamRef, ModuleParameters, ModuleParametersExt},
    nested::NestedHashMap,
    nn,
    ops::{
        self,
        indexing::{IndexOp, NewAxis},
    },
    Array,
};
use serde::Deserialize;

use super::paddleocr_vl::{debug_stats_enabled, print_stats};

pub type MResult<T> = std::result::Result<T, Exception>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    None,
    Relu,
    Silu,
    Gelu,
}

impl Act {
    fn apply(&self, x: &Array) -> MResult<Array> {
        match self {
            Act::None => Ok(x.clone()),
            Act::Relu => nn::Relu.forward(x),
            Act::Silu => nn::Silu.forward(x),
            Act::Gelu => nn::Gelu {
                approximate: nn::GeluApprox::None,
            }
            .forward(x),
        }
    }
}

fn conv2d(
    in_channels: i32,
    out_channels: i32,
    kernel: i32,
    stride: i32,
    padding: i32,
    groups: i32,
    bias: bool,
) -> MResult<nn::Conv2d> {
    nn::Conv2dBuilder::new(in_channels, out_channels, kernel)
        .bias(bias)
        .stride(stride)
        .padding(padding)
        .groups(groups)
        .build()
}

fn batch_norm(channels: i32) -> MResult<nn::BatchNorm> {
    nn::BatchNormBuilder::new(channels).eps(1e-5_f32).build()
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct HgConv {
    #[param]
    pub conv: nn::Conv2d,
    #[param]
    pub bn: nn::BatchNorm,
    pub activation: Act,
}

impl HgConv {
    pub fn new(
        in_channels: i32,
        out_channels: i32,
        kernel: i32,
        stride: i32,
        groups: i32,
        activation: Act,
    ) -> MResult<Self> {
        Ok(Self {
            conv: conv2d(
                in_channels,
                out_channels,
                kernel,
                stride,
                (kernel - 1) / 2,
                groups,
                false,
            )?,
            bn: batch_norm(out_channels)?,
            activation,
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        self.bn.training = mode;
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let x = self.conv.forward(x)?;
        let x = self.bn.forward(&x)?;
        self.activation.apply(&x)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct HgLightConv {
    #[param]
    pub conv1: HgConv,
    #[param]
    pub conv2: HgConv,
}

impl HgLightConv {
    pub fn new(
        in_channels: i32,
        out_channels: i32,
        kernel: i32,
        activation: Act,
    ) -> MResult<Self> {
        Ok(Self {
            conv1: HgConv::new(in_channels, out_channels, 1, 1, 1, Act::None)?,
            conv2: HgConv::new(
                out_channels,
                out_channels,
                kernel,
                1,
                out_channels,
                activation,
            )?,
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        self.conv1.set_training(mode);
        self.conv2.set_training(mode);
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let x = self.conv1.call(x)?;
        self.conv2.call(&x)
    }
}

#[derive(Debug, Clone)]
pub enum HgLayer {
    Plain(HgConv),
    Light(HgLightConv),
}

impl HgLayer {
    pub fn set_training(&mut self, mode: bool) {
        match self {
            HgLayer::Plain(c) => c.set_training(mode),
            HgLayer::Light(c) => c.set_training(mode),
        }
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        match self {
            HgLayer::Plain(c) => c.call(x),
            HgLayer::Light(c) => c.call(x),
        }
    }
}

impl ModuleParameters for HgLayer {
    fn num_parameters(&self) -> usize {
        match self {
            HgLayer::Plain(c) => c.num_parameters(),
            HgLayer::Light(c) => c.num_parameters(),
        }
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            HgLayer::Plain(c) => c.parameters(),
            HgLayer::Light(c) => c.parameters(),
        }
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            HgLayer::Plain(c) => c.parameters_mut(),
            HgLayer::Light(c) => c.parameters_mut(),
        }
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            HgLayer::Plain(c) => c.trainable_parameters(),
            HgLayer::Light(c) => c.trainable_parameters(),
        }
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        match self {
            HgLayer::Plain(c) => c.freeze_parameters(recursive),
            HgLayer::Light(c) => c.freeze_parameters(recursive),
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        match self {
            HgLayer::Plain(c) => c.unfreeze_parameters(recursive),
            HgLayer::Light(c) => c.unfreeze_parameters(recursive),
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        match self {
            HgLayer::Plain(c) => c.all_frozen(),
            HgLayer::Light(c) => c.all_frozen(),
        }
    }

    fn any_frozen(&self) -> Option<bool> {
        match self {
            HgLayer::Plain(c) => c.any_frozen(),
            HgLayer::Light(c) => c.any_frozen(),
        }
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct HgBlock {
    pub residual: bool,
    #[param]
    pub layers: Vec<HgLayer>,
    #[param]
    pub aggregation: Vec<HgConv>,
}

impl HgBlock {
    pub fn new(
        in_channels: i32,
        mid_channels: i32,
        out_channels: i32,
        layer_num: i32,
        kernel: i32,
        residual: bool,
        light: bool,
    ) -> MResult<Self> {
        let mut layers = Vec::new();
        for i in 0..layer_num {
            let inch = if i == 0 { in_channels } else { mid_channels };
            if light {
                layers.push(HgLayer::Light(HgLightConv::new(
                    inch,
                    mid_channels,
                    kernel,
                    Act::Relu,
                )?));
            } else {
                layers.push(HgLayer::Plain(HgConv::new(
                    inch,
                    mid_channels,
                    kernel,
                    1,
                    1,
                    Act::Relu,
                )?));
            }
        }
        let total = in_channels + layer_num * mid_channels;
        Ok(Self {
            residual,
            layers,
            aggregation: vec![
                HgConv::new(total, out_channels / 2, 1, 1, 1, Act::Relu)?,
                HgConv::new(out_channels / 2, out_channels, 1, 1, 1, Act::Relu)?,
            ],
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        for layer in self.layers.iter_mut() {
            layer.set_training(mode);
        }
        for agg in self.aggregation.iter_mut() {
            agg.set_training(mode);
        }
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let identity = x.clone();
        let mut feats: Vec<Array> = vec![x.clone()];
        let mut cur = x.clone();
        for layer in self.layers.iter_mut() {
            cur = layer.call(&cur)?;
            feats.push(cur.clone());
        }
        let refs: Vec<&Array> = feats.iter().collect();
        let mut out = ops::concatenate_axis(&refs, -1)?;
        for agg in self.aggregation.iter_mut() {
            out = agg.call(&out)?;
        }
        if self.residual {
            out = out.add(&identity)?;
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct HgStage {
    #[param]
    pub downsample: Option<HgConv>,
    #[param]
    pub blocks: Vec<HgBlock>,
}

impl HgStage {
    pub fn new(
        in_channels: i32,
        mid_channels: i32,
        out_channels: i32,
        num_blocks: i32,
        num_layers: i32,
        downsample: bool,
        light: bool,
        kernel: i32,
    ) -> MResult<Self> {
        let downsample = if downsample {
            Some(HgConv::new(
                in_channels,
                in_channels,
                3,
                2,
                in_channels,
                Act::None,
            )?)
        } else {
            None
        };
        let mut blocks = Vec::new();
        for i in 0..num_blocks {
            blocks.push(HgBlock::new(
                if i == 0 { in_channels } else { out_channels },
                mid_channels,
                out_channels,
                num_layers,
                kernel,
                i != 0,
                light,
            )?);
        }
        Ok(Self { downsample, blocks })
    }

    pub fn set_training(&mut self, mode: bool) {
        if let Some(d) = self.downsample.as_mut() {
            d.set_training(mode);
        }
        for block in self.blocks.iter_mut() {
            block.set_training(mode);
        }
    }

    pub fn call(&mut self, mut x: Array) -> MResult<Array> {
        if let Some(d) = self.downsample.as_mut() {
            x = d.call(&x)?;
        }
        for block in self.blocks.iter_mut() {
            x = block.call(&x)?;
        }
        Ok(x)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct HgStem {
    #[param]
    pub stem1: HgConv,
    #[param]
    pub stem2a: HgConv,
    #[param]
    pub stem2b: HgConv,
    #[param]
    pub stem3: HgConv,
    #[param]
    pub stem4: HgConv,
    pub pool: nn::MaxPool2d,
}

impl HgStem {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            stem1: HgConv::new(3, 32, 3, 2, 1, Act::Relu)?,
            stem2a: HgConv::new(32, 16, 2, 1, 1, Act::Relu)?,
            stem2b: HgConv::new(16, 32, 2, 1, 1, Act::Relu)?,
            stem3: HgConv::new(64, 32, 3, 2, 1, Act::Relu)?,
            stem4: HgConv::new(32, 48, 1, 1, 1, Act::Relu)?,
            pool: nn::MaxPool2d::new(2, 1),
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        self.stem1.set_training(mode);
        self.stem2a.set_training(mode);
        self.stem2b.set_training(mode);
        self.stem3.set_training(mode);
        self.stem4.set_training(mode);
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let pad_width: &[(i32, i32)] = &[(0, 0), (0, 1), (0, 1), (0, 0)];
        let e = self.stem1.call(x)?;
        let e = ops::pad(&e, pad_width, Array::from_f32(0.0), None::<mlx_rs::ops::PadMode>)?;
        let a = self.stem2a.call(&e)?;
        let a = ops::pad(&a, pad_width, Array::from_f32(0.0), None::<mlx_rs::ops::PadMode>)?;
        let a = self.stem2b.call(&a)?;
        let p = self.pool.forward(&e)?;
        self.stem4.call(&self.stem3.call(&ops::concatenate_axis(&[p, a], -1)?)?)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct HgBackbone {
    #[param]
    pub embedder: HgStem,
    #[param]
    pub encoder: HgEncoderStages,
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct HgEncoderStages {
    #[param]
    pub stages: Vec<HgStage>,
}

impl HgBackbone {
    pub fn new() -> MResult<Self> {
        let stage_in = [48, 128, 512, 1024];
        let stage_mid = [48, 96, 192, 384];
        let stage_out = [128, 512, 1024, 2048];
        let stage_blocks = [1, 1, 3, 1];
        let stage_layers = [6, 6, 6, 6];
        let stage_down = [false, true, true, true];
        let stage_light = [false, false, true, true];
        let stage_kernel = [3, 3, 5, 5];
        let mut stages = Vec::new();
        for i in 0..4 {
            stages.push(HgStage::new(
                stage_in[i],
                stage_mid[i],
                stage_out[i],
                stage_blocks[i],
                stage_layers[i],
                stage_down[i],
                stage_light[i],
                stage_kernel[i],
            )?);
        }
        Ok(Self {
            embedder: HgStem::new()?,
            encoder: HgEncoderStages { stages },
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        self.embedder.set_training(mode);
        for stage in self.encoder.stages.iter_mut() {
            stage.set_training(mode);
        }
    }

    pub fn call(&mut self, x: &Array) -> MResult<Vec<Array>> {
        let mut cur = self.embedder.call(x)?;
        let mut feats = Vec::new();
        for stage in self.encoder.stages.iter_mut() {
            cur = stage.call(cur)?;
            feats.push(cur.clone());
        }
        Ok(feats)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct Proj {
    #[param]
    pub conv: nn::Conv2d,
    #[param]
    pub bn: nn::BatchNorm,
    pub activation: Act,
}

impl Proj {
    pub fn new(
        in_channels: i32,
        out_channels: i32,
        kernel: i32,
        stride: i32,
        activation: Act,
    ) -> MResult<Self> {
        Ok(Self {
            conv: conv2d(
                in_channels,
                out_channels,
                kernel,
                stride,
                (kernel - 1) / 2,
                1,
                false,
            )?,
            bn: batch_norm(out_channels)?,
            activation,
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        self.bn.training = mode;
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let x = self.conv.forward(x)?;
        let x = self.bn.forward(&x)?;
        self.activation.apply(&x)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct RepVgg {
    #[param]
    pub conv1: Proj,
    #[param]
    pub conv2: Proj,
    pub activation: Act,
}

impl RepVgg {
    pub fn new(channels: i32, activation: Act) -> MResult<Self> {
        Ok(Self {
            conv1: Proj::new(channels, channels, 3, 1, Act::None)?,
            conv2: Proj::new(channels, channels, 1, 1, Act::None)?,
            activation,
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        self.conv1.set_training(mode);
        self.conv2.set_training(mode);
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let y = self.conv1.call(x)?.add(&self.conv2.call(x)?)?;
        self.activation.apply(&y)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct CspRep {
    #[param]
    pub conv1: Proj,
    #[param]
    pub conv2: Proj,
    #[param]
    pub bottlenecks: Vec<RepVgg>,
    #[param]
    pub conv3: Option<Proj>,
}

impl CspRep {
    pub fn new(in_channels: i32, out_channels: i32, num_blocks: i32, activation: Act) -> MResult<Self> {
        Ok(Self {
            conv1: Proj::new(in_channels, out_channels, 1, 1, activation)?,
            conv2: Proj::new(in_channels, out_channels, 1, 1, activation)?,
            bottlenecks: (0..num_blocks)
                .map(|_| RepVgg::new(out_channels, activation))
                .collect::<MResult<Vec<_>>>()?,
            conv3: None,
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        self.conv1.set_training(mode);
        self.conv2.set_training(mode);
        for b in self.bottlenecks.iter_mut() {
            b.set_training(mode);
        }
        if let Some(c) = self.conv3.as_mut() {
            c.set_training(mode);
        }
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let mut a = self.conv1.call(x)?;
        for b in self.bottlenecks.iter_mut() {
            a = b.call(&a)?;
        }
        let s = a.add(&self.conv2.call(x)?)?;
        match self.conv3.as_mut() {
            Some(c) => c.call(&s),
            None => Ok(s),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SinePe {
    pub embed_dim: i32,
    pub temperature: f32,
}

impl SinePe {
    pub fn call(&self, height: i32, width: i32) -> MResult<Array> {
        let pos_dim = self.embed_dim / 4;
        let omega = {
            let ar = ops::arange::<f32, f32>(None, pos_dim as f32, None)?;
            let base = ar
                .divide(&Array::from_f32(pos_dim as f32))?
                .multiply(&Array::from_f32(self.temperature.ln()))?
                .exp()?;
            ops::power(&base, &Array::from_f32(-1.0))?
        };
        let gh = ops::arange::<f32, f32>(None, height as f32, None)?.reshape(&[height, 1])?;
        let gw = ops::arange::<f32, f32>(None, width as f32, None)?.reshape(&[1, width])?;
        let eh = ops::broadcast_to(&gh, &[height, width])?.reshape(&[-1, 1])?.multiply(&omega.reshape(&[1, -1])?)?;
        let ew = ops::broadcast_to(&gw, &[height, width])?.reshape(&[-1, 1])?.multiply(&omega.reshape(&[1, -1])?)?;
        let pe = ops::concatenate_axis(
            &[eh.sin()?, eh.cos()?, ew.sin()?, ew.cos()?],
            1,
        )?;
        pe.expand_dims(0)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct SelfAttention {
    pub n_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    #[param]
    pub q_proj: nn::Linear,
    #[param]
    pub k_proj: nn::Linear,
    #[param]
    pub v_proj: nn::Linear,
    #[param]
    pub out_proj: nn::Linear,
}

impl SelfAttention {
    pub fn new(d: i32, n_heads: i32) -> MResult<Self> {
        let head_dim = d / n_heads;
        Ok(Self {
            n_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            q_proj: nn::LinearBuilder::new(d, d).build()?,
            k_proj: nn::LinearBuilder::new(d, d).build()?,
            v_proj: nn::LinearBuilder::new(d, d).build()?,
            out_proj: nn::LinearBuilder::new(d, d).build()?,
        })
    }

    pub fn call(&mut self, x: &Array, pos: Option<&Array>) -> MResult<Array> {
        let shape = x.shape().to_vec();
        let (b, n, d) = (shape[0], shape[1], shape[2]);
        let qk = match pos {
            Some(p) => x.add(p)?,
            None => x.clone(),
        };
        let q = self
            .q_proj
            .forward(&qk)?
            .reshape(&[b, n, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_proj
            .forward(&qk)?
            .reshape(&[b, n, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, n, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let out = mlx_rs::fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            self.scale,
            Option::<mlx_rs::fast::ScaledDotProductAttentionMask>::None,
            None::<&Array>,
        )?;
        let out = out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, n, d])?;
        self.out_proj.forward(&out)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct AifiLayer {
    #[param]
    pub self_attn: SelfAttention,
    #[param]
    pub self_attn_layer_norm: nn::LayerNorm,
    #[param]
    pub fc1: nn::Linear,
    #[param]
    pub fc2: nn::Linear,
    #[param]
    pub final_layer_norm: nn::LayerNorm,
}

impl AifiLayer {
    pub fn new(d: i32, ffn_dim: i32, n_heads: i32) -> MResult<Self> {
        Ok(Self {
            self_attn: SelfAttention::new(d, n_heads)?,
            self_attn_layer_norm: nn::LayerNormBuilder::new(d).eps(1e-5_f32).build()?,
            fc1: nn::LinearBuilder::new(d, ffn_dim).build()?,
            fc2: nn::LinearBuilder::new(ffn_dim, d).build()?,
            final_layer_norm: nn::LayerNormBuilder::new(d).eps(1e-5_f32).build()?,
        })
    }

    pub fn call(&mut self, x: &Array, pos: Option<&Array>) -> MResult<Array> {
        let r = x.clone();
        let attn_out = self.self_attn.call(x, pos)?;
        let x = self.self_attn_layer_norm.forward(&r.add(&attn_out)?)?;
        let r = x.clone();
        let hidden = self.fc1.forward(&x)?;
        let hidden = Act::Gelu.apply(&hidden)?;
        let mlp_out = self.fc2.forward(&hidden)?;
        self.final_layer_norm.forward(&r.add(&mlp_out)?)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct Aifi {
    pub position_embedding: SinePe,
    #[param]
    pub layers: Vec<AifiLayer>,
}

impl Aifi {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            position_embedding: SinePe {
                embed_dim: 256,
                temperature: 10000.0,
            },
            layers: vec![AifiLayer::new(256, 1024, 8)?],
        })
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let shape = x.shape().to_vec();
        let (b, h, w, d) = (shape[0], shape[1], shape[2], shape[3]);
        let mut seq = x.reshape(&[b, h * w, d])?;
        let pos = self.position_embedding.call(h, w)?.as_dtype(seq.dtype())?;
        for layer in self.layers.iter_mut() {
            seq = layer.call(&seq, Some(&pos))?;
        }
        seq.reshape(&[b, h, w, d])
    }
}

pub fn upsample_nearest2x(x: &Array) -> MResult<Array> {
    let x = ops::repeat_axis::<f32>(x.clone(), 2, 1)?;
    ops::repeat_axis::<f32>(x, 2, 2)
}

pub fn upsample_bilinear2x(x: &Array) -> MResult<Array> {
    fn up1d(v: &Array, axis: i32) -> MResult<Array> {
        let n = v.shape()[axis as usize];
        let first = v.take_axis(&Array::from_slice::<i32>(&[0], &[1]), axis)?;
        let left_full = ops::concatenate_axis(&[&first, v], axis)?;
        let left = left_full.take_axis(&ops::arange::<i32, i32>(None, n, None)?, axis)?;
        let last_idx = Array::from_slice::<i32>(&[n - 1], &[1]);
        let last = v.take_axis(&last_idx, axis)?;
        let right_full = ops::concatenate_axis(&[v, &last], axis)?;
        let right_idx = ops::arange::<i32, i32>(None, n, None)?.add(&Array::from_int(1))?;
        let right = right_full.take_axis(&right_idx, axis)?;
        let even = v.multiply(&Array::from_f32(0.75))?.add(&left.multiply(&Array::from_f32(0.25))?)?;
        let odd = v.multiply(&Array::from_f32(0.75))?.add(&right.multiply(&Array::from_f32(0.25))?)?;
        let stacked = ops::stack_axis(&[even, odd], axis + 1)?;
        let mut new_shape: Vec<i32> = v.shape().to_vec();
        new_shape[axis as usize] = n * 2;
        // stacked shape: [..., n, 2, ...] with 2 inserted after axis; flatten those two dims
        let mut flat_shape: Vec<i32> = Vec::new();
        for (i, s) in stacked.shape().iter().enumerate() {
            if i == axis as usize {
                flat_shape.push(n * 2);
            } else if i == axis as usize + 1 {
                continue;
            } else {
                flat_shape.push(*s);
            }
        }
        stacked.reshape(&flat_shape)
    }
    up1d(&up1d(x, 1)?, 2)
}

#[derive(Debug, Clone)]
pub enum ScaleLayer {
    Proj(Proj),
    Upsample,
}

impl ScaleLayer {
    pub fn set_training(&mut self, mode: bool) {
        if let ScaleLayer::Proj(p) = self {
            p.set_training(mode);
        }
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        match self {
            ScaleLayer::Proj(p) => p.call(x),
            ScaleLayer::Upsample => upsample_bilinear2x(x),
        }
    }
}

impl ModuleParameters for ScaleLayer {
    fn num_parameters(&self) -> usize {
        match self {
            ScaleLayer::Proj(p) => p.num_parameters(),
            ScaleLayer::Upsample => 0,
        }
    }
    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            ScaleLayer::Proj(p) => p.parameters(),
            ScaleLayer::Upsample => NestedHashMap::new(),
        }
    }
    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            ScaleLayer::Proj(p) => p.parameters_mut(),
            ScaleLayer::Upsample => NestedHashMap::new(),
        }
    }
    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            ScaleLayer::Proj(p) => p.trainable_parameters(),
            ScaleLayer::Upsample => NestedHashMap::new(),
        }
    }
    fn freeze_parameters(&mut self, recursive: bool) {
        if let ScaleLayer::Proj(p) = self {
            p.freeze_parameters(recursive);
        }
    }
    fn unfreeze_parameters(&mut self, recursive: bool) {
        if let ScaleLayer::Proj(p) = self {
            p.unfreeze_parameters(recursive);
        }
    }
    fn all_frozen(&self) -> Option<bool> {
        match self {
            ScaleLayer::Proj(p) => p.all_frozen(),
            ScaleLayer::Upsample => None,
        }
    }
    fn any_frozen(&self) -> Option<bool> {
        match self {
            ScaleLayer::Proj(p) => p.any_frozen(),
            ScaleLayer::Upsample => None,
        }
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct ScaleHead {
    #[param]
    pub layers: Vec<ScaleLayer>,
}

impl ScaleHead {
    pub fn new(in_channels: i32, feature_channels: i32, n_conv: i32, needs_upsample: bool) -> MResult<Self> {
        let mut layers = Vec::new();
        for k in 0..n_conv {
            let inch = if k == 0 { in_channels } else { feature_channels };
            layers.push(ScaleLayer::Proj(Proj::new(inch, feature_channels, 3, 1, Act::Silu)?));
            if needs_upsample {
                layers.push(ScaleLayer::Upsample);
            }
        }
        Ok(Self { layers })
    }

    pub fn set_training(&mut self, mode: bool) {
        for layer in self.layers.iter_mut() {
            layer.set_training(mode);
        }
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let mut cur = x.clone();
        for layer in self.layers.iter_mut() {
            cur = layer.call(&cur)?;
        }
        Ok(cur)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct MaskFeatFpn {
    #[param]
    pub scale_heads: Vec<ScaleHead>,
    #[param]
    pub output_conv: Proj,
}

impl MaskFeatFpn {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            scale_heads: vec![
                ScaleHead::new(256, 64, 1, false)?,
                ScaleHead::new(256, 64, 1, true)?,
                ScaleHead::new(256, 64, 2, true)?,
            ],
            output_conv: Proj::new(64, 64, 3, 1, Act::Silu)?,
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        for head in self.scale_heads.iter_mut() {
            head.set_training(mode);
        }
        self.output_conv.set_training(mode);
    }

    pub fn call(&mut self, pan_maps: &[Array]) -> MResult<Array> {
        let mut out = self.scale_heads[0].call(&pan_maps[0])?;
        for (head, feat) in self.scale_heads.iter_mut().skip(1).zip(pan_maps.iter().skip(1)) {
            out = out.add(&head.call(feat)?)?;
        }
        self.output_conv.call(&out)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct MaskOutput {
    #[param]
    pub base_conv: Proj,
    #[param]
    pub conv: nn::Conv2d,
}

impl MaskOutput {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            base_conv: Proj::new(64, 64, 3, 1, Act::Silu)?,
            conv: conv2d(64, 32, 1, 1, 0, 1, true)?,
        })
    }

    pub fn set_training(&mut self, mode: bool) {
        self.base_conv.set_training(mode);
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let x = self.base_conv.call(x)?;
        self.conv.forward(&x)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct HybridEncoder {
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
    #[param]
    pub mask_feature_head: MaskFeatFpn,
    #[param]
    pub encoder_mask_lateral: Proj,
    #[param]
    pub encoder_mask_output: MaskOutput,
}

impl HybridEncoder {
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
            mask_feature_head: MaskFeatFpn::new()?,
            encoder_mask_lateral: Proj::new(128, 64, 3, 1, Act::Silu)?,
            encoder_mask_output: MaskOutput::new()?,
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
        self.mask_feature_head.set_training(mode);
        self.encoder_mask_lateral.set_training(mode);
        self.encoder_mask_output.set_training(mode);
    }

    pub fn call(&mut self, feats_in: &mut [Array], x4_feat: &Array) -> MResult<(Vec<Array>, Array)> {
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

        let mut mask_feat = self.mask_feature_head.call(&pan)?;
        mask_feat = upsample_bilinear2x(&mask_feat)?;
        mask_feat = mask_feat.add(&self.encoder_mask_lateral.call(x4_feat)?)?;
        mask_feat = self.encoder_mask_output.call(&mask_feat)?;
        Ok((pan, mask_feat))
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct MlpHead {
    pub num_layers: i32,
    #[param]
    pub layers: Vec<nn::Linear>,
}

impl MlpHead {
    pub fn new(input_dim: i32, hidden_dim: i32, output_dim: i32, num_layers: i32) -> MResult<Self> {
        let mut dims = vec![input_dim];
        for _ in 0..num_layers - 1 {
            dims.push(hidden_dim);
        }
        dims.push(output_dim);
        let layers = dims
            .windows(2)
            .map(|w| nn::LinearBuilder::new(w[0], w[1]).build())
            .collect::<MResult<Vec<_>>>()?;
        Ok(Self { num_layers, layers })
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let mut cur = x.clone();
        for (i, layer) in self.layers.iter_mut().enumerate() {
            cur = layer.forward(&cur)?;
            if (i as i32) < self.num_layers - 1 {
                cur = Act::Relu.apply(&cur)?;
            }
        }
        Ok(cur)
    }
}

pub fn grid_sample(x: &Array, grid: &Array) -> MResult<Array> {
    let shape = x.shape().to_vec();
    let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
    let gshape = grid.shape().to_vec();
    let (gn, gm) = (gshape[1], gshape[2]);
    let gx = grid.index((.., .., .., 0)).as_type::<f32>()?;
    let gy = grid.index((.., .., .., 1)).as_type::<f32>()?;
    let ix = gx.add(&Array::from_f32(1.0))?.multiply(&Array::from_f32(w as f32))?.add(&Array::from_f32(-1.0))?.divide(&Array::from_f32(2.0))?;
    let iy = gy.add(&Array::from_f32(1.0))?.multiply(&Array::from_f32(h as f32))?.add(&Array::from_f32(-1.0))?.divide(&Array::from_f32(2.0))?;
    let ix0 = ix.floor()?.as_type::<i32>()?;
    let iy0 = iy.floor()?.as_type::<i32>()?;
    let ix1 = ix0.add(&Array::from_int(1))?;
    let iy1 = iy0.add(&Array::from_int(1))?;
    let ix0f = ix0.as_type::<f32>()?;
    let iy0f = iy0.as_type::<f32>()?;
    let ix1f = ix1.as_type::<f32>()?;
    let iy1f = iy1.as_type::<f32>()?;
    let dx0 = ix1f.subtract(&ix)?;
    let dx1 = ix.subtract(&ix0f)?;
    let dy0 = iy1f.subtract(&iy)?;
    let dy1 = iy.subtract(&iy0f)?;
    let wa = dx0.multiply(&dy0)?;
    let wb = dx1.multiply(&dy0)?;
    let wc = dx0.multiply(&dy1)?;
    let wd = dx1.multiply(&dy1)?;

    let x_flat = x.reshape(&[b * h * w, c])?;
    let b_off = ops::arange::<i32, i32>(None, b, None)?.reshape(&[b, 1, 1])?.multiply(&Array::from_int(h * w))?;
    let gather = |yy: &Array, xx: &Array| -> MResult<Array> {
        let valid = yy
            .ge(&Array::from_int(0))?
            .as_type::<f32>()?
            .multiply(&yy.le(&Array::from_int(h - 1))?.as_type::<f32>()?)?
            .multiply(&xx.ge(&Array::from_int(0))?.as_type::<f32>()?)?
            .multiply(&xx.le(&Array::from_int(w - 1))?.as_type::<f32>()?)?;
        let yy_c = ops::clip(yy, (0, h - 1))?;
        let xx_c = ops::clip(xx, (0, w - 1))?;
        let idx = yy_c.multiply(&Array::from_int(w))?.add(&xx_c)?.add(&b_off)?;
        let vals = x_flat.take_axis(&idx.reshape(&[-1])?, 0)?;
        let vals = vals.reshape(&[b, gn, gm, c])?;
        let valid_f = valid.expand_dims(-1)?;
        vals.multiply(&valid_f)
    };
    let out = wa
        .expand_dims(-1)?
        .multiply(&gather(&iy0, &ix0)?)?
        .add(&wb.expand_dims(-1)?.multiply(&gather(&iy0, &ix1)?)?)?
        .add(&wc.expand_dims(-1)?.multiply(&gather(&iy1, &ix0)?)?)?
        .add(&wd.expand_dims(-1)?.multiply(&gather(&iy1, &ix1)?)?)?;
    Ok(out)
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct MsDeformableAttention {
    pub n_heads: i32,
    pub n_levels: i32,
    pub n_points: i32,
    pub head_dim: i32,
    #[param]
    pub sampling_offsets: nn::Linear,
    #[param]
    pub attention_weights: nn::Linear,
    #[param]
    pub value_proj: nn::Linear,
    #[param]
    pub output_proj: nn::Linear,
}

impl MsDeformableAttention {
    pub fn new() -> MResult<Self> {
        let d = 256;
        let (n_heads, n_levels, n_points) = (8, 3, 4);
        let head_dim = d / n_heads;
        Ok(Self {
            n_heads,
            n_levels,
            n_points,
            head_dim,
            sampling_offsets: nn::LinearBuilder::new(d, n_heads * n_levels * n_points * 2).build()?,
            attention_weights: nn::LinearBuilder::new(d, n_heads * n_levels * n_points).build()?,
            value_proj: nn::LinearBuilder::new(d, d).build()?,
            output_proj: nn::LinearBuilder::new(d, d).build()?,
        })
    }

    pub fn call(
        &mut self,
        query: &Array,
        reference_points: &Array,
        value: &Array,
        spatial_shapes: &[(i32, i32)],
        position_embeddings: Option<&Array>,
    ) -> MResult<Array> {
        let query = match position_embeddings {
            Some(p) => query.add(p)?,
            None => query.clone(),
        };
        let shape = query.shape().to_vec();
        let (b, q, d) = (shape[0], shape[1], shape[2]);
        let (n_heads, n_levels, n_points) = (self.n_heads, self.n_levels, self.n_points);
        let seq_len = value.shape()[1];
        let v = self
            .value_proj
            .forward(value)?
            .reshape(&[b, seq_len, n_heads, self.head_dim])?;
        let offsets = self
            .sampling_offsets
            .forward(&query)?
            .reshape(&[b, q, n_heads, n_levels * n_points, 2])?;
        let attn_raw = self
            .attention_weights
            .forward(&query)?
            .reshape(&[b, q, n_heads, n_levels * n_points])?;
        let attn = ops::softmax_axis(&attn_raw, -1, false)?;
        let ref_xy = reference_points.index((.., .., .., 0..2)).expand_dims(2)?;
        let ref_wh = reference_points.index((.., .., .., 2..4)).expand_dims(2)?;
        let loc = ref_xy.add(
            &offsets
                .divide(&Array::from_f32(n_points as f32))?
                .multiply(&ref_wh)?
                .multiply(&Array::from_f32(0.5))?,
        )?;
        let point_indices: Vec<i32> = (1..n_levels).map(|i| i * n_points).collect();
        let loc_levels = loc.split_axis(&point_indices, -2)?;
        let mut v_start = 0;
        let mut sampled_parts: Vec<Array> = Vec::new();
        for (lvl, (h, w)) in spatial_shapes.iter().enumerate() {
            let s = h * w;
            let v_l = v
                .index((.., v_start..v_start + s, .., ..))
                .reshape(&[b, *h, *w, n_heads, self.head_dim])?
                .transpose_axes(&[0, 3, 1, 2, 4])?
                .reshape(&[b * n_heads, *h, *w, self.head_dim])?;
            v_start += s;
            let samp = loc_levels[lvl]
                .transpose_axes(&[0, 2, 1, 3, 4])?
                .reshape(&[b * n_heads, q, n_points, 2])?;
            let grid = samp.multiply(&Array::from_f32(2.0))?.add(&Array::from_f32(-1.0))?;
            sampled_parts.push(grid_sample(&v_l, &grid)?);
        }
        let refs: Vec<&Array> = sampled_parts.iter().collect();
        let sampled = ops::concatenate_axis(&refs, -2)?;
        let w = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b * n_heads, q, n_levels * n_points])?;
        let out = sampled.multiply(&w.expand_dims(-1)?)?.sum_axis(-2, false)?;
        let out = out
            .reshape(&[b, n_heads, q, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, q, d])?;
        self.output_proj.forward(&out)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct DecoderLayer {
    #[param]
    pub self_attn: SelfAttention,
    #[param]
    pub self_attn_layer_norm: nn::LayerNorm,
    #[param]
    pub encoder_attn: MsDeformableAttention,
    #[param]
    pub encoder_attn_layer_norm: nn::LayerNorm,
    #[param]
    pub fc1: nn::Linear,
    #[param]
    pub fc2: nn::Linear,
    #[param]
    pub final_layer_norm: nn::LayerNorm,
}

impl DecoderLayer {
    pub fn new() -> MResult<Self> {
        let d = 256;
        Ok(Self {
            self_attn: SelfAttention::new(d, 8)?,
            self_attn_layer_norm: nn::LayerNormBuilder::new(d).eps(1e-5_f32).build()?,
            encoder_attn: MsDeformableAttention::new()?,
            encoder_attn_layer_norm: nn::LayerNormBuilder::new(d).eps(1e-5_f32).build()?,
            fc1: nn::LinearBuilder::new(d, 1024).build()?,
            fc2: nn::LinearBuilder::new(1024, d).build()?,
            final_layer_norm: nn::LayerNormBuilder::new(d).eps(1e-5_f32).build()?,
        })
    }

    pub fn call(
        &mut self,
        x: &Array,
        pos: &Array,
        memory: &Array,
        reference_points: &Array,
        spatial_shapes: &[(i32, i32)],
    ) -> MResult<Array> {
        let r = x.clone();
        let attn_out = self.self_attn.call(x, Some(pos))?;
        let x = self.self_attn_layer_norm.forward(&r.add(&attn_out)?)?;
        let r = x.clone();
        let enc_out = self
            .encoder_attn
            .call(&x, reference_points, memory, spatial_shapes, Some(pos))?;
        let x = self.encoder_attn_layer_norm.forward(&r.add(&enc_out)?)?;
        let r = x.clone();
        let hidden = self.fc1.forward(&x)?;
        let hidden = Act::Relu.apply(&hidden)?;
        let mlp_out = self.fc2.forward(&hidden)?;
        self.final_layer_norm.forward(&r.add(&mlp_out)?)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct GlobalPointer {
    pub head_size: i32,
    #[param]
    pub dense: nn::Linear,
}

impl GlobalPointer {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            head_size: 64,
            dense: nn::LinearBuilder::new(256, 128).build()?,
        })
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let shape = x.shape().to_vec();
        let (b, q) = (shape[0], shape[1]);
        let qk = self
            .dense
            .forward(x)?
            .reshape(&[b, q, 2, self.head_size])?;
        let queries = qk.index((.., .., 0, ..));
        let keys = qk.index((.., .., 1, ..));
        let scores = ops::matmul(&queries, &keys.transpose_axes(&[0, 2, 1])?)?
            .divide(&Array::from_f32((self.head_size as f32).sqrt()))?;
        let ones = ops::ones::<f32>(&[q, q])?;
        let tril_mask = ops::tril(&ones, 0)?.gt(&Array::from_f32(0.5))?;
        let masked = ops::r#where(
            &tril_mask.expand_dims(0)?,
            &Array::from_f32(-1e4),
            &scores,
        )?;
        Ok(masked)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct Decoder {
    #[param]
    pub layers: Vec<DecoderLayer>,
    #[param]
    pub query_pos_head: MlpHead,
}

impl Decoder {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            layers: (0..6).map(|_| DecoderLayer::new()).collect::<MResult<Vec<_>>>()?,
            query_pos_head: MlpHead::new(4, 512, 256, 2)?,
        })
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct EncOutput {
    #[param]
    pub fc: nn::Linear,
    #[param]
    pub ln: nn::LayerNorm,
}

impl EncOutput {
    pub fn new() -> MResult<Self> {
        Ok(Self {
            fc: nn::LinearBuilder::new(256, 256).build()?,
            ln: nn::LayerNormBuilder::new(256).eps(1e-5_f32).build()?,
        })
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let x = self.fc.forward(x)?;
        self.ln.forward(&x)
    }
}

pub fn inverse_sigmoid(x: &Array) -> MResult<Array> {
    let clipped = ops::clip(x, (0.0f32, 1.0f32))?;
    let x1 = ops::clip(&clipped, (1e-5f32, 1.0f32))?;
    let x2 = ops::clip(
        &clipped.multiply(&Array::from_f32(-1.0))?.add(&Array::from_f32(1.0))?,
        (1e-5f32, 1.0f32),
    )?;
    x1.divide(&x2)?.log()
}

pub fn mask_to_box_coordinate(mask: &Array) -> MResult<Array> {
    let shape = mask.shape().to_vec();
    let (b, q, h, w) = (shape[0], shape[1], shape[2], shape[3]);
    let m = mask.reshape(&[b, q, h * w])?;
    let xs_1d = ops::arange::<f32, f32>(None, w as f32, None)?;
    let xs = ops::tile(&xs_1d.reshape(&[1, 1, w])?, &[b, q, h])?.reshape(&[b, q, h * w])?;
    let ys_1d = ops::arange::<f32, f32>(None, h as f32, None)?.reshape(&[1, 1, h, 1])?;
    let ys = ops::broadcast_to(&ys_1d, &[b, q, h, w])?.reshape(&[b, q, h * w])?;
    let mf = m.as_type::<f32>()?;
    let big = Array::from_f32(16777216.0);
    let prod = |a: &Array| a.multiply(&mf);
    let x_max = prod(&xs)?.max_axis(-1, false)?.add(&Array::from_f32(1.0))?;
    let y_max = prod(&ys)?.max_axis(-1, false)?.add(&Array::from_f32(1.0))?;
    let mask_bool = mf.gt(&Array::from_f32(0.0))?;
    let x_min = ops::r#where(&mask_bool, &xs, &big)?.min_axis(-1, false)?;
    let y_min = ops::r#where(&mask_bool, &ys, &big)?.min_axis(-1, false)?;
    let nonempty = mf.max_axis(-1, false)?;
    let dims = Array::from_slice::<f32>(&[w as f32, h as f32, w as f32, h as f32], &[1, 1, 4]);
    let stacked = ops::stack_axis(&[x_min, y_min, x_max, y_max], -1)?;
    let boxed = stacked.divide(&dims)?.multiply(&nonempty.expand_dims(-1)?)?;
    let x0 = boxed.index((.., .., 0));
    let y0 = boxed.index((.., .., 1));
    let x1 = boxed.index((.., .., 2));
    let y1 = boxed.index((.., .., 3));
    let cx = x0.add(&x1)?.divide(&Array::from_f32(2.0))?;
    let cy = y0.add(&y1)?.divide(&Array::from_f32(2.0))?;
    let bw = x1.add(&x0.multiply(&Array::from_f32(-1.0))?)?;
    let bh = y1.add(&y0.multiply(&Array::from_f32(-1.0))?)?;
    ops::stack_axis(&[cx, cy, bw, bh], -1)
}

pub fn generate_anchors(spatial_shapes: &[(i32, i32)]) -> MResult<(Array, Array)> {
    let eps = 0.01f32;
    let mut per_level: Vec<Array> = Vec::new();
    for (level, (h, w)) in spatial_shapes.iter().enumerate() {
        let gx = ops::arange::<f32, f32>(None, *w as f32, None)?
            .add(&Array::from_f32(0.5))?
            .divide(&Array::from_f32(*w as f32))?
            .reshape(&[1, 1, *w])?;
        let gy = ops::arange::<f32, f32>(None, *h as f32, None)?
            .add(&Array::from_f32(0.5))?
            .divide(&Array::from_f32(*h as f32))?
            .reshape(&[1, *h, 1])?;
        let cx = ops::broadcast_to(&gx, &[1, *h, *w])?.reshape(&[1, *h, *w, 1])?;
        let cy = ops::broadcast_to(&gy, &[1, *h, *w])?.reshape(&[1, *h, *w, 1])?;
        let wh_val = 0.05f32 * (2.0f32).powi(level as i32);
        let wh = ops::full::<f32>(&[1, *h, *w, 1], &Array::from_f32(wh_val))?;
        let level_anchors = ops::concatenate_axis(&[cx, cy, wh.clone(), wh], -1)?;
        per_level.push(level_anchors.reshape(&[1, h * w, 4])?);
    }
    let refs: Vec<&Array> = per_level.iter().collect();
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

#[derive(Debug, Clone, Deserialize)]
pub struct LayoutConfigFile {
    pub id2label: HashMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct LayoutBox {
    pub bbox: [f32; 4],
    pub label: String,
    pub reading_order: i32,
    pub score: f32,
}

/// 未四舍五入的检测框：bbox 为归一化 [x0, y0, x1, y1]，score 为 sigmoid 概率。
#[derive(Debug, Clone)]
pub struct RawLayoutBox {
    pub cls_id: i32,
    pub score: f32,
    pub bbox: [f32; 4],
    pub reading_order: i32,
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct LayoutModel {
    pub config_id2label: HashMap<i32, String>,
    #[param]
    pub backbone: HgBackbone,
    #[param]
    pub encoder_input_proj: Vec<Proj>,
    #[param]
    pub encoder: HybridEncoder,
    #[param]
    pub enc_output: EncOutput,
    #[param]
    pub enc_score_head: nn::Linear,
    #[param]
    pub enc_bbox_head: MlpHead,
    #[param]
    pub decoder_input_proj: Vec<Proj>,
    #[param]
    pub decoder: Decoder,
    #[param]
    pub decoder_order_head: Vec<nn::Linear>,
    #[param]
    pub decoder_global_pointer: GlobalPointer,
    #[param]
    pub decoder_norm: nn::LayerNorm,
    #[param]
    pub mask_query_head: MlpHead,
}

impl LayoutModel {
    pub fn new(id2label: HashMap<i32, String>) -> MResult<Self> {
        Ok(Self {
            config_id2label: id2label,
            backbone: HgBackbone::new()?,
            encoder_input_proj: vec![
                Proj::new(512, 256, 1, 1, Act::None)?,
                Proj::new(1024, 256, 1, 1, Act::None)?,
                Proj::new(2048, 256, 1, 1, Act::None)?,
            ],
            encoder: HybridEncoder::new()?,
            enc_output: EncOutput::new()?,
            enc_score_head: nn::LinearBuilder::new(256, 25).build()?,
            enc_bbox_head: MlpHead::new(256, 256, 4, 3)?,
            decoder_input_proj: vec![
                Proj::new(256, 256, 1, 1, Act::None)?,
                Proj::new(256, 256, 1, 1, Act::None)?,
                Proj::new(256, 256, 1, 1, Act::None)?,
            ],
            decoder: Decoder::new()?,
            decoder_order_head: (0..6)
                .map(|_| nn::LinearBuilder::new(256, 256).build())
                .collect::<MResult<Vec<_>>>()?,
            decoder_global_pointer: GlobalPointer::new()?,
            decoder_norm: nn::LayerNormBuilder::new(256).eps(1e-5_f32).build()?,
            mask_query_head: MlpHead::new(256, 256, 32, 3)?,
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

    pub fn raw_boxes(
        &mut self,
        image: &image::DynamicImage,
        conf: f32,
    ) -> Result<Vec<RawLayoutBox>> {
        let resized = image::imageops::resize(
            &image.to_rgb8(),
            1024,
            1024,
            image::imageops::FilterType::CatmullRom,
        );
        let raw: Vec<u8> = resized.pixels().flat_map(|p| p.0).collect();
        let x = Array::from_slice::<u8>(&raw, &[1024, 1024, 3])
            .as_type::<f32>()?
            .divide(&Array::from_f32(255.0))?
            .expand_dims(0)?;
        let (mut logits, mut boxes, mut order_logits) = self.forward(&x)?;
        logits.eval()?;
        boxes.eval()?;
        order_logits.eval()?;
        let logits_f = logits.as_type::<f32>()?;
        let boxes_f = boxes.as_type::<f32>()?;
        let num_queries = 300usize;
        let num_labels = 25usize;
        let logits_data = logits_f.as_slice::<f32>().to_vec();
        let boxes_data = boxes_f.as_slice::<f32>().to_vec();
        drop(&mut logits);
        drop(&mut boxes);

        let mut keep: Vec<usize> = Vec::new();
        let mut labels: Vec<usize> = Vec::new();
        let mut bests: Vec<f32> = Vec::new();
        for qi in 0..num_queries {
            let row = &logits_data[qi * num_labels..(qi + 1) * num_labels];
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (ci, v) in row.iter().enumerate() {
                let s = 1.0 / (1.0 + (-v).exp());
                if s > best_val {
                    best_val = s;
                    best_idx = ci;
                }
            }
            if best_val > conf {
                keep.push(qi);
                labels.push(best_idx);
                bests.push(best_val);
            }
        }
        if keep.is_empty() {
            return Ok(Vec::new());
        }
        let keep_arr = Array::from_slice::<i32>(
            &keep.iter().map(|k| *k as i32).collect::<Vec<_>>(),
            &[keep.len() as i32],
        );
        let sub = order_logits
            .index((0, .., ..))
            .take_axis(&keep_arr, 0)?
            .take_axis(&keep_arr, 1)?;
        let sequence = decode_order(&sub)?;
        let mut rank = vec![0i32; sequence.len()];
        for (r, pos) in sequence.iter().enumerate() {
            rank[*pos as usize] = r as i32 + 1;
        }
        let mut out = Vec::new();
        for (j, qi) in keep.iter().enumerate() {
            let cx = boxes_data[qi * 4];
            let cy = boxes_data[qi * 4 + 1];
            let w = boxes_data[qi * 4 + 2];
            let h = boxes_data[qi * 4 + 3];
            let x0 = cx - w / 2.0;
            let y0 = cy - h / 2.0;
            let x1 = cx + w / 2.0;
            let y1 = cy + h / 2.0;
            out.push(RawLayoutBox {
                cls_id: labels[j] as i32,
                score: bests[j],
                bbox: [x0, y0, x1, y1],
                reading_order: rank[j],
            });
        }
        Ok(out)
    }

    pub fn detect(&mut self, image: &image::DynamicImage, conf: f32) -> Result<Vec<LayoutBox>> {
        let raw = self.raw_boxes(image, conf)?;
        let round1 = |v: f32| (v * 10000.0).round_ties_even() / 10.0;
        let round3 = |v: f32| (v * 1000.0).round_ties_even() / 1000.0;
        Ok(raw
            .into_iter()
            .map(|b| LayoutBox {
                bbox: [
                    round1(b.bbox[1]),
                    round1(b.bbox[0]),
                    round1(b.bbox[3]),
                    round1(b.bbox[2]),
                ],
                label: self
                    .config_id2label
                    .get(&b.cls_id)
                    .cloned()
                    .unwrap_or_else(|| b.cls_id.to_string()),
                reading_order: b.reading_order,
                score: round3(b.score),
            })
            .collect())
    }

    fn forward(&mut self, pixel_values: &Array) -> MResult<(Array, Array, Array)> {
        let feats = self.backbone.call(pixel_values)?;
        if debug_stats_enabled() {
            for (i, f) in feats.iter().enumerate() {
                print_stats(&format!("layout.backbone.{i}"), f);
            }
        }
        let x4 = feats[0].clone();
        let mut proj_feats: Vec<Array> = Vec::new();
        for (i, p) in self.encoder_input_proj.iter_mut().enumerate() {
            proj_feats.push(p.call(&feats[i + 1])?);
        }
        let (pan, mask_feat) = self.encoder.call(&mut proj_feats, &x4)?;
        if debug_stats_enabled() {
            for (i, f) in pan.iter().enumerate() {
                print_stats(&format!("layout.pan.{i}"), f);
            }
            print_stats("layout.mask_feat", &mask_feat);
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
        let (anchors, valid_mask) = generate_anchors(&spatial_shapes)?;
        let anchors = anchors.as_dtype(flat.dtype())?;
        let memory = valid_mask.multiply(&flat)?;
        let output_memory = self.enc_output.call(&memory)?;
        if debug_stats_enabled() {
            print_stats("layout.flat", &flat);
            print_stats("layout.output_memory", &output_memory);
        }
        let enc_class = self.enc_score_head.forward(&output_memory)?;
        let enc_bbox = self.enc_bbox_head.call(&output_memory)?;
        let enc_coord = enc_bbox.add(&anchors)?;
        let neg_max = enc_class
            .max_axis(-1, false)?
            .multiply(&Array::from_f32(-1.0))?;
        let sorted = mlx_rs::argsort_axis!(&neg_max, 1)?;
        let topk = sorted.index((.., 0..300));
        let gather4 = ops::broadcast_to(&topk.expand_dims(-1)?, &[b, 300, 4])?;
        let mut ref_unact = enc_coord.take_along_axis(&gather4, 1)?;
        let gather_d = ops::broadcast_to(&topk.expand_dims(-1)?, &[b, 300, 256])?;
        let target = output_memory
            .take_along_axis(&gather_d, 1)?;
        if debug_stats_enabled() {
            print_stats("layout.enc_class", &enc_class);
            print_stats(
                "layout.topk10",
                &topk.index((.., 0..10)).as_type::<f32>()?,
            );
            print_stats("layout.target", &target);
        }

        let out_q0 = self.decoder_norm.forward(&target)?;
        let mq = self.mask_query_head.call(&out_q0)?;
        if debug_stats_enabled() {
            print_stats("layout.out_q0", &out_q0);
            print_stats("layout.mq", &mq);
            print_stats("layout.valid_sum", &valid_mask.as_type::<f32>()?);
        }
        let mf_shape = mask_feat.shape().to_vec();
        let (mb, mh, mw) = (mf_shape[0], mf_shape[1], mf_shape[2]);
        let enc_masks = ops::matmul(
            &mq,
            &mask_feat
                .reshape(&[mb, mh * mw, -1])?
                .transpose_axes(&[0, 2, 1])?,
        )?
        .reshape(&[mb, 300, mh, mw])?;
        let mask_bool = enc_masks.gt(&Array::from_f32(0.0))?;
        ref_unact = inverse_sigmoid(&mask_to_box_coordinate(&mask_bool)?)?;
        if debug_stats_enabled() {
            print_stats("layout.enc_masks", &enc_masks);
            print_stats("layout.ref_points", &ref_unact);
        }

        let mut reference = ops::sigmoid(&ref_unact)?;
        let mut tgt = target;
        let mut last_logits = Array::from_f32(0.0);
        let mut last_refs = reference.clone();
        let mut last_order = Array::from_f32(0.0);
        for idx in 0..self.decoder.layers.len() {
            let pos = self.decoder.query_pos_head.call(&reference)?;
            let ref4 = reference.expand_dims(2)?;
            let hidden = self.decoder.layers[idx].call(
                &tgt,
                &pos,
                &flat,
                &ref4,
                &spatial_shapes,
            )?;
            tgt = hidden.clone();
            let new_ref_unact = inverse_sigmoid(&reference)?;
            let new_ref_raw = self.enc_bbox_head.call(&hidden)?.add(&new_ref_unact)?;
            let new_ref = ops::sigmoid(&new_ref_raw)?;
            reference = new_ref;
            let out_q = self.decoder_norm.forward(&hidden)?;
            last_logits = self.enc_score_head.forward(&out_q)?;
            last_refs = reference.clone();
            let order_in = self.decoder_order_head[idx].forward(&out_q)?;
            last_order = self.decoder_global_pointer.call(&order_in)?;
            if debug_stats_enabled() {
                print_stats(&format!("layout.dec_layers.{idx}"), &hidden);
            }
        }
        print_stats("layout.logits", &last_logits);
        print_stats("layout.boxes", &last_refs);
        print_stats("layout.order_logits", &last_order);
        Ok((last_logits, last_refs, last_order))
    }
}

pub fn decode_order(scores: &Array) -> MResult<Vec<i32>> {
    let sc = ops::sigmoid(scores)?;
    let upper = ops::triu(&sc, 1)?.sum_axis(0, false)?;
    let lower_src = ops::tril(
        &Array::from_f32(1.0).add(&sc.t().multiply(&Array::from_f32(-1.0))?)?,
        -1,
    )?;
    let lower = lower_src.sum_axis(0, false)?;
    let votes = upper.add(&lower)?;
    let order = mlx_rs::argsort!(&votes)?;
    order.eval()?;
    if debug_stats_enabled() {
        print_stats("layout.order_votes", &votes);
    }
    let v = order.as_type::<i32>()?;
    Ok(v.as_slice::<i32>().to_vec())
}

#[allow(dead_code)]
fn _unused_newaxis(_a: &Array) -> Array {
    _a.index(NewAxis)
}
