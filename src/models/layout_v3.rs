use std::collections::HashMap;

use mlx_rs::{
    builder::Builder,
    error::Exception,
    macros::ModuleParameters,
    module::{Module, ModuleParamMut, ModuleParamRef, ModuleParameters},
    nn,
    ops::{self, indexing::IndexOp},
    Array,
};
use serde::Deserialize;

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
