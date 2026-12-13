use std::path::Path;

use anyhow::{Context, Result};
use image::{DynamicImage, GenericImageView, ImageBuffer, imageops::FilterType};
use mlx_rs::{
    builder::Builder,
    error::Exception,
    fast::ScaledDotProductAttentionMask,
    macros::ModuleParameters,
    module::{Module, ModuleParametersExt, Param},
    nn,
    ops::{
        self,
        indexing::{IndexOp, IntoStrideBy, NewAxis},
    },
    Array, Dtype,
};
use serde::Deserialize;

pub type MResult<T> = std::result::Result<T, Exception>;

/// 8bit affine 量化线性层（group_size=64，与 mlx-community 8bit 权重一致）。
#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct QLinear {
    pub group_size: i32,
    pub bits: i32,
    #[param]
    pub weight: Param<Array>,
    #[param]
    pub scales: Param<Array>,
    #[param]
    pub biases: Param<Array>,
    #[param]
    pub bias: Param<Option<Array>>,
}

impl QLinear {
    pub fn new(input_dims: i32, output_dims: i32, with_bias: bool) -> MResult<Self> {
        let groups = input_dims / 64;
        Ok(Self {
            group_size: 64,
            bits: 8,
            weight: Param::new(ops::zeros_dtype(
                &[output_dims, input_dims],
                Dtype::Uint8,
            )?),
            scales: Param::new(ops::zeros_dtype(&[output_dims, groups], Dtype::Bfloat16)?),
            biases: Param::new(ops::zeros_dtype(&[output_dims, groups], Dtype::Bfloat16)?),
            bias: Param::new(if with_bias {
                Some(ops::zeros_dtype(&[output_dims], Dtype::Bfloat16)?)
            } else {
                None
            }),
        })
    }

    pub fn forward(&mut self, x: &Array) -> MResult<Array> {
        let mut out = ops::quantized_matmul(
            x,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            true,
            self.group_size,
            self.bits,
        )?;
        if let Some(bias) = self.bias.value.as_ref() {
            out = out.add(bias)?;
        }
        Ok(out)
    }

    pub fn training_mode(&mut self, _mode: bool) {}
}

/// 8bit affine 量化嵌入表（group_size=64）。
#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct QEmbedding {
    pub group_size: i32,
    pub bits: i32,
    #[param]
    pub weight: Param<Array>,
    #[param]
    pub scales: Param<Array>,
    #[param]
    pub biases: Param<Array>,
}

impl QEmbedding {
    pub fn new(num_embeddings: i32, dims: i32) -> MResult<Self> {
        let groups = dims / 64;
        Ok(Self {
            group_size: 64,
            bits: 8,
            weight: Param::new(ops::zeros_dtype(&[num_embeddings, dims], Dtype::Uint8)?),
            scales: Param::new(ops::zeros_dtype(
                &[num_embeddings, groups],
                Dtype::Bfloat16,
            )?),
            biases: Param::new(ops::zeros_dtype(
                &[num_embeddings, groups],
                Dtype::Bfloat16,
            )?),
        })
    }

    pub fn forward(&mut self, x: &Array) -> MResult<Array> {
        let shape = x.shape().to_vec();
        let flat = x.flatten(None::<i32>, None::<i32>)?;
        let w = self.weight.index(&flat);
        let scales = self.scales.index(&flat);
        let biases = self.biases.index(&flat);
        let out = ops::dequantize(&w, &scales, &biases, self.group_size, self.bits)?;
        let mut ret_shape = shape.clone();
        ret_shape.push(-1);
        out.reshape(&ret_shape)
    }

    pub fn training_mode(&mut self, _mode: bool) {}
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_channels: i32,
    pub image_size: i32,
    pub patch_size: i32,
    pub layer_norm_eps: f32,
    pub spatial_merge_size: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    pub mrope_section: [i32; 3],
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub vision_config: VisionConfig,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub vocab_size: i32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub head_dim: i32,
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
    pub eos_token_id: i32,
    pub rope_scaling: RopeScaling,
}

pub fn debug_stats_enabled() -> bool {
    std::env::var_os("DOCKIT_DEBUG_STATS").is_some()
}

pub fn print_stats(name: &str, arr: &Array) {
    if !debug_stats_enabled() {
        return;
    }
    let flat = match arr.as_type::<f32>().and_then(|a| a.reshape(&[-1])) {
        Ok(a) => a,
        Err(_) => return,
    };
    if flat.eval().is_err() {
        return;
    }
    let data = flat.as_slice::<f32>();
    if data.is_empty() {
        tracing::debug!("[stats] {name}: empty shape={:?}", arr.shape());
        return;
    }
    let n = data.len() as f64;
    let mean = data.iter().map(|v| *v as f64).sum::<f64>() / n;
    let var = data.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n;
    let max_abs = data.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let argmax_abs = data
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    tracing::debug!(
        "[stats] {name}: shape={:?} dtype={:?} mean={mean:.6} std={:.6} max_abs={max_abs:.6} argmax_abs={argmax_abs} argmax_val={:.6}",
        arr.shape(),
        arr.dtype(),
        var.sqrt(),
        data[argmax_abs]
    );
}

fn arange_i32(stop: i32) -> MResult<Array> {
    ops::arange::<i32, i32>(None, stop, None)
}

fn arange_f32(stop: i32) -> MResult<Array> {
    ops::arange::<f32, f32>(None, stop as f32, None)
}

fn rotate_half(x: &Array) -> MResult<Array> {
    let half = x.shape()[x.ndim() - 1] / 2;
    let axis = x.ndim() as i32 - 1;
    let parts = x.split_axis(&[half], axis)?;
    let x1 = &parts[0];
    let x2 = &parts[1];
    let neg_x2 = x2.negative()?;
    ops::concatenate_axis(&[neg_x2, x1.clone()], axis)
}

fn bilinear_interpolate(image: &Array, new_height: i32, new_width: i32) -> MResult<Array> {
    let in_h = image.shape()[0];
    let in_w = image.shape()[1];
    let extra_dims = image.ndim() - 2;

    let row_positions = if new_height == 1 {
        Array::from_slice::<f32>(&[0.0], &[1])
    } else {
        (arange_f32(new_height)?.add(&Array::from_f32(0.5))?
            .multiply(&Array::from_f32(in_h as f32 / new_height as f32))?
            .add(&Array::from_f32(-0.5))?)
    };
    let col_positions = if new_width == 1 {
        Array::from_slice::<f32>(&[0.0], &[1])
    } else {
        (arange_f32(new_width)?.add(&Array::from_f32(0.5))?
            .multiply(&Array::from_f32(in_w as f32 / new_width as f32))?
            .add(&Array::from_f32(-0.5))?)
    };

    let row_floor_raw = row_positions.floor()?.as_type::<i32>()?;
    let col_floor_raw = col_positions.floor()?.as_type::<i32>()?;
    let row_floor = ops::clip(&row_floor_raw, (0, in_h - 1))?;
    let col_floor = ops::clip(&col_floor_raw, (0, in_w - 1))?;
    let row_ceil = ops::clip(&row_floor_raw.add(&Array::from_int(1))?, (0, in_h - 1))?;
    let col_ceil = ops::clip(&col_floor_raw.add(&Array::from_int(1))?, (0, in_w - 1))?;

    let row_weight = row_positions.add(&row_floor.as_type::<f32>()?.multiply(&Array::from_f32(-1.0))?)?;
    let col_weight = col_positions.add(&col_floor.as_type::<f32>()?.multiply(&Array::from_f32(-1.0))?)?;

    let flat_image = image.reshape(&[-1, image.shape()[2]])?;
    if extra_dims > 1 {
        return Err(Exception::custom("bilinear_interpolate extra_dims > 1 unsupported"));
    }
    let channel = image.shape()[2];
    let flat_image = flat_image.reshape(&[-1, channel])?;

    let gather = |row_idx: &Array, col_idx: &Array| -> MResult<Array> {
        let idx = row_idx
            .reshape(&[new_height, 1])?
            .multiply(&Array::from_int(in_w))?
            .add(&col_idx.reshape(&[1, new_width])?)?;
        let gathered = flat_image.take_axis(&idx.reshape(&[-1])?, 0)?;
        gathered.reshape(&[new_height, new_width, channel])
    };

    let top_left = gather(&row_floor, &col_floor)?;
    let top_right = gather(&row_floor, &col_ceil)?;
    let bottom_left = gather(&row_ceil, &col_floor)?;
    let bottom_right = gather(&row_ceil, &col_ceil)?;

    let r_weight = row_weight.reshape(&[new_height, 1, 1])?;
    let c_weight = col_weight.reshape(&[1, new_width, 1])?;
    let one = Array::from_f32(1.0);
    let term1 = one
        .add(&r_weight.multiply(&Array::from_f32(-1.0))?)?
        .multiply(&one.add(&c_weight.multiply(&Array::from_f32(-1.0))?)?)?
        .multiply(&top_left)?;
    let term2 = one
        .add(&r_weight.multiply(&Array::from_f32(-1.0))?)?
        .multiply(&c_weight)?
        .multiply(&top_right)?;
    let term3 = r_weight
        .multiply(&one.add(&c_weight.multiply(&Array::from_f32(-1.0))?)?)?
        .multiply(&bottom_left)?;
    let term4 = r_weight.multiply(&c_weight)?.multiply(&bottom_right)?;
    term1.add(&term2)?.add(&term3)?.add(&term4)
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct VisionEmbeddings {
    #[param]
    pub patch_embedding: nn::Conv2d,
    #[param]
    pub position_embedding: QEmbedding,
}

impl VisionEmbeddings {
    pub fn new(config: &VisionConfig) -> MResult<Self> {
        let patch_embedding = nn::Conv2dBuilder::new(
            config.num_channels,
            config.hidden_size,
            config.patch_size,
        )
        .stride(config.patch_size)
        .build()?;
        let num_patches = (config.image_size / config.patch_size).pow(2);
        let position_embedding = QEmbedding::new(num_patches, config.hidden_size)?;
        Ok(Self {
            patch_embedding,
            position_embedding,
        })
    }

    fn interpolate_pos_encoding(&mut self, height: i32, width: i32) -> MResult<Array> {
        let num_positions = self.position_embedding.weight.as_ref().shape()[0];
        let sqrt_num_positions = (num_positions as f64).sqrt() as i32;
        let position_ids = ops::arange::<i32, i32>(None, num_positions, None)?;
        let patch_pos_embed = self.position_embedding.forward(&position_ids)?;
        let dim = patch_pos_embed.shape()[1];
        let patch_pos_embed =
            patch_pos_embed.reshape(&[1, sqrt_num_positions, sqrt_num_positions, dim])?;
        let interpolated = bilinear_interpolate(&patch_pos_embed.index(0), height, width)?;
        interpolated
            .as_type::<f32>()?
            .as_dtype(patch_pos_embed.dtype())?
            .reshape(&[-1, dim])
    }

    fn patch_embed(&mut self, hidden_states: &Array) -> MResult<Array> {
        let shape = hidden_states.shape().to_vec();
        let batch_size = shape[0];
        let sequence_len = shape[1];
        let channel = shape[2];
        let patch_height = shape[3];
        let patch_width = shape[4];
        let target_dtype = self.patch_embedding.weight.as_ref().dtype();
        let reshaped =
            hidden_states.reshape(&[batch_size * sequence_len, channel, patch_height, patch_width])?;
        let transposed = reshaped.transpose_axes(&[0, 2, 3, 1])?;
        let patch_embeds = self.patch_embedding.forward(&transposed)?;
        let patch_embeds = patch_embeds
            .as_dtype(target_dtype)?
            .transpose_axes(&[0, 3, 1, 2])?;
        let flattened = patch_embeds
            .flatten(Some(-2), None::<i32>)?
            .squeeze_axes(&[-1])?;
        flattened.reshape(&[batch_size, sequence_len, -1])
    }

    pub fn call(&mut self, hidden_states: &Array, grid_thw: &Array) -> MResult<Array> {
        let embeddings = self.patch_embed(hidden_states)?;
        let embeddings = embeddings.squeeze_axes(&[0])?;
        let grid = grid_thw.as_slice::<i32>().to_vec();
        let mut parts: Vec<Array> = Vec::new();
        let mut start = 0usize;
        for idx in 0..grid.len() / 3 {
            let t = grid[idx * 3];
            let h = grid[idx * 3 + 1];
            let w = grid[idx * 3 + 2];
            let end = start + (t * h * w) as usize;
            let image_embeddings = embeddings.index(start as i32..end as i32);
            let position_embedding = self.interpolate_pos_encoding(h, w)?;
            parts.push(image_embeddings.add(&position_embedding)?);
            start = end;
        }
        if parts.len() == 1 {
            Ok(parts.into_iter().next().unwrap())
        } else {
            ops::concatenate_axis(&parts, 0)
        }
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct VisionAttention {
    pub num_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    #[param]
    pub qkv: QLinear,
    #[param]
    pub out_proj: QLinear,
}

impl VisionAttention {
    pub fn new(config: &VisionConfig) -> MResult<Self> {
        let dim = config.hidden_size;
        let num_heads = config.num_attention_heads;
        let head_dim = dim / num_heads;
        Ok(Self {
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            qkv: QLinear::new(dim, dim * 3, true)?,
            out_proj: QLinear::new(dim, dim, true)?,
        })
    }

    pub fn call(&mut self, x: &Array, rotary_pos_emb: &Array) -> MResult<Array> {
        let unbatched = x.ndim() == 2;
        let x = if unbatched { x.expand_dims(0)? } else { x.clone() };
        let batch_size = x.shape()[0];
        let seq_length = x.shape()[1];
        let qkv = self
            .qkv
            .forward(&x)?
            .reshape(&[batch_size, seq_length, 3, self.num_heads, -1])?
            .transpose_axes(&[2, 0, 1, 3, 4])?;
        let q = qkv.index(0);
        let k = qkv.index(1);
        let v = qkv.index(2);

        let q = apply_rotary_pos_emb_vision(&q, rotary_pos_emb)?;
        let k = apply_rotary_pos_emb_vision(&k, rotary_pos_emb)?;

        let q = q.transpose_axes(&[0, 2, 1, 3])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let output = mlx_rs::fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            self.scale,
            Option::<ScaledDotProductAttentionMask>::None,
            None::<&Array>,
        )?;
        let output = output
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[batch_size, seq_length, -1])?;
        let output = if unbatched { output.squeeze_axes(&[0])? } else { output };
        self.out_proj.forward(&output)
    }

    pub fn call_batched(
        &mut self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
    ) -> MResult<Array> {
        let batch_size = x.shape()[0];
        let seq_length = x.shape()[1];
        let qkv = self
            .qkv
            .forward(x)?
            .reshape(&[batch_size, seq_length, 3, self.num_heads, -1])?
            .transpose_axes(&[2, 0, 1, 3, 4])?;
        let q = qkv.index(0);
        let k = qkv.index(1);
        let v = qkv.index(2);
        let q = apply_rotary_pos_emb_vision_cached(&q, cos, sin)?;
        let k = apply_rotary_pos_emb_vision_cached(&k, cos, sin)?;
        let q = q.transpose_axes(&[0, 2, 1, 3])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let output = mlx_rs::fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            self.scale,
            mask.map(ScaledDotProductAttentionMask::Array),
            None::<&Array>,
        )?;
        let output = output
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[batch_size, seq_length, -1])?;
        self.out_proj.forward(&output)
    }
}

fn apply_rotary_pos_emb_vision(tensor: &Array, freqs: &Array) -> MResult<Array> {
    let orig_dtype = tensor.dtype();
    let cos = ops::tile(&freqs.cos()?.expand_dims(1)?, &[1, 1, 2])?.expand_dims(0)?;
    let sin = ops::tile(&freqs.sin()?.expand_dims(1)?, &[1, 1, 2])?.expand_dims(0)?;
    let rotated = rotate_half(tensor)?;
    tensor
        .multiply(&cos)?
        .add(&rotated.multiply(&sin)?)?
        .as_dtype(orig_dtype)
}

fn apply_rotary_pos_emb_vision_cached(tensor: &Array, cos: &Array, sin: &Array) -> MResult<Array> {
    let orig_dtype = tensor.dtype();
    let rotated = rotate_half(tensor)?;
    tensor
        .multiply(cos)?
        .add(&rotated.multiply(sin)?)?
        .as_dtype(orig_dtype)
}

fn pad_axis(x: &Array, axis: i32, target: i32) -> MResult<Array> {
    let cur = x.shape()[axis as usize];
    if cur >= target {
        return Ok(x.clone());
    }
    let mut shape = x.shape().to_vec();
    shape[axis as usize] = target - cur;
    let zeros = ops::zeros_dtype(&shape, x.dtype())?;
    ops::concatenate_axis(&[x.clone(), zeros], axis)
}

/// 精确 GELU（erf）：以 f32 计算后转回输入精度。
fn gelu_exact(x: &Array) -> MResult<Array> {
    let orig_dtype = x.dtype();
    let xf = x.as_type::<f32>()?;
    let y = xf
        .multiply(&(ops::erf(&(xf.divide(&Array::from_f32(std::f32::consts::SQRT_2))?))?.add(&Array::from_f32(1.0))?))?
        .divide(&Array::from_f32(2.0))?;
    y.as_dtype(orig_dtype)
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct VisionMlp {
    #[param]
    pub fc1: QLinear,
    #[param]
    pub fc2: nn::Linear,
}

impl VisionMlp {
    pub fn new(dim: i32, hidden_dim: i32) -> MResult<Self> {
        Ok(Self {
            fc1: QLinear::new(dim, hidden_dim, true)?,
            fc2: nn::LinearBuilder::new(hidden_dim, dim).build()?,
        })
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let hidden = self.fc1.forward(x)?;
        let hidden = gelu_exact(&hidden)?;
        self.fc2.forward(&hidden)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct VisionEncoderLayer {
    #[param]
    pub layer_norm1: nn::LayerNorm,
    #[param]
    pub layer_norm2: nn::LayerNorm,
    #[param]
    pub self_attn: VisionAttention,
    #[param]
    pub mlp: VisionMlp,
}

impl VisionEncoderLayer {
    pub fn new(config: &VisionConfig) -> MResult<Self> {
        Ok(Self {
            layer_norm1: nn::LayerNormBuilder::new(config.hidden_size).eps(1e-6).build()?,
            layer_norm2: nn::LayerNormBuilder::new(config.hidden_size).eps(1e-6).build()?,
            self_attn: VisionAttention::new(config)?,
            mlp: VisionMlp::new(config.hidden_size, config.intermediate_size)?,
        })
    }

    pub fn call(&mut self, hidden_states: &Array, rotary_pos_emb: &Array) -> MResult<Array> {
        let normed = self.layer_norm1.forward(hidden_states)?;
        let attn_out = self.self_attn.call(&normed, rotary_pos_emb)?;
        let hidden_states = hidden_states.add(&attn_out)?;
        let normed = self.layer_norm2.forward(&hidden_states)?;
        let mlp_out = self.mlp.call(&normed)?;
        hidden_states.add(&mlp_out)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct VisionProjector {
    pub spatial_merge_size: i32,
    #[param]
    pub pre_norm: nn::LayerNorm,
    #[param]
    pub linear_1: QLinear,
    #[param]
    pub linear_2: QLinear,
}

impl VisionProjector {
    pub fn new(dim: i32, context_dim: i32, spatial_merge_size: i32) -> MResult<Self> {
        let hidden_size = dim * spatial_merge_size * spatial_merge_size;
        Ok(Self {
            spatial_merge_size,
            pre_norm: nn::LayerNormBuilder::new(dim).eps(1e-6).build()?,
            linear_1: QLinear::new(hidden_size, hidden_size, true)?,
            linear_2: QLinear::new(hidden_size, context_dim, true)?,
        })
    }

    pub fn call(&mut self, x: &Array, grid_thw: &Array) -> MResult<Array> {
        let x = self.pre_norm.forward(x)?;
        let grid = grid_thw.as_slice::<i32>().to_vec();
        let t = grid[0];
        let h = grid[1];
        let w = grid[2];
        let d = x.shape()[x.ndim() - 1];
        let h_block = h / self.spatial_merge_size;
        let w_block = w / self.spatial_merge_size;
        let merged = x
            .reshape(&[t, h_block, self.spatial_merge_size, w_block, self.spatial_merge_size, d])?
            .transpose_axes(&[0, 1, 3, 2, 4, 5])?
            .reshape(&[t * h_block * w_block, self.spatial_merge_size * self.spatial_merge_size * d])?;
        let hidden = self.linear_1.forward(&merged)?;
        let hidden = gelu_exact(&hidden)?;
        self.linear_2.forward(&hidden)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct VisionModel {
    #[param]
    pub embeddings: VisionEmbeddings,
    pub head_dim: i32,
    #[param]
    pub layers: Vec<VisionEncoderLayer>,
    #[param]
    pub post_layernorm: nn::LayerNorm,
    #[param]
    pub projector: VisionProjector,
}

impl VisionModel {
    pub fn new(config: &VisionConfig) -> MResult<Self> {
        let head_dim = config.hidden_size / config.num_attention_heads;
        let layers = (0..config.num_hidden_layers)
            .map(|_| VisionEncoderLayer::new(config))
            .collect::<MResult<Vec<_>>>()?;
        Ok(Self {
            embeddings: VisionEmbeddings::new(config)?,
            head_dim,
            layers,
            post_layernorm: nn::LayerNormBuilder::new(config.hidden_size)
                .eps(config.layer_norm_eps)
                .build()?,
            projector: VisionProjector::new(config.hidden_size, 1024, config.spatial_merge_size)?,
        })
    }

    fn rotary_freqs(&self, grid_thw: &Array) -> MResult<Array> {
        let grid = grid_thw.as_slice::<i32>().to_vec();
        let t = grid[0];
        let h = grid[1];
        let w = grid[2];
        let n = t * h * w;
        let ar = arange_i32(n)?;
        let h_ids = ops::floor_divide(&ar, &Array::from_int(w))?;
        let w_ids = ops::remainder(&ar, &Array::from_int(w))?;
        let dim = self.head_dim / 2;
        let inv_freq = exps_inv_freq(dim)?;
        print_stats("vision.inv_freq", &inv_freq);
        let h_freqs = h_ids
            .as_type::<f32>()?
            .reshape(&[-1, 1])?
            .multiply(&inv_freq.reshape(&[1, -1])?)?;
        let w_freqs = w_ids
            .as_type::<f32>()?
            .reshape(&[-1, 1])?
            .multiply(&inv_freq.reshape(&[1, -1])?)?;
        let both = ops::concatenate_axis(&[h_freqs, w_freqs], 1)?;
        both.reshape(&[n, -1])
    }

    pub fn call(&mut self, pixel_values: &Array, grid_thw: &Array, debug_index: usize) -> MResult<Array> {
        let mut hidden_states = self.embeddings.call(pixel_values, grid_thw)?;
        print_stats(&format!("vision.embeddings[{debug_index}]"), &hidden_states);
        let rotary_pos_emb = self.rotary_freqs(grid_thw)?;
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            hidden_states = layer.call(&hidden_states, &rotary_pos_emb)?;
            print_stats(
                &format!("vision.layers.{idx}[{debug_index}]"),
                &hidden_states,
            );
        }
        let hidden_states = self.post_layernorm.forward(&hidden_states)?;
        let output = self.projector.call(&hidden_states, grid_thw)?;
        print_stats(&format!("vision.projector[{debug_index}]"), &output);
        Ok(output)
    }

    pub fn call_batched(&mut self, items: &[(Array, i32, i32)]) -> MResult<Vec<Array>> {
        let batch_size = items.len() as i32;
        let n_max = items.iter().map(|(_, h, w)| h * w).max().unwrap_or(0);
        let mut patch_parts: Vec<Array> = Vec::with_capacity(items.len());
        for (patches, _, _) in items {
            patch_parts.push(pad_axis(patches, 1, n_max)?);
        }
        let stacked = ops::concatenate_axis(&patch_parts, 0)?;
        let mut hidden = self.embeddings.patch_embed(&stacked)?;
        let mut pos_parts: Vec<Array> = Vec::with_capacity(items.len());
        let mut freqs_parts: Vec<Array> = Vec::with_capacity(items.len());
        for (_, h, w) in items {
            let pos = self.embeddings.interpolate_pos_encoding(*h, *w)?;
            pos_parts.push(pad_axis(&pos, 0, n_max)?.expand_dims(0)?);
            let grid_thw = Array::from_slice::<i32>(&[1, *h, *w], &[1, 3]);
            let freqs = self.rotary_freqs(&grid_thw)?;
            freqs_parts.push(pad_axis(&freqs, 0, n_max)?.expand_dims(0)?);
        }
        let pos_stack = ops::concatenate_axis(&pos_parts, 0)?;
        hidden = hidden.add(&pos_stack)?;
        let freqs_stack = ops::concatenate_axis(&freqs_parts, 0)?;
        let vis_dtype = hidden.dtype();
        let cos_stack = ops::tile(&freqs_stack.cos()?.expand_dims(2)?, &[1, 1, 1, 2])?.as_dtype(vis_dtype)?;
        let sin_stack = ops::tile(&freqs_stack.sin()?.expand_dims(2)?, &[1, 1, 1, 2])?.as_dtype(vis_dtype)?;
        let uniform = items.iter().all(|(_, h, w)| h * w == n_max);
        let mask_arr;
        let mask: Option<&Array> = if uniform {
            None
        } else {
            let mask_dtype = self.embeddings.patch_embedding.weight.as_ref().dtype();
            let mut mask_data = vec![0.0f32; (batch_size * n_max) as usize];
            for (bi, (_, h, w)) in items.iter().enumerate() {
                for j in (h * w) as usize..n_max as usize {
                    mask_data[bi * n_max as usize + j] = -10000.0;
                }
            }
            mask_arr =
                Array::from_slice::<f32>(&mask_data, &[batch_size, 1, 1, n_max]).as_dtype(mask_dtype)?;
            Some(&mask_arr)
        };
        for layer in self.layers.iter_mut() {
            let normed = layer.layer_norm1.forward(&hidden)?;
            let attn_out = layer.self_attn.call_batched(&normed, &cos_stack, &sin_stack, mask)?;
            hidden = hidden.add(&attn_out)?;
            let normed = layer.layer_norm2.forward(&hidden)?;
            let mlp_out = layer.mlp.call(&normed)?;
            hidden = hidden.add(&mlp_out)?;
        }
        let hidden = self.post_layernorm.forward(&hidden)?;
        let mut outputs: Vec<Array> = Vec::with_capacity(items.len());
        for (bi, (_, h, w)) in items.iter().enumerate() {
            let n_i = h * w;
            let rows = hidden.index((bi as i32, 0..n_i));
            let grid_thw = Array::from_slice::<i32>(&[1, *h, *w], &[1, 3]);
            outputs.push(self.projector.call(&rows, &grid_thw)?);
        }
        Ok(outputs)
    }
}

fn exps_inv_freq(half_dim: i32) -> MResult<Array> {
    let indices = arange_f32(half_dim)?;
    let stepped = indices.index((0..half_dim).stride_by(2));
    let exponents = stepped.divide(&Array::from_f32(half_dim as f32))?;
    let powered = exponents
        .multiply(&Array::from_f32(10000.0f32.ln()))?
        .exp()?;
    ops::power(&powered, &Array::from_f32(-1.0))
}

fn inv_freq_embeddings(head_dim: i32, theta: f32) -> MResult<Array> {
    let indices = arange_f32(head_dim)?;
    let stepped = indices.index((0..head_dim).stride_by(2));
    let exponents = stepped.divide(&Array::from_f32(head_dim as f32))?;
    let powered = exponents
        .multiply(&Array::from_f32(theta.ln()))?
        .exp()?;
    ops::power(&powered, &Array::from_f32(-1.0))
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct LanguageAttention {
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    #[param]
    pub q_proj: QLinear,
    #[param]
    pub k_proj: QLinear,
    #[param]
    pub v_proj: QLinear,
    #[param]
    pub o_proj: QLinear,
    /// 推理前预融合的 `[q; k; v]` 量化投影层（加载完成后通过 `fuse_weights` 构建）。
    pub qkv_fused: Option<QLinear>,
}

#[derive(Debug, Clone, Default)]
pub struct KvEntry {
    pub keys: Option<Array>,
    pub values: Option<Array>,
    pub offset: i32,
    pub capacity: i32,
}

impl KvEntry {
    pub fn update_and_fetch(&mut self, keys: Array, values: Array) -> MResult<(Array, Array)> {
        use mlx_rs::ops::indexing::TryIndexMutOp;

        let shape = keys.shape().to_vec();
        let len = shape[2];
        let start = self.offset;
        let end = start + len;
        if self.keys.is_none() {
            let cap = self.capacity.max(end);
            self.capacity = cap;
            let buf_shape = [shape[0], shape[1], cap, shape[3]];
            self.keys = Some(mlx_rs::ops::zeros_dtype(&buf_shape, keys.dtype())?);
            self.values = Some(mlx_rs::ops::zeros_dtype(&buf_shape, values.dtype())?);
        } else if end > self.capacity {
            let grow = (end - self.capacity).max(128);
            let pad = mlx_rs::ops::zeros_dtype(&[shape[0], shape[1], grow, shape[3]], keys.dtype())?;
            let old_k = self.keys.take().unwrap();
            let old_v = self.values.take().unwrap();
            self.keys = Some(ops::concatenate_axis(&[old_k, pad.clone()], 2)?);
            self.values = Some(ops::concatenate_axis(&[old_v, pad], 2)?);
            self.capacity += grow;
        }
        let mut buf_k = self.keys.take().unwrap();
        buf_k.try_index_mut((0..shape[0], 0..shape[1], start..end, 0..shape[3]), &keys)?;
        let mut buf_v = self.values.take().unwrap();
        buf_v.try_index_mut((0..shape[0], 0..shape[1], start..end, 0..shape[3]), &values)?;
        self.offset = end;
        let fetched_keys = buf_k.index((0..shape[0], 0..shape[1], 0..end, 0..shape[3]));
        let fetched_values = buf_v.index((0..shape[0], 0..shape[1], 0..end, 0..shape[3]));
        tracing::debug!(
            "kv fetch len={len} offset={} keys={:?} values={:?}",
            self.offset,
            fetched_keys.shape(),
            fetched_values.shape()
        );
        self.keys = Some(buf_k);
        self.values = Some(buf_v);
        Ok((fetched_keys, fetched_values))
    }
}

pub struct BatchedKv {
    pub keys: Array,
    pub values: Array,
}

pub struct PrefillState {
    pub caches: Vec<Option<KvEntry>>,
    pub decode_cos_sin: Option<(Array, Array)>,
    pub first_token: Array,
}

pub struct PreppedMeta {
    pub grid_h: i32,
    pub grid_w: i32,
    pub input_ids_vec: Vec<i32>,
    pub seq_len: i32,
    pub grid_thw: Array,
}

pub struct CpuProcessedImage {
    /// 每个 patch 按 `[kh, kw, rgb]` 展开成 588 个 f32，归一化到 `[-1, 1]`，总长 `grid_h * grid_w * 588`
    pub patches_hwc: Vec<f32>,
    pub grid_h: i32,
    pub grid_w: i32,
}

fn mrope_cos_sin(
    position_ids: &Array,
    head_dim: i32,
    rope_theta: f32,
    mrope_section: [i32; 3],
    target_dtype: Dtype,
) -> MResult<(Array, Array)> {
    let half = head_dim / 2;
    let inv_freq = inv_freq_embeddings(head_dim, rope_theta)?;
    let positions = position_ids.as_type::<f32>()?;
    let freqs = positions
        .reshape(&[3, position_ids.shape()[1], position_ids.shape()[2], 1])?
        .multiply(&inv_freq.reshape(&[1, 1, 1, half])?)?;
    let cos_all = freqs.cos()?;
    let sin_all = freqs.sin()?;
    let s0 = mrope_section[0];
    let s1 = mrope_section[1];
    let select = |source: &Array| -> MResult<Array> {
        let a = source.index((0, .., .., 0..s0));
        let b = source.index((1, .., .., s0..s0 + s1));
        let c = source.index((2, .., .., s0 + s1..half));
        let joined = ops::concatenate_axis(&[a, b, c], 2)?;
        ops::concatenate_axis(&[joined.clone(), joined], 2)
    };
    let cos = select(&cos_all)?.as_dtype(target_dtype)?;
    let sin = select(&sin_all)?.as_dtype(target_dtype)?;
    Ok((cos, sin))
}

impl LanguageAttention {
    pub fn new(config: &ModelConfig) -> MResult<Self> {
        let dim = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            q_proj: QLinear::new(dim, n_heads * head_dim, false)?,
            k_proj: QLinear::new(dim, n_kv_heads * head_dim, false)?,
            v_proj: QLinear::new(dim, n_kv_heads * head_dim, false)?,
            o_proj: QLinear::new(n_heads * head_dim, dim, false)?,
            qkv_fused: None,
        })
    }

    /// 预融合 q/k/v 量化权重以减少单步解码 kernel 启动次数与激活读取次数。
    pub fn fuse_qkv(&mut self) -> MResult<()> {
        let w = ops::concatenate_axis(
            &[
                self.q_proj.weight.as_ref(),
                self.k_proj.weight.as_ref(),
                self.v_proj.weight.as_ref(),
            ],
            0,
        )?;
        let s = ops::concatenate_axis(
            &[
                self.q_proj.scales.as_ref(),
                self.k_proj.scales.as_ref(),
                self.v_proj.scales.as_ref(),
            ],
            0,
        )?;
        let b = ops::concatenate_axis(
            &[
                self.q_proj.biases.as_ref(),
                self.k_proj.biases.as_ref(),
                self.v_proj.biases.as_ref(),
            ],
            0,
        )?;
        w.eval()?;
        s.eval()?;
        b.eval()?;
        self.qkv_fused = Some(QLinear {
            group_size: self.q_proj.group_size,
            bits: self.q_proj.bits,
            weight: Param::new(w),
            scales: Param::new(s),
            biases: Param::new(b),
            bias: Param::new(None),
        });
        // 释放原分离权重，避免额外显存占用
        let empty_u8 = ops::zeros_dtype(&[0], Dtype::Uint8)?;
        let empty_bf = ops::zeros_dtype(&[0], Dtype::Bfloat16)?;
        for proj in [&mut self.q_proj, &mut self.k_proj, &mut self.v_proj] {
            proj.weight = Param::new(empty_u8.clone());
            proj.scales = Param::new(empty_bf.clone());
            proj.biases = Param::new(empty_bf.clone());
        }
        Ok(())
    }

    pub fn project_qkv(&mut self, x: &Array) -> MResult<(Array, Array, Array)> {
        let shape = x.shape();
        let b = shape[0];
        let l = shape[1];
        if let Some(ref mut fused) = self.qkv_fused {
            let qkv = fused.forward(x)?;
            let q_dim = self.n_heads * self.head_dim;
            let kv_dim = self.n_kv_heads * self.head_dim;
            let q = qkv
                .index((.., .., 0..q_dim))
                .reshape(&[b, l, self.n_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let k = qkv
                .index((.., .., q_dim..q_dim + kv_dim))
                .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let v = qkv
                .index((.., .., q_dim + kv_dim..q_dim + 2 * kv_dim))
                .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            Ok((q, k, v))
        } else {
            let q = self
                .q_proj
                .forward(x)?
                .reshape(&[b, l, self.n_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let k = self
                .k_proj
                .forward(x)?
                .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let v = self
                .v_proj
                .forward(x)?
                .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            Ok((q, k, v))
        }
    }

    pub fn call(
        &mut self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        cache: Option<&mut KvEntry>,
        causal: bool,
    ) -> MResult<Array> {
        let shape = x.shape().to_vec();
        let b = shape[0];
        let l = shape[1];
        let (mut queries, mut keys, values) = self.project_qkv(x)?;

        let cos_b = cos.index((.., NewAxis, ..));
        let sin_b = sin.index((.., NewAxis, ..));
        let q_rot = queries
            .multiply(&cos_b)?
            .add(&rotate_half(&queries)?.multiply(&sin_b)?)?;
        let k_rot = keys
            .multiply(&cos_b)?
            .add(&rotate_half(&keys)?.multiply(&sin_b)?)?;
        queries = q_rot;
        keys = k_rot;

        let (keys, values) = match cache {
            Some(entry) => entry.update_and_fetch(keys, values)?,
            None => (keys, values),
        };

        let mask_arg = causal.then_some(ScaledDotProductAttentionMask::Causal);
        let output = mlx_rs::fast::scaled_dot_product_attention(
            &queries,
            &keys,
            &values,
            self.scale,
            mask_arg,
            None::<&Array>,
        )?;
        let output = output
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, -1])?;
        self.o_proj.forward(&output)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct SwiGluMlp {
    pub hidden_dim: i32,
    #[param]
    pub gate_proj: QLinear,
    #[param]
    pub up_proj: QLinear,
    #[param]
    pub down_proj: QLinear,
    /// 预融合的 `[gate; up]` 量化投影层。
    pub gate_up_fused: Option<QLinear>,
}

impl SwiGluMlp {
    pub fn new(dim: i32, hidden_dim: i32) -> MResult<Self> {
        Ok(Self {
            hidden_dim,
            gate_proj: QLinear::new(dim, hidden_dim, false)?,
            up_proj: QLinear::new(dim, hidden_dim, false)?,
            down_proj: QLinear::new(hidden_dim, dim, false)?,
            gate_up_fused: None,
        })
    }

    pub fn fuse_gate_up(&mut self) -> MResult<()> {
        let w = ops::concatenate_axis(
            &[self.gate_proj.weight.as_ref(), self.up_proj.weight.as_ref()],
            0,
        )?;
        let s = ops::concatenate_axis(
            &[self.gate_proj.scales.as_ref(), self.up_proj.scales.as_ref()],
            0,
        )?;
        let b = ops::concatenate_axis(
            &[self.gate_proj.biases.as_ref(), self.up_proj.biases.as_ref()],
            0,
        )?;
        w.eval()?;
        s.eval()?;
        b.eval()?;
        self.gate_up_fused = Some(QLinear {
            group_size: self.gate_proj.group_size,
            bits: self.gate_proj.bits,
            weight: Param::new(w),
            scales: Param::new(s),
            biases: Param::new(b),
            bias: Param::new(None),
        });
        let empty_u8 = ops::zeros_dtype(&[0], Dtype::Uint8)?;
        let empty_bf = ops::zeros_dtype(&[0], Dtype::Bfloat16)?;
        for proj in [&mut self.gate_proj, &mut self.up_proj] {
            proj.weight = Param::new(empty_u8.clone());
            proj.scales = Param::new(empty_bf.clone());
            proj.biases = Param::new(empty_bf.clone());
        }
        Ok(())
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        if let Some(ref mut fused) = self.gate_up_fused {
            let gu = fused.forward(x)?;
            let hd = self.hidden_dim;
            let gate = gu.index((.., .., 0..hd));
            let up = gu.index((.., .., hd..2 * hd));
            let hidden = nn::silu(&gate)?.multiply(&up)?;
            self.down_proj.forward(&hidden)
        } else {
            let gate = self.gate_proj.forward(x)?;
            let silu_gate = nn::silu(&gate)?;
            let up = self.up_proj.forward(x)?;
            let hidden = silu_gate.multiply(&up)?;
            self.down_proj.forward(&hidden)
        }
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct DecoderLayer {
    #[param]
    pub self_attn: LanguageAttention,
    #[param]
    pub mlp: SwiGluMlp,
    #[param]
    pub input_layernorm: nn::RmsNorm,
    #[param]
    pub post_attention_layernorm: nn::RmsNorm,
}

impl DecoderLayer {
    pub fn new(config: &ModelConfig) -> MResult<Self> {
        Ok(Self {
            self_attn: LanguageAttention::new(config)?,
            mlp: SwiGluMlp::new(config.hidden_size, config.intermediate_size)?,
            input_layernorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
            post_attention_layernorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
        })
    }

    pub fn call(
        &mut self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        cache: Option<&mut KvEntry>,
        causal: bool,
    ) -> MResult<Array> {
        let normed = self.input_layernorm.forward(x)?;
        let attn_out = self.self_attn.call(&normed, cos, sin, cache, causal)?;
        let h = x.add(&attn_out)?;
        let normed = self.post_attention_layernorm.forward(&h)?;
        let mlp_out = self.mlp.call(&normed)?;
        h.add(&mlp_out)
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct LanguageInner {
    #[param]
    pub embed_tokens: QEmbedding,
    #[param]
    pub layers: Vec<DecoderLayer>,
    #[param]
    pub norm: nn::RmsNorm,
}

impl LanguageInner {
    pub fn new(config: &ModelConfig) -> MResult<Self> {
        let layers = (0..config.num_hidden_layers)
            .map(|_| DecoderLayer::new(config))
            .collect::<MResult<Vec<_>>>()?;
        Ok(Self {
            embed_tokens: QEmbedding::new(config.vocab_size, config.hidden_size)?,
            layers,
            norm: nn::RmsNormBuilder::new(config.hidden_size).eps(config.rms_norm_eps).build()?,
        })
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct LanguageModel {
    #[param]
    pub model: LanguageInner,
    #[param]
    pub lm_head: QLinear,
}

impl LanguageModel {
    pub fn new(config: &ModelConfig) -> MResult<Self> {
        Ok(Self {
            model: LanguageInner::new(config)?,
            lm_head: QLinear::new(config.hidden_size, config.vocab_size, false)?,
        })
    }
}

#[derive(Debug, Clone, ModuleParameters)]
#[module(root = mlx_rs)]
pub struct PaddleOcrVlModel {
    #[param]
    pub visual: VisionModel,
    #[param]
    pub language_model: LanguageModel,
}

impl PaddleOcrVlModel {
    pub fn new(config: &ModelConfig) -> MResult<Self> {
        Ok(Self {
            visual: VisionModel::new(&config.vision_config)?,
            language_model: LanguageModel::new(config)?,
        })
    }

    pub fn load(dir: &Path, config: &ModelConfig) -> Result<Self> {
        let mut model = Self::new(config).map_err(anyhow::Error::from)?;
        let weights = dir.join("model.safetensors");
        model
            .load_safetensors(&weights)
            .with_context(|| format!("load safetensors {weights:?}"))?;
        tracing::debug!(
            "loaded dtypes patch={:?} embed={:?} gate={:?}",
            model.visual.embeddings.patch_embedding.weight.dtype(),
            model.language_model.model.embed_tokens.weight.dtype(),
            model.language_model.model.layers[0].mlp.gate_proj.weight.dtype()
        );
        if std::env::var_os("DOCKIT_DEBUG_PARAMS").is_some() {
            use mlx_rs::module::ModuleParameters as _;
            let loaded = Array::load_safetensors(&weights)?;
            let params = model.parameters().flatten();
            let param_keys: std::collections::HashSet<String> =
                params.keys().map(|k| k.to_string()).collect();
            let loaded_keys: std::collections::HashSet<String> =
                loaded.keys().map(|k| k.to_string()).collect();
            let mut missing: Vec<&String> = param_keys.difference(&loaded_keys).collect();
            let mut extra: Vec<&String> = loaded_keys.difference(&param_keys).collect();
            missing.sort();
            extra.sort();
            tracing::debug!(
                "[params] model={} loaded={} missing={} extra={}",
                params.len(),
                loaded.len(),
                missing.len(),
                extra.len()
            );
            for k in missing.iter().take(40) {
                tracing::debug!("[params] MISSING {k}");
            }
            for k in extra.iter().take(40) {
                tracing::debug!("[params] EXTRA {k}");
            }
        }
        for layer in model.language_model.model.layers.iter_mut() {
            layer.self_attn.fuse_qkv().map_err(anyhow::Error::from)?;
            layer.mlp.fuse_gate_up().map_err(anyhow::Error::from)?;
        }
        Ok(model)
    }

    fn language_forward(
        &mut self,
        inputs_embeds: &Array,
        cos_sin: &(Array, Array),
        caches: &mut [Option<KvEntry>],
        causal: bool,
        last_token_only: bool,
        debug_index: usize,
    ) -> MResult<Array> {
        let (cos, sin) = cos_sin;
        print_stats(&format!("lm.cos[{debug_index}]"), cos);
        print_stats(&format!("lm.sin[{debug_index}]"), sin);
        let mut h = inputs_embeds.clone();
        for (idx, layer) in self.language_model.model.layers.iter_mut().enumerate() {
            let cache = caches[idx].as_mut();
            h = layer.call(&h, cos, sin, cache, causal)?;
            print_stats(&format!("lm.layers.{idx}[{debug_index}]"), &h);
        }
        let h_for_head = if last_token_only && h.shape()[1] > 1 {
            let seq = h.shape()[1];
            let h_normed = self.language_model.model.norm.forward(&h.index((.., (seq - 1)..seq, ..)))?;
            print_stats(&format!("lm.norm[{debug_index}]"), &h_normed);
            h_normed
        } else {
            let h_normed = self.language_model.model.norm.forward(&h)?;
            print_stats(&format!("lm.norm[{debug_index}]"), &h_normed);
            h_normed
        };
        self.language_model.lm_head.forward(&h_for_head)
    }

    fn prefill_entry(
        &mut self,
        image: &DynamicImage,
        prompt_text: &str,
        max_tokens: usize,
        min_pixels: i32,
        max_pixels: i32,
        config: &ModelConfig,
        tokenizer: &tokenizers::Tokenizer,
        ane_vision: Option<&crate::ane::vision::AneVisionEngine>,
    ) -> Result<PrefillState> {
        let timing_start = std::time::Instant::now();
        let cpu_img = preprocess_image_cpu(image, min_pixels, max_pixels, &config.vision_config);
        let grid_h = cpu_img.grid_h;
        let grid_w = cpu_img.grid_w;
        let n_patches = (grid_h * grid_w) as usize;
        let prepped = Self::build_prepped_meta(grid_h, grid_w, prompt_text, tokenizer)?;

        let weight_dtype = self.visual.embeddings.patch_embedding.weight.as_ref().dtype();
        let image_features = if let Some(ane) = ane_vision
            && n_patches <= ane.max_patches()
        {
            let feat_f32 = ane.encode_image(&cpu_img.patches_hwc, grid_h as usize, grid_w as usize)?;
            let m = ((grid_h / 2) * (grid_w / 2)) as i32;
            Array::from_slice::<f32>(&feat_f32, &[m, config.hidden_size])
                .as_dtype(weight_dtype)?
        } else {
            let patches_arr = cpu_patches_to_mlx(&cpu_img.patches_hwc, grid_h, grid_w, config.vision_config.patch_size)?
                .as_dtype(weight_dtype)?;
            self.visual
                .call(&patches_arr, &prepped.grid_thw, 0)
                .map_err(anyhow::Error::from)?
        };
        tracing::debug!("vision {}ms", timing_start.elapsed().as_millis());
        if std::env::var_os("DOCKIT_SYNC_TIMING").is_some() {
            image_features.eval()?;
            tracing::debug!("vision_sync {}ms", timing_start.elapsed().as_millis());
        }
        print_stats("vision.features", &image_features);
        self.finish_prefill_meta(&prepped, &image_features, max_tokens, config, timing_start)
    }

    fn build_prepped_meta(
        grid_h: i32,
        grid_w: i32,
        prompt_text: &str,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Result<PreppedMeta> {
        let grid_thw = Array::from_slice::<i32>(&[1, grid_h, grid_w], &[1, 3]);
        let num_image_tokens = ((grid_h / 2) * (grid_w / 2)) as usize;
        let prompt = format!(
            "<|begin_of_sentence|>User: <|IMAGE_START|>{}<|IMAGE_END|>{}\nAssistant:\n",
            "<|IMAGE_PLACEHOLDER|>".repeat(num_image_tokens),
            prompt_text
        );
        let encoding = tokenizer
            .encode(prompt.as_str(), false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let input_ids_vec: Vec<i32> = encoding.get_ids().iter().map(|id| *id as i32).collect();
        let seq_len = input_ids_vec.len() as i32;
        tracing::debug!(
            "grid {}x{} patches={} seq={}",
            grid_h,
            grid_w,
            grid_h * grid_w,
            seq_len
        );
        Ok(PreppedMeta {
            grid_h,
            grid_w,
            input_ids_vec,
            seq_len,
            grid_thw,
        })
    }

    fn finish_prefill_meta(
        &mut self,
        prepped: &PreppedMeta,
        image_features: &Array,
        max_tokens: usize,
        config: &ModelConfig,
        timing_start: std::time::Instant,
    ) -> Result<PrefillState> {
        let seq_len = prepped.seq_len;
        let input_ids = Array::from_slice::<i32>(&prepped.input_ids_vec, &[1, seq_len]);

        let inputs_embeds = self
            .language_model
            .model
            .embed_tokens
            .forward(&input_ids)
            .map_err(anyhow::Error::from)?;
        let merged = merge_image_features(
            config.image_token_id,
            &image_features,
            &inputs_embeds,
            &input_ids,
        )?;
        print_stats("lm.inputs_embeds", &merged);

        let (position_ids, rope_delta) = rope_index(
            &prepped.input_ids_vec,
            config.image_token_id,
            config.vision_start_token_id,
            prepped.grid_h / config.vision_config.spatial_merge_size,
            prepped.grid_w / config.vision_config.spatial_merge_size,
        )?;
        print_stats("lm.position_ids", &position_ids);

        let target_dtype = merged.dtype();
        let cos_sin = mrope_cos_sin(
            &position_ids,
            config.head_dim,
            config.rope_theta,
            config.rope_scaling.mrope_section,
            target_dtype,
        )?;

        let layer_count = self.language_model.model.layers.len();
        // 单条 prefill 只需要容纳 seq_len（若后续单条 decode 按需扩容，批量 decode 会直接拷入紧凑波次缓冲）
        let mut caches: Vec<Option<KvEntry>> = (0..layer_count)
            .map(|_| {
                Some(KvEntry {
                    capacity: seq_len,
                    ..Default::default()
                })
            })
            .collect();

        let logits = self.language_forward(
            &merged,
            &cos_sin,
            &mut caches,
            true,
            true,
            0,
        )?;
        tracing::debug!("prefill {}ms", timing_start.elapsed().as_millis());
        if std::env::var_os("DOCKIT_SYNC_TIMING").is_some() {
            logits.eval()?;
            tracing::debug!("prefill_sync {}ms", timing_start.elapsed().as_millis());
        }
        print_stats("lm.prefill_logits", &logits);

        let first_token = argmax_last_tensor(&logits)?;
        let cache_offset = seq_len;
        let decode_cos_sin = if max_tokens > 0 {
            let base = cache_offset + rope_delta;
            let positions: Vec<i32> = (0..max_tokens as i32).map(|t| base + t).collect();
            let mut pos_vec = Vec::with_capacity(positions.len() * 3);
            for _ in 0..3 {
                pos_vec.extend_from_slice(&positions);
            }
            let pos_ids_all =
                Array::from_slice::<i32>(&pos_vec, &[3, max_tokens as i32, 1]);
            Some(mrope_cos_sin(
                &pos_ids_all,
                config.head_dim,
                config.rope_theta,
                config.rope_scaling.mrope_section,
                target_dtype,
            )?)
        } else {
            None
        };
        Ok(PrefillState {
            caches,
            decode_cos_sin,
            first_token,
        })
    }

    /// 批量因果 Prefill（右填充）：利用严格因果掩码保证有效位置 0..L_i 互不感知右侧填充，
    /// 与逐条 Prefill 数学完全等价，权重读取次数按批次大小成倍减少。
    fn finish_prefill_batch(
        &mut self,
        batch: &[(&PreppedMeta, &Array)],
        max_tokens: usize,
        config: &ModelConfig,
        timing_start: std::time::Instant,
    ) -> Result<Vec<PrefillState>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        if batch.len() == 1 {
            let (meta, feat) = batch[0];
            return Ok(vec![self.finish_prefill_meta(
                meta,
                feat,
                max_tokens,
                config,
                timing_start,
            )?]);
        }

        let k = batch.len();
        let l_max = batch.iter().map(|(m, _)| m.seq_len).max().unwrap();
        let mut merged_parts: Vec<Array> = Vec::with_capacity(k);
        let mut cos_parts: Vec<Array> = Vec::with_capacity(k);
        let mut sin_parts: Vec<Array> = Vec::with_capacity(k);
        let mut deltas: Vec<i32> = Vec::with_capacity(k);
        let mut target_dtype = Dtype::Bfloat16;

        for (meta, feat) in batch {
            let seq_len = meta.seq_len;
            let input_ids = Array::from_slice::<i32>(&meta.input_ids_vec, &[1, seq_len]);
            let inputs_embeds = self
                .language_model
                .model
                .embed_tokens
                .forward(&input_ids)
                .map_err(anyhow::Error::from)?;
            let merged = merge_image_features(
                config.image_token_id,
                feat,
                &inputs_embeds,
                &input_ids,
            )?;
            target_dtype = merged.dtype();
            let (position_ids, rope_delta) = rope_index(
                &meta.input_ids_vec,
                config.image_token_id,
                config.vision_start_token_id,
                meta.grid_h / config.vision_config.spatial_merge_size,
                meta.grid_w / config.vision_config.spatial_merge_size,
            )?;
            let (cos, sin) = mrope_cos_sin(
                &position_ids,
                config.head_dim,
                config.rope_theta,
                config.rope_scaling.mrope_section,
                target_dtype,
            )?;
            merged_parts.push(pad_axis(&merged, 1, l_max)?);
            cos_parts.push(pad_axis(&cos, 1, l_max)?);
            sin_parts.push(pad_axis(&sin, 1, l_max)?);
            deltas.push(rope_delta);
        }

        let embeds_b = ops::concatenate_axis(&merged_parts, 0)?;
        let cos_b = ops::concatenate_axis(&cos_parts, 0)?;
        let sin_b = ops::concatenate_axis(&sin_parts, 0)?;
        let cos_4d = cos_b.expand_dims(1)?;
        let sin_4d = sin_b.expand_dims(1)?;

        let layer_count = self.language_model.model.layers.len();
        let mut layer_keys: Vec<Array> = Vec::with_capacity(layer_count);
        let mut layer_vals: Vec<Array> = Vec::with_capacity(layer_count);

        let mut h = embeds_b;
        for layer in self.language_model.model.layers.iter_mut() {
            let normed = layer.input_layernorm.forward(&h)?;
            let attn = &mut layer.self_attn;
            let b = k as i32;
            let (queries, keys, values) = attn.project_qkv(&normed)?;
            let q_rot = queries
                .multiply(&cos_4d)?
                .add(&rotate_half(&queries)?.multiply(&sin_4d)?)?;
            let k_rot = keys
                .multiply(&cos_4d)?
                .add(&rotate_half(&keys)?.multiply(&sin_4d)?)?;
            let attn_out = mlx_rs::fast::scaled_dot_product_attention(
                &q_rot,
                &k_rot,
                &values,
                attn.scale,
                Some(ScaledDotProductAttentionMask::Causal),
                None::<&Array>,
            )?;
            let attn_out = attn_out
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, l_max, -1])?;
            let attn_proj = attn.o_proj.forward(&attn_out)?;
            h = h.add(&attn_proj)?;
            let normed2 = layer.post_attention_layernorm.forward(&h)?;
            let mlp_out = layer.mlp.call(&normed2)?;
            h = h.add(&mlp_out)?;
            layer_keys.push(k_rot);
            layer_vals.push(values);
        }

        // 只取每条在各自真实末尾位置 (seq_len - 1) 的隐状态过 norm + lm_head
        let mut last_h_parts: Vec<Array> = Vec::with_capacity(k);
        for (bi, (meta, _)) in batch.iter().enumerate() {
            let last_pos = meta.seq_len - 1;
            last_h_parts.push(h.index((bi as i32..bi as i32 + 1, last_pos..last_pos + 1, ..)));
        }
        let last_h = ops::concatenate_axis(&last_h_parts, 0)?;
        let last_h = self.language_model.model.norm.forward(&last_h)?;
        let logits = self.language_model.lm_head.forward(&last_h)?;
        let first_tokens =
            mlx_rs::ops::indexing::argmax_axis(&logits, -1, false)?.as_type::<i32>()?;

        // 拆分为各条目的独立 PrefillState（仅截取有效长度 0..seq_len）
        let mut results = Vec::with_capacity(k);
        for (bi, (meta, _)) in batch.iter().enumerate() {
            let seq_len = meta.seq_len;
            let mut caches: Vec<Option<KvEntry>> = Vec::with_capacity(layer_count);
            for l in 0..layer_count {
                let k_slice = layer_keys[l].index((bi as i32..bi as i32 + 1, .., 0..seq_len, ..));
                let v_slice = layer_vals[l].index((bi as i32..bi as i32 + 1, .., 0..seq_len, ..));
                caches.push(Some(KvEntry {
                    keys: Some(k_slice),
                    values: Some(v_slice),
                    offset: seq_len,
                    capacity: seq_len,
                }));
            }
            let decode_cos_sin = if max_tokens > 0 {
                let base = seq_len + deltas[bi];
                let positions: Vec<i32> = (0..max_tokens as i32).map(|t| base + t).collect();
                let mut pos_vec = Vec::with_capacity(positions.len() * 3);
                for _ in 0..3 {
                    pos_vec.extend_from_slice(&positions);
                }
                let pos_ids_all = Array::from_slice::<i32>(&pos_vec, &[3, max_tokens as i32, 1]);
                Some(mrope_cos_sin(
                    &pos_ids_all,
                    config.head_dim,
                    config.rope_theta,
                    config.rope_scaling.mrope_section,
                    target_dtype,
                )?)
            } else {
                None
            };
            let first_token = first_tokens.index((bi as i32..bi as i32 + 1, ..));
            results.push(PrefillState {
                caches,
                decode_cos_sin,
                first_token,
            });
        }
        Ok(results)
    }

    pub fn generate(
        &mut self,
        image: &DynamicImage,
        prompt_text: &str,
        max_tokens: usize,
        min_pixels: i32,
        max_pixels: i32,
        config: &ModelConfig,
        tokenizer: &tokenizers::Tokenizer,
        skip_special_tokens: bool,
    ) -> Result<String> {
        self.generate_with_ane(
            image,
            prompt_text,
            max_tokens,
            min_pixels,
            max_pixels,
            config,
            tokenizer,
            skip_special_tokens,
            None,
        )
    }

    pub fn generate_with_ane(
        &mut self,
        image: &DynamicImage,
        prompt_text: &str,
        max_tokens: usize,
        min_pixels: i32,
        max_pixels: i32,
        config: &ModelConfig,
        tokenizer: &tokenizers::Tokenizer,
        skip_special_tokens: bool,
        ane_vision: Option<&crate::ane::vision::AneVisionEngine>,
    ) -> Result<String> {
        let timing_start = std::time::Instant::now();
        let mut state = self.prefill_entry(
            image,
            prompt_text,
            max_tokens,
            min_pixels,
            max_pixels,
            config,
            tokenizer,
            ane_vision,
        )?;
        let mut generated: Vec<u32> = Vec::new();
        let mut current_token = state.first_token.clone();
        let mut pending: Vec<Array> = vec![current_token.clone()];
        for step in 0..max_tokens {
            if step % 16 == 15 || step + 1 == max_tokens {
                for token_tensor in &pending {
                    token_tensor.eval()?;
                }
                let mut finished = false;
                for token_tensor in pending.drain(..) {
                    let id = token_tensor.as_slice::<i32>()[0];
                    if id == config.eos_token_id {
                        finished = true;
                        break;
                    }
                    generated.push(id as u32);
                }
                if finished {
                    break;
                }
            }
            if step + 1 >= max_tokens {
                break;
            }
            let embeds = self
                .language_model
                .model
                .embed_tokens
                .forward(&current_token)
                .map_err(anyhow::Error::from)?;
            let (decode_cos, decode_sin) = state.decode_cos_sin.as_ref().unwrap();
            let cos1 = decode_cos.index((step as i32..step as i32 + 1, ..));
            let sin1 = decode_sin.index((step as i32..step as i32 + 1, ..));
            let logits1 = self.language_forward(
                &embeds,
                &(cos1, sin1),
                &mut state.caches,
                false,
                false,
                step + 1,
            )?;
            current_token = argmax_last_tensor(&logits1)?;
            pending.push(current_token.clone());
        }
        tracing::debug!(
            "decode {}ms tokens={}",
            timing_start.elapsed().as_millis(),
            generated.len()
        );
        let text = tokenizer
            .decode(&generated, skip_special_tokens)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        Ok(text)
    }

    /// 左对齐紧凑动态 KV Cache 单步批量解码：
    /// 所有条目右对齐到 cur_len，直接按固定切片写入 cur_len..cur_len+1，避免全量 scatter 拷贝。
    fn lm_decode_compact(
        &mut self,
        embeds: &Array,
        cos: &Array,
        sin: &Array,
        bkv: &mut [BatchedKv],
        cur_len: i32,
        mask: &Array,
    ) -> MResult<Array> {
        use mlx_rs::ops::indexing::TryIndexMutOp;
        let b = embeds.shape()[0];
        let cos_b = cos.expand_dims(2)?;
        let sin_b = sin.expand_dims(2)?;
        let mut h = embeds.clone();
        let next_len = cur_len + 1;
        for (idx, layer) in self.language_model.model.layers.iter_mut().enumerate() {
            let normed = layer.input_layernorm.forward(&h)?;
            let attn = {
                let attn = &mut layer.self_attn;
                let (q, k, v) = attn.project_qkv(&normed)?;
                let q_rot = q
                    .multiply(&cos_b)?
                    .add(&rotate_half(&q)?.multiply(&sin_b)?)?;
                let k_rot = k
                    .multiply(&cos_b)?
                    .add(&rotate_half(&k)?.multiply(&sin_b)?)?;
                {
                    let kv = &mut bkv[idx];
                    kv.keys.try_index_mut((0..b, 0..2, cur_len..next_len, 0..128), &k_rot)?;
                    kv.values.try_index_mut((0..b, 0..2, cur_len..next_len, 0..128), &v)?;
                }
                let ka = bkv[idx].keys.index((0..b, 0..2, 0..next_len, 0..128));
                let va = bkv[idx].values.index((0..b, 0..2, 0..next_len, 0..128));
                let attn_out = mlx_rs::fast::scaled_dot_product_attention(
                    &q_rot,
                    &ka,
                    &va,
                    attn.scale,
                    mask,
                    None::<&Array>,
                )?;
                let reshaped = attn_out
                    .transpose_axes(&[0, 2, 1, 3])?
                    .reshape(&[b, 1, -1])?;
                attn.o_proj.forward(&reshaped)?
            };
            h = h.add(&attn)?;
            let normed = layer.post_attention_layernorm.forward(&h)?;
            let mlp_out = layer.mlp.call(&normed)?;
            h = h.add(&mlp_out)?;
        }
        let h = self.language_model.model.norm.forward(&h)?;
        self.language_model.lm_head.forward(&h)
    }
}

/// 送入 ANE 后台 3 级视觉流水线的单条裁剪任务。
pub struct AneStreamTask {
    pub idx: usize,
    pub image: DynamicImage,
    pub is_table: bool,
    pub n_patches: i32,
}

/// ANE 后台流水线产出的单条视觉特征。
pub struct AneReadyFeature {
    pub idx: usize,
    pub grid_h: i32,
    pub grid_w: i32,
    pub feat_f32: Vec<f32>,
}

/// ANE 后台流水线运行统计。
pub struct AnePipelineStats {
    pub count: usize,
    pub wall_ms: u128,
    pub hw_ms: u128,
}

/// 线程安全的 ANE 视觉双端任务队列：
/// Layout 阶段向队尾推入裁剪块，ANE 预处理线程从队头取图，GPU 在空闲时从队尾窃取大块。
pub struct AneFeedQueue {
    queue: std::sync::Mutex<std::collections::VecDeque<AneStreamTask>>,
    sealed: std::sync::atomic::AtomicBool,
    cv: std::sync::Condvar,
}

impl AneFeedQueue {
    pub fn new() -> Self {
        Self {
            queue: std::sync::Mutex::new(std::collections::VecDeque::new()),
            sealed: std::sync::atomic::AtomicBool::new(false),
            cv: std::sync::Condvar::new(),
        }
    }

    pub fn push(&self, task: AneStreamTask) {
        let mut q = self.queue.lock().unwrap();
        q.push_back(task);
        self.cv.notify_one();
    }

    /// 标记不再有新页面入队，并对剩余待算任务按 `(is_table, n_patches)` 排序：
    /// 非表格小块在队头优先交给 ANE，大块与表格在队尾便于 GPU 窃取及集中长解码。
    pub fn seal_and_sort(&self) {
        let mut q = self.queue.lock().unwrap();
        let mut vec: Vec<AneStreamTask> = q.drain(..).collect();
        vec.sort_by_key(|t| (if t.is_table { 1 } else { 0 }, t.n_patches));
        q.extend(vec);
        self.sealed.store(true, std::sync::atomic::Ordering::Release);
        self.cv.notify_all();
    }

    pub fn pop_front_blocking(&self) -> Option<AneStreamTask> {
        let mut q = self.queue.lock().unwrap();
        loop {
            if let Some(t) = q.pop_front() {
                return Some(t);
            }
            if self.sealed.load(std::sync::atomic::Ordering::Acquire) {
                return None;
            }
            q = self.cv.wait(q).unwrap();
        }
    }

    pub fn steal_back(&self, max_want: usize) -> (Vec<AneStreamTask>, usize) {
        let mut q = self.queue.lock().unwrap();
        let remaining = q.len();
        let want = max_want.min(remaining);
        let mut stolen = Vec::with_capacity(want);
        for _ in 0..want {
            if let Some(t) = q.pop_back() {
                stolen.push(t);
            } else {
                break;
            }
        }
        (stolen, q.len())
    }

    pub fn remaining_len(&self) -> usize {
        self.queue.lock().unwrap().len()
    }
}

/// 3 级 ANE 视觉流水线的线程句柄组。
pub struct AneVisionHandles<'scope> {
    h_pre: std::thread::ScopedJoinHandle<'scope, ()>,
    h_ane: std::thread::ScopedJoinHandle<'scope, AnePipelineStats>,
    h_post: std::thread::ScopedJoinHandle<'scope, ()>,
}

impl<'scope> AneVisionHandles<'scope> {
    pub fn join(self) -> AnePipelineStats {
        self.h_pre.join().expect("ANE prep thread panicked");
        let stats = self.h_ane.join().expect("ANE eval thread panicked");
        self.h_post.join().expect("ANE post thread panicked");
        stats
    }
}

/// 在给定线程作用域内启动 3 级 ANE 视觉流水线（CPU 缩放+PatchEmbed -> ANE 硬件求值 -> CPU Projector）。
pub fn spawn_ane_vision_pipeline<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    ane: &'env crate::ane::vision::AneVisionEngine,
    feed_q: std::sync::Arc<AneFeedQueue>,
    min_pixels: i32,
    max_pixels: i32,
    vision_config: VisionConfig,
) -> (
    std::sync::mpsc::Receiver<Result<AneReadyFeature>>,
    AneVisionHandles<'scope>,
) {
    let (tx_prep, rx_prep) = std::sync::mpsc::sync_channel::<
        Result<(usize, i32, i32, crate::ane::vision::AnePreparedInput)>,
    >(3);
    let (tx_raw, rx_raw) =
        std::sync::mpsc::sync_channel::<Result<(usize, i32, i32, crate::ane::vision::AneRawOutput)>>(3);
    let (tx_ready, rx_ready) = std::sync::mpsc::channel::<Result<AneReadyFeature>>();

    let h_pre = scope.spawn(move || {
        while let Some(task) = feed_q.pop_front_blocking() {
            let ci = preprocess_image_cpu(&task.image, min_pixels, max_pixels, &vision_config);
            let res = ane
                .prepare_input(&ci.patches_hwc, ci.grid_h as usize, ci.grid_w as usize)
                .map(|p| (task.idx, ci.grid_h, ci.grid_w, p));
            if tx_prep.send(res).is_err() {
                break;
            }
        }
    });

    let h_ane = scope.spawn(move || {
        let mut t_first: Option<std::time::Instant> = None;
        let mut count = 0usize;
        let mut hw_ms = 0u128;
        for item in rx_prep {
            let first = *t_first.get_or_insert_with(std::time::Instant::now);
            let _ = first;
            let res = item.and_then(|(idx, gh, gw, prep)| {
                let th = std::time::Instant::now();
                let raw = ane.eval_ane(prep)?;
                hw_ms += th.elapsed().as_millis();
                Ok((idx, gh, gw, raw))
            });
            count += 1;
            if tx_raw.send(res).is_err() {
                break;
            }
        }
        let wall_ms = t_first.map(|t| t.elapsed().as_millis()).unwrap_or(0);
        AnePipelineStats {
            count,
            wall_ms,
            hw_ms,
        }
    });

    let h_post = scope.spawn(move || {
        for item in rx_raw {
            let res = item.and_then(|(idx, gh, gw, raw)| {
                let feat_f32 = ane.finish_output(raw)?;
                Ok(AneReadyFeature {
                    idx,
                    grid_h: gh,
                    grid_w: gw,
                    feat_f32,
                })
            });
            if tx_ready.send(res).is_err() {
                break;
            }
        }
    });

    (
        rx_ready,
        AneVisionHandles {
            h_pre,
            h_ane,
            h_post,
        },
    )
}

impl PaddleOcrVlModel {
    pub fn generate_batch(
        &mut self,
        items: &[(&DynamicImage, &str, bool)],
        max_tokens: usize,
        min_pixels: i32,
        max_pixels: i32,
        config: &ModelConfig,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Result<Vec<String>> {
        self.generate_batch_accel(items, max_tokens, min_pixels, max_pixels, config, tokenizer, None)
    }

    /// 异构加速批量识别（支持整篇文档级连续批处理 + ANE 视觉编码线程与 GPU 解码并行 + 原地槽位池）。
    pub fn generate_batch_accel(
        &mut self,
        items: &[(&DynamicImage, &str, bool)],
        max_tokens: usize,
        min_pixels: i32,
        max_pixels: i32,
        config: &ModelConfig,
        tokenizer: &tokenizers::Tokenizer,
        ane_vision: Option<&crate::ane::vision::AneVisionEngine>,
    ) -> Result<Vec<String>> {
        use std::sync::Arc;

        let n = items.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let factor = config.vision_config.patch_size * config.vision_config.spatial_merge_size;
        let patch = config.vision_config.patch_size;
        let max_ane_patches = ane_vision.map(|a| a.max_patches()).unwrap_or(0);

        let mut gpu_only_indices: Vec<usize> = Vec::new();
        let feed_q = Arc::new(AneFeedQueue::new());
        for (i, (img, prompt, _)) in items.iter().enumerate() {
            let (rh, rw) = smart_resize(
                img.height() as i32,
                img.width() as i32,
                factor,
                min_pixels,
                max_pixels,
            );
            let np = (rh / patch) * (rw / patch);
            let is_table = prompt.starts_with("Table");
            if ane_vision.is_some() && (np as usize) <= max_ane_patches {
                feed_q.push(AneStreamTask {
                    idx: i,
                    image: (*img).clone(),
                    is_table,
                    n_patches: np,
                });
            } else {
                gpu_only_indices.push(i);
            }
        }
        feed_q.seal_and_sort();

        std::thread::scope(|scope| {
            let (rx_ready, ane_handles) = if let Some(ane) = ane_vision {
                let (rx, h) = spawn_ane_vision_pipeline(
                    scope,
                    ane,
                    Arc::clone(&feed_q),
                    min_pixels,
                    max_pixels,
                    config.vision_config.clone(),
                );
                (Some(rx), Some(h))
            } else {
                (None, None)
            };
            self.generate_batch_consume_stream(
                items,
                gpu_only_indices,
                if ane_vision.is_some() {
                    Some(Arc::clone(&feed_q))
                } else {
                    None
                },
                rx_ready,
                ane_handles,
                max_tokens,
                min_pixels,
                max_pixels,
                config,
                tokenizer,
            )
        })
    }

    /// 消费已启动（可与页面 Layout 重叠预热）的 ANE 视觉流水线并执行 GPU 紧凑连续批处理解码。
    #[allow(clippy::too_many_arguments)]
    pub fn generate_batch_consume_stream<'scope>(
        &mut self,
        items: &[(&DynamicImage, &str, bool)],
        mut gpu_only_indices: Vec<usize>,
        feed_q: Option<std::sync::Arc<AneFeedQueue>>,
        rx_ready: Option<std::sync::mpsc::Receiver<Result<AneReadyFeature>>>,
        ane_handles: Option<AneVisionHandles<'scope>>,
        max_tokens: usize,
        min_pixels: i32,
        max_pixels: i32,
        config: &ModelConfig,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Result<Vec<String>> {
        use mlx_rs::ops::indexing::TryIndexMutOp;
        use std::collections::VecDeque;

        let n = items.len();
        if n == 0 {
            if let Some(h) = ane_handles {
                let _ = h.join();
            }
            return Ok(Vec::new());
        }
        let timing_start = std::time::Instant::now();

        let factor = config.vision_config.patch_size * config.vision_config.spatial_merge_size;
        let patch_size = config.vision_config.patch_size;
        let weight_dtype = self.visual.embeddings.patch_embedding.weight.as_ref().dtype();
        let layer_count = self.language_model.model.layers.len();
        let hidden_size = config.hidden_size;

        // 按 (grid_h, grid_w) 预建所有条目的分词与 RoPE 元数据（纯 CPU 轻量操作）
        let mut metas: Vec<PreppedMeta> = Vec::with_capacity(n);
        for (img, prompt_text, _) in items {
            let (rh, rw) = smart_resize(
                img.height() as i32,
                img.width() as i32,
                factor,
                min_pixels,
                max_pixels,
            );
            let gh = rh / patch_size;
            let gw = rw / patch_size;
            metas.push(Self::build_prepped_meta(gh, gw, prompt_text, tokenizer)?);
        }

        // GPU 必跑大图：表格优先（LPT 尽早启动长解码以与其余短块完全并行）
        gpu_only_indices.sort_by_key(|&i| {
            let is_table = if items[i].1.starts_with("Table") { 0 } else { 1 };
            let np = metas[i].grid_h * metas[i].grid_w;
            (is_table, -np)
        });

        let is_table_item: Vec<bool> = items.iter().map(|(_, p, _)| p.starts_with("Table")).collect();
        let mut generated: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut finished: Vec<bool> = vec![max_tokens == 0; n];
        let mut decode_steps: Vec<usize> = vec![0; n];
        let mut decode_cos_sin_store: Vec<Option<(Array, Array)>> = (0..n).map(|_| None).collect();
        let mut prefilled_short: VecDeque<(usize, PrefillState)> = VecDeque::new();
        let mut prefilled_table: VecDeque<(usize, PrefillState)> = VecDeque::new();

        // 活跃波次（左对齐原地槽位池 + 动态紧凑 KV Cache；B=32 为 M4 Pro 最佳吞吐点）
        const MAX_ACTIVE: usize = 32;
        const SYNC_STRIDE: usize = 16;
        const KV_GROW_CHUNK: i32 = 96;

        let mut wave: Vec<Option<usize>> = Vec::new();
        let mut bkv: Vec<BatchedKv> = Vec::new();
        let mut wave_lens: Vec<i32> = Vec::new();
        let mut wave_left_pad: Vec<i32> = Vec::new();
        let mut wave_cur_len: i32 = 0;
        let mut wave_cap: i32 = 0;
        let mut wave_mask_host: Vec<f32> = Vec::new();
        let mut wave_mask_full: Option<Array> = None;
        let mut wave_token: Option<Array> = None;
        let mut kv_dtype = weight_dtype;
        let dummy_cos_sin = ops::zeros_dtype(&[1, 1, config.head_dim], weight_dtype)?;

        let mut ane_vision_count = 0usize;
        let mut gpu_vision_count = 0usize;
        let mut ane_wall_ms = 0u128;
        let mut ane_hw_ms = 0u128;
        let mut gpu_vision_ms = 0u128;
        let mut gpu_prefill_ms = 0u128;
        let mut gpu_decode_ms = 0u128;
        let mut gpu_sync_ms = 0u128;
        let mut gpu_rebuild_ms = 0u128;
        let mut gpu_wait_ane_ms = 0u128;
        let mut rebuild_count = 0usize;
        let mut inplace_fill_count = 0usize;
        let mut decode_step_count = 0usize;
        let mut decode_batch_sum = 0usize;

        let mut ane_done = rx_ready.is_none();
        let mut gpu_only_pos = 0usize;
        let mut total_prefilled = 0usize;
        let mut total_finished = if max_tokens == 0 { n } else { 0 };
        let mut pending_tokens: Vec<(Vec<Option<usize>>, Array)> = Vec::new();
        let mut ane_feat_buf: Vec<(usize, Array)> = Vec::new();
        let mut steps_since_sync = 0usize;

        // 辅助函数：把一批 (idx, feat) 按相似 seq_len 分组做 Batched Prefill，按是否表格分入两个队列
        let run_batched_prefill = |this: &mut Self,
                                   items_feat: Vec<(usize, Array)>,
                                   out_short: &mut VecDeque<(usize, PrefillState)>,
                                   out_table: &mut VecDeque<(usize, PrefillState)>|
         -> Result<()> {
            if items_feat.is_empty() {
                return Ok(());
            }
            let mut ord: Vec<usize> = (0..items_feat.len()).collect();
            ord.sort_by_key(|&k| -metas[items_feat[k].0].seq_len);
            let mut gi = 0usize;
            while gi < ord.len() {
                let gmax = metas[items_feat[ord[gi]].0].seq_len;
                let mut grp = Vec::new();
                while gi < ord.len() && grp.len() < 16 {
                    let sl = metas[items_feat[ord[gi]].0].seq_len;
                    if !grp.is_empty() && (sl as f64) < 0.70 * gmax as f64 {
                        break;
                    }
                    grp.push(ord[gi]);
                    gi += 1;
                }
                let batch_refs: Vec<(&PreppedMeta, &Array)> = grp
                    .iter()
                    .map(|&k| (&metas[items_feat[k].0], &items_feat[k].1))
                    .collect();
                let states =
                    this.finish_prefill_batch(&batch_refs, max_tokens, config, timing_start)?;
                for (&k, st) in grp.iter().zip(states) {
                    let idx = items_feat[k].0;
                    if is_table_item[idx] {
                        out_table.push_back((idx, st));
                    } else {
                        out_short.push_back((idx, st));
                    }
                }
            }
            Ok(())
        };

        // 辅助函数：GPU 批处理跑 Vision + Batched Prefill
        let run_gpu_vision_batch = |this: &mut Self,
                                    batch_indices: &[usize],
                                    out_short: &mut VecDeque<(usize, PrefillState)>,
                                    out_table: &mut VecDeque<(usize, PrefillState)>|
         -> Result<()> {
            if batch_indices.is_empty() {
                return Ok(());
            }
            let mut ord: Vec<usize> = batch_indices.to_vec();
            ord.sort_by_key(|&i| -(metas[i].grid_h * metas[i].grid_w));
            let mut ready_feats: Vec<(usize, Array)> = Vec::with_capacity(ord.len());
            let mut gi = 0usize;
            while gi < ord.len() {
                let gmax = metas[ord[gi]].grid_h * metas[ord[gi]].grid_w;
                let mut grp = Vec::new();
                while gi < ord.len() && grp.len() < 16 {
                    let np = metas[ord[gi]].grid_h * metas[ord[gi]].grid_w;
                    if !grp.is_empty() && (np as f64) < 0.85 * gmax as f64 {
                        break;
                    }
                    grp.push(ord[gi]);
                    gi += 1;
                }
                let mut vitems = Vec::with_capacity(grp.len());
                for &idx in &grp {
                    let ci = preprocess_image_cpu(
                        items[idx].0,
                        min_pixels,
                        max_pixels,
                        &config.vision_config,
                    );
                    let arr = cpu_patches_to_mlx(&ci.patches_hwc, ci.grid_h, ci.grid_w, patch_size)?
                        .as_dtype(weight_dtype)?;
                    vitems.push((arr, ci.grid_h, ci.grid_w));
                }
                let feats = this
                    .visual
                    .call_batched(&vitems)
                    .map_err(anyhow::Error::from)?;
                for (&idx, feat) in grp.iter().zip(feats) {
                    ready_feats.push((idx, feat));
                }
            }
            run_batched_prefill(this, ready_feats, out_short, out_table)
        };

        // 辅助闭包：重建/压缩左对齐紧凑波次（仅在首次建波、扩宽、扩槽或尾部稀疏时触发）
        let rebuild_wave = |wave: &mut Vec<Option<usize>>,
                            bkv: &mut Vec<BatchedKv>,
                            wave_lens: &mut Vec<i32>,
                            wave_left_pad: &mut Vec<i32>,
                            wave_cur_len: &mut i32,
                            wave_cap: &mut i32,
                            wave_mask_host: &mut Vec<f32>,
                            wave_mask_full: &mut Option<Array>,
                            wave_token: &mut Option<Array>,
                            kv_dtype: &mut Dtype,
                            finished: &[bool],
                            decode_steps: &[usize],
                            new_entries: Vec<(usize, PrefillState)>|
         -> Result<()> {
            let mut alive_old: Vec<(usize, usize)> = Vec::new();
            for (pos, slot) in wave.iter().enumerate() {
                if let Some(si) = *slot {
                    if !finished[si] && decode_steps[si] < max_tokens {
                        alive_old.push((pos, si));
                    }
                }
            }
            let new_b = alive_old.len() + new_entries.len();
            if new_b == 0 {
                wave.clear();
                bkv.clear();
                wave_lens.clear();
                wave_left_pad.clear();
                *wave_cur_len = 0;
                *wave_cap = 0;
                wave_mask_host.clear();
                *wave_mask_full = None;
                *wave_token = None;
                return Ok(());
            }
            if let Some((_, st0)) = new_entries.first() {
                if let Some(dt) = st0.caches[0]
                    .as_ref()
                    .and_then(|e| e.keys.as_ref())
                    .map(|k| k.dtype())
                {
                    *kv_dtype = dt;
                }
            }

            let mut new_wave: Vec<Option<usize>> = Vec::with_capacity(new_b);
            let mut new_lens = Vec::with_capacity(new_b);
            for &(old_p, si) in &alive_old {
                new_wave.push(Some(si));
                new_lens.push(wave_lens[old_p]);
            }
            for (si, st) in &new_entries {
                new_wave.push(Some(*si));
                new_lens.push(st.caches[0].as_ref().unwrap().offset);
            }
            let new_cur_len = *new_lens.iter().max().unwrap();
            let new_cap = new_cur_len + KV_GROW_CHUNK;
            let new_lpad: Vec<i32> = new_lens.iter().map(|&l| new_cur_len - l).collect();

            let mut nbkv = Vec::with_capacity(layer_count);
            for layer in 0..layer_count {
                let mut bk = ops::zeros_dtype(&[new_b as i32, 2, new_cap, 128], *kv_dtype)?;
                let mut bv = ops::zeros_dtype(&[new_b as i32, 2, new_cap, 128], *kv_dtype)?;
                let mut wi = 0i32;
                for &(old_p, _) in &alive_old {
                    let old_start = wave_left_pad[old_p];
                    let old_end = *wave_cur_len;
                    let dst_start = new_lpad[wi as usize];
                    let krow = bkv[layer]
                        .keys
                        .index((old_p as i32..old_p as i32 + 1, 0..2, old_start..old_end, 0..128));
                    let vrow = bkv[layer]
                        .values
                        .index((old_p as i32..old_p as i32 + 1, 0..2, old_start..old_end, 0..128));
                    bk.try_index_mut((wi..wi + 1, 0..2, dst_start..new_cur_len, 0..128), &krow)?;
                    bv.try_index_mut((wi..wi + 1, 0..2, dst_start..new_cur_len, 0..128), &vrow)?;
                    wi += 1;
                }
                for (_, st) in &new_entries {
                    let entry = st.caches[layer].as_ref().expect("prefill kv");
                    let len = entry.offset;
                    let dst_start = new_lpad[wi as usize];
                    let krow = entry.keys.as_ref().unwrap().index((0..1, 0..2, 0..len, 0..128));
                    let vrow = entry.values.as_ref().unwrap().index((0..1, 0..2, 0..len, 0..128));
                    bk.try_index_mut((wi..wi + 1, 0..2, dst_start..new_cur_len, 0..128), &krow)?;
                    bv.try_index_mut((wi..wi + 1, 0..2, dst_start..new_cur_len, 0..128), &vrow)?;
                    wi += 1;
                }
                nbkv.push(BatchedKv { keys: bk, values: bv });
            }

            let mut mask_data = vec![0.0f32; new_b * new_cap as usize];
            for (wi, &lp) in new_lpad.iter().enumerate() {
                let row_off = wi * new_cap as usize;
                for j in 0..lp as usize {
                    mask_data[row_off + j] = -10000.0;
                }
            }
            let mask_arr =
                Array::from_slice::<f32>(&mask_data, &[new_b as i32, 1, 1, new_cap])
                    .as_dtype(*kv_dtype)?;

            let mut tok_parts: Vec<Array> = Vec::with_capacity(new_b);
            if !alive_old.is_empty() {
                let old_tok = wave_token.take().expect("alive wave_token");
                let pos: Vec<i32> = alive_old.iter().map(|&(p, _)| p as i32).collect();
                let pos_arr = Array::from_slice::<i32>(&pos, &[pos.len() as i32, 1]);
                tok_parts.push(mlx_rs::ops::indexing::take_along_axis(&old_tok, &pos_arr, 0)?);
            }
            for (_, st) in &new_entries {
                tok_parts.push(st.first_token.clone());
            }
            let new_tok = if tok_parts.len() == 1 {
                tok_parts.into_iter().next().unwrap()
            } else {
                ops::concatenate_axis(&tok_parts, 0)?
            };

            *wave = new_wave;
            *bkv = nbkv;
            *wave_lens = new_lens;
            *wave_left_pad = new_lpad;
            *wave_cur_len = new_cur_len;
            *wave_cap = new_cap;
            *wave_mask_host = mask_data;
            *wave_mask_full = Some(mask_arr);
            *wave_token = Some(new_tok);
            Ok(())
        };

        // 主调度循环：融合 ANE 产出 + Batched Prefill + GPU 自适应负载均衡窃取 + 原地槽位池连续批处理 Decode
        while total_finished < n {
            // A. 非阻塞收集 ANE 流水线特征到 ane_feat_buf，攒满 8 条以上再统一做 Batched Prefill（提升 GEMM 利用率）
            if let Some(ref rx) = rx_ready {
                loop {
                    match rx.try_recv() {
                        Ok(msg) => {
                            let ready = msg?;
                            let m = ((ready.grid_h / 2) * (ready.grid_w / 2)) as i32;
                            let feat = Array::from_slice::<f32>(&ready.feat_f32, &[m, hidden_size])
                                .as_dtype(weight_dtype)?;
                            ane_feat_buf.push((ready.idx, feat));
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            ane_done = true;
                            break;
                        }
                    }
                }
            }
            let alive_now_a = wave.iter().filter(|s| s.is_some()).count();
            let ready_now_a = prefilled_short.len() + prefilled_table.len();
            let flush_ane_buf = !ane_feat_buf.is_empty()
                && (ane_feat_buf.len() >= 8
                    || ane_done
                    || alive_now_a == 0
                    || alive_now_a + ready_now_a < 16);
            if flush_ane_buf {
                let tp = std::time::Instant::now();
                let batch = std::mem::take(&mut ane_feat_buf);
                let cnt = batch.len();
                run_batched_prefill(self, batch, &mut prefilled_short, &mut prefilled_table)?;
                gpu_prefill_ms += tp.elapsed().as_millis();
                total_prefilled += cnt;
            }

            // B. 按需负载均衡：GPU 优先消化必跑大图，仅当活跃与就绪总量不足 16（GPU 即将饥饿）时才从 ANE 队尾窃取
            let alive_now = wave.iter().filter(|s| s.is_some()).count();
            let ready_total = prefilled_short.len() + prefilled_table.len() + ane_feat_buf.len();
            if gpu_only_pos < gpu_only_indices.len() && ready_total < 16 {
                let tv = std::time::Instant::now();
                let take = 16.min(gpu_only_indices.len() - gpu_only_pos);
                let slice = &gpu_only_indices[gpu_only_pos..gpu_only_pos + take];
                gpu_only_pos += take;
                run_gpu_vision_batch(self, slice, &mut prefilled_short, &mut prefilled_table)?;
                gpu_vision_ms += tv.elapsed().as_millis();
                gpu_vision_count += take;
                total_prefilled += take;
            } else if let Some(ref fq) = feed_q {
                let rem = fq.remaining_len();
                let should_steal = rem > 0 && (alive_now == 0 || alive_now + ready_total < 16);
                if should_steal {
                    let want = if alive_now == 0 {
                        8
                    } else {
                        (16usize.saturating_sub(alive_now + ready_total)).clamp(4, 8)
                    };
                    let (stolen, _) = fq.steal_back(want);
                    if !stolen.is_empty() {
                        let stolen_idx: Vec<usize> = stolen.iter().map(|t| t.idx).collect();
                        let tv = std::time::Instant::now();
                        run_gpu_vision_batch(
                            self,
                            &stolen_idx,
                            &mut prefilled_short,
                            &mut prefilled_table,
                        )?;
                        gpu_vision_ms += tv.elapsed().as_millis();
                        gpu_vision_count += stolen_idx.len();
                        total_prefilled += stolen_idx.len();
                    }
                }
            }

            // C. 若波次为空且暂无条目，则阻塞等待 ANE 通道送出下一条
            let ready_total = prefilled_short.len() + prefilled_table.len();
            if alive_now == 0 && ready_total == 0 && !ane_done {
                if let Some(ref rx) = rx_ready {
                    let tw = std::time::Instant::now();
                    match rx.recv() {
                        Ok(msg) => {
                            gpu_wait_ane_ms += tw.elapsed().as_millis();
                            let tp = std::time::Instant::now();
                            let ready = msg?;
                            let m = ((ready.grid_h / 2) * (ready.grid_w / 2)) as i32;
                            let feat = Array::from_slice::<f32>(&ready.feat_f32, &[m, hidden_size])
                                .as_dtype(weight_dtype)?;
                            let st = self.finish_prefill_meta(
                                &metas[ready.idx],
                                &feat,
                                max_tokens,
                                config,
                                timing_start,
                            )?;
                            gpu_prefill_ms += tp.elapsed().as_millis();
                            if is_table_item[ready.idx] {
                                prefilled_table.push_back((ready.idx, st));
                            } else {
                                prefilled_short.push_back((ready.idx, st));
                            }
                            total_prefilled += 1;
                        }
                        Err(_) => {
                            gpu_wait_ane_ms += tw.elapsed().as_millis();
                            ane_done = true;
                        }
                    }
                }
            }

            // D. 检查是否需要同步 pending_tokens（LPT 调度：表格与短块同池满载，最长任务最先启动以消除尾部等待）
            let alive_now = wave.iter().filter(|s| s.is_some()).count();
            let admit_source_len = prefilled_table.len() + prefilled_short.len();
            let has_new_to_admit = admit_source_len > 0
                && (alive_now == 0
                    || (alive_now < MAX_ACTIVE
                        && (admit_source_len >= 8
                            || total_prefilled == n
                            || steps_since_sync >= SYNC_STRIDE)));
            let hit_max_step = wave
                .iter()
                .flatten()
                .any(|&i| decode_steps[i] >= max_tokens);
            let need_sync = !pending_tokens.is_empty()
                && (steps_since_sync >= SYNC_STRIDE || has_new_to_admit || hit_max_step);

            let mut wave_changed = false;
            if need_sync {
                let ts = std::time::Instant::now();
                for (snap_wave, tensor) in pending_tokens.drain(..) {
                    tensor.eval()?;
                    let ids = tensor.as_slice::<i32>();
                    for (bi, slot) in snap_wave.iter().enumerate() {
                        let Some(i) = *slot else {
                            continue;
                        };
                        if finished[i] {
                            continue;
                        }
                        let id = ids[bi];
                        if id == config.eos_token_id {
                            finished[i] = true;
                            total_finished += 1;
                            wave_changed = true;
                            continue;
                        }
                        generated[i].push(id as u32);
                        if generated[i].len() >= max_tokens {
                            finished[i] = true;
                            total_finished += 1;
                            wave_changed = true;
                        }
                    }
                }
                for slot in wave.iter_mut() {
                    if let Some(i) = *slot {
                        if finished[i] || decode_steps[i] >= max_tokens {
                            *slot = None;
                        }
                    }
                }
                gpu_sync_ms += ts.elapsed().as_millis();
                steps_since_sync = 0;
            }

            // E. 原地槽位填充优先（LPT：优先接纳长表格以与短块完全并行）；仅在左侧死 padding >= 192 列、需扩槽/扩宽或尾部稀疏时紧凑重建
            if wave_changed || has_new_to_admit {
                let tr = std::time::Instant::now();
                let mut free_slots: Vec<usize> = Vec::new();
                let mut alive_cnt = 0usize;
                let mut alive_max_len = 0i32;
                for (bi, slot) in wave.iter().enumerate() {
                    if slot.is_some() {
                        alive_cnt += 1;
                        alive_max_len = alive_max_len.max(wave_lens[bi]);
                    } else {
                        free_slots.push(bi);
                    }
                }
                let admit_cap = MAX_ACTIVE.saturating_sub(alive_cnt);
                let mut to_admit: Vec<(usize, PrefillState)> = Vec::new();
                while to_admit.len() < admit_cap {
                    let next_item = prefilled_table
                        .pop_front()
                        .or_else(|| prefilled_short.pop_front());
                    let Some((si, mut st)) = next_item else {
                        break;
                    };
                    pending_tokens.push((vec![Some(si)], st.first_token.clone()));
                    decode_cos_sin_store[si] = st.decode_cos_sin.take();
                    to_admit.push((si, st));
                }

                let new_alive = alive_cnt + to_admit.len();
                let empty_after = wave.len().saturating_sub(new_alive);
                let dead_left_pad = wave_cur_len - alive_max_len;
                let need_left_trim = dead_left_pad >= 192;
                let fits_inplace = !wave.is_empty()
                    && alive_cnt > 0
                    && !need_left_trim
                    && to_admit.len() <= free_slots.len()
                    && to_admit
                        .iter()
                        .all(|(_, st)| st.caches[0].as_ref().unwrap().offset <= wave_cur_len)
                    && !(prefilled_short.is_empty()
                        && prefilled_table.is_empty()
                        && total_prefilled == n
                        && empty_after * 3 > wave.len());

                if fits_inplace {
                    if !to_admit.is_empty() {
                        let cap_u = wave_cap as usize;
                        let wt = wave_token.as_mut().expect("inplace wave_token");
                        for (k, (si, st)) in to_admit.into_iter().enumerate() {
                            let bi = free_slots[k];
                            let bi_i32 = bi as i32;
                            let len = st.caches[0].as_ref().unwrap().offset;
                            let lpad = wave_cur_len - len;
                            wave[bi] = Some(si);
                            wave_lens[bi] = len;
                            wave_left_pad[bi] = lpad;
                            for layer in 0..layer_count {
                                let entry = st.caches[layer].as_ref().expect("prefill kv");
                                let krow =
                                    entry.keys.as_ref().unwrap().index((0..1, 0..2, 0..len, 0..128));
                                let vrow = entry
                                    .values
                                    .as_ref()
                                    .unwrap()
                                    .index((0..1, 0..2, 0..len, 0..128));
                                bkv[layer].keys.try_index_mut(
                                    (bi_i32..bi_i32 + 1, 0..2, lpad..wave_cur_len, 0..128),
                                    &krow,
                                )?;
                                bkv[layer].values.try_index_mut(
                                    (bi_i32..bi_i32 + 1, 0..2, lpad..wave_cur_len, 0..128),
                                    &vrow,
                                )?;
                            }
                            let row_off = bi * cap_u;
                            for j in 0..lpad as usize {
                                wave_mask_host[row_off + j] = -10000.0;
                            }
                            for j in lpad as usize..cap_u {
                                wave_mask_host[row_off + j] = 0.0;
                            }
                            wt.try_index_mut((bi_i32..bi_i32 + 1, 0..1), &st.first_token)?;
                            inplace_fill_count += 1;
                        }
                        wave_mask_full = Some(
                            Array::from_slice::<f32>(
                                &wave_mask_host,
                                &[wave.len() as i32, 1, 1, wave_cap],
                            )
                            .as_dtype(kv_dtype)?,
                        );
                    }
                    gpu_rebuild_ms += tr.elapsed().as_millis();
                } else {
                    rebuild_wave(
                        &mut wave,
                        &mut bkv,
                        &mut wave_lens,
                        &mut wave_left_pad,
                        &mut wave_cur_len,
                        &mut wave_cap,
                        &mut wave_mask_host,
                        &mut wave_mask_full,
                        &mut wave_token,
                        &mut kv_dtype,
                        &finished,
                        &decode_steps,
                        to_admit,
                    )?;
                    gpu_rebuild_ms += tr.elapsed().as_millis();
                    rebuild_count += 1;
                }
            }

            if wave.iter().all(|s| s.is_none()) {
                if total_finished >= n {
                    break;
                }
                continue;
            }

            // F. 若紧凑 KV cache 写满，动态扩展 +KV_GROW_CHUNK 列
            if wave_cur_len >= wave_cap {
                let b = wave.len() as i32;
                let pad_kv = ops::zeros_dtype(&[b, 2, KV_GROW_CHUNK, 128], kv_dtype)?;
                for kv in bkv.iter_mut() {
                    kv.keys = ops::concatenate_axis(&[kv.keys.clone(), pad_kv.clone()], 2)?;
                    kv.values = ops::concatenate_axis(&[kv.values.clone(), pad_kv.clone()], 2)?;
                }
                let old_cap = wave_cap as usize;
                let new_cap = (wave_cap + KV_GROW_CHUNK) as usize;
                let mut new_host = vec![0.0f32; wave.len() * new_cap];
                for bi in 0..wave.len() {
                    new_host[bi * new_cap..bi * new_cap + old_cap]
                        .copy_from_slice(&wave_mask_host[bi * old_cap..(bi + 1) * old_cap]);
                }
                wave_mask_host = new_host;
                let pad_mask = ops::zeros_dtype(&[b, 1, 1, KV_GROW_CHUNK], kv_dtype)?;
                wave_mask_full = Some(ops::concatenate_axis(
                    &[wave_mask_full.take().unwrap(), pad_mask],
                    3,
                )?);
                wave_cap += KV_GROW_CHUNK;
            }

            // G. 单步紧凑批量 Decode
            let td = std::time::Instant::now();
            let embeds = self
                .language_model
                .model
                .embed_tokens
                .forward(wave_token.as_ref().unwrap())
                .map_err(anyhow::Error::from)?;
            let mut cos_parts: Vec<Array> = Vec::with_capacity(wave.len());
            let mut sin_parts: Vec<Array> = Vec::with_capacity(wave.len());
            for slot in &wave {
                if let Some(i) = *slot {
                    let (decode_cos, decode_sin) = decode_cos_sin_store[i].as_ref().unwrap();
                    let s = decode_steps[i] as i32;
                    cos_parts.push(decode_cos.index((s..s + 1, ..)));
                    sin_parts.push(decode_sin.index((s..s + 1, ..)));
                } else {
                    cos_parts.push(dummy_cos_sin.clone());
                    sin_parts.push(dummy_cos_sin.clone());
                }
            }
            let cos_stack = ops::concatenate_axis(&cos_parts, 0)?;
            let sin_stack = ops::concatenate_axis(&sin_parts, 0)?;
            let next_len = wave_cur_len + 1;
            let mask_slice = wave_mask_full
                .as_ref()
                .unwrap()
                .index((.., .., .., 0..next_len));
            let logits = self.lm_decode_compact(
                &embeds,
                &cos_stack,
                &sin_stack,
                &mut bkv,
                wave_cur_len,
                &mask_slice,
            )?;
            wave_cur_len = next_len;
            for (bi, slot) in wave.iter().enumerate() {
                if let Some(i) = *slot {
                    wave_lens[bi] += 1;
                    decode_steps[i] += 1;
                }
            }
            let last = logits.index((.., 0..1, ..));
            let argmax_b =
                mlx_rs::ops::indexing::argmax_axis(&last, -1, false)?.as_type::<i32>()?;
            wave_token = Some(argmax_b.clone());
            pending_tokens.push((wave.clone(), argmax_b));
            steps_since_sync += 1;
            decode_step_count += 1;
            decode_batch_sum += wave.iter().filter(|s| s.is_some()).count();
            gpu_decode_ms += td.elapsed().as_millis();
        }

        // 清空剩余 pending_tokens
        for (snap_wave, tensor) in pending_tokens.drain(..) {
            tensor.eval()?;
            let ids = tensor.as_slice::<i32>();
            for (bi, slot) in snap_wave.iter().enumerate() {
                let Some(i) = *slot else {
                    continue;
                };
                if finished[i] {
                    continue;
                }
                let id = ids[bi];
                if id == config.eos_token_id {
                    finished[i] = true;
                    continue;
                }
                generated[i].push(id as u32);
                if generated[i].len() >= max_tokens {
                    finished[i] = true;
                }
            }
        }

        if let Some(handles) = ane_handles {
            let stats = handles.join();
            ane_vision_count = stats.count;
            ane_wall_ms = stats.wall_ms;
            ane_hw_ms = stats.hw_ms;
        }

        let total_tokens: usize = generated.iter().map(|g| g.len()).sum();
        tracing::info!(
            "VLM 异构批量识别完成: items={} (ANE={} wall={:.1}s hw={:.1}s, GPU={}) tokens={} steps={} avg_b={:.1} | gpu_vis={}ms prefill={}ms dec_enq={}ms sync={}ms rebuild={}ms(rb={},ip={}) wait_ane={}ms | 总用时 {:.2}s",
            n,
            ane_vision_count,
            ane_wall_ms as f64 / 1000.0,
            ane_hw_ms as f64 / 1000.0,
            gpu_vision_count,
            total_tokens,
            decode_step_count,
            decode_batch_sum as f64 / decode_step_count.max(1) as f64,
            gpu_vision_ms,
            gpu_prefill_ms,
            gpu_decode_ms,
            gpu_sync_ms,
            gpu_rebuild_ms,
            rebuild_count,
            inplace_fill_count,
            gpu_wait_ane_ms,
            timing_start.elapsed().as_secs_f32()
        );
        let mut texts = Vec::with_capacity(n);
        for (i, (_, _, skip_special)) in items.iter().enumerate() {
            texts.push(
                tokenizer
                    .decode(&generated[i], *skip_special)
                    .map_err(|e| anyhow::anyhow!(e.to_string()))?,
            );
        }
        Ok(texts)
    }
}

fn argmax_last_tensor(logits: &Array) -> MResult<Array> {
    let last = logits.index((
        ..,
        (logits.shape()[1] - 1)..logits.shape()[1],
        ..,
    ));
    let idx = mlx_rs::ops::indexing::argmax_axis(&last, -1, false)?;
    idx.as_type::<i32>()
}

fn merge_image_features(
    image_token_id: i32,
    image_features: &Array,
    inputs_embeds: &Array,
    input_ids: &Array,
) -> Result<Array> {
    let mask = input_ids.eq(&Array::from_int(image_token_id))?;
    let mask_i32 = mask.as_type::<i32>()?;
    let cumsum = mask_i32.cumsum(1, false, true)?;
    let feature_indices = ops::r#where(
        &mask,
        &cumsum.add(&Array::from_int(-1))?,
        &ops::zeros::<i32>(&[1, input_ids.shape()[1]])?,
    )?;
    let gathered = image_features.index((feature_indices.squeeze_axes(&[0])?,));
    let expanded = mask.expand_dims(-1)?;
    let embeds0 = inputs_embeds.index(0);
    let merged = ops::r#where(&expanded, &gathered, &embeds0)?;
    merged.reshape(&[1, input_ids.shape()[1], -1]).map_err(anyhow::Error::from)
}

fn rope_index(
    input_ids: &[i32],
    image_token_id: i32,
    vision_start_token_id: i32,
    llm_grid_h: i32,
    llm_grid_w: i32,
) -> Result<(Array, i32)> {
    let seq_len = input_ids.len() as i32;
    let num_image_tokens = input_ids.iter().filter(|t| **t == image_token_id).count() as i32;
    let ed = input_ids
        .iter()
        .position(|t| *t == image_token_id)
        .map(|p| p as i32)
        .unwrap_or(seq_len);
    let text_len = ed;
    let grid_t = 1;

    let seg_text = {
        let ar = arange_i32(text_len)?;
        let reshaped = ar.reshape(&[1, text_len])?;
        ops::broadcast_to(&reshaped, &[3, text_len])?
    };
    let merged_count = llm_grid_h * llm_grid_w * grid_t;
    let seg_image = {
        let t_index = ops::zeros::<i32>(&[1, merged_count])?;
        let h_index = {
            let col = arange_i32(llm_grid_h)?.reshape(&[llm_grid_h, 1])?;
            let row = ops::ones::<i32>(&[1, llm_grid_w])?;
            col.multiply(&row)?.reshape(&[merged_count])?
        };
        let w_index = {
            let row = arange_i32(llm_grid_w)?.reshape(&[1, llm_grid_w])?;
            let col = ops::ones::<i32>(&[llm_grid_h, 1])?;
            ops::broadcast_to(&row.multiply(&col)?, &[llm_grid_h, llm_grid_w])?.reshape(&[merged_count])?
        };
        let t1d = t_index.reshape(&[merged_count])?;
        let stacked = ops::stack_axis(&[t1d, h_index, w_index], 0)?;
        stacked.add(&Array::from_int(text_len))?
    };
    let image_max = text_len + (llm_grid_h - 1).max(llm_grid_w - 1).max(grid_t - 1).max(0);
    let st = ed + merged_count;
    let remaining = seq_len - st;
    let mut segments: Vec<Array> = vec![seg_text, seg_image];
    let mut max_pos = image_max;
    if remaining > 0 {
        let st_idx = max_pos + 1;
        let ar = arange_i32(remaining)?;
        let reshaped = ar.reshape(&[1, remaining])?;
        let seg = ops::broadcast_to(&reshaped, &[3, remaining])?.add(&Array::from_int(st_idx))?;
        max_pos = st_idx + remaining - 1;
        segments.push(seg);
    }
    let position_ids = if segments.len() == 1 {
        segments.into_iter().next().unwrap()
    } else {
        ops::concatenate_axis(&segments, 1)?
    };
    let _ = num_image_tokens;
    let position_ids = position_ids.reshape(&[3, 1, seq_len])?;
    let delta = max_pos + 1 - seq_len;
    Ok((position_ids, delta))
}

pub struct ProcessedImage {
    pub patches: Array,
    pub grid_h: i32,
    pub grid_w: i32,
}

pub fn smart_resize(height: i32, width: i32, factor: i32, min_pixels: i32, max_pixels: i32) -> (i32, i32) {
    let (mut h, mut w) = (height, width);
    if h < factor {
        w = ((w * factor) as f32 / h as f32).round() as i32;
        h = factor;
    }
    if w < factor {
        h = ((h * factor) as f32 / w as f32).round() as i32;
        w = factor;
    }
    assert!((h.max(w) as f32 / h.min(w) as f32) <= 200.0);
    let mut h_bar = (h as f32 / factor as f32).round() as i32 * factor;
    let mut w_bar = (w as f32 / factor as f32).round() as i32 * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) as f32 / max_pixels as f32).sqrt();
        h_bar = ((h as f32 / beta / factor as f32).floor() as i32) * factor;
        w_bar = ((w as f32 / beta / factor as f32).floor() as i32) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f32 / (h * w) as f32).sqrt();
        h_bar = ((h as f32 * beta / factor as f32).ceil() as i32) * factor;
        w_bar = ((w as f32 * beta / factor as f32).ceil() as i32) * factor;
    }
    (h_bar, w_bar)
}

/// CPU 预处理：CatmullRom 缩放并按 `[grid_h * grid_w, patch_h, patch_w, 3]` 展开归一化 f32，
/// 可直接送入 ANE Vision 或通过 `cpu_patches_to_mlx` 转为 MLX 张量。
pub fn preprocess_image_cpu(
    image: &DynamicImage,
    min_pixels: i32,
    max_pixels: i32,
    vision_config: &VisionConfig,
) -> CpuProcessedImage {
    let rgb = image.to_rgb8();
    let (width, height) = rgb.dimensions();
    let factor = vision_config.patch_size * vision_config.spatial_merge_size;
    let (resized_h, resized_w) = smart_resize(
        height as i32,
        width as i32,
        factor,
        min_pixels,
        max_pixels,
    );
    let resized = image::imageops::resize(
        &rgb,
        resized_w as u32,
        resized_h as u32,
        FilterType::CatmullRom,
    );
    let patch = vision_config.patch_size as usize;
    let grid_h = (resized_h as usize) / patch;
    let grid_w = (resized_w as usize) / patch;
    let rw = resized_w as usize;
    let raw = resized.as_raw();
    let mut patches_hwc = vec![0.0f32; grid_h * grid_w * patch * patch * 3];
    let patch_elems = patch * patch * 3;
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let dst_base = (gy * grid_w + gx) * patch_elems;
            let mut di = dst_base;
            for py in 0..patch {
                let sy = gy * patch + py;
                let row_start = (sy * rw + gx * patch) * 3;
                for px in 0..patch {
                    let si = row_start + px * 3;
                    patches_hwc[di] = (raw[si] as f32 / 255.0 - 0.5) / 0.5;
                    patches_hwc[di + 1] = (raw[si + 1] as f32 / 255.0 - 0.5) / 0.5;
                    patches_hwc[di + 2] = (raw[si + 2] as f32 / 255.0 - 0.5) / 0.5;
                    di += 3;
                }
            }
        }
    }
    CpuProcessedImage {
        patches_hwc,
        grid_h: grid_h as i32,
        grid_w: grid_w as i32,
    }
}

/// 将 CPU 展开的 `[N, patch, patch, 3]` f32 转为 MLX Vision 所需的 `[1, N, 3, patch, patch]`。
pub fn cpu_patches_to_mlx(
    patches_hwc: &[f32],
    grid_h: i32,
    grid_w: i32,
    patch: i32,
) -> MResult<Array> {
    let n = grid_h * grid_w;
    Array::from_slice::<f32>(patches_hwc, &[1, n, patch, patch, 3])
        .transpose_axes(&[0, 1, 4, 2, 3])
}

pub fn preprocess_image(
    image: &DynamicImage,
    min_pixels: i32,
    max_pixels: i32,
    vision_config: &VisionConfig,
) -> ProcessedImage {
    let rgb = image.to_rgb8();
    let (width, height) = rgb.dimensions();
    let factor = vision_config.patch_size * vision_config.spatial_merge_size;
    let (resized_h, resized_w) = smart_resize(
        height as i32,
        width as i32,
        factor,
        min_pixels,
        max_pixels,
    );
    let resized = image::imageops::resize(
        &rgb,
        resized_w as u32,
        resized_h as u32,
        FilterType::CatmullRom,
    );
    let raw: Vec<u8> = resized.pixels().flat_map(|p| p.0).collect();
    let img = Array::from_slice::<u8>(&raw, &[resized_h, resized_w, 3]);
    let normalized = img
        .as_type::<f32>()
        .unwrap()
        .divide(&Array::from_f32(255.0))
        .unwrap()
        .add(&Array::from_f32(-0.5))
        .unwrap()
        .divide(&Array::from_f32(0.5))
        .unwrap();
    let patch = vision_config.patch_size;
    let grid_h = resized_h / patch;
    let grid_w = resized_w / patch;
    let patches = normalized
        .reshape(&[grid_h, patch, grid_w, patch, 3])
        .unwrap()
        .transpose_axes(&[0, 2, 4, 1, 3])
        .unwrap()
        .reshape(&[1, grid_h * grid_w, 3, patch, patch])
        .unwrap();
    ProcessedImage {
        patches,
        grid_h,
        grid_w,
    }
}

pub fn load_config(dir: &Path) -> Result<ModelConfig> {
    let file = std::fs::File::open(dir.join("config.json"))?;
    let config: ModelConfig = serde_json::from_reader(file)?;
    Ok(config)
}

pub fn load_tokenizer(dir: &Path) -> Result<tokenizers::Tokenizer> {
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    Ok(tok)
}

#[allow(dead_code)]
fn _unused(_img: &ImageBuffer<image::Rgb<u8>, Vec<u8>>) {}
