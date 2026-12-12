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
        rotary_pos_emb: &Array,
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
        let q = apply_rotary_pos_emb_vision_batched(&q, rotary_pos_emb)?;
        let k = apply_rotary_pos_emb_vision_batched(&k, rotary_pos_emb)?;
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

fn apply_rotary_pos_emb_vision_batched(tensor: &Array, freqs: &Array) -> MResult<Array> {
    let orig_dtype = tensor.dtype();
    let cos = ops::tile(&freqs.cos()?.expand_dims(2)?, &[1, 1, 1, 2])?;
    let sin = ops::tile(&freqs.sin()?.expand_dims(2)?, &[1, 1, 1, 2])?;
    let rotated = rotate_half(tensor)?;
    tensor
        .multiply(&cos)?
        .add(&rotated.multiply(&sin)?)?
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
            let attn_out = layer.self_attn.call_batched(&normed, &freqs_stack, mask)?;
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
        if self.keys.is_none() {
            let cap = self.capacity.max(len);
            let buf_shape = [shape[0], shape[1], cap, shape[3]];
            self.keys = Some(mlx_rs::ops::zeros_dtype(&buf_shape, keys.dtype())?);
            self.values = Some(mlx_rs::ops::zeros_dtype(&buf_shape, values.dtype())?);
        }
        let start = self.offset;
        let end = start + len;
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

pub struct PreppedEntry {
    pub processed: ProcessedImage,
    pub input_ids_vec: Vec<i32>,
    pub seq_len: i32,
    pub grid_thw: Array,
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
        let shape = x.shape().to_vec();
        let b = shape[0];
        let l = shape[1];
        let mut queries = self.q_proj.forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let mut keys = self.k_proj.forward(x)?
            .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let mut values = self.v_proj.forward(x)?
            .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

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
    #[param]
    pub gate_proj: QLinear,
    #[param]
    pub up_proj: QLinear,
    #[param]
    pub down_proj: QLinear,
}

impl SwiGluMlp {
    pub fn new(dim: i32, hidden_dim: i32) -> MResult<Self> {
        Ok(Self {
            gate_proj: QLinear::new(dim, hidden_dim, false)?,
            up_proj: QLinear::new(dim, hidden_dim, false)?,
            down_proj: QLinear::new(hidden_dim, dim, false)?,
        })
    }

    pub fn call(&mut self, x: &Array) -> MResult<Array> {
        let gate = self.gate_proj.forward(x)?;
        let silu_gate = nn::silu(&gate)?;
        let up = self.up_proj.forward(x)?;
        let hidden = silu_gate.multiply(&up)?;
        self.down_proj.forward(&hidden)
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
        Ok(model)
    }

    fn language_forward(
        &mut self,
        inputs_embeds: &Array,
        cos_sin: &(Array, Array),
        caches: &mut [Option<KvEntry>],
        causal: bool,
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
        let h = self.language_model.model.norm.forward(&h)?;
        print_stats(&format!("lm.norm[{debug_index}]"), &h);
        self.language_model.lm_head.forward(&h)
    }

    fn preprocess_item(
        image: &DynamicImage,
        prompt_text: &str,
        min_pixels: i32,
        max_pixels: i32,
        config: &ModelConfig,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Result<PreppedEntry> {
        let processed = preprocess_image(image, min_pixels, max_pixels, &config.vision_config);
        let grid_thw = Array::from_slice::<i32>(
            &[1, processed.grid_h, processed.grid_w],
            &[1, 3],
        );
        let num_image_tokens = ((processed.grid_h / 2) * (processed.grid_w / 2)) as usize;
        let prompt = format!(
            "<|begin_of_sentence|>User: <|IMAGE_START|>{}<|IMAGE_END|>{}\nAssistant:\n",
            "<|IMAGE_PLACEHOLDER|>".repeat(num_image_tokens),
            prompt_text
        );
        let encoding = tokenizer
            .encode(prompt.as_str(), false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let input_ids_vec: Vec<i32> = encoding
            .get_ids()
            .iter()
            .map(|id| *id as i32)
            .collect();
        let seq_len = input_ids_vec.len() as i32;
        tracing::debug!(
            "grid {}x{} patches={} seq={}",
            processed.grid_h,
            processed.grid_w,
            processed.grid_h * processed.grid_w,
            seq_len
        );
        Ok(PreppedEntry {
            processed,
            input_ids_vec,
            seq_len,
            grid_thw,
        })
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
    ) -> Result<PrefillState> {
        let timing_start = std::time::Instant::now();
        let prepped = Self::preprocess_item(
            image,
            prompt_text,
            min_pixels,
            max_pixels,
            config,
            tokenizer,
        )?;
        let weight_dtype = self.visual.embeddings.patch_embedding.weight.as_ref().dtype();
        let pixel_values = prepped.processed.patches.as_dtype(weight_dtype)?;
        let image_features = self
            .visual
            .call(&pixel_values, &prepped.grid_thw, 0)
            .map_err(anyhow::Error::from)?;
        tracing::debug!("vision {}ms", timing_start.elapsed().as_millis());
        if std::env::var_os("DOCKIT_SYNC_TIMING").is_some() {
            image_features.eval()?;
            tracing::debug!("vision_sync {}ms", timing_start.elapsed().as_millis());
        }
        print_stats("vision.features", &image_features);
        self.finish_prefill(&prepped, &image_features, max_tokens, config, timing_start)
    }

    fn finish_prefill(
        &mut self,
        prepped: &PreppedEntry,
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
            prepped.processed.grid_h / config.vision_config.spatial_merge_size,
            prepped.processed.grid_w / config.vision_config.spatial_merge_size,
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
        let kv_capacity = seq_len + max_tokens as i32;
        let mut caches: Vec<Option<KvEntry>> = (0..layer_count)
            .map(|_| {
                Some(KvEntry {
                    capacity: kv_capacity,
                    ..Default::default()
                })
            })
            .collect();

        let logits = self.language_forward(
            &merged,
            &cos_sin,
            &mut caches,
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
        let _ = cache_offset;
        Ok(PrefillState {
            caches,
            decode_cos_sin,
            first_token,
        })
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
        let timing_start = std::time::Instant::now();
        let mut state = self.prefill_entry(
            image,
            prompt_text,
            max_tokens,
            min_pixels,
            max_pixels,
            config,
            tokenizer,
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

    fn lm_decode_batched(
        &mut self,
        embeds: &Array,
        cos: &Array,
        sin: &Array,
        bkv: &mut [BatchedKv],
        kv_pos: &Array,
        maxlen: i32,
        mask: &Array,
    ) -> MResult<Array> {
        let b = embeds.shape()[0];
        let cos_b = cos.expand_dims(2)?;
        let sin_b = sin.expand_dims(2)?;
        let mut h = embeds.clone();
        for (idx, layer) in self.language_model.model.layers.iter_mut().enumerate() {
            let normed = layer.input_layernorm.forward(&h)?;
            let attn = {
                let attn = &mut layer.self_attn;
                let q = attn
                    .q_proj
                    .forward(&normed)?
                    .reshape(&[b, 1, attn.n_heads, attn.head_dim])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                let k = attn
                    .k_proj
                    .forward(&normed)?
                    .reshape(&[b, 1, attn.n_kv_heads, attn.head_dim])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                let v = attn
                    .v_proj
                    .forward(&normed)?
                    .reshape(&[b, 1, attn.n_kv_heads, attn.head_dim])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                let q_rot = q
                    .multiply(&cos_b)?
                    .add(&rotate_half(&q)?.multiply(&sin_b)?)?;
                let k_rot = k
                    .multiply(&cos_b)?
                    .add(&rotate_half(&k)?.multiply(&sin_b)?)?;
                {
                    let kv = &mut bkv[idx];
                    kv.keys = kv.keys.put_along_axis(kv_pos, &k_rot, 2)?;
                    kv.values = kv.values.put_along_axis(kv_pos, &v, 2)?;
                }
                let ka = bkv[idx].keys.index((0..b, 0..2, 0..maxlen, 0..128));
                let va = bkv[idx].values.index((0..b, 0..2, 0..maxlen, 0..128));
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

    pub fn generate_batch(
        &mut self,
        items: &[(&DynamicImage, &str, bool)],
        max_tokens: usize,
        min_pixels: i32,
        max_pixels: i32,
        config: &ModelConfig,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Result<Vec<String>> {
        use mlx_rs::ops::indexing::TryIndexMutOp;
        let timing_start = std::time::Instant::now();
        let mut prepped_list: Vec<PreppedEntry> = Vec::with_capacity(items.len());
        for (image, prompt_text, _) in items {
            prepped_list.push(Self::preprocess_item(
                image,
                prompt_text,
                min_pixels,
                max_pixels,
                config,
                tokenizer,
            )?);
        }
        let weight_dtype = self.visual.embeddings.patch_embedding.weight.as_ref().dtype();
        let mut vision_items: Vec<(Array, i32, i32)> = Vec::with_capacity(items.len());
        for prepped in &prepped_list {
            vision_items.push((
                prepped.processed.patches.as_dtype(weight_dtype)?,
                prepped.processed.grid_h,
                prepped.processed.grid_w,
            ));
        }
        // 按补丁数量从大到小分组做视觉批处理，限制填充浪费在 1.5 倍以内。
        let mut order: Vec<usize> = (0..vision_items.len()).collect();
        order.sort_by_key(|&i| -(vision_items[i].1 * vision_items[i].2));
        let mut grouped: Vec<Option<Array>> =
            (0..vision_items.len()).map(|_| None).collect();
        let mut gi = 0usize;
        let mut total_real: i64 = 0;
        let mut total_padded: i64 = 0;
        while gi < order.len() {
            let group_max = vision_items[order[gi]].1 * vision_items[order[gi]].2;
            let mut group: Vec<usize> = Vec::new();
            while gi < order.len() && group.len() < 32 {
                let n = vision_items[order[gi]].1 * vision_items[order[gi]].2;
                if !group.is_empty() && (n as f64) < 0.95 * group_max as f64 {
                    break;
                }
                group.push(order[gi]);
                gi += 1;
            }
            total_real += group
                .iter()
                .map(|&i| (vision_items[i].1 * vision_items[i].2) as i64)
                .sum::<i64>();
            total_padded += group_max as i64 * group.len() as i64;
            let group_items: Vec<(Array, i32, i32)> =
                group.iter().map(|&i| vision_items[i].clone()).collect();
            let feats = self
                .visual
                .call_batched(&group_items)
                .map_err(anyhow::Error::from)?;
            for (idx, feat) in group.iter().zip(feats) {
                grouped[*idx] = Some(feat);
            }
        }
        tracing::debug!(
            "vision patches real={} padded={}",
            total_real,
            total_padded
        );
        let features_list: Vec<Array> =
            grouped.into_iter().map(|f| f.unwrap()).collect();
        if std::env::var_os("DOCKIT_SYNC_TIMING").is_some() {
            for f in &features_list {
                f.eval()?;
            }
            tracing::debug!(
                "vision_batch_sync {}ms items={}",
                timing_start.elapsed().as_millis(),
                items.len()
            );
        }
        let mut states: Vec<PrefillState> = Vec::with_capacity(items.len());
        for (prepped, features) in prepped_list.iter().zip(features_list.iter()) {
            states.push(self.finish_prefill(
                prepped,
                features,
                max_tokens,
                config,
                timing_start,
            )?);
        }
        tracing::debug!(
            "batch prefill {}ms items={}",
            timing_start.elapsed().as_millis(),
            items.len()
        );
        let n = items.len();
        let mut generated: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut current: Vec<Array> = states.iter().map(|s| s.first_token.clone()).collect();
        let mut decode_steps: Vec<usize> = vec![0; n];
        let mut finished: Vec<bool> = vec![max_tokens == 0; n];
        let mut active: Vec<usize> = (0..n).filter(|&i| max_tokens > 0).collect();
        let mut pending: Vec<(Vec<usize>, Array)> = Vec::new();
        if max_tokens > 0 && n > 0 {
            let first_stack = ops::concatenate_axis(&current, 0)?;
            pending.push(((0..n).collect(), first_stack));
        }
        // 批量 KV 缓冲（波次制）：bkv 行对应 wave 中的条目，条目完成时按需重建波次。
        let layer_count = self.language_model.model.layers.len();
        let mut cap_max: i32 = 0;
        let mut kv_dtype = Dtype::Bfloat16;
        let mut wave: Vec<usize> = active.clone();
        let mut bkv: Vec<BatchedKv> = Vec::new();
        let mut kv_lens: Vec<i32> = Vec::new();
        let mut arange_full: Option<Array> = None;
        if max_tokens > 0 && n > 0 {
            cap_max = states
                .iter()
                .map(|s| {
                    s.caches[0]
                        .as_ref()
                        .map(|e| e.capacity)
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            kv_dtype = states[0].caches[0]
                .as_ref()
                .and_then(|e| e.keys.as_ref())
                .map(|k| k.dtype())
                .unwrap_or(Dtype::Bfloat16);
            for layer in 0..layer_count {
                let mut bk =
                    ops::zeros_dtype(&[wave.len() as i32, 2, cap_max, 128], kv_dtype)?;
                let mut bv =
                    ops::zeros_dtype(&[wave.len() as i32, 2, cap_max, 128], kv_dtype)?;
                for (wi, &si) in wave.iter().enumerate() {
                    let entry = states[si].caches[layer].as_ref().expect("kv entry");
                    let k = entry.keys.as_ref().unwrap();
                    let v = entry.values.as_ref().unwrap();
                    let len = entry.offset;
                    let krow = k.index((0..1, 0..2, 0..len, 0..128));
                    let vrow = v.index((0..1, 0..2, 0..len, 0..128));
                    bk.try_index_mut(
                        (wi as i32..wi as i32 + 1, 0..2, 0..len, 0..128),
                        &krow,
                    )?;
                    bv.try_index_mut(
                        (wi as i32..wi as i32 + 1, 0..2, 0..len, 0..128),
                        &vrow,
                    )?;
                }
                bkv.push(BatchedKv {
                    keys: bk,
                    values: bv,
                });
            }
            kv_lens = wave
                .iter()
                .map(|&si| states[si].caches[0].as_ref().unwrap().offset)
                .collect();
            arange_full = Some(arange_i32(cap_max)?.reshape(&[1, 1, 1, cap_max])?);
        }
        let mut global_step = 0usize;
        let mut wave_token: Option<Array> = None;
        while !active.is_empty() {
            if !pending.is_empty()
                && (global_step % 32 == 0
                    || active.iter().any(|&i| decode_steps[i] >= max_tokens))
            {
                for (snap_active, tensor) in pending.drain(..) {
                    tensor.eval()?;
                    let ids = tensor.as_slice::<i32>();
                    for (bi, &i) in snap_active.iter().enumerate() {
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
                active.retain(|&i| !finished[i] && decode_steps[i] < max_tokens);
                if active.is_empty() {
                    break;
                }
                if active.len() < wave.len() {
                    let old_pos: std::collections::HashMap<usize, usize> = wave
                        .iter()
                        .enumerate()
                        .map(|(p, &si)| (si, p))
                        .collect();
                    let mut nbkv: Vec<BatchedKv> = Vec::with_capacity(layer_count);
                    let mut nlens: Vec<i32> = Vec::with_capacity(active.len());
                    for layer in 0..layer_count {
                        let mut bk = ops::zeros_dtype(
                            &[active.len() as i32, 2, cap_max, 128],
                            kv_dtype,
                        )?;
                        let mut bv = ops::zeros_dtype(
                            &[active.len() as i32, 2, cap_max, 128],
                            kv_dtype,
                        )?;
                        for (wi, &si) in active.iter().enumerate() {
                            let p = old_pos[&si] as i32;
                            let len = kv_lens[p as usize];
                            let krow =
                                bkv[layer].keys.index((p..p + 1, 0..2, 0..len, 0..128));
                            let vrow =
                                bkv[layer].values.index((p..p + 1, 0..2, 0..len, 0..128));
                            bk.try_index_mut(
                                (wi as i32..wi as i32 + 1, 0..2, 0..len, 0..128),
                                &krow,
                            )?;
                            bv.try_index_mut(
                                (wi as i32..wi as i32 + 1, 0..2, 0..len, 0..128),
                                &vrow,
                            )?;
                        }
                        nbkv.push(BatchedKv {
                            keys: bk,
                            values: bv,
                        });
                    }
                    for &si in &active {
                        nlens.push(kv_lens[old_pos[&si]]);
                    }
                    bkv = nbkv;
                    kv_lens = nlens;
                    wave = active.clone();
                    if let Some(tok) = wave_token.take() {
                        let pos: Vec<i32> =
                            active.iter().map(|&si| old_pos[&si] as i32).collect();
                        let pos_arr =
                            Array::from_slice::<i32>(&pos, &[pos.len() as i32, 1]);
                        wave_token = Some(
                            mlx_rs::ops::indexing::take_along_axis(&tok, &pos_arr, 0)?,
                        );
                    }
                }
            }
            if wave_token.is_none() {
                wave_token = Some(ops::concatenate_axis(
                    &wave.iter().map(|&i| current[i].clone()).collect::<Vec<_>>(),
                    0,
                )?);
            }
            let embeds = self
                .language_model
                .model
                .embed_tokens
                .forward(wave_token.as_ref().unwrap())
                .map_err(anyhow::Error::from)?;
            let mut cos_parts: Vec<Array> = Vec::with_capacity(wave.len());
            let mut sin_parts: Vec<Array> = Vec::with_capacity(wave.len());
            for &i in &wave {
                let (decode_cos, decode_sin) = states[i].decode_cos_sin.as_ref().unwrap();
                let s = decode_steps[i] as i32;
                cos_parts.push(decode_cos.index((s..s + 1, ..)));
                sin_parts.push(decode_sin.index((s..s + 1, ..)));
            }
            let cos_stack = ops::concatenate_axis(&cos_parts, 0)?;
            let sin_stack = ops::concatenate_axis(&sin_parts, 0)?;
            let maxlen = *kv_lens.iter().max().unwrap() + 1;
            let lens_after: Vec<i32> = kv_lens.iter().map(|l| l + 1).collect();
            let lens_arr =
                Array::from_slice::<i32>(&lens_after, &[wave.len() as i32, 1, 1, 1]);
            let ar = arange_full.as_ref().unwrap().index((.., .., .., 0..maxlen));
            let keep = ar.lt(&lens_arr)?;
            let mask = keep
                .as_type::<f32>()?
                .add(&Array::from_f32(-1.0))?
                .multiply(&Array::from_f32(10000.0))?
                .as_dtype(kv_dtype)?;
            let pos_arr = Array::from_slice::<i32>(&kv_lens, &[wave.len() as i32, 1, 1, 1]);
            let kv_pos =
                mlx_rs::ops::broadcast_to(&pos_arr, &[wave.len() as i32, 2, 1, 128])?;
            let logits = self.lm_decode_batched(
                &embeds,
                &cos_stack,
                &sin_stack,
                &mut bkv,
                &kv_pos,
                maxlen,
                &mask,
            )?;
            for l in kv_lens.iter_mut() {
                *l += 1;
            }
            let last = logits.index((.., 0..1, ..));
            let argmax_b = mlx_rs::ops::indexing::argmax_axis(&last, -1, false)?.as_type::<i32>()?;
            for &i in &wave {
                decode_steps[i] += 1;
            }
            wave_token = Some(argmax_b.clone());
            pending.push((wave.clone(), argmax_b));
            global_step += 1;
        }
        for tensor_pair in pending.drain(..) {
            let (snap_active, tensor) = tensor_pair;
            tensor.eval()?;
            let ids = tensor.as_slice::<i32>();
            for (bi, &i) in snap_active.iter().enumerate() {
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
        tracing::debug!(
            "batch decode {}ms items={} tokens={}",
            timing_start.elapsed().as_millis(),
            n,
            generated.iter().map(|g| g.len()).sum::<usize>()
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
