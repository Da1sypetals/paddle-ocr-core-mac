use std::path::Path;

use anyhow::{Context, Result};
use image::{DynamicImage, GenericImageView, ImageBuffer, imageops::FilterType};
use mlx_rs::{
    builder::Builder,
    error::Exception,
    fast::ScaledDotProductAttentionMask,
    macros::ModuleParameters,
    module::{Module, ModuleParametersExt},
    nn,
    ops::{
        self,
        indexing::{IndexOp, IntoStrideBy, NewAxis},
    },
    Array, Dtype,
};
use serde::Deserialize;

pub type MResult<T> = std::result::Result<T, Exception>;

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
    pub position_embedding: nn::Embedding,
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
        let position_embedding = nn::Embedding::new(num_patches, config.hidden_size)?;
        Ok(Self {
            patch_embedding,
            position_embedding,
        })
    }

    fn interpolate_pos_encoding(&mut self, height: i32, width: i32) -> MResult<Array> {
        let num_positions = self.position_embedding.weight.as_ref().shape()[0];
        let dim = self.position_embedding.weight.as_ref().shape()[1];
        let sqrt_num_positions = (num_positions as f64).sqrt() as i32;
        let position_ids = ops::arange::<i32, i32>(None, num_positions, None)?;
        let patch_pos_embed = self.position_embedding.forward(&position_ids)?;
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
    pub qkv: nn::Linear,
    #[param]
    pub out_proj: nn::Linear,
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
            qkv: nn::LinearBuilder::new(dim, dim * 3).build()?,
            out_proj: nn::LinearBuilder::new(dim, dim).build()?,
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
    pub fc1: nn::Linear,
    #[param]
    pub fc2: nn::Linear,
}

impl VisionMlp {
    pub fn new(dim: i32, hidden_dim: i32) -> MResult<Self> {
        Ok(Self {
            fc1: nn::LinearBuilder::new(dim, hidden_dim).build()?,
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
    pub linear_1: nn::Linear,
    #[param]
    pub linear_2: nn::Linear,
}

impl VisionProjector {
    pub fn new(dim: i32, context_dim: i32, spatial_merge_size: i32) -> MResult<Self> {
        let hidden_size = dim * spatial_merge_size * spatial_merge_size;
        Ok(Self {
            spatial_merge_size,
            pre_norm: nn::LayerNormBuilder::new(dim).eps(1e-6).build()?,
            linear_1: nn::LinearBuilder::new(hidden_size, hidden_size).build()?,
            linear_2: nn::LinearBuilder::new(hidden_size, context_dim).build()?,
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
    pub q_proj: nn::Linear,
    #[param]
    pub k_proj: nn::Linear,
    #[param]
    pub v_proj: nn::Linear,
    #[param]
    pub o_proj: nn::Linear,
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
            q_proj: nn::LinearBuilder::new(dim, n_heads * head_dim).bias(false).build()?,
            k_proj: nn::LinearBuilder::new(dim, n_kv_heads * head_dim).bias(false).build()?,
            v_proj: nn::LinearBuilder::new(dim, n_kv_heads * head_dim).bias(false).build()?,
            o_proj: nn::LinearBuilder::new(n_heads * head_dim, dim).bias(false).build()?,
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
    pub gate_proj: nn::Linear,
    #[param]
    pub up_proj: nn::Linear,
    #[param]
    pub down_proj: nn::Linear,
}

impl SwiGluMlp {
    pub fn new(dim: i32, hidden_dim: i32) -> MResult<Self> {
        Ok(Self {
            gate_proj: nn::LinearBuilder::new(dim, hidden_dim).bias(false).build()?,
            up_proj: nn::LinearBuilder::new(dim, hidden_dim).bias(false).build()?,
            down_proj: nn::LinearBuilder::new(hidden_dim, dim).bias(false).build()?,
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
    pub embed_tokens: nn::Embedding,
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
            embed_tokens: nn::Embedding::new(config.vocab_size, config.hidden_size)?,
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
    pub lm_head: nn::Linear,
}

impl LanguageModel {
    pub fn new(config: &ModelConfig) -> MResult<Self> {
        Ok(Self {
            model: LanguageInner::new(config)?,
            lm_head: nn::LinearBuilder::new(config.hidden_size, config.vocab_size)
                .bias(false)
                .build()?,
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
        let processed = preprocess_image(image, min_pixels, max_pixels, &config.vision_config);
        debug_assert!(debug_stats_enabled() || true);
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
        let input_ids = Array::from_slice::<i32>(&input_ids_vec, &[1, seq_len]);

        let weight_dtype = self.visual.embeddings.patch_embedding.weight.as_ref().dtype();
        let pixel_values = processed.patches.as_dtype(weight_dtype)?;

        let image_features = self
            .visual
            .call(&pixel_values, &grid_thw, 0)
            .map_err(anyhow::Error::from)?;
        tracing::debug!("vision {}ms", timing_start.elapsed().as_millis());
        print_stats("vision.features", &image_features);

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
            &input_ids_vec,
            config.image_token_id,
            config.vision_start_token_id,
            processed.grid_h / config.vision_config.spatial_merge_size,
            processed.grid_w / config.vision_config.spatial_merge_size,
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
        print_stats("lm.prefill_logits", &logits);

        let mut generated: Vec<u32> = Vec::new();
        let mut current_token = argmax_last_tensor(&logits)?;
        let mut pending: Vec<Array> = vec![current_token.clone()];
        let mut cache_offset = seq_len;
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
            let (decode_cos, decode_sin) = decode_cos_sin.as_ref().unwrap();
            let cos1 = decode_cos.index((step as i32..step as i32 + 1, ..));
            let sin1 = decode_sin.index((step as i32..step as i32 + 1, ..));
            let logits1 = self.language_forward(
                &embeds,
                &(cos1, sin1),
                &mut caches,
                false,
                step + 1,
            )?;
            current_token = argmax_last_tensor(&logits1)?;
            pending.push(current_token.clone());
            cache_offset += 1;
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
