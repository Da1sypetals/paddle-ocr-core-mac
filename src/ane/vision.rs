use std::fmt::Write as _;
use std::path::Path;

use anyhow::{bail, Context, Result};
use safetensors::{Dtype as StDtype, SafeTensors};

use super::ffi::AneKernel;
use super::{bf16_to_f32, erff, f16_to_f32, f32_to_f16, sgemm_nt};

const VISION_DIM: usize = 1152;
const VISION_HEADS: usize = 16;
const VISION_HEAD_DIM: usize = 72;
const VISION_MLP: usize = 4304;
const VISION_LAYERS: usize = 27;
const LAYERS_PER_SEG: usize = 27;
const NUM_SEGS: usize = VISION_LAYERS / LAYERS_PER_SEG;
const PATCH_DIM: usize = 14 * 14 * 3; // 588
const PROJ_IN: usize = VISION_DIM * 4; // 4608
const PROJ_OUT: usize = 1024;
const CACHE_SCHEMA_VER: &str = "siglip27_1seg_int8pc_v2";
const CPU_CACHE_VER: &str = "vision_cpu_v1";

/// ANE Vision 支持的空间长度桶（按从小到大排列，精细覆盖 576..1024 区间）。
pub const ANE_VISION_BUCKETS: &[usize] = &[576, 608, 640, 704, 768, 1024];

/// CPU 预处理完成后待送入 ANE 硬件求值的中间包。
pub struct AnePreparedInput {
    pub bucket_idx: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub in_fp16: Vec<u16>,
}

/// ANE 硬件求值完成后待送入 CPU Projector 后处理的中间包。
pub struct AneRawOutput {
    pub bucket_idx: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub out_fp16: Vec<u16>,
}

/// 单个空间长度桶的 3 段 ANE 内核（每段 9 层，共 27 层）。
struct VisionBucket {
    spatial: usize,
    segments: Vec<AneKernel>,
}

/// CPU 侧轻量前后处理权重（PatchEmbed + PosEmbed + PostLayerNorm + Projector），
/// 全程不依赖 MLX/Metal，可在独立线程与 GPU 推理 100% 并行。
struct VisionCpuSide {
    patch_w: Vec<f32>,      // [1152, 588]
    patch_b: Vec<f32>,      // [1152]
    pos_embed: Vec<f32>,    // [729, 1152] (27x27)
    pos_grid_side: usize,   // 27
    post_ln_w: Vec<f32>,    // [1152]
    post_ln_b: Vec<f32>,    // [1152]
    proj_pre_w: Vec<f32>,   // [1152]
    proj_pre_b: Vec<f32>,   // [1152]
    proj_l1_w: Vec<f32>,    // [4608, 4608]
    proj_l1_b: Vec<f32>,    // [4608]
    proj_l2_w: Vec<f32>,    // [1024, 4608]
    proj_l2_b: Vec<f32>,    // [1024]
    inv_freq: Vec<f32>,     // [18]
}

/// PaddleOCR-VL 视觉编码器 ANE 加速引擎。
pub struct AneVisionEngine {
    buckets: Vec<VisionBucket>,
    cpu: VisionCpuSide,
}

impl AneVisionEngine {
    /// 支持的最大 patch 数量（超过此阈值时交由 MLX GPU 处理）。
    pub fn max_patches(&self) -> usize {
        self.buckets.last().map(|b| b.spatial).unwrap_or(0)
    }

    /// 已加载的 ANE 内核数量。
    pub fn kernel_count(&self) -> usize {
        self.buckets.iter().map(|b| b.segments.len()).sum()
    }

    /// 从 MLX 8bit `model.safetensors` 加载权重并构建/恢复全部 ANE Vision 内核。
    pub fn load(vlm_dir: &Path, cache_dir: Option<&Path>) -> Result<Self> {
        super::ffi::init_ane_runtime()?;
        let t0 = std::time::Instant::now();
        let st_path = vlm_dir.join("model.safetensors");
        let meta = std::fs::metadata(&st_path)
            .with_context(|| format!("stat safetensors {st_path:?}"))?;
        let file_sig = format!("{}_{}", meta.len(), mtime_secs(&meta));

        // 延迟打开 1GB safetensors：仅在 CPU 缓存或任一 ANE 桶缓存缺失时读取
        let mut raw_st_bytes: Option<Vec<u8>> = None;
        let cpu_cache_path = cache_dir.map(|d| d.join(format!("{CPU_CACHE_VER}_{file_sig}.bin")));
        let cpu = if let Some(ref p) = cpu_cache_path
            && let Ok(c) = load_cpu_side_cache(p)
        {
            c
        } else {
            let bytes = std::fs::read(&st_path)
                .with_context(|| format!("read safetensors {st_path:?}"))?;
            let st = SafeTensors::deserialize(&bytes)
                .with_context(|| format!("parse safetensors {st_path:?}"))?;
            let c = load_cpu_side(&st)?;
            if let Some(ref p) = cpu_cache_path {
                let _ = save_cpu_side_cache(p, &c);
            }
            raw_st_bytes = Some(bytes);
            c
        };

        let all_cached = cache_dir.is_some_and(|d| {
            ANE_VISION_BUCKETS.iter().all(|&sp| {
                let key = format!("{CACHE_SCHEMA_VER}_S{sp}_seg0_{file_sig}");
                d.join(&key).join("net.plist").exists()
                    && d.join(&key).join("model.mil").exists()
                    && d.join(&key).join("weights/weight.bin").exists()
            })
        });

        let mut cached_hits = 0usize;
        let mut compiled_cnt = 0usize;
        let mut buckets: Vec<VisionBucket> = Vec::with_capacity(ANE_VISION_BUCKETS.len());

        if all_cached {
            let cd = cache_dir.unwrap();
            let first_key = format!(
                "{CACHE_SCHEMA_VER}_S{}_seg0_{file_sig}",
                ANE_VISION_BUCKETS[0]
            );
            let shared_blob = std::fs::read(cd.join(&first_key).join("weights/weight.bin"))
                .with_context(|| format!("read cached ANE weight blob for {first_key}"))?;
            let blob_ref = &shared_blob;
            let file_sig_ref = file_sig.as_str();
            let loaded_res: Vec<Result<VisionBucket>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(ANE_VISION_BUCKETS.len());
                for &sp in ANE_VISION_BUCKETS {
                    handles.push(scope.spawn(move || -> Result<VisionBucket> {
                        let in_bytes = (VISION_DIM + 2 * VISION_HEAD_DIM + 1) * sp * 2;
                        let out_bytes = VISION_DIM * sp * 2;
                        let cache_key = format!("{CACHE_SCHEMA_VER}_S{sp}_seg0_{file_sig_ref}");
                        let mil = std::fs::read_to_string(cd.join(&cache_key).join("model.mil"))?;
                        let kernel = AneKernel::load_or_compile(
                            Some(cd),
                            &cache_key,
                            &mil,
                            blob_ref,
                            in_bytes,
                            out_bytes,
                        )?;
                        Ok(VisionBucket {
                            spatial: sp,
                            segments: vec![kernel],
                        })
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("ANE bucket load thread panicked"))
                    .collect()
            });
            for res in loaded_res {
                let vb = match res {
                    Ok(vb) => vb,
                    Err(e) => {
                        tracing::warn!("ANE 桶加载失败，跳过该桶: {e}");
                        continue;
                    }
                };
                for k in &vb.segments {
                    if k.from_cache() {
                        cached_hits += 1;
                    } else {
                        compiled_cnt += 1;
                    }
                }
                buckets.push(vb);
            }
        } else {
            let mut seg_blobs: Vec<Option<(Vec<u8>, Vec<u64>)>> =
                (0..NUM_SEGS).map(|_| None).collect();
            let mut cached_seg_weights: Vec<Option<Vec<u8>>> = (0..NUM_SEGS).map(|_| None).collect();

            'bucket: for &sp in ANE_VISION_BUCKETS {
                let in_bytes = (VISION_DIM + 2 * VISION_HEAD_DIM + 1) * sp * 2;
                let out_bytes = VISION_DIM * sp * 2;
                let mut segments = Vec::with_capacity(NUM_SEGS);
                for seg in 0..NUM_SEGS {
                    let cache_key = format!("{CACHE_SCHEMA_VER}_S{sp}_seg{seg}_{file_sig}");
                    let has_disk_cache = cache_dir
                        .map(|d| d.join(&cache_key).join("net.plist").exists())
                        .unwrap_or(false);

                    let kernel = if has_disk_cache {
                        let cdir = cache_dir.unwrap().join(&cache_key);
                        let mil_res = std::fs::read_to_string(cdir.join("model.mil"));
                        if cached_seg_weights[seg].is_none() {
                            if let Ok(wb) = std::fs::read(cdir.join("weights/weight.bin")) {
                                cached_seg_weights[seg] = Some(wb);
                            }
                        }
                        if let (Ok(mil), Some(blob)) = (mil_res, cached_seg_weights[seg].as_ref()) {
                            AneKernel::load_or_compile(
                                cache_dir,
                                &cache_key,
                                &mil,
                                blob,
                                in_bytes,
                                out_bytes,
                            )
                        } else {
                            Err(anyhow::anyhow!("cache dir incomplete"))
                        }
                    } else {
                        Err(anyhow::anyhow!("cache miss"))
                    };

                    let kernel = match kernel {
                        Ok(k) => k,
                        Err(_) => {
                            // 构建路径失败只跳过当前桶，不终止整个引擎加载。
                            let built: Result<AneKernel> = (|| {
                                if raw_st_bytes.is_none() {
                                    raw_st_bytes = Some(
                                        std::fs::read(&st_path).with_context(|| {
                                            format!("read safetensors {st_path:?}")
                                        })?,
                                    );
                                }
                                if seg_blobs[seg].is_none() {
                                    let st =
                                        SafeTensors::deserialize(raw_st_bytes.as_ref().unwrap())
                                            .with_context(|| {
                                                format!("parse safetensors {st_path:?}")
                                            })?;
                                    let ls = seg * LAYERS_PER_SEG;
                                    let le = ls + LAYERS_PER_SEG;
                                    seg_blobs[seg] = Some(build_segment_int8_blob(&st, ls, le)?);
                                }
                                let (blob, offs) = seg_blobs[seg].as_ref().unwrap();
                                let mil = gen_vision_seg_mil(LAYERS_PER_SEG, sp, offs);
                                AneKernel::load_or_compile(
                                    cache_dir,
                                    &cache_key,
                                    &mil,
                                    blob,
                                    in_bytes,
                                    out_bytes,
                                )
                            })();
                            match built {
                                Ok(k) => k,
                                Err(e) => {
                                    tracing::warn!(
                                        "ANE 桶构建失败，跳过该桶 sp={sp}: {e}"
                                    );
                                    continue 'bucket;
                                }
                            }
                        }
                    };
                    if kernel.from_cache() {
                        cached_hits += 1;
                    } else {
                        compiled_cnt += 1;
                    }
                    segments.push(kernel);
                }
                buckets.push(VisionBucket {
                    spatial: sp,
                    segments,
                });
            }
        }
        drop(raw_st_bytes);

        tracing::info!(
            "ANE Vision 引擎就绪: buckets={:?} kernels={} (cache_hit={}, compiled={}) 用时 {:.2}s",
            ANE_VISION_BUCKETS,
            cached_hits + compiled_cnt,
            cached_hits,
            compiled_cnt,
            t0.elapsed().as_secs_f32()
        );
        Ok(Self { buckets, cpu })
    }

    /// 阶段 1（CPU）：PatchEmbed + 双线性 PosEmbed + 2D RoPE + FP16 打包。
    pub fn prepare_input(
        &self,
        patches_hwc: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<AnePreparedInput> {
        let n = grid_h * grid_w;
        let bucket_idx = self
            .buckets
            .iter()
            .position(|b| n <= b.spatial)
            .with_context(|| format!("patch count {n} exceeds max ANE bucket"))?;
        let s = self.buckets[bucket_idx].spatial;

        let mut hidden = vec![0.0f32; n * VISION_DIM];
        sgemm_nt(n, VISION_DIM, PATCH_DIM, patches_hwc, &self.cpu.patch_w, &mut hidden);
        add_bilinear_pos_embed(&mut hidden, &self.cpu, grid_h, grid_w);

        let in_ch = VISION_DIM + 2 * VISION_HEAD_DIM + 1;
        let mut in_fp16 = vec![0u16; in_ch * s];
        for tok in 0..n {
            let row = &hidden[tok * VISION_DIM..(tok + 1) * VISION_DIM];
            for c in 0..VISION_DIM {
                in_fp16[c * s + tok] = f32_to_f16(row[c]);
            }
        }
        let half_hd = VISION_HEAD_DIM / 2;
        let quarter_hd = half_hd / 2;
        let cos_base = VISION_DIM * s;
        let sin_base = (VISION_DIM + VISION_HEAD_DIM) * s;
        for tok in 0..n {
            let hi = (tok / grid_w) as f32;
            let wi = (tok % grid_w) as f32;
            for k in 0..quarter_hd {
                let f_h = hi * self.cpu.inv_freq[k];
                let (sh, ch) = f_h.sin_cos();
                let ch16 = f32_to_f16(ch);
                let sh16 = f32_to_f16(sh);
                in_fp16[cos_base + k * s + tok] = ch16;
                in_fp16[cos_base + (k + half_hd) * s + tok] = ch16;
                in_fp16[sin_base + k * s + tok] = sh16;
                in_fp16[sin_base + (k + half_hd) * s + tok] = sh16;

                let f_w = wi * self.cpu.inv_freq[k];
                let (sw, cw) = f_w.sin_cos();
                let cw16 = f32_to_f16(cw);
                let sw16 = f32_to_f16(sw);
                in_fp16[cos_base + (quarter_hd + k) * s + tok] = cw16;
                in_fp16[cos_base + (quarter_hd + k + half_hd) * s + tok] = cw16;
                in_fp16[sin_base + (quarter_hd + k) * s + tok] = sw16;
                in_fp16[sin_base + (quarter_hd + k + half_hd) * s + tok] = sw16;
            }
        }
        let mask_base = (VISION_DIM + 2 * VISION_HEAD_DIM) * s;
        let neg_mask = f32_to_f16(-10000.0);
        for tok in n..s {
            in_fp16[mask_base + tok] = neg_mask;
        }
        Ok(AnePreparedInput {
            bucket_idx,
            grid_h,
            grid_w,
            in_fp16,
        })
    }

    /// 阶段 2（纯 ANE 硬件）：连续执行 3 段共 27 层 SigLIP Transformer。
    pub fn eval_ane(&self, mut prep: AnePreparedInput) -> Result<AneRawOutput> {
        let bucket = &self.buckets[prep.bucket_idx];
        let s = bucket.spatial;
        let mut out_fp16 = vec![0u16; VISION_DIM * s];
        for (si, seg) in bucket.segments.iter().enumerate() {
            seg.eval_u16(&prep.in_fp16, &mut out_fp16)?;
            if si + 1 < bucket.segments.len() {
                prep.in_fp16[..VISION_DIM * s].copy_from_slice(&out_fp16);
            }
        }
        Ok(AneRawOutput {
            bucket_idx: prep.bucket_idx,
            grid_h: prep.grid_h,
            grid_w: prep.grid_w,
            out_fp16,
        })
    }

    /// 阶段 3（CPU）：Post-LayerNorm + Projector Pre-Norm + 2×2 空间合并 + Projector MLP。
    pub fn finish_output(&self, raw: AneRawOutput) -> Result<Vec<f32>> {
        let s = self.buckets[raw.bucket_idx].spatial;
        let grid_h = raw.grid_h;
        let grid_w = raw.grid_w;
        let n = grid_h * grid_w;
        let mut hidden = vec![0.0f32; n * VISION_DIM];
        for tok in 0..n {
            let row = &mut hidden[tok * VISION_DIM..(tok + 1) * VISION_DIM];
            for c in 0..VISION_DIM {
                row[c] = f16_to_f32(raw.out_fp16[c * s + tok]);
            }
        }
        self.finish_from_hidden(&mut hidden, grid_h, grid_w)
    }

    /// token 主序隐藏状态的收尾：Post-LN + Pre-Norm + 空间合并 + Projector MLP。
    pub(crate) fn finish_from_hidden(
        &self,
        hidden: &mut [f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        let n = grid_h * grid_w;
        for tok in 0..n {
            let row = &mut hidden[tok * VISION_DIM..(tok + 1) * VISION_DIM];
            layer_norm_inplace(row, &self.cpu.post_ln_w, &self.cpu.post_ln_b, 1e-6);
            layer_norm_inplace(row, &self.cpu.proj_pre_w, &self.cpu.proj_pre_b, 1e-6);
        }

        let hb = grid_h / 2;
        let wb = grid_w / 2;
        let m = hb * wb;
        let mut merged = vec![0.0f32; m * PROJ_IN];
        for by in 0..hb {
            for bx in 0..wb {
                let dst_base = (by * wb + bx) * PROJ_IN;
                let mut sub = 0usize;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let src_tok = (by * 2 + dy) * grid_w + (bx * 2 + dx);
                        let src = &hidden[src_tok * VISION_DIM..(src_tok + 1) * VISION_DIM];
                        let dst = &mut merged
                            [dst_base + sub * VISION_DIM..dst_base + (sub + 1) * VISION_DIM];
                        dst.copy_from_slice(src);
                        sub += 1;
                    }
                }
            }
        }

        let mut fc1_out = vec![0.0f32; m * PROJ_IN];
        sgemm_nt(m, PROJ_IN, PROJ_IN, &merged, &self.cpu.proj_l1_w, &mut fc1_out);
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        for row in fc1_out.chunks_exact_mut(PROJ_IN) {
            for (v, &b) in row.iter_mut().zip(&self.cpu.proj_l1_b) {
                let x = *v + b;
                *v = 0.5 * x * (1.0 + unsafe { erff(x * inv_sqrt2) });
            }
        }

        let mut proj_out = vec![0.0f32; m * PROJ_OUT];
        sgemm_nt(m, PROJ_OUT, PROJ_IN, &fc1_out, &self.cpu.proj_l2_w, &mut proj_out);
        for row in proj_out.chunks_exact_mut(PROJ_OUT) {
            for (v, &b) in row.iter_mut().zip(&self.cpu.proj_l2_b) {
                *v += b;
            }
        }
        Ok(proj_out)
    }

    /// 对单张预处理后的图像运行完整 27 层 ANE Vision + Projector，返回 `[N/4, 1024]` f32 特征。
    pub fn encode_image(
        &self,
        patches_hwc: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        let prep = self.prepare_input(patches_hwc, grid_h, grid_w)?;
        let raw = self.eval_ane(prep)?;
        self.finish_output(raw)
    }
}

fn mtime_secs(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn layer_norm_inplace(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = (1.0 / (var + eps as f64).sqrt()) as f32;
    let mean_f = mean as f32;
    for i in 0..x.len() {
        x[i] = (x[i] - mean_f) * inv_std * weight[i] + bias[i];
    }
}

fn add_bilinear_pos_embed(hidden: &mut [f32], cpu: &VisionCpuSide, grid_h: usize, grid_w: usize) {
    let sq = cpu.pos_grid_side as i32;
    let mut r_floor = Vec::with_capacity(grid_h);
    let mut r_ceil = Vec::with_capacity(grid_h);
    let mut r_w = Vec::with_capacity(grid_h);
    for y in 0..grid_h {
        let pos = if grid_h == 1 {
            0.0f32
        } else {
            (y as f32 + 0.5) * (sq as f32 / grid_h as f32) - 0.5
        };
        let fl_raw = pos.floor() as i32;
        let fl = fl_raw.clamp(0, sq - 1);
        let cl = (fl_raw + 1).clamp(0, sq - 1);
        r_floor.push(fl as usize);
        r_ceil.push(cl as usize);
        r_w.push(pos - fl as f32);
    }
    let mut c_floor = Vec::with_capacity(grid_w);
    let mut c_ceil = Vec::with_capacity(grid_w);
    let mut c_w = Vec::with_capacity(grid_w);
    for x in 0..grid_w {
        let pos = if grid_w == 1 {
            0.0f32
        } else {
            (x as f32 + 0.5) * (sq as f32 / grid_w as f32) - 0.5
        };
        let fl_raw = pos.floor() as i32;
        let fl = fl_raw.clamp(0, sq - 1);
        let cl = (fl_raw + 1).clamp(0, sq - 1);
        c_floor.push(fl as usize);
        c_ceil.push(cl as usize);
        c_w.push(pos - fl as f32);
    }

    let side = cpu.pos_grid_side;
    for y in 0..grid_h {
        let rf = r_floor[y];
        let rc = r_ceil[y];
        let rw = r_w[y];
        let om_rw = 1.0 - rw;
        for x in 0..grid_w {
            let cf = c_floor[x];
            let cc = c_ceil[x];
            let cw = c_w[x];
            let om_cw = 1.0 - cw;
            let w00 = om_rw * om_cw;
            let w01 = om_rw * cw;
            let w10 = rw * om_cw;
            let w11 = rw * cw;
            let p00 = &cpu.pos_embed[(rf * side + cf) * VISION_DIM..][..VISION_DIM];
            let p01 = &cpu.pos_embed[(rf * side + cc) * VISION_DIM..][..VISION_DIM];
            let p10 = &cpu.pos_embed[(rc * side + cf) * VISION_DIM..][..VISION_DIM];
            let p11 = &cpu.pos_embed[(rc * side + cc) * VISION_DIM..][..VISION_DIM];
            let tok = y * grid_w + x;
            let dst = &mut hidden[tok * VISION_DIM..(tok + 1) * VISION_DIM];
            for d in 0..VISION_DIM {
                dst[d] += cpu.patch_b[d] + w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        }
    }
}

fn read_tensor_f32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let view = st
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let bytes = view.data();
    match view.dtype() {
        StDtype::BF16 => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for c in bytes.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        StDtype::F16 => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for c in bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        StDtype::F32 => {
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        other => bail!("unsupported dtype {other:?} for tensor {name}"),
    }
}

/// 读取线性层权重（兼容 MLX 8-bit group_size=64 量化权重与 BF16/F32 普通权重）。
fn read_linear_weight_f32(st: &SafeTensors<'_>, prefix: &str) -> Result<(Vec<f32>, usize, usize)> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scales");
    let b_name = format!("{prefix}.biases");
    if let (Ok(w_view), Ok(s_view), Ok(b_view)) = (
        st.tensor(&w_name),
        st.tensor(&s_name),
        st.tensor(&b_name),
    ) {
        let shape = w_view.shape();
        let rows = shape[0];
        let cols_u32 = shape[1];
        let cols = cols_u32 * 4;
        let groups = cols / 64;
        assert_eq!(s_view.shape(), &[rows, groups]);
        assert_eq!(b_view.shape(), &[rows, groups]);
        let w_u8 = w_view.data(); // 小端 U32 字节序直接对应 4 个 u8 顺序
        let scales = read_tensor_f32(st, &s_name)?;
        let biases = read_tensor_f32(st, &b_name)?;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row_u8 = &w_u8[r * cols..(r + 1) * cols];
            let row_out = &mut out[r * cols..(r + 1) * cols];
            for g in 0..groups {
                let sc = scales[r * groups + g];
                let bi = biases[r * groups + g];
                let base = g * 64;
                for k in 0..64 {
                    row_out[base + k] = (row_u8[base + k] as f32) * sc + bi;
                }
            }
        }
        Ok((out, rows, cols))
    } else {
        let view = st
            .tensor(&w_name)
            .with_context(|| format!("missing linear weight {w_name}"))?;
        let shape = view.shape();
        let data = read_tensor_f32(st, &w_name)?;
        Ok((data, shape[0], shape[1]))
    }
}

fn load_cpu_side(st: &SafeTensors<'_>) -> Result<VisionCpuSide> {
    let patch_w = read_tensor_f32(st, "visual.embeddings.patch_embedding.weight")?;
    let patch_b = read_tensor_f32(st, "visual.embeddings.patch_embedding.bias")?;
    let (pos_embed, pos_rows, _) = read_linear_weight_f32(st, "visual.embeddings.position_embedding")?;
    let pos_grid_side = (pos_rows as f64).sqrt().round() as usize;

    let post_ln_w = read_tensor_f32(st, "visual.post_layernorm.weight")?;
    let post_ln_b = read_tensor_f32(st, "visual.post_layernorm.bias")?;
    let proj_pre_w = read_tensor_f32(st, "visual.projector.pre_norm.weight")?;
    let proj_pre_b = read_tensor_f32(st, "visual.projector.pre_norm.bias")?;
    let (proj_l1_w, _, _) = read_linear_weight_f32(st, "visual.projector.linear_1")?;
    let proj_l1_b = read_tensor_f32(st, "visual.projector.linear_1.bias")?;
    let (proj_l2_w, _, _) = read_linear_weight_f32(st, "visual.projector.linear_2")?;
    let proj_l2_b = read_tensor_f32(st, "visual.projector.linear_2.bias")?;

    let half_hd = (VISION_HEAD_DIM / 2) as f32; // 36.0
    let inv_freq: Vec<f32> = (0..(VISION_HEAD_DIM / 4))
        .map(|k| 1.0 / 10000.0f32.powf((2 * k) as f32 / half_hd))
        .collect();

    Ok(VisionCpuSide {
        patch_w,
        patch_b,
        pos_embed,
        pos_grid_side,
        post_ln_w,
        post_ln_b,
        proj_pre_w,
        proj_pre_b,
        proj_l1_w,
        proj_l1_b,
        proj_l2_w,
        proj_l2_b,
        inv_freq,
    })
}

const CPU_CACHE_MAGIC: &[u8; 8] = b"DKVCPU01";

fn save_cpu_side_cache(path: &Path, cpu: &VisionCpuSide) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let vecs: [&[f32]; 13] = [
        &cpu.patch_w,
        &cpu.patch_b,
        &cpu.pos_embed,
        &cpu.post_ln_w,
        &cpu.post_ln_b,
        &cpu.proj_pre_w,
        &cpu.proj_pre_b,
        &cpu.proj_l1_w,
        &cpu.proj_l1_b,
        &cpu.proj_l2_w,
        &cpu.proj_l2_b,
        &cpu.inv_freq,
        &[],
    ];
    let total_floats: usize = vecs.iter().map(|v| v.len()).sum();
    let mut buf = Vec::with_capacity(8 + 8 + 12 * 8 + total_floats * 4);
    buf.extend_from_slice(CPU_CACHE_MAGIC);
    buf.extend_from_slice(&(cpu.pos_grid_side as u64).to_le_bytes());
    for v in &vecs[..12] {
        buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
    }
    for v in &vecs[..12] {
        let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        buf.extend_from_slice(raw);
    }
    let tmp = path.with_extension("bin.tmp");
    std::fs::write(&tmp, &buf)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn load_cpu_side_cache(path: &Path) -> Result<VisionCpuSide> {
    let data = std::fs::read(path)?;
    if data.len() < 16 + 12 * 8 || &data[..8] != CPU_CACHE_MAGIC {
        bail!("invalid cpu cache header");
    }
    let pos_grid_side = u64::from_le_bytes(data[8..16].try_into()?) as usize;
    let mut lens = [0usize; 12];
    let mut off = 16usize;
    for l in &mut lens {
        *l = u64::from_le_bytes(data[off..off + 8].try_into()?) as usize;
        off += 8;
    }
    let read_vec = |off: &mut usize, len: usize| -> Result<Vec<f32>> {
        let bytes = len * 4;
        if *off + bytes > data.len() {
            bail!("truncated cpu cache");
        }
        let mut out = vec![0.0f32; len];
        unsafe {
            std::ptr::copy_nonoverlapping(
                data[*off..*off + bytes].as_ptr(),
                out.as_mut_ptr() as *mut u8,
                bytes,
            );
        }
        *off += bytes;
        Ok(out)
    };
    Ok(VisionCpuSide {
        patch_w: read_vec(&mut off, lens[0])?,
        patch_b: read_vec(&mut off, lens[1])?,
        pos_embed: read_vec(&mut off, lens[2])?,
        pos_grid_side,
        post_ln_w: read_vec(&mut off, lens[3])?,
        post_ln_b: read_vec(&mut off, lens[4])?,
        proj_pre_w: read_vec(&mut off, lens[5])?,
        proj_pre_b: read_vec(&mut off, lens[6])?,
        proj_l1_w: read_vec(&mut off, lens[7])?,
        proj_l1_b: read_vec(&mut off, lens[8])?,
        proj_l2_w: read_vec(&mut off, lens[9])?,
        proj_l2_b: read_vec(&mut off, lens[10])?,
        inv_freq: read_vec(&mut off, lens[11])?,
    })
}

enum BlobChunk {
    Fp16(Vec<u16>),
    Int8(Vec<i8>),
}

impl BlobChunk {
    fn byte_len(&self) -> usize {
        match self {
            BlobChunk::Fp16(v) => v.len() * 2,
            BlobChunk::Int8(v) => v.len(),
        }
    }
    fn marker(&self) -> u8 {
        match self {
            BlobChunk::Fp16(_) => 0x10,
            BlobChunk::Int8(_) => 0x08,
        }
    }
}

fn to_fp16_chunk(v: &[f32]) -> BlobChunk {
    BlobChunk::Fp16(v.iter().map(|&x| f32_to_f16(x)).collect())
}

fn quant_per_channel_int8(w: &[f32], rows: usize, cols: usize) -> (BlobChunk, BlobChunk) {
    let mut scales = Vec::with_capacity(rows);
    let mut qdata = vec![0i8; rows * cols];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc_f32 = (max_abs / 127.0).max(1e-4);
        let sc_f16 = f32_to_f16(sc_f32);
        let sc_exact = f16_to_f32(sc_f16).max(1e-5);
        scales.push(sc_f16);
        let qrow = &mut qdata[r * cols..(r + 1) * cols];
        for c in 0..cols {
            qrow[c] = (row[c] / sc_exact).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (BlobChunk::Int8(qdata), BlobChunk::Fp16(scales))
}

fn pack_ane_blob(chunks: &[BlobChunk]) -> (Vec<u8>, Vec<u64>) {
    let mut total = 64usize;
    for ch in chunks {
        let pay = ch.byte_len();
        total += 64 + ((pay + 63) & !63);
    }
    let mut buf = vec![0u8; total];
    buf[0] = 0x01;
    buf[4] = 0x02;
    let mut pos = 64usize;
    let mut offs = Vec::with_capacity(chunks.len());
    for ch in chunks {
        offs.push(pos as u64);
        let pay = ch.byte_len();
        buf[pos] = 0xEF;
        buf[pos + 1] = 0xBE;
        buf[pos + 2] = 0xAD;
        buf[pos + 3] = 0xDE;
        buf[pos + 4] = 0x01;
        buf[pos + 10] = ch.marker();
        buf[pos + 8..pos + 12].copy_from_slice(&(pay as u32).to_le_bytes());
        buf[pos + 16..pos + 20].copy_from_slice(&((pos + 64) as u32).to_le_bytes());
        match ch {
            BlobChunk::Fp16(v) => {
                let dst = &mut buf[pos + 64..pos + 64 + pay];
                for (i, &h) in v.iter().enumerate() {
                    dst[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            BlobChunk::Int8(v) => {
                let dst = &mut buf[pos + 64..pos + 64 + pay];
                for (i, &q) in v.iter().enumerate() {
                    dst[i] = q as u8;
                }
            }
        }
        pos += 64 + ((pay + 63) & !63);
    }
    (buf, offs)
}

fn build_segment_int8_blob(
    st: &SafeTensors<'_>,
    layer_start: usize,
    layer_end: usize,
) -> Result<(Vec<u8>, Vec<u64>)> {
    let attn_sc = 1.0f32 / (VISION_HEAD_DIM as f32).sqrt();
    let mut chunks = Vec::with_capacity((layer_end - layer_start) * 16);
    for l in layer_start..layer_end {
        let p = format!("visual.layers.{l}");
        chunks.push(to_fp16_chunk(&read_tensor_f32(st, &format!("{p}.layer_norm1.weight"))?));
        chunks.push(to_fp16_chunk(&read_tensor_f32(st, &format!("{p}.layer_norm1.bias"))?));
        for sub in ["self_attn.qkv", "self_attn.out_proj"] {
            let (mut wf, rows, cols) = read_linear_weight_f32(st, &format!("{p}.{sub}"))?;
            let mut bf = read_tensor_f32(st, &format!("{p}.{sub}.bias"))?;
            // 将 1/sqrt(head_dim) 预融合到 Q 投影权重与偏置中，消除每层逐元素缩放算子
            if sub == "self_attn.qkv" {
                for v in &mut wf[..VISION_DIM * cols] {
                    *v *= attn_sc;
                }
                for v in &mut bf[..VISION_DIM] {
                    *v *= attn_sc;
                }
            }
            let (q, sc) = quant_per_channel_int8(&wf, rows, cols);
            chunks.push(q);
            chunks.push(sc);
            chunks.push(to_fp16_chunk(&bf));
        }
        chunks.push(to_fp16_chunk(&read_tensor_f32(st, &format!("{p}.layer_norm2.weight"))?));
        chunks.push(to_fp16_chunk(&read_tensor_f32(st, &format!("{p}.layer_norm2.bias"))?));
        for sub in ["mlp.fc1", "mlp.fc2"] {
            let (wf, rows, cols) = read_linear_weight_f32(st, &format!("{p}.{sub}"))?;
            let bf = read_tensor_f32(st, &format!("{p}.{sub}.bias"))?;
            let (q, sc) = quant_per_channel_int8(&wf, rows, cols);
            chunks.push(q);
            chunks.push(sc);
            chunks.push(to_fp16_chunk(&bf));
        }
    }
    Ok(pack_ane_blob(&chunks))
}

/// 生成单段 SigLIP Vision MIL（INT8 per-channel 权重 + 零 transpose 预缩放精确掩码注意力）。
fn gen_vision_seg_mil(n_layers: usize, s: usize, offs: &[u64]) -> String {
    let d = VISION_DIM;
    let h = VISION_HEADS;
    let hd = VISION_HEAD_DIM;
    let mlp = VISION_MLP;
    let in_ch = d + 2 * hd + 1;

    let mut m = String::with_capacity(n_layers * 8192);
    let _ = writeln!(m, "program(1.3)");
    let _ = writeln!(
        m,
        "[buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, {{\"coremlc-version\", \"3505.4.1\"}}, {{\"coremltools-component-milinternal\", \"\"}}, {{\"coremltools-version\", \"9.0\"}}}})]"
    );
    let _ = writeln!(m, "{{");
    let _ = writeln!(
        m,
        "    func main<ios18>(tensor<fp16, [1, {in_ch}, 1, {s}]> inp) {{"
    );
    let _ = writeln!(m, "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];");
    let _ = writeln!(m, "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];");
    let _ = writeln!(m, "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];");
    let _ = writeln!(m, "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];");
    let _ = writeln!(m, "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];");
    let _ = writeln!(m, "        tensor<int32, [1]> ax1 = const()[name=string(\"ax1\"), val=tensor<int32, [1]>([1])];");
    let _ = writeln!(m, "        bool bF = const()[name=string(\"bF\"), val=bool(false)];");
    let _ = writeln!(m, "        bool bT = const()[name=string(\"bT\"), val=bool(true)];");
    let _ = writeln!(m, "        fp16 eps_ln = const()[name=string(\"eps_ln\"), val=fp16(0.000001)];");
    let _ = writeln!(m, "        fp16 neg1 = const()[name=string(\"neg1\"), val=fp16(-1.0)];");
    let _ = writeln!(m, "        int32 sax = const()[name=string(\"sax\"), val=int32(-1)];");
    let _ = writeln!(m, "        int32 ax2 = const()[name=string(\"ax2\"), val=int32(2)];");
    let _ = writeln!(m, "        string gelu_mode = const()[name=string(\"gelu_mode\"), val=string(\"EXACT\")];");
    let _ = writeln!(m, "        tensor<int32, [4]> b0 = const()[name=string(\"b0\"), val=tensor<int32, [4]>([0,0,0,0])];");
    let _ = writeln!(m, "        tensor<int32, [4]> b1 = const()[name=string(\"b1\"), val=tensor<int32, [4]>([0,{d},0,0])];");
    let _ = writeln!(m, "        tensor<int32, [4]> b2 = const()[name=string(\"b2\"), val=tensor<int32, [4]>([0,{},0,0])];", 2 * d);
    let _ = writeln!(m, "        tensor<int32, [4]> sh_d = const()[name=string(\"sh_d\"), val=tensor<int32, [4]>([1,{d},1,{s}])];");
    let _ = writeln!(m, "        tensor<int32, [4]> sh_h = const()[name=string(\"sh_h\"), val=tensor<int32, [4]>([1,{h},{hd},{s}])];");
    let _ = writeln!(m, "        tensor<int32, [4]> sc_sz = const()[name=string(\"sc_sz\"), val=tensor<int32, [4]>([1,{hd},1,{s}])];");
    let _ = writeln!(m, "        tensor<int32, [4]> bs = const()[name=string(\"bs\"), val=tensor<int32, [4]>([0,{},0,0])];", d + hd);
    let _ = writeln!(m, "        tensor<int32, [4]> bm = const()[name=string(\"bm\"), val=tensor<int32, [4]>([0,{},0,0])];", d + 2 * hd);
    let _ = writeln!(m, "        tensor<int32, [4]> sm = const()[name=string(\"sm\"), val=tensor<int32, [4]>([1,1,1,{s}])];");
    let _ = writeln!(m, "        tensor<int32, [4]> rcs = const()[name=string(\"rcs\"), val=tensor<int32, [4]>([1,1,{hd},{s}])];");
    let _ = writeln!(m, "        tensor<int32, [4]> rh_b1 = const()[name=string(\"rh_b1\"), val=tensor<int32, [4]>([0,0,{},0])];", hd / 2);
    let _ = writeln!(m, "        tensor<int32, [4]> rh_sz = const()[name=string(\"rh_sz\"), val=tensor<int32, [4]>([1,{h},{},{s}])];", hd / 2);
    let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> x = slice_by_size(x=inp,begin=b0,size=sh_d)[name=string(\"sl_x\")];");
    let _ = writeln!(m, "        tensor<fp16, [1,{hd},1,{s}]> c0 = slice_by_size(x=inp,begin=b1,size=sc_sz)[name=string(\"c0\")];");
    let _ = writeln!(m, "        tensor<fp16, [1,1,{hd},{s}]> c1 = reshape(shape=rcs,x=c0)[name=string(\"c1\")];");
    let _ = writeln!(m, "        tensor<fp16, [1,{hd},1,{s}]> s0 = slice_by_size(x=inp,begin=bs,size=sc_sz)[name=string(\"s0\")];");
    let _ = writeln!(m, "        tensor<fp16, [1,1,{hd},{s}]> s1 = reshape(shape=rcs,x=s0)[name=string(\"s1\")];");
    let _ = writeln!(m, "        tensor<fp16, [1,1,1,{s}]> amask = slice_by_size(x=inp,begin=bm,size=sm)[name=string(\"amask\")];");

    let emit_w = |m: &mut String, ci: &mut usize, wn: &str, oc: usize, ic: usize| {
        let ow = offs[*ci];
        let os = offs[*ci + 1];
        *ci += 2;
        let _ = writeln!(
            m,
            "        tensor<fp16, [{oc},{ic},1,1]> {wn} = constexpr_affine_dequantize()[axis=int32(0), name=string(\"{wn}\"), quantized_data=tensor<int8, [{oc},{ic},1,1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({ow}))), scale=tensor<fp16, [{oc}]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({os}))), zero_point=int8(0)];"
        );
    };

    let mut cur = String::from("x");
    let mut ci = 0usize;
    for idx in 0..n_layers {
        let o_g1 = offs[ci];
        let o_b1 = offs[ci + 1];
        ci += 2;
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_n1 = layer_norm(axes=ax1,epsilon=eps_ln,x={cur})[name=string(\"l{idx}_n1\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,1]> l{idx}_g1 = const()[name=string(\"l{idx}_g1\"), val=tensor<fp16, [1,{d},1,1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({o_g1})))];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,1]> l{idx}_b1 = const()[name=string(\"l{idx}_b1\"), val=tensor<fp16, [1,{d},1,1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({o_b1})))];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_n1g = mul(x=l{idx}_n1,y=l{idx}_g1)[name=string(\"l{idx}_n1g\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_ln1 = add(x=l{idx}_n1g,y=l{idx}_b1)[name=string(\"l{idx}_ln1\")];");

        emit_w(&mut m, &mut ci, &format!("l{idx}_wqkv"), 3 * d, d);
        let o_bqkv = offs[ci];
        ci += 1;
        let _ = writeln!(m, "        tensor<fp16, [{}]> l{idx}_bqkv = const()[name=string(\"l{idx}_bqkv\"), val=tensor<fp16, [{}]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({o_bqkv})))];", 3 * d, 3 * d);
        let _ = writeln!(m, "        tensor<fp16, [1,{},1,{s}]> l{idx}_qkv = conv(bias=l{idx}_bqkv,dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight=l{idx}_wqkv,x=l{idx}_ln1)[name=string(\"l{idx}_qkv\")];", 3 * d);

        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_q0 = slice_by_size(x=l{idx}_qkv,begin=b0,size=sh_d)[name=string(\"l{idx}_q0\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_k0 = slice_by_size(x=l{idx}_qkv,begin=b1,size=sh_d)[name=string(\"l{idx}_k0\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_v0 = slice_by_size(x=l{idx}_qkv,begin=b2,size=sh_d)[name=string(\"l{idx}_v0\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_q1 = reshape(shape=sh_h,x=l{idx}_q0)[name=string(\"l{idx}_q1\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_k1 = reshape(shape=sh_h,x=l{idx}_k0)[name=string(\"l{idx}_k1\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_v1 = reshape(shape=sh_h,x=l{idx}_v0)[name=string(\"l{idx}_v1\")];");

        // 零 transpose RoPE（沿 axis=2）
        let h2 = hd / 2;
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{h2},{s}]> l{idx}_qa = slice_by_size(x=l{idx}_q1,begin=b0,size=rh_sz)[name=string(\"l{idx}_qa\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{h2},{s}]> l{idx}_qb = slice_by_size(x=l{idx}_q1,begin=rh_b1,size=rh_sz)[name=string(\"l{idx}_qb\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{h2},{s}]> l{idx}_nqb = mul(x=l{idx}_qb,y=neg1)[name=string(\"l{idx}_nqb\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_qr = concat(axis=ax2,interleave=bF,values=(l{idx}_nqb,l{idx}_qa))[name=string(\"l{idx}_qr\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_qc = mul(x=l{idx}_q1,y=c1)[name=string(\"l{idx}_qc\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_qs = mul(x=l{idx}_qr,y=s1)[name=string(\"l{idx}_qs\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_qrope = add(x=l{idx}_qc,y=l{idx}_qs)[name=string(\"l{idx}_qrope\")];");

        let _ = writeln!(m, "        tensor<fp16, [1,{h},{h2},{s}]> l{idx}_ka = slice_by_size(x=l{idx}_k1,begin=b0,size=rh_sz)[name=string(\"l{idx}_ka\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{h2},{s}]> l{idx}_kb = slice_by_size(x=l{idx}_k1,begin=rh_b1,size=rh_sz)[name=string(\"l{idx}_kb\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{h2},{s}]> l{idx}_nkb = mul(x=l{idx}_kb,y=neg1)[name=string(\"l{idx}_nkb\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_kr = concat(axis=ax2,interleave=bF,values=(l{idx}_nkb,l{idx}_ka))[name=string(\"l{idx}_kr\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_kc = mul(x=l{idx}_k1,y=c1)[name=string(\"l{idx}_kc\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_ks = mul(x=l{idx}_kr,y=s1)[name=string(\"l{idx}_ks\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_krope = add(x=l{idx}_kc,y=l{idx}_ks)[name=string(\"l{idx}_krope\")];");

        // 预缩放精确掩码注意力（attn_sc 已融合到 Q 权重）：Q^T @ K + amask -> softmax -> V @ AW^T
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{s},{s}]> l{idx}_sc0 = matmul(transpose_x=bT,transpose_y=bF,x=l{idx}_qrope,y=l{idx}_krope)[name=string(\"l{idx}_sc0\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{s},{s}]> l{idx}_sc2 = add(x=l{idx}_sc0,y=amask)[name=string(\"l{idx}_sc2\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{s},{s}]> l{idx}_aw = softmax(axis=sax,x=l{idx}_sc2)[name=string(\"l{idx}_aw\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{h},{hd},{s}]> l{idx}_a1 = matmul(transpose_x=bF,transpose_y=bT,x=l{idx}_v1,y=l{idx}_aw)[name=string(\"l{idx}_a1\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_a2 = reshape(shape=sh_d,x=l{idx}_a1)[name=string(\"l{idx}_a2\")];");

        emit_w(&mut m, &mut ci, &format!("l{idx}_wo"), d, d);
        let o_bo = offs[ci];
        ci += 1;
        let _ = writeln!(m, "        tensor<fp16, [{d}]> l{idx}_bo = const()[name=string(\"l{idx}_bo\"), val=tensor<fp16, [{d}]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({o_bo})))];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_ao = conv(bias=l{idx}_bo,dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight=l{idx}_wo,x=l{idx}_a2)[name=string(\"l{idx}_ao\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_h1 = add(x={cur},y=l{idx}_ao)[name=string(\"l{idx}_h1\")];");

        let o_g2 = offs[ci];
        let o_b2 = offs[ci + 1];
        ci += 2;
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_n2 = layer_norm(axes=ax1,epsilon=eps_ln,x=l{idx}_h1)[name=string(\"l{idx}_n2\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,1]> l{idx}_g2 = const()[name=string(\"l{idx}_g2\"), val=tensor<fp16, [1,{d},1,1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({o_g2})))];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,1]> l{idx}_b2 = const()[name=string(\"l{idx}_b2\"), val=tensor<fp16, [1,{d},1,1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({o_b2})))];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_n2g = mul(x=l{idx}_n2,y=l{idx}_g2)[name=string(\"l{idx}_n2g\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_ln2 = add(x=l{idx}_n2g,y=l{idx}_b2)[name=string(\"l{idx}_ln2\")];");

        emit_w(&mut m, &mut ci, &format!("l{idx}_wfc1"), mlp, d);
        let o_bfc1 = offs[ci];
        ci += 1;
        let _ = writeln!(m, "        tensor<fp16, [{mlp}]> l{idx}_bfc1 = const()[name=string(\"l{idx}_bfc1\"), val=tensor<fp16, [{mlp}]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({o_bfc1})))];");
        let _ = writeln!(m, "        tensor<fp16, [1,{mlp},1,{s}]> l{idx}_fc1 = conv(bias=l{idx}_bfc1,dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight=l{idx}_wfc1,x=l{idx}_ln2)[name=string(\"l{idx}_fc1\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{mlp},1,{s}]> l{idx}_gelu = gelu(mode=gelu_mode,x=l{idx}_fc1)[name=string(\"l{idx}_gelu\")];");

        emit_w(&mut m, &mut ci, &format!("l{idx}_wfc2"), d, mlp);
        let o_bfc2 = offs[ci];
        ci += 1;
        let _ = writeln!(m, "        tensor<fp16, [{d}]> l{idx}_bfc2 = const()[name=string(\"l{idx}_bfc2\"), val=tensor<fp16, [{d}]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64({o_bfc2})))];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_fc2 = conv(bias=l{idx}_bfc2,dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight=l{idx}_wfc2,x=l{idx}_gelu)[name=string(\"l{idx}_fc2\")];");
        let _ = writeln!(m, "        tensor<fp16, [1,{d},1,{s}]> l{idx}_out = add(x=l{idx}_h1,y=l{idx}_fc2)[name=string(\"l{idx}_out\")];");
        cur = format!("l{idx}_out");
    }
    let _ = writeln!(m, "    }} -> ({cur});");
    let _ = writeln!(m, "}}");
    m
}
