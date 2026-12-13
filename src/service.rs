use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use image::DynamicImage;

use crate::ane::ffi::{mlx_clear_all_caches, mlx_clear_metal_cache, mlx_memory_bytes};
use crate::ane::vision::AneVisionEngine;
use crate::models::layout_v3::LayoutBox;
use crate::models::layout_v4::LayoutV4Model;
use crate::models::paddleocr_vl::{
    load_config, load_tokenizer, ModelConfig, PaddleOcrVlModel,
};
use crate::pipeline::pdf::PdfRenderer;
use crate::pipeline::{run_pages_in_memory, write_pdf_output, PdfOutput};

/// OCR 服务配置。
#[derive(Debug, Clone)]
pub struct OcrServiceConfig {
    pub vlm_dir: PathBuf,
    pub layout_dir: PathBuf,
    pub docpost_dir: PathBuf,
    /// ANE 编译产物持久化缓存目录；为 None 时默认使用 `<vlm_dir>/.ane_cache`。
    pub ane_cache_dir: Option<PathBuf>,
    /// 是否启用 Apple Neural Engine 视觉编码加速（默认 true）。
    pub use_ane: bool,
    /// 版面检测置信度阈值（默认 0.3，对应 PaddleOCR-VL-1.8 管线配置 LayoutDetection.threshold）。
    pub layout_threshold: f32,
    /// VLM 最大生成 token 数（默认 8192，对应官方 PADDLEOCR_VL_MAX_NEW_TOKENS）。
    pub max_new_tokens: usize,
    /// VLM 图像预处理最小像素数（默认 112896）。
    pub min_pixels: i32,
    /// VLM 图像预处理最大像素数（默认 1003520）。
    pub max_pixels: i32,
}

impl OcrServiceConfig {
    pub fn new(
        vlm_dir: impl Into<PathBuf>,
        layout_dir: impl Into<PathBuf>,
        docpost_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            vlm_dir: vlm_dir.into(),
            layout_dir: layout_dir.into(),
            docpost_dir: docpost_dir.into(),
            ane_cache_dir: None,
            use_ane: true,
            layout_threshold: 0.3,
            max_new_tokens: 8192,
            min_pixels: 112_896,
            max_pixels: 1_003_520,
        }
    }

    pub fn with_use_ane(mut self, use_ane: bool) -> Self {
        self.use_ane = use_ane;
        self
    }

    pub fn with_ane_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.ane_cache_dir = Some(dir.into());
        self
    }

    pub fn with_layout_threshold(mut self, threshold: f32) -> Self {
        self.layout_threshold = threshold;
        self
    }

    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens;
        self
    }

    pub fn with_pixel_range(mut self, min_pixels: i32, max_pixels: i32) -> Self {
        self.min_pixels = min_pixels;
        self.max_pixels = max_pixels;
        self
    }

    pub fn resolved_ane_cache_dir(&self) -> PathBuf {
        self.ane_cache_dir
            .clone()
            .unwrap_or_else(|| self.vlm_dir.join(".ane_cache"))
    }
}

/// 当前服务内存与硬件资源占用统计。
#[derive(Debug, Clone, Copy)]
pub struct MemoryStats {
    pub is_loaded: bool,
    pub mlx_active_bytes: usize,
    pub mlx_cache_bytes: usize,
    pub ane_loaded_kernels: usize,
}

struct LoadedModels {
    layout: LayoutV4Model,
    vl: PaddleOcrVlModel,
    vl_config: ModelConfig,
    tokenizer: tokenizers::Tokenizer,
    ane_vision: Option<AneVisionEngine>,
    renderer: PdfRenderer,
}

/// 面向服务化部署的文档 OCR 包装类：
/// 支持按需 `load()` / `unload()` 资源管理、ANE+GPU 异构加速，以及图片/PDF 推理接口。
pub struct OcrService {
    config: OcrServiceConfig,
    loaded: Option<LoadedModels>,
}

impl OcrService {
    /// 创建未加载状态的服务实例，调用 `load()` 后开始服务请求。
    pub fn new(config: OcrServiceConfig) -> Self {
        Self {
            config,
            loaded: None,
        }
    }

    pub fn config(&self) -> &OcrServiceConfig {
        &self.config
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded.is_some()
    }

    /// 加载全部模型（MLX 权重 + ANE 视觉编码器缓存内核 + PDFium 渲染器）；已加载时直接返回。
    pub fn load(&mut self) -> Result<()> {
        if self.loaded.is_some() {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let vlm_dir = &self.config.vlm_dir;
        let layout_dir = &self.config.layout_dir;
        let use_ane = self.config.use_ane;
        let cache_dir = self.config.resolved_ane_cache_dir();

        // MLX GPU 模型加载与 ANE 硬件内核加载相互独立，并发执行以缩短冷/热启动耗时
        let (mlx_res, ane_res, renderer_res) = std::thread::scope(|scope| {
            let h_ane = scope.spawn(|| -> Result<Option<AneVisionEngine>> {
                if use_ane {
                    Ok(Some(AneVisionEngine::load(vlm_dir, Some(&cache_dir))?))
                } else {
                    Ok(None)
                }
            });
            let h_pdf = scope.spawn(PdfRenderer::new);
            let mlx_res = (|| -> Result<(ModelConfig, tokenizers::Tokenizer, PaddleOcrVlModel, LayoutV4Model)> {
                let vl_config = load_config(vlm_dir)?;
                let tokenizer = load_tokenizer(vlm_dir)?;
                let vl = PaddleOcrVlModel::load(vlm_dir, &vl_config)?;
                let layout = LayoutV4Model::load(layout_dir)?;
                Ok((vl_config, tokenizer, vl, layout))
            })();
            let ane_res = h_ane.join().expect("ANE load thread panicked");
            let renderer_res = h_pdf.join().expect("PDFium init thread panicked");
            (mlx_res, ane_res, renderer_res)
        });
        let (vl_config, tokenizer, vl, layout) = mlx_res?;
        let ane_vision = ane_res?;
        let renderer = renderer_res?;
        self.loaded = Some(LoadedModels {
            layout,
            vl,
            vl_config,
            tokenizer,
            ane_vision,
            renderer,
        });
        let stats = self.memory_stats();
        tracing::info!(
            "OcrService 加载完成: 用时 {:.2}s, ane_kernels={}, mlx_active={:.1}MB, mlx_cache={:.1}MB",
            t0.elapsed().as_secs_f32(),
            stats.ane_loaded_kernels,
            stats.mlx_active_bytes as f64 / (1024.0 * 1024.0),
            stats.mlx_cache_bytes as f64 / (1024.0 * 1024.0),
        );
        Ok(())
    }

    /// 卸载全部模型：释放 ANE 硬件内核与 IOSurface、释放 MLX 权重并清空 Metal 显存缓存池。
    pub fn unload(&mut self) {
        if let Some(models) = self.loaded.take() {
            drop(models);
            mlx_clear_all_caches();
            let stats = self.memory_stats();
            tracing::info!(
                "OcrService 卸载完成: mlx_active={:.1}MB, mlx_cache={:.1}MB",
                stats.mlx_active_bytes as f64 / (1024.0 * 1024.0),
                stats.mlx_cache_bytes as f64 / (1024.0 * 1024.0),
            );
        }
    }

    /// 卸载并重新加载全部模型。
    pub fn reload(&mut self) -> Result<()> {
        self.unload();
        self.load()
    }

    /// 清理 MLX 临时显存缓存池（保留已加载的模型权重），适合在长驻服务空闲时调用。
    pub fn clear_gpu_cache(&self) {
        mlx_clear_metal_cache();
    }

    /// 查询当前加载状态、MLX 显存与 ANE 内核数量。
    pub fn memory_stats(&self) -> MemoryStats {
        let (mlx_active_bytes, mlx_cache_bytes) = mlx_memory_bytes();
        let ane_loaded_kernels = self
            .loaded
            .as_ref()
            .and_then(|m| m.ane_vision.as_ref())
            .map(|a| a.kernel_count())
            .unwrap_or(0);
        MemoryStats {
            is_loaded: self.loaded.is_some(),
            mlx_active_bytes,
            mlx_cache_bytes,
            ane_loaded_kernels,
        }
    }

    fn require_loaded(&mut self) -> Result<&mut LoadedModels> {
        match self.loaded.as_mut() {
            Some(m) => Ok(m),
            None => bail!("OcrService is not loaded; call load() first"),
        }
    }

    /// 对单张图片执行 PP-DocLayoutV4 版面检测。
    pub fn detect_layout(
        &mut self,
        image: &DynamicImage,
        conf: Option<f32>,
    ) -> Result<Vec<LayoutBox>> {
        let threshold = conf.unwrap_or(self.config.layout_threshold);
        let m = self.require_loaded()?;
        m.layout.detect(image, threshold)
    }

    /// 对单张图片执行 PaddleOCR-VL 识别（优先使用 ANE 视觉编码）。
    pub fn recognize_image(
        &mut self,
        image: &DynamicImage,
        prompt: &str,
        max_tokens: Option<usize>,
    ) -> Result<String> {
        let max_t = max_tokens.unwrap_or(self.config.max_new_tokens);
        let min_p = self.config.min_pixels;
        let max_p = self.config.max_pixels;
        let m = self.require_loaded()?;
        m.vl.generate_with_ane(
            image,
            prompt,
            max_t,
            min_p,
            max_p,
            &m.vl_config,
            &m.tokenizer,
            true,
            m.ane_vision.as_ref(),
        )
    }

    /// 批量识别多张裁剪图片（启用 ANE 视觉线程 + GPU 紧凑连续批处理）。
    pub fn recognize_batch(
        &mut self,
        items: &[(&DynamicImage, &str, bool)],
        max_tokens: Option<usize>,
    ) -> Result<Vec<String>> {
        let max_t = max_tokens.unwrap_or(self.config.max_new_tokens);
        let min_p = self.config.min_pixels;
        let max_p = self.config.max_pixels;
        let m = self.require_loaded()?;
        m.vl.generate_batch_accel(
            items,
            max_t,
            min_p,
            max_p,
            &m.vl_config,
            &m.tokenizer,
            m.ane_vision.as_ref(),
        )
    }

    /// 对单张文档图片执行完整版面检测 + 识别 + 后处理，返回内存 Markdown 与提取图片。
    pub fn process_image_document(
        &mut self,
        image: &DynamicImage,
        doc_name: &str,
    ) -> Result<PdfOutput> {
        self.process_pages(std::slice::from_ref(image), doc_name)
    }

    /// 对已渲染的页面图片序列执行完整版面检测 + 识别 + 后处理，返回内存 Markdown 与提取图片。
    pub fn process_pages(&mut self, pages: &[DynamicImage], doc_name: &str) -> Result<PdfOutput> {
        self.process_pages_with_progress(pages, doc_name, &mut |_| {})
    }

    /// 同 process_pages，但通过 progress_cb 回报 0.0 至 1.0 的完成比例。
    pub fn process_pages_with_progress(
        &mut self,
        pages: &[DynamicImage],
        doc_name: &str,
        progress_cb: &mut dyn FnMut(f64),
    ) -> Result<PdfOutput> {
        let cfg = self.config.clone();
        let m = self.require_loaded()?;
        let stem = Path::new(doc_name)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "output".to_string());
        let out = run_pages_in_memory(
            pages,
            &stem,
            doc_name,
            &mut m.layout,
            &mut m.vl,
            &m.vl_config,
            &m.tokenizer,
            &cfg.docpost_dir,
            m.ane_vision.as_ref(),
            cfg.layout_threshold,
            cfg.max_new_tokens,
            cfg.min_pixels,
            cfg.max_pixels,
            Some(progress_cb),
        )?;
        mlx_clear_metal_cache();
        Ok(out)
    }

    /// 解析 PDF 文件并在内存中返回 Markdown 与提取的图片。
    pub fn process_pdf(&mut self, pdf_path: &Path) -> Result<PdfOutput> {
        self.process_pdf_with_progress(pdf_path, &mut |_| {})
    }

    /// 同 process_pdf，但通过 progress_cb 回报 0.0 至 1.0 的完成比例。
    pub fn process_pdf_with_progress(
        &mut self,
        pdf_path: &Path,
        progress_cb: &mut dyn FnMut(f64),
    ) -> Result<PdfOutput> {
        let cfg = self.config.clone();
        let m = self.require_loaded()?;
        let pages = m.renderer.render_pdf(pdf_path)?;
        let stem = pdf_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "output".to_string());
        let out = run_pages_in_memory(
            &pages,
            &stem,
            &pdf_path.to_string_lossy(),
            &mut m.layout,
            &mut m.vl,
            &m.vl_config,
            &m.tokenizer,
            &cfg.docpost_dir,
            m.ane_vision.as_ref(),
            cfg.layout_threshold,
            cfg.max_new_tokens,
            cfg.min_pixels,
            cfg.max_pixels,
            Some(progress_cb),
        )?;
        mlx_clear_metal_cache();
        Ok(out)
    }

    /// 从内存中的 PDF 字节流解析并返回 Markdown 与图片。
    pub fn process_pdf_bytes(&mut self, pdf_bytes: &[u8], doc_name: &str) -> Result<PdfOutput> {
        let cfg = self.config.clone();
        let m = self.require_loaded()?;
        let pages = m.renderer.render_pdf_bytes(pdf_bytes)?;
        let stem = Path::new(doc_name)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "output".to_string());
        let out = run_pages_in_memory(
            &pages,
            &stem,
            doc_name,
            &mut m.layout,
            &mut m.vl,
            &m.vl_config,
            &m.tokenizer,
            &cfg.docpost_dir,
            m.ane_vision.as_ref(),
            cfg.layout_threshold,
            cfg.max_new_tokens,
            cfg.min_pixels,
            cfg.max_pixels,
            None,
        )?;
        mlx_clear_metal_cache();
        Ok(out)
    }

    /// 解析 PDF 文件并将 Markdown 与 `imgs/` 写入指定目录，返回生成的 `.md` 路径。
    pub fn process_pdf_to_dir(&mut self, pdf_path: &Path, output_dir: &Path) -> Result<PathBuf> {
        let output = self.process_pdf(pdf_path)?;
        let stem = pdf_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "output".to_string());
        write_pdf_output(&output, output_dir, &stem)
    }
}

impl Drop for OcrService {
    fn drop(&mut self) {
        self.unload();
    }
}
