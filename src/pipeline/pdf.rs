use anyhow::{Context, Result};
use pdfium_render::prelude::*;
use std::path::{Path, PathBuf};

/// PDF 渲染缩放（对应 paddlex PDF_RENDER_SCALE，2.0 = 144 DPI）。
pub const PDF_RENDER_SCALE: f64 = 2.0;
pub const PDF_MIN_RENDER_SCALE: f64 = 0.1;
pub const DEFAULT_MAX_IMAGE_PIXELS: u64 = 178_956_970;

pub struct PdfRenderer {
    pdfium: Pdfium,
}

fn estimate_pixels(w_pt: f64, h_pt: f64, scale: f64) -> (u64, u64, u64) {
    let w = (w_pt * scale).ceil() as u64;
    let h = (h_pt * scale).ceil() as u64;
    (w, h, w * h)
}

fn render_scale(w_pt: f64, h_pt: f64, page_index: usize) -> Result<f64> {
    anyhow::ensure!(w_pt > 0.0 && h_pt > 0.0, "page {page_index} invalid size");
    let (_, _, requested) = estimate_pixels(w_pt, h_pt, PDF_RENDER_SCALE);
    if requested <= DEFAULT_MAX_IMAGE_PIXELS {
        return Ok(PDF_RENDER_SCALE);
    }
    let (_, _, min_pixels) = estimate_pixels(w_pt, h_pt, PDF_MIN_RENDER_SCALE);
    anyhow::ensure!(
        min_pixels <= DEFAULT_MAX_IMAGE_PIXELS,
        "page {page_index} exceeds max pixels at minimum scale"
    );
    let mut upper = PDF_RENDER_SCALE.min((DEFAULT_MAX_IMAGE_PIXELS as f64 / (w_pt * h_pt)).sqrt());
    let mut lower = PDF_MIN_RENDER_SCALE;
    for _ in 0..32 {
        let scale = (lower + upper) / 2.0;
        let (_, _, pixels) = estimate_pixels(w_pt, h_pt, scale);
        if pixels <= DEFAULT_MAX_IMAGE_PIXELS {
            lower = scale;
        } else {
            upper = scale;
        }
    }
    Ok(lower)
}

impl PdfRenderer {
    pub fn new() -> Result<Self> {
        let mut errors: Vec<String> = Vec::new();
        if let Ok(lib) = std::env::var("DOCKIT_PDFIUM_LIB") {
            match Pdfium::bind_to_library(Path::new(&lib)) {
                Ok(bindings) => return Ok(Self { pdfium: Pdfium::new(bindings) }),
                Err(e) => errors.push(format!("{lib}: {e}")),
            }
        }
        match Pdfium::bind_to_system_library() {
            Ok(bindings) => return Ok(Self { pdfium: Pdfium::new(bindings) }),
            Err(e) => errors.push(format!("system: {e}")),
        }
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("lib").join(Pdfium::pdfium_platform_library_name()));
                candidates.push(dir.join(Pdfium::pdfium_platform_library_name()));
            }
        }
        candidates.push(PathBuf::from("lib").join(Pdfium::pdfium_platform_library_name()));
        candidates.push(PathBuf::from("/opt/homebrew/lib").join(Pdfium::pdfium_platform_library_name()));
        candidates.push(PathBuf::from("/usr/local/lib").join(Pdfium::pdfium_platform_library_name()));
        for cand in candidates {
            if cand.exists() {
                if let Ok(bindings) = Pdfium::bind_to_library(&cand) {
                    return Ok(Self { pdfium: Pdfium::new(bindings) });
                }
            }
        }
        anyhow::bail!("libpdfium load failed ({})", errors.join("; "))
    }

    /// 渲染 PDF 全部页面为 RGB 图像（DynamicImage::ImageRgb8）。
    pub fn render_pdf(&mut self, path: &Path) -> Result<Vec<image::DynamicImage>> {
        let document = self
            .pdfium
            .load_pdf_from_file(path, None)
            .with_context(|| format!("load pdf {path:?}"))?;
        let page_count = document.pages().len();
        let mut images = Vec::with_capacity(page_count as usize);
        for i in 0..page_count {
            let page = document.pages().get(i)?;
            let w_pt = page.width().value as f64;
            let h_pt = page.height().value as f64;
            let scale = render_scale(w_pt, h_pt, i as usize)?;
            let (w_px, h_px, _) = estimate_pixels(w_pt, h_pt, scale);
            let config = PdfRenderConfig::new()
                .set_target_width(w_px as i32)
                .set_target_height(h_px as i32);
            let bitmap = page.render_with_config(&config)?;
            let img = bitmap.as_image()?;
            images.push(img.to_rgb8().into());
        }
        Ok(images)
    }
}
