use std::path::PathBuf;

use dockit_ocr::pipeline::pdf::PdfRenderer;
use dockit_ocr::{OcrService, OcrServiceConfig};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace parent")
        .to_path_buf()
}

fn default_config(use_ane: bool) -> OcrServiceConfig {
    let root = repo_root();
    OcrServiceConfig::new(
        root.join("checkpoints/PaddleOCR-VL-1.8-8bit-MLX"),
        root.join("checkpoints/PP-DocLayoutV4-MLX"),
        root.join("checkpoints/doc_postprocess_models"),
    )
    .with_use_ane(use_ane)
}

#[test]
fn test_service_lifecycle_and_all_apis() {
    let root = repo_root();
    let pdf_path = root.join("resources/gaokao2025_math.pdf");
    let pdf_bytes = std::fs::read(&pdf_path).expect("read gaokao2025_math.pdf");

    // 1. 未加载状态：所有推理接口必须快速失败并返回明确错误
    let mut service = OcrService::new(default_config(true));
    assert!(!service.is_loaded());
    let stats0 = service.memory_stats();
    assert!(!stats0.is_loaded);
    assert_eq!(stats0.ane_loaded_kernels, 0);

    let dummy_img = image::DynamicImage::new_rgb8(64, 64);
    assert!(service.detect_layout(&dummy_img, None).is_err());
    assert!(service.recognize_image(&dummy_img, "OCR:", Some(32)).is_err());
    assert!(service
        .recognize_batch(&[(&dummy_img, "OCR:", true)], Some(32))
        .is_err());
    assert!(service.process_pdf(&pdf_path).is_err());
    assert!(service.process_pdf_bytes(&pdf_bytes, "gaokao2025_math.pdf").is_err());
    assert!(service.process_image_document(&dummy_img, "dummy.png").is_err());

    // 2. 首次加载与幂等重入校验
    service.load().expect("first load");
    assert!(service.is_loaded());
    let st_loaded = service.memory_stats();
    assert!(st_loaded.is_loaded);
    assert_eq!(st_loaded.ane_loaded_kernels, 6);
    assert!(st_loaded.mlx_active_bytes > 500 * 1024 * 1024);

    // 幂等 load()
    service.load().expect("idempotent load");
    assert_eq!(service.memory_stats().ane_loaded_kernels, 6);

    // 3. process_pdf 与 process_pdf_bytes 输出一致性校验
    let out_file = service.process_pdf(&pdf_path).expect("process_pdf");
    assert_eq!(out_file.page_count, 2);
    assert!(out_file.markdown.len() > 1500);
    let out_bytes = service
        .process_pdf_bytes(&pdf_bytes, "gaokao2025_math.pdf")
        .expect("process_pdf_bytes");
    assert_eq!(out_file.page_count, out_bytes.page_count);
    assert_eq!(out_file.images.len(), out_bytes.images.len());
    assert_eq!(
        out_file.markdown.lines().count(),
        out_bytes.markdown.lines().count()
    );
    let len_diff = out_file.markdown.len().abs_diff(out_bytes.markdown.len());
    assert!(
        len_diff * 100 <= out_file.markdown.len(),
        "process_pdf vs process_pdf_bytes length drift too large: {len_diff}"
    );

    // 4. detect_layout / recognize_image / recognize_batch / process_image_document 校验
    let mut renderer = PdfRenderer::new().expect("PdfRenderer");
    let pages = renderer.render_pdf(&pdf_path).expect("render pdf");
    let boxes = service
        .detect_layout(&pages[0], None)
        .expect("detect_layout");
    assert!(boxes.len() >= 5, "expected layout boxes on page 0");

    // 截取首个正文框用于单图与批量识别校验
    let crop_box = boxes
        .iter()
        .find(|b| b.label == "text" || b.label == "doc_title")
        .unwrap_or(&boxes[0]);
    let x1 = crop_box.bbox[0].max(0.0) as u32;
    let y1 = crop_box.bbox[1].max(0.0) as u32;
    let x2 = (crop_box.bbox[2].max(0.0) as u32).min(pages[0].width());
    let y2 = (crop_box.bbox[3].max(0.0) as u32).min(pages[0].height());
    let crop = pages[0].crop_imm(x1, y1, (x2 - x1).max(1), (y2 - y1).max(1));

    let single_text = service
        .recognize_image(&crop, "OCR:", Some(256))
        .expect("recognize_image");
    assert!(!single_text.trim().is_empty());

    let batch_texts = service
        .recognize_batch(&[(&crop, "OCR:", true), (&crop, "OCR:", true)], Some(256))
        .expect("recognize_batch");
    assert_eq!(batch_texts.len(), 2);
    assert_eq!(batch_texts[0], batch_texts[1]);
    assert_eq!(batch_texts[0], single_text);

    let img_doc = service
        .process_image_document(&pages[0], "page0.png")
        .expect("process_image_document");
    assert_eq!(img_doc.page_count, 1);
    assert!(!img_doc.markdown.trim().is_empty());

    // 5. clear_gpu_cache 清理临时缓存后服务依然可用
    service.clear_gpu_cache();
    assert!(service.is_loaded());
    let after_clear = service
        .recognize_image(&crop, "OCR:", Some(256))
        .expect("recognize after clear_gpu_cache");
    assert_eq!(after_clear, single_text);

    // 6. 5 轮连续 load / 推理 / unload 循环验证（显存释放至常量级 <=64B 且跨轮次零增长、ANE 内核归零、重载结果一致）
    let mut unload_baseline_active: Option<usize> = None;
    for cycle in 1..=5 {
        service.unload();
        assert!(!service.is_loaded());
        let st_off = service.memory_stats();
        assert!(!st_off.is_loaded);
        assert_eq!(st_off.ane_loaded_kernels, 0);
        assert!(
            st_off.mlx_active_bytes <= 64,
            "cycle {cycle}: expected <= 64B constant PRNG key after unload, got {}",
            st_off.mlx_active_bytes
        );
        if let Some(base) = unload_baseline_active {
            assert_eq!(
                st_off.mlx_active_bytes, base,
                "cycle {cycle}: MLX active memory leaked across reload cycles"
            );
        } else {
            unload_baseline_active = Some(st_off.mlx_active_bytes);
        }
        assert_eq!(st_off.mlx_cache_bytes, 0);
        assert!(service.recognize_image(&crop, "OCR:", Some(64)).is_err());

        let t0 = std::time::Instant::now();
        service.load().expect("reload");
        let load_sec = t0.elapsed().as_secs_f32();
        let st_on = service.memory_stats();
        assert!(st_on.is_loaded);
        assert_eq!(st_on.ane_loaded_kernels, 6);
        assert!(
            load_sec < 5.0,
            "cycle {cycle}: warm reload should hit ANE cache quickly, got {load_sec:.2}s"
        );

        let text = service
            .recognize_image(&crop, "OCR:", Some(256))
            .expect("recognize after reload");
        assert_eq!(text, single_text, "cycle {cycle}: output mismatch after reload");
    }

    // 最终 reload() 与卸载校验
    service.reload().expect("reload()");
    assert!(service.is_loaded());
    assert_eq!(service.memory_stats().ane_loaded_kernels, 6);
    assert_eq!(
        service.recognize_image(&crop, "OCR:", Some(256)).expect("after reload()"),
        single_text
    );
    service.unload();
    let st_end = service.memory_stats();
    assert!(!st_end.is_loaded);
    assert_eq!(st_end.ane_loaded_kernels, 0);
    assert_eq!(st_end.mlx_active_bytes, unload_baseline_active.unwrap());
    assert_eq!(st_end.mlx_cache_bytes, 0);

    // 7. 纯 GPU 模式（use_ane = false）加载、推理与卸载校验
    let mut gpu_service = OcrService::new(default_config(false));
    gpu_service.load().expect("gpu load");
    let st_gpu = gpu_service.memory_stats();
    assert!(st_gpu.is_loaded);
    assert_eq!(st_gpu.ane_loaded_kernels, 0);
    let gpu_text = gpu_service
        .recognize_image(&crop, "OCR:", Some(256))
        .expect("gpu recognize_image");
    assert!(!gpu_text.trim().is_empty());
    gpu_service.unload();
    let st_gpu_off = gpu_service.memory_stats();
    assert_eq!(st_gpu_off.mlx_active_bytes, unload_baseline_active.unwrap());
    assert_eq!(st_gpu_off.mlx_cache_bytes, 0);
}
