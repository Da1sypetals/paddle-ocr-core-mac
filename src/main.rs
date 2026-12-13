use dockit_ocr::{OcrService, OcrServiceConfig};

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "dockit-ocr")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// 对单张图片运行 PaddleOCR-VL 识别（ANE + MLX）
    VlTest {
        /// 图片路径
        image: PathBuf,
        /// 任务提示文本
        #[arg(long, default_value = "OCR:")]
        prompt: String,
        /// MLX 权重目录
        #[arg(long, default_value = "../checkpoints/PaddleOCR-VL-1.8-8bit-MLX")]
        vlm_dir: PathBuf,
        /// PP-DocLayoutV4 MLX 权重目录
        #[arg(long, default_value = "../checkpoints/PP-DocLayoutV4-MLX")]
        layout_dir: PathBuf,
        /// doc_postprocess 模型包目录
        #[arg(long, default_value = "../checkpoints/doc_postprocess_models")]
        docpost_dir: PathBuf,
        /// ANE 编译产物缓存目录
        #[arg(long)]
        ane_cache_dir: Option<PathBuf>,
        /// 禁用 ANE，纯 GPU 运行
        #[arg(long, default_value_t = false)]
        no_ane: bool,
        /// 最大生成 token 数
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// 最小像素数
        #[arg(long, default_value_t = 112896)]
        min_pixels: i32,
        /// 最大像素数
        #[arg(long, default_value_t = 1003520)]
        max_pixels: i32,
    },
    /// 全管线：PDF → Markdown（版面 MLX + 识别 ANE/MLX）
    Pdf {
        /// 输入 PDF（可多个）
        inputs: Vec<PathBuf>,
        /// 输出目录
        #[arg(long)]
        output_dir: PathBuf,
        /// PaddleOCR-VL MLX 权重目录
        #[arg(long, default_value = "../checkpoints/PaddleOCR-VL-1.8-8bit-MLX")]
        vlm_dir: PathBuf,
        /// PP-DocLayoutV4 MLX 权重目录
        #[arg(long, default_value = "../checkpoints/PP-DocLayoutV4-MLX")]
        layout_dir: PathBuf,
        /// doc_postprocess 模型包目录
        #[arg(long, default_value = "../checkpoints/doc_postprocess_models")]
        docpost_dir: PathBuf,
        /// ANE 编译产物缓存目录
        #[arg(long)]
        ane_cache_dir: Option<PathBuf>,
        /// 禁用 ANE，纯 GPU 运行
        #[arg(long, default_value_t = false)]
        no_ane: bool,
    },
    /// 对单张图片运行 PP-DocLayoutV4 版面分析（MLX）
    LayoutTest {
        /// 图片路径
        image: PathBuf,
        /// MLX 权重目录
        #[arg(long, default_value = "../checkpoints/PP-DocLayoutV4-MLX")]
        layout_dir: PathBuf,
        /// 置信度阈值
        #[arg(long, default_value_t = 0.3)]
        conf: f32,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let cli = Cli::parse();
    match cli.command {
        Commands::VlTest {
            image,
            prompt,
            vlm_dir,
            layout_dir,
            docpost_dir,
            ane_cache_dir,
            no_ane,
            max_tokens,
            min_pixels,
            max_pixels,
        } => {
            let mut cfg = OcrServiceConfig::new(vlm_dir, layout_dir, docpost_dir);
            cfg.ane_cache_dir = ane_cache_dir;
            cfg.use_ane = !no_ane;
            cfg.min_pixels = min_pixels;
            cfg.max_pixels = max_pixels;
            let mut service = OcrService::new(cfg);
            service.load()?;
            let image = image::open(&image)?;
            let text = service.recognize_image(&image, &prompt, Some(max_tokens))?;
            println!("{text}");
            service.unload();
            Ok(())
        }
        Commands::Pdf {
            inputs,
            output_dir,
            vlm_dir,
            layout_dir,
            docpost_dir,
            ane_cache_dir,
            no_ane,
        } => {
            let mut cfg = OcrServiceConfig::new(vlm_dir, layout_dir, docpost_dir);
            cfg.ane_cache_dir = ane_cache_dir;
            cfg.use_ane = !no_ane;
            let mut service = OcrService::new(cfg);
            service.load()?;
            for input in &inputs {
                let t = std::time::Instant::now();
                tracing::info!("开始处理 {input:?}");
                let out = service.process_pdf_to_dir(input, &output_dir)?;
                tracing::info!("完成 {out:?} 用时 {:.1}s", t.elapsed().as_secs_f32());
            }
            service.unload();
            Ok(())
        }
        Commands::LayoutTest {
            image,
            layout_dir,
            conf,
        } => {
            let mut model = dockit_ocr::models::layout_v4::LayoutV4Model::load(&layout_dir)?;
            let image = image::open(&image)?;
            let boxes = model.detect(&image, conf)?;
            for b in &boxes {
                println!(
                    "{{\"bbox\":{:?},\"label\":\"{}\",\"reading_order\":{},\"score\":{}}}",
                    b.bbox, b.label, b.reading_order, b.score
                );
            }
            tracing::info!("total {}", boxes.len());
            Ok(())
        }
    }
}
