use dockit_ocr::models;
use dockit_ocr::pipeline;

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
    /// 对单张图片运行 PaddleOCR-VL 识别（MLX）
    VlTest {
        /// 图片路径
        image: PathBuf,
        /// 任务提示文本
        #[arg(long, default_value = "OCR:")]
        prompt: String,
        /// MLX 权重目录
        #[arg(long, default_value = "../checkpoints/PaddleOCR-VL-1.8-8bit-MLX")]
        vlm_dir: PathBuf,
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
    /// 全管线：PDF → Markdown（版面 MLX + 识别 MLX）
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
            max_tokens,
            min_pixels,
            max_pixels,
        } => {
            let config = models::paddleocr_vl::load_config(&vlm_dir)?;
            let tokenizer = models::paddleocr_vl::load_tokenizer(&vlm_dir)?;
            let mut model = models::paddleocr_vl::PaddleOcrVlModel::load(&vlm_dir, &config)?;
            let image = image::open(&image)?;
            let text = model.generate(
                &image,
                &prompt,
                max_tokens,
                min_pixels,
                max_pixels,
                &config,
                &tokenizer,
                true,
            )?;
            println!("{text}");
            Ok(())
        }
        Commands::Pdf {
            inputs,
            output_dir,
            vlm_dir,
            layout_dir,
            docpost_dir,
        } => {
            let mut models = pipeline::load_models(&vlm_dir, &layout_dir)?;
            let mut renderer = pipeline::pdf::PdfRenderer::new()?;
            for input in &inputs {
                let t = std::time::Instant::now();
                tracing::info!("开始处理 {input:?}");
                let out = pipeline::run_pdf(
                    input,
                    &output_dir,
                    &mut models.layout,
                    &mut models.vl,
                    &models.vl_config,
                    &models.tokenizer,
                    &mut renderer,
                    &docpost_dir,
                )?;
                tracing::info!("完成 {out:?} 用时 {:.1}s", t.elapsed().as_secs_f32());
            }
            Ok(())
        }
        Commands::LayoutTest {
            image,
            layout_dir,
            conf,
        } => {
            let mut model = models::layout_v4::LayoutV4Model::load(&layout_dir)?;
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
