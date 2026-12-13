use std::collections::HashMap;

use image::DynamicImage;

#[derive(Debug, Clone)]
pub struct FinalBlock {
    pub label: String,
    pub bbox: [i32; 4],
    pub content: String,
    pub image_path: Option<String>,
    pub image: Option<DynamicImage>,
    pub title_level: Option<i32>,
    pub group_id: Option<usize>,
    pub global_block_id: usize,
    pub global_group_id: usize,
}

pub const MARKDOWN_IGNORE_LABELS: &[&str] = &[
    "number",
    "footnote",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "aside_text",
];

fn collapse_soft_newlines(s: &str) -> String {
    s.replace("-\n", "").replace('\n', " ")
}

fn title_regex() -> regex::Regex {
    // compile_title_pattern 的等价正则。
    let numbering = concat!(
        r"(?:[1-9][0-9]*(?:\.[1-9][0-9]*)*[\.、]?|",
        r"[\(\（](?:[1-9][0-9]*|[一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾]+)[\)\）]|",
        r"[一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾]+[\.、]?|",
        r"(?:I|II|III|IV|V|VI|VII|VIII|IX|X)(?:\.|\s))"
    );
    regex::Regex::new(&format!(r"^\s*({numbering})(\s*)(.*)$")).unwrap()
}

fn format_title(block: &FinalBlock) -> String {
    let mut title = block.content.clone();
    let re = title_regex();
    if let Some(caps) = re.captures(&title) {
        let numbering = caps[1].trim().to_string();
        let rest = caps[3].trim_start().to_string();
        title = format!("{numbering} {rest}");
    }
    while title.ends_with('.') {
        title.pop();
    }
    let level = if title.contains('.') {
        title.matches('.').count() + 1
    } else {
        1
    };
    collapse_soft_newlines(&format!("#{} {title}", "#".repeat(level)))
}

fn format_para_title(block: &FinalBlock) -> String {
    match block.title_level {
        None => format_title(block),
        Some(level) => {
            let level = level.max(0) as usize;
            // 官方 format_para_title 为 f"#{'#' * level}"：title_level=0 对应一级标题。
            collapse_soft_newlines(&format!("{} {}", "#".repeat(level + 1), block.content))
        }
    }
}

fn format_centered(content: &str) -> String {
    format!(
        "<div style=\"text-align: center;\">{}</div>\n",
        collapse_soft_newlines(content)
    )
}

fn format_text_centered(block: &FinalBlock) -> String {
    format_centered(&block.content)
}

fn format_image_scaled(block: &FinalBlock, page_width: i32) -> String {
    let Some(path) = &block.image_path else {
        return String::new();
    };
    if block.image.is_none() {
        // Python: block.image 为 None 时返回 ""；path 存在但 img 为 None 只出现在
        // basic restructure 的 _get_img_obj 中（我们的管线直接携带 img，不走此分支）。
        return String::new();
    }
    let image_width = block.bbox[2] - block.bbox[0];
    let scale = (image_width as f64 / page_width as f64 * 100.0) as i32;
    let tag = format!(
        "<img src=\"{}\" alt=\"Image\" width=\"{scale}%\" />",
        collapse_soft_newlines(path)
    );
    format_centered(&tag)
}

fn format_table_center(block: &FinalBlock) -> String {
    let mut s = block.content.clone();
    s = s.replace("<table>", "<table border=1 style='margin: auto; word-wrap: break-word;'>");
    s = s.replace("<th>", "<th style='text-align: center; word-wrap: break-word;'>");
    s = s.replace("<td>", "<td style='text-align: center; word-wrap: break-word;'>");
    format!("\n{s}")
}

fn normalize_newlines(block: &FinalBlock) -> String {
    block.content.replace("\n\n", "\n").replace('\n', "\n\n")
}

fn format_first_line(
    block: &FinalBlock,
    templates: &[&str],
    splitter: &str,
    format_func: &dyn Fn(&str) -> String,
) -> String {
    let mut lines: Vec<String> = block.content.split(splitter).map(|s| s.to_string()).collect();
    for idx in 0..lines.len() {
        let line = lines[idx].clone();
        if line.trim().is_empty() {
            continue;
        }
        if templates.contains(&line.to_lowercase().as_str()) {
            lines[idx] = format_func(&line);
        }
        break;
    }
    lines.join(splitter)
}

/// 构建 label → handler 映射（pretty=True、use_chart/seal/ocr 均为 false 的配置）。
fn handle_block(
    block: &FinalBlock,
    page_width: i32,
    ignore: &[&str],
) -> Option<String> {
    if ignore.contains(&block.label.as_str()) {
        return None;
    }
    let out = match block.label.as_str() {
        "paragraph_title" => format_para_title(block),
        "abstract_title" | "reference_title" | "content_title" => format_title(block),
        "doc_title" => collapse_soft_newlines(&format!("# {}", block.content)),
        "table_title" | "figure_title" | "chart_title" => format_text_centered(block),
        "vision_footnote" | "text" | "ocr" | "vertical_text" | "reference_content" => {
            normalize_newlines(block)
        }
        "abstract" => format_first_line(block, &["摘要", "abstract"], " ", &|l: &str| {
            format!("## {l}\n")
        }),
        "content" => block
            .content
            .replace("-\n", "  \n")
            .replace('\n', "  \n"),
        "image" | "chart" | "seal" => format_image_scaled(block, page_width),
        "formula" | "display_formula" | "inline_formula" => block.content.clone(),
        "table" => format_table_center(block),
        "reference" => format_first_line(
            block,
            &["参考文献", "references"],
            "\n",
            &|l: &str| format!("## {l}"),
        ),
        "algorithm" => block.content.trim_matches('\n').to_string(),
        "spotting" => block.content.clone(),
        _ => return None,
    };
    Some(out)
}

/// MarkdownConverter.convert 的等价逻辑（show_formula_number=False）。
pub fn blocks_to_markdown(
    blocks: &[FinalBlock],
    page_width: i32,
) -> (String, Vec<(String, DynamicImage)>) {
    let mut content = String::new();
    let mut images: Vec<(String, DynamicImage)> = Vec::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    for block in blocks {
        if let (Some(path), Some(img)) = (&block.image_path, &block.image) {
            if let Some(&i) = seen.get(path.as_str()) {
                images[i].1 = img.clone();
            } else {
                seen.insert(path.clone(), images.len());
                images.push((path.clone(), img.clone()));
            }
        }
        if let Some(formatted) = handle_block(block, page_width, MARKDOWN_IGNORE_LABELS) {
            if content.is_empty() {
                content.push_str(&formatted);
            } else {
                content.push_str("\n\n");
                content.push_str(&formatted);
            }
        }
    }
    (content, images)
}
