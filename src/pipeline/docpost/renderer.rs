use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::Value;

use super::text_features::{dblocks, dcontent, dlabel, dbbox};
use super::textutil::py_round;

static RE_TITLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*((?:[1-9][0-9]*(?:\.[1-9][0-9]*)*[\.、]?|[\(（](?:[1-9][0-9]*|[一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾]+)[\)）]|[一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾]+[、\.]?|(?:I|II|III|IV|V|VI|VII|VIII|IX|X)(?:\.|\s)))(\s*)(.*)$")
        .unwrap()
});

fn collapse_soft(s: &str) -> String {
    s.replace("-\n", "").replace('\n', " ")
}

fn normalize_newlines(content: &str) -> String {
    content.replace("\n\n", "\n").replace('\n', "\n\n")
}

fn format_title(content: &str) -> String {
    let mut title = content.to_string();
    if let Ok(Some(caps)) = RE_TITLE.captures(content) {
        let numbering = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let rest = caps.get(3).map(|m| m.as_str()).unwrap_or("").trim_start();
        title = format!("{numbering} {rest}");
    }
    let title = title.trim_end_matches('.');
    let level = if title.contains('.') {
        title.matches('.').count() + 1
    } else {
        1
    };
    collapse_soft(&format!("{}{} {}", "#", "#".repeat(level), title))
}

fn format_para_title(content: &str, title_level: Option<i64>) -> String {
    match title_level {
        None => format_title(content),
        Some(level) => collapse_soft(&format!("{}{} {}", "#", "#".repeat(level.max(0) as usize), content)),
    }
}

fn format_first_line(content: &str, templates: &[&str], make: &str, splitter: &str) -> String {
    let mut lines: Vec<String> = content.split(splitter).map(|s| s.to_string()).collect();
    for idx in 0..lines.len() {
        let line = lines[idx].clone();
        if line.trim().is_empty() {
            continue;
        }
        if templates.contains(&line.to_lowercase().as_str()) {
            lines[idx] = make.replace("{l}", &line);
        }
        break;
    }
    lines.join(splitter)
}

fn format_image_plain(image_path: Option<&str>, content: &str, show_ocr: bool) -> String {
    match image_path {
        Some(path) => {
            let mut out = format!("![]({})", collapse_soft(path));
            if show_ocr {
                out.push_str(&format!("\n\n{content}\n\n"));
            }
            out
        }
        None => String::new(),
    }
}

fn simplify_table(content: &str) -> String {
    let code = format!("\n{content}");
    format!(
        "\n{}",
        code.replace("<html>", "")
            .replace("</html>", "")
            .replace("<body>", "")
            .replace("</body>", "")
    )
}

pub fn render(final_pages: &[Value]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (pi, page) in final_pages.iter().enumerate() {
        let ms = page.get("model_settings").cloned().unwrap_or_else(|| Value::Object(Default::default()));
        let get_bool = |k: &str| ms.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
        let use_ocr = get_bool("use_ocr_for_image_block");
        let use_seal = get_bool("use_seal_recognition");
        let use_chart = get_bool("use_chart_recognition");
        let use_layout = get_bool("use_layout_detection");
        let ignore: Vec<String> = ms
            .get("markdown_ignore_labels")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        let pw = page.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ph = page.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let mut markdown = String::new();
        for b in dblocks(page) {
            let label = dlabel(b).to_string();
            if ignore.contains(&label) {
                continue;
            }
            let content = dcontent(b).to_string();
            let bbox = dbbox(b);
            // _get_img_obj
            let existing_image = b.get("image").filter(|v| match v {
                Value::Object(o) => !o.is_empty(),
                Value::Null => false,
                _ => true,
            });
            let mut image_path: Option<String> = None;
            if let Some(img) = existing_image {
                if let Some(p) = img.get("path").and_then(|v| v.as_str()) {
                    image_path = Some(p.to_string());
                }
            } else if matches!(label.as_str(), "image" | "seal")
                || (label == "chart" && !use_chart)
            {
                image_path = Some(format!(
                    "imgs/img_in_{}_{}_{}_{}_{}.jpg",
                    label, bbox[0] as i32, bbox[1] as i32, bbox[2] as i32, bbox[3] as i32
                ));
            }
            if let Some(_p) = &image_path {
                let scales = [pw, ph, pw, ph];
                let bx: Vec<i64> = bbox
                    .iter()
                    .zip(scales.iter())
                    .map(|(v, s)| py_round(v / s * 1000.0).clamp(0.0, 1000.0) as i64)
                    .collect();
                image_path = Some(format!(
                    "page{}_{}_{}_{}_{}.jpg",
                    pi + 1,
                    bx[0], bx[1], bx[2], bx[3]
                ));
            }
            let out: Option<String> = match label.as_str() {
                "paragraph_title" => {
                    let tl = b
                        .get("title_level")
                        .filter(|v| !v.is_null())
                        .and_then(|v| v.as_i64());
                    Some(format_para_title(&content, tl))
                }
                "abstract_title" | "reference_title" | "content_title" => {
                    Some(format_title(&content))
                }
                "doc_title" => Some(collapse_soft(&format!("# {content}"))),
                "table_title" | "figure_title" | "chart_title" => Some(content.clone()),
                "vision_footnote" | "text" | "ocr" | "vertical_text" | "reference_content" => {
                    Some(normalize_newlines(&content))
                }
                "abstract" => Some(format_first_line(
                    &content,
                    &["摘要", "abstract"],
                    "## {l}\n",
                    " ",
                )),
                "content" => Some(content.replace("-\n", "  \n").replace('\n', "  \n")),
                "image" => Some(format_image_plain(image_path.as_deref(), &content, use_ocr)),
                "chart" => Some(format_image_plain(image_path.as_deref(), &content, use_ocr)),
                "formula" | "display_formula" | "inline_formula" => Some(content.clone()),
                "table" => Some(simplify_table(&content)),
                "reference" => Some(format_first_line(
                    &content,
                    &["参考文献", "references"],
                    "## {l}",
                    "\n",
                )),
                "algorithm" => Some(content.trim_matches('\n').to_string()),
                "seal" => {
                    if use_layout {
                        Some(format_image_plain(image_path.as_deref(), &content, use_seal))
                    } else {
                        Some(content.clone())
                    }
                }
                "spotting" | "number" | "footnote" | "header" | "footer" | "aside_text" => {
                    Some(content.clone())
                }
                "header_image" | "footer_image" => {
                    Some(format_image_plain(image_path.as_deref(), &content, false))
                }
                _ => None,
            };
            let Some(out) = out else { continue };
            if markdown.is_empty() {
                markdown.push_str(&out);
            } else {
                markdown.push_str("\n\n");
                markdown.push_str(&out);
            }
        }
        parts.push(markdown);
    }
    format!("{}\n", parts.join("\n\n"))
}
