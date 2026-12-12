use std::sync::LazyLock;

use fancy_regex::Regex;

pub const TEXT_LABELS: &[&str] = &[
    "text",
    "abstract",
    "reference_content",
    "vertical_text",
    "content",
    "algorithm",
    "code",
    "code_txt",
];

pub const SKIP_LABELS: &[&str] = &[
    "header",
    "header_image",
    "footer",
    "footer_image",
    "number",
    "footnote",
    "aside_text",
    "vision_footnote",
    "formula_number",
];

pub fn is_text(label: &str) -> bool {
    TEXT_LABELS.contains(&label)
}

pub fn is_skip(label: &str) -> bool {
    SKIP_LABELS.contains(&label)
}

static RE_END: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r##"[。！？.!?][”’"'）)\]]*\s*$"##).unwrap());
static RE_LIST: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(?:[•●▪■◆※]|\(?\d+[.)、]\s+|[（(][一二三四五六七八九十\d]+[）)]|[一二三四五六七八九十]+[、．])")
        .unwrap()
});
static RE_SPEAKER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:DR\.|MR\.|MS\.|MRS\.|CHAIRMAN|CHAIRWOMAN)\s+[A-Z][A-Z .\-]{1,35}:").unwrap()
});
static RE_BLANK_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n\s*\n+").unwrap());
static RE_HYPHEN_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-zA-Z]-$").unwrap());
static RE_LOWER_START: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z]").unwrap());
static RE_CJK_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\u{4e00}-\u{9fff}]$").unwrap());
static RE_CJK_PUNCT_START: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\u{4e00}-\u{9fff}，。；：！？]").unwrap());

pub fn end_re() -> &'static Regex {
    &RE_END
}
pub fn list_re() -> &'static Regex {
    &RE_LIST
}
pub fn speaker_re() -> &'static Regex {
    &RE_SPEAKER
}

pub fn end_search(s: &str) -> bool {
    RE_END.is_match(s).unwrap_or(false)
}
pub fn list_match(s: &str) -> bool {
    RE_LIST.is_match(s).unwrap_or(false)
}
pub fn speaker_search(s: &str) -> bool {
    RE_SPEAKER.is_match(s).unwrap_or(false)
}

pub fn squash(s: &str) -> String {
    RE_BLANK_RUN.replace_all(s, "\n").into_owned()
}

pub fn join(x: &str, y: &str) -> String {
    let x2 = x.trim_end();
    let y2 = y.trim_start();
    if RE_HYPHEN_END.is_match(x2).unwrap_or(false) && RE_LOWER_START.is_match(y2).unwrap_or(false) {
        let mut out = x2[..x2.len() - 1].to_string();
        out.push_str(y2);
        return out;
    }
    let sep = if RE_CJK_END.is_match(x2).unwrap_or(false)
        || RE_CJK_PUNCT_START.is_match(y2).unwrap_or(false)
    {
        ""
    } else {
        " "
    };
    format!("{x2}{sep}{y2}")
}
