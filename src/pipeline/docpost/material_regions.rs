use std::sync::LazyLock;

use fancy_regex::Regex;

use super::regions_text;
use super::Ctx;

static RE_SECTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:[仪儀]器[与與和及]?[试試][剂劑药藥]|[仪儀]器[设設][备備]|[仪儀]器和[药藥]品)")
        .unwrap()
});
static RE_SUB: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*[12一二][.、．]?\s*([仪儀]器|[试試][剂劑药藥]|[药藥]品)").unwrap()
});
static RE_UNIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d+\s*(?:台|支|套|个|個|块|根|只|把|张|瓶|本)").unwrap());
static RE_PURITY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:分析|化学|色谱|优级|光谱|化學|色譜|優級)[纯純]").unwrap());

pub fn section_re() -> &'static Regex {
    &RE_SECTION
}
pub fn sub_re() -> &'static Regex {
    &RE_SUB
}
pub fn unit_re() -> &'static Regex {
    &RE_UNIT
}
pub fn purity_re() -> &'static Regex {
    &RE_PURITY
}

pub fn plain(ctx: &Ctx, s: &str) -> String {
    regions_text::plain(ctx, s)
}
