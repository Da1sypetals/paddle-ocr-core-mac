use std::sync::LazyLock;

use fancy_regex::Regex;

static RE_ENV: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\\begin\{(align\*?|equation\*?|gather\*?)\}(.*?)\\end\{\1\}").unwrap()
});
static RE_AMP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?<!\\)&").unwrap());

pub fn apply(text: &str) -> (String, usize) {
    let mut out = String::new();
    let mut count = 0usize;
    let mut last = 0usize;
    for caps in RE_ENV.captures_iter(text).filter_map(|c| c.ok()) {
        let m = caps.get(0).unwrap();
        let body = caps.get(2).map(|g| g.as_str()).unwrap_or("");
        let whole = m.as_str();
        let new_body = if body.contains("\\\\") {
            whole.to_string()
        } else {
            RE_AMP.replace_all(body, "").trim().to_string()
        };
        if new_body != whole {
            count += 1;
        }
        out.push_str(&text[last..m.start()]);
        out.push_str(&new_body);
        last = m.end();
    }
    out.push_str(&text[last..]);
    (out, count)
}
