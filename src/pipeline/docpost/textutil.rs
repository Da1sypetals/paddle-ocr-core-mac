use unicode_normalization::UnicodeNormalization;

/// Python `str.isspace()` 字符集。
pub fn py_isspace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{1f}')
}

pub fn py_trim(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

pub fn py_trim_start(s: &str) -> &str {
    s.trim_start_matches(py_isspace)
}

pub fn py_trim_end(s: &str) -> &str {
    s.trim_end_matches(py_isspace)
}

pub fn py_split_whitespace(s: &str) -> Vec<&str> {
    s.split_whitespace().collect()
}

pub fn py_is_all_space(s: &str) -> bool {
    s.chars().all(py_isspace)
}

pub fn nfkc(s: &str) -> String {
    s.nfkc().collect()
}

/// Python `statistics.median`（空列表返回 default）。
pub fn median_or(values: &[f64], default: f64) -> f64 {
    if values.is_empty() {
        return default;
    }
    median_sorted(values)
}

pub fn median_sorted(values: &[f64]) -> f64 {
    let mut v: Vec<f64> = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Python `round(x, 1)`（十进制半偶舍入近似）。
pub fn py_round1(x: f64) -> f64 {
    (x * 10.0).round_ties_even() / 10.0
}

/// Python `round(x)` 到整数（半偶）。
pub fn py_round(x: f64) -> f64 {
    x.round_ties_even()
}

/// numpy pairwise 求和（heading_fast.pairwise_sums 文档化的算法），正值输入。
pub fn pairwise_sum(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    pairwise_sum_range(values, 0, values.len())
}

fn pairwise_sum_range(a: &[f64], off: usize, cnt: usize) -> f64 {
    if cnt < 8 {
        let mut acc = 0.0f64;
        for i in 0..cnt {
            acc += a[off + i];
        }
        acc
    } else if cnt <= 128 {
        let nb = cnt / 8;
        let mut r = [0.0f64; 8];
        for lane in 0..8 {
            let mut acc = 0.0f64;
            for blk in 0..nb {
                acc += a[off + 8 * blk + lane];
            }
            r[lane] = acc;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for i in 0..(cnt - 8 * nb) {
            res += a[off + 8 * nb + i];
        }
        res
    } else {
        let mut n2 = cnt / 2;
        n2 -= n2 % 8;
        pairwise_sum_range(a, off, n2) + pairwise_sum_range(a, off + n2, cnt - n2)
    }
}

pub fn pairwise_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    pairwise_sum(values) / values.len() as f64
}
