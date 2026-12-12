use std::collections::HashMap;

use std::sync::LazyLock;

use fancy_regex::Regex;

use super::block::Block;

static RE_NUM_LIST_BRACKET: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:[\(（])?(\d+(?:\.\d+)*)[\)）]").unwrap());
static RE_ROMAN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*([IVX]+)(?:[\.．\)\s]|$)").unwrap());
static RE_CHINESE_NUM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:第|[（\(])?([一二三四五六七八九十]{1,2})(?:[章节篇卷部条题讲课回）\)]|(?![a-zA-Z\u4e00-\u9fa5]))").unwrap()
});
static RE_LETTER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*([A-Z])(?:[\.．\)\s])").unwrap());
static RE_NUM_LIST: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(\d+(?:\.\d+)*)(?![）)])(?:[\.]?\s*|(?=[A-Z]))").unwrap());

const SPECIAL_KEYWORDS: &[&str] = &[
    "ABSTRACT", "SUMMARY", "RESUME", "绪论", "引言", "CONTENTS", "REFERENCES", "REFERENCE",
    "参考文献", "APPENDIX", "APPENDICES", "附录", "ACKNOWLEDGMENTS", "INTRODUCTION",
    "BACKGROUNDANDRELATEDWORK", "BACKGROUND", "RELATEDWORK", "THEORETICALMODELS", "DATA",
    "METHOD", "METHODS", "METHODOLOGY", "TOPICANALYSIS", "RESULT", "RESULTS", "DISCUSSION",
    "CONCLUSIONS", "CONCLUSION", "LIMITATIONS", "研究背景", "相关工作", "研究方法", "实验结果",
    "讨论", "结论", "致谢", "目录",
];

fn special_level(content: &str) -> Option<i64> {
    let key: String = content
        .trim()
        .trim_end_matches(['：', ':', ' '])
        .replace(' ', "")
        .to_uppercase();
    if SPECIAL_KEYWORDS.contains(&key.as_str()) {
        Some(1)
    } else {
        None
    }
}

pub fn get_symbol_and_level(content: &str) -> (Option<&'static str>, i64) {
    let txt = content.trim();
    if RE_NUM_LIST_BRACKET.is_match(txt).unwrap_or(false) {
        return (Some("NUM_LIST_BRACKET"), 4);
    }
    if RE_ROMAN.is_match(txt).unwrap_or(false) {
        return (Some("ROMAN"), 1);
    }
    if RE_CHINESE_NUM.is_match(txt).unwrap_or(false) {
        return (Some("CHINESE_NUM"), 1);
    }
    if RE_LETTER.is_match(txt).unwrap_or(false) {
        return (Some("LETTER"), 2);
    }
    if let Ok(Some(m)) = RE_NUM_LIST.find(txt) {
        let num = m.as_str();
        let level = num.matches('.').count() as i64 + 1;
        return (Some("NUM_LIST"), level);
    }
    (None, -1)
}

pub fn get_title_height(block: &Block) -> i64 {
    if block.label == "doc_title" {
        return 0;
    }
    let x1 = block.bbox[0];
    let y1 = block.bbox[1];
    let x2 = block.bbox[2];
    let y2 = block.bbox[3];
    let (h, w) = (y2 - y1, x2 - x1);
    let lines_num = block.content.trim().matches('\n').count() as i64 + 1;
    if h == 0 {
        return 0;
    }
    if (w as f64 / h as f64) >= 1.0 {
        h / lines_num
    } else {
        w / lines_num
    }
}

/// MT19937（numpy RandomState 流兼容）。
pub struct Mt19937 {
    state: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Mt19937 {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            state[i] = 1812433253u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Mt19937 { state, idx: 624 }
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
            let mut v = self.state[(i + 397) % 624] ^ (y >> 1);
            if y & 1 == 1 {
                v ^= 0x9908b0df;
            }
            self.state[i] = v;
        }
        self.idx = 0;
    }

    pub fn genrand_int32(&mut self) -> u32 {
        if self.idx >= 624 {
            self.twist();
        }
        let mut y = self.state[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        y
    }

    pub fn random_sample(&mut self) -> f64 {
        let a = (self.genrand_int32() >> 5) as f64;
        let b = (self.genrand_int32() >> 6) as f64;
        (a * 67108864.0 + b) / 9007199254740992.0
    }

    /// numpy legacy randint(0, n)（掩码拒绝采样）。
    pub fn randint(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let mut mask = (n - 1) as u32;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        loop {
            let v = (self.genrand_int32() & mask) as usize;
            if v < n {
                return v;
            }
        }
    }
}

/// sklearn KMeans 一维复刻（k-means++ 单次运行 + Lloyd）。
fn sklearn_kmeans_1d(values: &[f64], k: usize) -> Vec<f64> {
    let n = values.len();
    let mut rng = Mt19937::new(42);
    let mut centers: Vec<f64> = Vec::with_capacity(k);
    let first = rng.randint(n);
    centers.push(values[first]);
    let mut closest: Vec<f64> = values.iter().map(|&x| (x - centers[0]).powi(2)).collect();
    for _ in 1..k {
        let total: f64 = closest.iter().sum();
        let r = rng.random_sample();
        let mut cumulative = 0.0f64;
        let mut chosen = n - 1;
        for (i, &d) in closest.iter().enumerate() {
            cumulative += d / total;
            if cumulative >= r {
                chosen = i;
                break;
            }
        }
        // searchsorted(cumprod, r, side=left)
        centers.push(values[chosen]);
        for i in 0..n {
            let nd = (values[i] - centers[centers.len() - 1]).powi(2);
            if nd < closest[i] {
                closest[i] = nd;
            }
        }
    }
    // Lloyd 迭代。
    loop {
        let mut labels = vec![0usize; n];
        let mut dist_to_own = vec![0.0f64; n];
        for i in 0..n {
            let mut best = 0usize;
            let mut best_d = f64::INFINITY;
            for (ci, &c) in centers.iter().enumerate() {
                let d = (values[i] - c).abs();
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            labels[i] = best;
            dist_to_own[i] = best_d;
        }
        let mut new_centers = centers.clone();
        let mut counts = vec![0usize; k];
        let mut sums = vec![0.0f64; k];
        for i in 0..n {
            counts[labels[i]] += 1;
            sums[labels[i]] += values[i];
        }
        for c in 0..k {
            if counts[c] > 0 {
                new_centers[c] = sums[c] / counts[c] as f64;
            }
        }
        // 空簇：重定位到距所属中心最远的样本。
        let mut farthest = 0usize;
        for i in 0..n {
            if dist_to_own[i] > dist_to_own[farthest] {
                farthest = i;
            }
        }
        for c in 0..k {
            if counts[c] == 0 {
                new_centers[c] = values[farthest];
            }
        }
        let shift: f64 = new_centers
            .iter()
            .zip(centers.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        centers = new_centers;
        if shift <= 1e-4 {
            break;
        }
    }
    centers
}

pub fn cluster_global_heights(heights: &[i64]) -> HashMap<i64, i64> {
    let mut uniq: Vec<i64> = heights.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    if uniq.is_empty() {
        return HashMap::new();
    }
    let k = 4usize.min(uniq.len());
    let values: Vec<f64> = heights.iter().map(|&h| h as f64).collect();
    let centers = sklearn_kmeans_1d(&values, k);
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| centers[b].partial_cmp(&centers[a]).unwrap());
    let mut old2new: HashMap<usize, i64> = HashMap::new();
    for (new_idx, &old) in order.iter().enumerate() {
        old2new.insert(old, new_idx as i64 + 1);
    }
    let mut mapping = HashMap::new();
    for &h in &uniq {
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for (ci, &c) in centers.iter().enumerate() {
            let d = ((h as f64) - c).abs();
            if d < best_d {
                best_d = d;
                best = ci;
            }
        }
        mapping.insert(h, old2new[&best]);
    }
    mapping
}

struct Entry {
    block_idx: (usize, usize),
    content: String,
    height: i64,
    symbol: Option<&'static str>,
    level: i64,
}

fn compute_levels(entries: &mut [Entry]) {
    let mut title_symbol_level: Vec<(Option<&'static str>, i64)> = Vec::with_capacity(entries.len());
    for e in entries.iter_mut() {
        let (symbol, level) = get_symbol_and_level(&e.content);
        e.symbol = symbol;
        e.level = level;
        title_symbol_level.push((symbol, level));
    }
    let heights: Vec<i64> = entries.iter().map(|e| e.height).collect();
    let cluster_map = cluster_global_heights(&heights);
    // global_seq
    let mut seq: HashMap<Option<&'static str>, i64> = HashMap::new();
    let mut counter: i64 = 1;
    for &(symbol, level) in &title_symbol_level {
        if level > 0 && !seq.contains_key(&symbol) {
            seq.insert(symbol, counter);
            counter += 1;
        }
    }
    let mut first_num_level: i64 = 0;
    for (idx, e) in entries.iter_mut().enumerate() {
        if e.level == 0 {
            continue;
        }
        let (symbol, level) = title_symbol_level[idx];
        enum Bucket {
            Semantic,
            Special(i64),
            Cluster,
        }
        let bucket = if level > 0 {
            Bucket::Semantic
        } else if let Some(l) = special_level(&e.content) {
            Bucket::Special(l)
        } else {
            Bucket::Cluster
        };
        let cluster_level = cluster_map[&e.height];
        let final_level = match bucket {
            Bucket::Semantic => {
                let semantic_level = level;
                let relative_order_level = if symbol == Some("NUM_LIST") {
                    if first_num_level != 0 {
                        seq.get(&symbol).copied().unwrap_or(0) + (level - first_num_level)
                    } else {
                        first_num_level = level;
                        seq.get(&symbol).copied().unwrap_or(0)
                    }
                } else {
                    seq.get(&symbol).copied().unwrap_or(0)
                };
                let votes = [semantic_level, relative_order_level, cluster_level];
                let mut best = votes[0];
                let mut best_count = 1;
                for a in 0..3 {
                    let cnt = votes.iter().filter(|&&v| v == votes[a]).count();
                    if cnt > best_count {
                        best_count = cnt;
                        best = votes[a];
                    }
                }
                if best_count > 1 {
                    best
                } else {
                    relative_order_level
                }
            }
            Bucket::Special(l) => l,
            Bucket::Cluster => cluster_level,
        };
        e.level = final_level;
    }
}

pub fn assign_levels_to_parsing_res(blocks_by_page: &mut [Vec<Block>]) {
    let mut flat: Vec<(usize, usize)> = Vec::new();
    for (pi, page) in blocks_by_page.iter_mut().enumerate() {
        for (bi, block) in page.iter_mut().enumerate() {
            block.page_index = Some(pi);
            flat.push((pi, bi));
        }
    }
    let mut entries: Vec<Entry> = Vec::new();
    let mut entry_blocks: Vec<(usize, usize)> = Vec::new();
    for &(pi, bi) in &flat {
        let block = &blocks_by_page[pi][bi];
        if block.label == "paragraph_title" {
            entries.push(Entry {
                block_idx: (pi, bi),
                content: block.content.clone(),
                height: get_title_height(block),
                symbol: None,
                level: -1,
            });
            entry_blocks.push((pi, bi));
        }
    }
    compute_levels(&mut entries);
    for (e, &(pi, bi)) in entries.iter().zip(entry_blocks.iter()) {
        let _ = e.block_idx;
        blocks_by_page[pi][bi].title_level = Some(e.level);
    }
}
