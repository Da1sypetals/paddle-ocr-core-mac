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

/// sklearn KMeans(n_clusters=k, random_state=42, n_init="auto") 一维复刻：
/// k-means++ 初始化（首中心为均匀分布的 choice，后续每步抽 2+int(ln(k))
/// 个候选并贪心选势最小者）+ Lloyd 迭代（含严格收敛判定与空簇重定位），
/// 随机数流与 numpy RandomState(42) 一致。
fn sklearn_kmeans_1d(values: &[f64], k: usize) -> Vec<f64> {
    let n = values.len();
    let mut rng = Mt19937::new(42);
    // 首中心：RandomState.choice(n, p=均匀) 即 cdf 的 searchsorted(side='right')。
    let p = 1.0 / n as f64;
    let mut cdf = vec![0.0f64; n];
    let mut acc = 0.0f64;
    for i in 0..n {
        acc += p;
        cdf[i] = acc;
    }
    let last = cdf[n - 1];
    for v in cdf.iter_mut() {
        *v /= last;
    }
    let u = rng.random_sample();
    let first = cdf.iter().filter(|&&c| c <= u).count().min(n - 1);
    let mut centers: Vec<f64> = vec![values[first]];
    let mut closest: Vec<f64> = values.iter().map(|&x| (x - centers[0]).powi(2)).collect();
    let n_trials = 2 + (k as f64).ln() as usize;
    // sklearn 的 k-means++ 以 CHUNK_SIZE=256 分块汇总势并抽取候选。
    const CHUNK: usize = 256;
    for _ in 1..k {
        let mut chunk_cum: Vec<f64> = Vec::new();
        let mut run = 0.0f64;
        for chunk in closest.chunks(CHUNK) {
            run += chunk.iter().sum::<f64>();
            chunk_cum.push(run);
        }
        let total = *chunk_cum.last().unwrap_or(&0.0);
        let mut best_cand = 0usize;
        let mut best_pot = f64::INFINITY;
        for _ in 0..n_trials {
            let rp = rng.random_sample() * total;
            // 首个累积势达到 rp 的分块（二分查找，累积值 < rp 时右移）。
            let mut lo = 0usize;
            let mut hi = chunk_cum.len() - 1;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if chunk_cum[mid] < rp {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let chunk_idx = lo;
            let rp_local = rp
                - if chunk_idx > 0 {
                    chunk_cum[chunk_idx - 1]
                } else {
                    0.0
                };
            let start = chunk_idx * CHUNK;
            let end = (start + CHUNK).min(n);
            let mut cand = start;
            let mut cum = 0.0f64;
            for i in start..end {
                if closest[i] > 0.0 {
                    cand = i;
                    cum += closest[i];
                    if cum >= rp_local {
                        break;
                    }
                }
            }
            let cv = values[cand];
            let pot: f64 = (0..n)
                .map(|i| closest[i].min((values[i] - cv).powi(2)))
                .sum();
            if pot < best_pot {
                best_pot = pot;
                best_cand = cand;
            }
        }
        centers.push(values[best_cand]);
        let c_new = *centers.last().unwrap();
        for i in 0..n {
            let nd = (values[i] - c_new).powi(2);
            if nd < closest[i] {
                closest[i] = nd;
            }
        }
    }
    // Lloyd 迭代：与 sklearn _kmeans_single_lloyd 的收敛与空簇处理一致。
    let mean = values.iter().sum::<f64>() / n as f64;
    let var = values
        .iter()
        .map(|&x| (x - mean).powi(2))
        .sum::<f64>()
        / n as f64;
    let tol = var * 1e-4;
    let mut labels_old = vec![-1i32; n];
    for _ in 0..300 {
        let mut labels = vec![0i32; n];
        for i in 0..n {
            let x = values[i];
            let mut best = 0usize;
            let mut best_d = f64::INFINITY;
            for (ci, &c) in centers.iter().enumerate() {
                // sklearn 稠密路径以 ||c||^2 - 2*x*c 形式计算平方距离参与比较。
                let d = c * c - 2.0 * x * c;
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            labels[i] = best as i32;
        }
        let mut sums = vec![0.0f64; k];
        let mut counts = vec![0i64; k];
        for i in 0..n {
            sums[labels[i] as usize] += values[i];
            counts[labels[i] as usize] += 1;
        }
        // 空簇重定位：把距所属旧中心最远的样本逐个移入空簇。
        let empty: Vec<usize> = (0..k).filter(|&c| counts[c] == 0).collect();
        if !empty.is_empty() {
            let dists_old: Vec<f64> = (0..n)
                .map(|i| (values[i] - centers[labels[i] as usize]).powi(2))
                .collect();
            if dists_old.iter().cloned().fold(0.0f64, f64::max) > 0.0 {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| {
                    dists_old[b]
                        .partial_cmp(&dists_old[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for (idx_pos, &c) in empty.iter().enumerate() {
                    let far = order[idx_pos];
                    let old = labels[far] as usize;
                    sums[old] -= values[far];
                    sums[c] = values[far];
                    counts[old] -= 1;
                    counts[c] = 1;
                }
            }
        }
        // 权重为 0 的簇取权重最大簇的就地中心值（顺序与 sklearn 一致）。
        let mut argmax_w = 0usize;
        for c in 1..k {
            if counts[c] > counts[argmax_w] {
                argmax_w = c;
            }
        }
        let mut new_centers = sums;
        for c in 0..k {
            if counts[c] > 0 {
                new_centers[c] /= counts[c] as f64;
            } else {
                new_centers[c] = new_centers[argmax_w];
            }
        }
        let strict = labels == labels_old;
        let shift_tot: f64 = new_centers
            .iter()
            .zip(centers.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        centers = new_centers;
        if strict || shift_tot <= tol {
            break;
        }
        labels_old = labels;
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
