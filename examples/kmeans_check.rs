use dockit_ocr::pipeline::docpost::title_level::cluster_global_heights;

fn main() {
    let heights: Vec<i64> = std::env::args()
        .skip(1)
        .map(|a| a.parse::<i64>().unwrap())
        .collect();
    let m = cluster_global_heights(&heights);
    let mut keys: Vec<i64> = m.keys().copied().collect();
    keys.sort();
    for k in keys {
        println!("{k} {}", m[&k]);
    }
}
