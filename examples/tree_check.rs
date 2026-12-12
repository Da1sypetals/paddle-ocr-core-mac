use std::path::Path;

use dockit_ocr::pipeline::docpost::trees::load_portable_package;

fn main() {
    let dir = std::env::args().nth(1).expect("package dir");
    let pkg_path = Path::new(&dir).join("fold-0.safetensors");
    let pkg_path = [
        "fold-0.safetensors",
        "span-fold-0.safetensors",
        "parent-fold-0.safetensors",
        "graph-fold-0.safetensors",
    ]
    .iter()
    .map(|f| Path::new(&dir).join(f))
    .find(|p| p.exists())
    .unwrap_or(pkg_path);
    let pkg = load_portable_package(&pkg_path).expect("load package");
    for name in ["binary", "depth", "pair", "span", "parent", "relation", "model"] {
        let Some(clf) = pkg.models.get(name) else {
            continue;
        };
        let nf = clf.n_features;
        let mut rows: Vec<Vec<f64>> = Vec::new();
        for r in 0..3 {
            let mut row = vec![0.0; nf];
            for (i, v) in row.iter_mut().enumerate() {
                *v = ((i * 37 + r * 101) % 1000) as f64 / 250.0 - 2.0;
            }
            if r == 1 && nf > 10 {
                row[3] = f64::NAN;
                row[7] = 0.0;
            }
            if r == 2 && nf > 5 {
                row[5] = f64::INFINITY;
            }
            rows.push(row);
        }
        let out = clf.predict_proba(&rows);
        println!("== {name} kind={} classes={:?}", clf.kind, clf.classes);
        for row in &out {
            println!(
                "{}",
                row.iter()
                    .map(|v| format!("{v:.12}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    }
}
