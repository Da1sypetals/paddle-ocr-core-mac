use serde_json::Value;

use super::material_regions;
use super::regions_text;
use super::text_features::{dblocks, dcontent, dlabel};
use super::text_graph::is_text;
use super::textutil::py_trim;
use super::Ctx;

pub fn apply(ctx: &Ctx, pre: &mut [Value], final_pages: &mut [Value]) -> Vec<Value> {
    let mut active = false;
    let mut current: Vec<(usize, usize)> = Vec::new();
    let mut regions: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut startpage: i64 = -1;
    macro_rules! flush {
        () => {
            if current.len() > 1 {
                let ss: String = current
                    .iter()
                    .map(|&(p, b)| material_regions::plain(ctx, dcontent(&dblocks(&pre[p])[b])))
                    .collect::<Vec<_>>()
                    .join(" ");
                let hits = material_regions::unit_re()
                    .find_iter(&ss)
                    .filter_map(|m| m.ok())
                    .count()
                    + material_regions::purity_re()
                        .find_iter(&ss)
                        .filter_map(|m| m.ok())
                        .count();
                if hits >= 3 {
                    regions.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            } else {
                current.clear();
            }
        };
    }
    for pi in 0..pre.len() {
        for bi in 0..dblocks(&pre[pi]).len() {
            let (s, lab) = {
                let b = &dblocks(&pre[pi])[bi];
                (py_trim(dcontent(b)).to_string(), dlabel(b).to_string())
            };
            if s.is_empty() || matches!(lab.as_str(), "header" | "footer" | "number" | "footnote") {
                continue;
            }
            if s.chars().count() < 90
                && material_regions::section_re().is_match(&s).unwrap_or(false)
            {
                flush!();
                active = true;
                startpage = pi as i64;
                continue;
            }
            if active
                && s.chars().count() < 45
                && material_regions::sub_re().is_match(&s).unwrap_or(false)
            {
                flush!();
                startpage = pi as i64;
                continue;
            }
            if matches!(lab.as_str(), "paragraph_title" | "doc_title") {
                flush!();
                active = false;
                continue;
            }
            if !active {
                continue;
            }
            if (pi as i64 - startpage) > 2 {
                flush!();
                active = false;
                continue;
            }
            if (is_text(&lab) || lab == "table")
                && material_regions::plain(ctx, &s).chars().count() < 1800
            {
                current.push((pi, bi));
            } else {
                flush!();
                active = false;
            }
        }
    }
    flush!();
    regions_text::collapse(ctx, pre, final_pages, regions, "structured_inventory")
}
