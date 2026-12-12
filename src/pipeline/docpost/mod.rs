pub mod annotators;
pub mod basic;
pub mod caption_streams;
pub mod catalogue_regions;
pub mod charcount;
pub mod clean_repetition;
pub mod code_recovery;
pub mod code_regions;
pub mod bilingual_titles;
pub mod cover_report_titles;
pub mod edge_gate;
pub mod enumeration_features;
pub mod extras;
pub mod figure_noise;
pub mod formula_numbers_after;
pub mod formula_repair;
pub mod formula_wrappers;
pub mod graphic_component_apply;
pub mod graphic_components;
pub mod marginal_figures;
pub mod marginal_text;
pub mod markup_repair;
pub mod option_split;
pub mod renderer;
pub mod figure_flow;
pub mod geometric_links;
pub mod graph_pipeline;
pub mod inventory_text;
pub mod isolated_notes;
pub mod label_recovery;
pub mod layout_text;
pub mod line_breaks;
pub mod material_regions;
pub mod metadata_refs;
pub mod navigation_fast;
pub mod paragraph_guard;
pub mod paragraph_identity;
pub mod paragraph_lines;
pub mod paragraph_pair_features;
pub mod paragraph_runtime_features;
pub mod paragraph_runtime_gate;
pub mod panel_layout;
pub mod quote_paths;
pub mod quoted_regions;
pub mod regions_text;
pub mod running_text;
pub mod semantic_regions;
pub mod source_paragraphs;
pub mod structural_text;
pub mod tail_regions;
pub mod text_features;
pub mod text_graph;
pub mod text_stage;
pub mod transcript_lines;
pub mod column_alignment;
pub mod course_tables;
pub mod block;
pub mod fast_html;
pub mod features;
pub mod grammar;
pub mod heading_features;
pub mod heading_joint;
pub mod heading_ml;
pub mod heading_ml_features;
pub mod heading_span;
pub mod layout_context;
pub mod hierarchical_sections;
pub mod math_boundaries;
pub mod merge_table;
pub mod narrative;
pub mod numeric_grid_recovery;
pub mod postprocess;
pub mod record_panels;
pub mod recover_headings;
pub mod structural_links;
pub mod table_features_v2;
pub mod table_graph;
pub mod table_identity;
pub mod table_row_repair;
pub mod table_text_columns;
pub mod tables_stage;
pub mod text_table_recovery;
pub mod textutil;
pub mod title_level;
pub mod toc_anchors;
pub mod trees;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::Result;
use serde_json::Value;

use trees::{load_portable_package, Package};

/// 对应 Python `DocPostprocessConfig` 默认值。
#[derive(Clone)]
pub struct Config {
    pub heading_keep_old: f64,
    pub heading_new_cut: f64,
    pub heading_contact_roles: bool,
    pub heading_cover_segments: bool,
    pub heading_toc_page_anchors: bool,
    pub heading_numbering_grammar: bool,
    pub heading_span_weight: Option<f64>,
    pub heading_span_lookahead: i64,
    pub heading_features_v3: bool,
    pub heading_index_entries: bool,
    pub heading_reset_nesting: bool,
    pub heading_joint_relation_weight: f64,
    pub heading_graph_weight: Option<f64>,
    pub heading_text_model: bool,
    pub heading_structure_mode: Option<String>,
    pub bilingual_titles: bool,
    pub cover_report_titles: bool,
    pub table_veto_bare_cn: bool,
    pub table_veto_continued: bool,
    pub table_veto_learned: f64,
    pub table_strict_identity: bool,
    pub table_new_caption_guard: bool,
    pub table_rebuild_chains: bool,
    pub paragraph_same_page_threshold: f64,
    pub paragraph_cross_page_threshold: f64,
    pub date_split: bool,
    pub section_split: bool,
    pub font_barrier: bool,
    pub indent_barrier: bool,
    pub wide_parenthesis: bool,
    pub reference_end: String,
    pub paired_caption_columns: bool,
    pub early_running_markers: bool,
    pub metadata_references: bool,
    pub tail_regions: Option<String>,
    pub quote_closure: bool,
    pub margin_text: Option<String>,
    pub layout_item_mode: String,
    pub layout_ref_mode: String,
    pub layout_numeric_items: bool,
    pub layout_letter_items: bool,
    pub keep_visual: bool,
    pub quote_paths_guarded: bool,
    pub keep_source_order: bool,
    pub formula_repair: bool,
    pub formula_number_after: bool,
    pub formula_single_line_env: bool,
    pub figure_noise: bool,
    pub figure_marginal_if_none: bool,
    pub option_split: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            heading_keep_old: 0.55,
            heading_new_cut: 0.55,
            heading_contact_roles: true,
            heading_cover_segments: true,
            heading_toc_page_anchors: true,
            heading_numbering_grammar: true,
            heading_span_weight: Some(2.0),
            heading_span_lookahead: 32,
            heading_features_v3: true,
            heading_index_entries: true,
            heading_reset_nesting: true,
            heading_joint_relation_weight: 3.0,
            heading_graph_weight: None,
            heading_text_model: false,
            heading_structure_mode: None,
            bilingual_titles: true,
            cover_report_titles: true,
            table_veto_bare_cn: true,
            table_veto_continued: true,
            table_veto_learned: 0.0,
            table_strict_identity: true,
            table_new_caption_guard: true,
            table_rebuild_chains: false,
            paragraph_same_page_threshold: 0.35,
            paragraph_cross_page_threshold: 0.5,
            date_split: true,
            section_split: true,
            font_barrier: true,
            indent_barrier: false,
            wide_parenthesis: false,
            reference_end: "circled".to_string(),
            paired_caption_columns: true,
            early_running_markers: false,
            metadata_references: true,
            tail_regions: Some("both".to_string()),
            quote_closure: false,
            margin_text: Some("all_plus".to_string()),
            layout_item_mode: "roman".to_string(),
            layout_ref_mode: "split".to_string(),
            layout_numeric_items: true,
            layout_letter_items: false,
            keep_visual: true,
            quote_paths_guarded: true,
            keep_source_order: true,
            formula_repair: true,
            formula_number_after: true,
            formula_single_line_env: true,
            figure_noise: true,
            figure_marginal_if_none: true,
            option_split: true,
        }
    }
}

/// 引擎运行时上下文，对应 Python `runtime_context` 的 ContextVar 集合。
pub struct Ctx {
    pub config: Config,
    pub models_dir: PathBuf,
    pub default_fold: usize,
    pub backend: &'static str,
    store: RefCell<HashMap<PathBuf, Rc<Package>>>,
    pub html_cache: RefCell<HashMap<String, Rc<fast_html::Soup>>>,
    pub analysis_cache: RefCell<HashMap<String, Value>>,
    pub raw_pages: RefCell<Option<Value>>,
    pub input_pages: RefCell<Option<(String, Value)>>,
    pub table_features_v2: Cell<bool>,
}

impl Ctx {
    pub fn new(models_dir: PathBuf) -> Ctx {
        Ctx {
            config: Config::default(),
            models_dir,
            default_fold: 0,
            backend: "cpu",
            store: RefCell::new(HashMap::new()),
            html_cache: RefCell::new(HashMap::new()),
            analysis_cache: RefCell::new(HashMap::new()),
            raw_pages: RefCell::new(None),
            input_pages: RefCell::new(None),
            table_features_v2: Cell::new(false),
        }
    }

    pub fn load_model(&self, path: &Path) -> Result<Rc<Package>> {
        if let Some(pkg) = self.store.borrow().get(path) {
            return Ok(pkg.clone());
        }
        let pkg = Rc::new(load_portable_package(path)?);
        self.store.borrow_mut().insert(path.to_path_buf(), pkg.clone());
        Ok(pkg)
    }

    pub fn family_path(&self, family: &str) -> PathBuf {
        self.models_dir.join(family)
    }

    pub fn has_stem(directory: &Path, stem: &str) -> bool {
        directory.join(format!("{stem}.safetensors")).is_file()
            && directory.join(format!("{stem}.json")).is_file()
    }

    /// doc_resources.heading_route：四族 final 齐全时用 final，否则 default_fold。
    pub fn heading_route(&self) -> (String, String) {
        let checks = [
            ("headings", "fold-final"),
            ("parents", "parent-fold-final"),
            ("spans", "span-fold-final"),
            ("graph", "graph-fold-final"),
        ];
        if checks
            .iter()
            .all(|(fam, stem)| Self::has_stem(&self.family_path(fam), stem))
        {
            return ("final".to_string(), "final_model".to_string());
        }
        (self.default_fold.to_string(), "default_fold".to_string())
    }

    /// doc_resources.fold：目录有 fold-final 时返回 final，否则 default_fold。
    pub fn fold_for(&self, root: &Path) -> String {
        if Self::has_stem(root, "fold-final") {
            "final".to_string()
        } else {
            self.default_fold.to_string()
        }
    }

    pub fn heading_stem(&self, family: &str, fold: &str) -> PathBuf {
        let stem = match family {
            "headings" => format!("fold-{fold}"),
            "parents" => format!("parent-fold-{fold}"),
            "spans" => format!("span-fold-{fold}"),
            "graph" => format!("graph-fold-{fold}"),
            _ => format!("fold-{fold}"),
        };
        self.family_path(family).join(format!("{stem}.safetensors"))
    }

    /// 对应 Python `readonly_soup(text, "html.parser")`。
    pub fn readonly_soup(&self, text: &str) -> Rc<fast_html::Soup> {
        if let Some(soup) = self.html_cache.borrow().get(text) {
            return soup.clone();
        }
        let soup = fast_html::parse(text);
        self.html_cache
            .borrow_mut()
            .insert(text.to_string(), soup.clone());
        soup
    }
}

pub fn block_label(block: &Value) -> &str {
    block.get("block_label").and_then(|v| v.as_str()).unwrap_or("")
}

pub fn block_content(block: &Value) -> &str {
    block
        .get("block_content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
}

pub fn block_bbox(block: &Value) -> [f64; 4] {
    let b = block.get("block_bbox").and_then(|v| v.as_array());
    match b {
        Some(a) if a.len() >= 4 => [
            a[0].as_f64().unwrap_or(0.0),
            a[1].as_f64().unwrap_or(0.0),
            a[2].as_f64().unwrap_or(0.0),
            a[3].as_f64().unwrap_or(0.0),
        ],
        _ => [0.0; 4],
    }
}

pub fn page_blocks(page: &Value) -> &Vec<Value> {
    static EMPTY: Vec<Value> = Vec::new();
    match page.get("parsing_res_list").and_then(|v| v.as_array()) {
        Some(blocks) => blocks,
        None => &EMPTY,
    }
}

pub fn page_width(page: &Value) -> f64 {
    page.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0)
}

pub fn page_height(page: &Value) -> f64 {
    page.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0)
}
