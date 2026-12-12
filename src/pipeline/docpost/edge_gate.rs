use serde_json::Value;

use super::text_features::{block_of, Node};

pub fn protected(pages: &[Value], a: &Node, b: &Node) -> bool {
    [a, b].iter().any(|n| {
        n.transcript
            || super::text_features::block_truthy(block_of(pages, n), "_text_region")
            || super::text_features::block_truthy(block_of(pages, n), "_code_region")
    })
}
