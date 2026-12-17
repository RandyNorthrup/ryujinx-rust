// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Dominator tree computation.
//!
//! Implements the Cooper-Harvey-Kennedy algorithm from
//! "A Simple, Fast Dominance Algorithm" (<https://www.cs.rice.edu/~keith/EMBED/dom.pdf>).

use super::control_flow_graph::ControlFlowGraph;
use crate::ir::BasicBlock;

/// Computes immediate dominators for every block in the CFG.
///
/// After this function returns, each block's `immediate_dominator` field
/// is set. The entry block (index 0) dominates itself.
pub fn find_dominators(cfg: &mut ControlFlowGraph) {
    // Entry block dominates itself.
    cfg.blocks[0].immediate_dominator = Some(0);

    let mut modified = true;

    while modified {
        modified = false;

        // Iterate in reverse post-order, skipping the entry (last in post-order).
        for po_idx in (0..cfg.post_order_blocks.len().saturating_sub(1)).rev() {
            let block_idx = cfg.post_order_blocks[po_idx];

            let mut new_idom: Option<usize> = None;

            for i in 0..cfg.blocks[block_idx].predecessors.len() {
                let pred = cfg.blocks[block_idx].predecessors[i];

                if cfg.blocks[pred].immediate_dominator.is_some() {
                    new_idom = Some(new_idom.map_or(pred, |current| intersect(cfg, pred, current)));
                }
            }

            if cfg.blocks[block_idx].immediate_dominator != new_idom {
                cfg.blocks[block_idx].immediate_dominator = new_idom;
                modified = true;
            }
        }
    }
}

/// Computes dominance frontiers for every reachable block.
///
/// Requires that [`find_dominators`] has already been called.
pub fn find_dominance_frontiers(blocks: &mut [BasicBlock]) {
    for blk_index in 0..blocks.len() {
        if blocks[blk_index].predecessors.len() < 2 {
            continue;
        }

        let Some(idom) = blocks[blk_index].immediate_dominator else {
            continue;
        };

        let preds: Vec<usize> = blocks[blk_index].predecessors.clone();

        for pred in preds {
            if blocks[pred].immediate_dominator.is_none() {
                continue;
            }
            let mut current = pred;

            while current != idom {
                // Add blk_index to current's dominance frontiers (dedup).
                if !blocks[current].dominance_frontiers.contains(&blk_index) {
                    blocks[current].dominance_frontiers.push(blk_index);
                }
                let Some(next) = blocks[current].immediate_dominator else {
                    break;
                };
                if next == current {
                    break;
                }
                current = next;
            }
        }
    }
}

/// Finds the common dominator of two blocks using the post-order map.
fn intersect(cfg: &ControlFlowGraph, mut b1: usize, mut b2: usize) -> usize {
    while b1 != b2 {
        while cfg.post_order_map[b1] < cfg.post_order_map[b2] {
            b1 = cfg.blocks[b1]
                .immediate_dominator
                .expect("dominator must be set");
        }
        while cfg.post_order_map[b2] < cfg.post_order_map[b1] {
            b2 = cfg.blocks[b2]
                .immediate_dominator
                .expect("dominator must be set");
        }
    }
    b1
}
