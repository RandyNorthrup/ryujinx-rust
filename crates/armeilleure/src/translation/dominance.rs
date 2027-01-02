// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Dominator tree computation using the Rice algorithm.
//!
//! Implements "A Simple, Fast Dominance Algorithm" by Cooper, Harvey, and
//! Kennedy (<https://www.cs.rice.edu/~keith/EMBED/dom.pdf>).
//!
//! Operates on the [`ControlFlowGraph`] post-order data, populating the
//! `immediate_dominator` and `dominance_frontiers` fields on each
//! `BasicBlock`.

use crate::intermediate_repr::BasicBlockId;
use crate::translation::ControlFlowGraph;

/// Compute the immediate dominator of every reachable block.
///
/// After this function returns, `block.immediate_dominator` is set for
/// every reachable block in `cfg`. The entry block is its own dominator.
pub fn find_dominators(cfg: &mut ControlFlowGraph) {
    let post_order: Vec<BasicBlockId> = cfg.post_order_blocks().to_vec();
    if post_order.is_empty() {
        return;
    }

    // The entry block is the last element in post-order.
    let entry = post_order[post_order.len() - 1];
    cfg.block_mut(entry).immediate_dominator = entry;

    let mut modified = true;
    while modified {
        modified = false;

        // Iterate in reverse post-order (skip the entry at the end).
        for blk_index in (0..post_order.len() - 1).rev() {
            let block_id = post_order[blk_index];
            let preds: Vec<BasicBlockId> = cfg.block(block_id).predecessors.clone();

            let mut new_idom = BasicBlockId::NONE;

            for &pred in &preds {
                if !cfg.block(pred).immediate_dominator.is_none() {
                    if new_idom.is_none() {
                        new_idom = pred;
                    } else {
                        new_idom = intersect(cfg, pred, new_idom);
                    }
                }
            }

            if cfg.block(block_id).immediate_dominator != new_idom {
                cfg.block_mut(block_id).immediate_dominator = new_idom;
                modified = true;
            }
        }
    }
}

/// Walk up the dominator tree from both sides until paths meet.
fn intersect(cfg: &ControlFlowGraph, mut b1: BasicBlockId, mut b2: BasicBlockId) -> BasicBlockId {
    let pom = cfg.post_order_map();
    while b1 != b2 {
        while pom[b1.index() as usize] < pom[b2.index() as usize] {
            b1 = cfg.block(b1).immediate_dominator;
        }
        while pom[b2.index() as usize] < pom[b1.index() as usize] {
            b2 = cfg.block(b2).immediate_dominator;
        }
    }
    b1
}

/// Compute dominance frontiers for every block.
///
/// Must be called after [`find_dominators`].
pub fn find_dominance_frontiers(cfg: &mut ControlFlowGraph) {
    // Collect all blocks and their predecessor info first.
    let block_ids: Vec<BasicBlockId> = {
        let mut ids = Vec::new();
        let mut bid = cfg.blocks_first();
        while !bid.is_none() {
            ids.push(bid);
            bid = cfg.block(bid).list_next;
        }
        ids
    };

    for &block_id in &block_ids {
        let preds: Vec<BasicBlockId> = cfg.block(block_id).predecessors.clone();
        if preds.len() < 2 {
            continue;
        }

        let idom = cfg.block(block_id).immediate_dominator;

        for &pred in &preds {
            let mut current = pred;
            while current != idom {
                let frontiers = cfg
                    .block_mut(current)
                    .dominance_frontiers
                    .get_or_insert_with(Vec::new);
                if !frontiers.contains(&block_id) {
                    frontiers.push(block_id);
                }
                current = cfg.block(current).immediate_dominator;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::*;
    use crate::translation::ControlFlowGraph;

    /// Build a diamond CFG: entry -> A, B -> exit
    fn make_diamond_cfg() -> ControlFlowGraph {
        let mut blocks = vec![
            BasicBlock::new(0), // entry
            BasicBlock::new(1), // A
            BasicBlock::new(2), // B
            BasicBlock::new(3), // exit
        ];

        // entry -> A, B
        blocks[0].add_successor(BasicBlockId::new(1));
        blocks[0].add_successor(BasicBlockId::new(2));
        blocks[1].predecessors.push(BasicBlockId::new(0));
        blocks[2].predecessors.push(BasicBlockId::new(0));

        // A -> exit
        blocks[1].add_successor(BasicBlockId::new(3));
        blocks[3].predecessors.push(BasicBlockId::new(1));

        // B -> exit
        blocks[2].add_successor(BasicBlockId::new(3));
        blocks[3].predecessors.push(BasicBlockId::new(2));

        // Link the block list.
        blocks[0].list_next = BasicBlockId::new(1);
        blocks[1].list_prev = BasicBlockId::new(0);
        blocks[1].list_next = BasicBlockId::new(2);
        blocks[2].list_prev = BasicBlockId::new(1);
        blocks[2].list_next = BasicBlockId::new(3);
        blocks[3].list_prev = BasicBlockId::new(2);

        // Add a return operation to the exit block.
        let operations = vec![OperationData {
            instruction: Instruction::Return,
            sources: [].into(),
            destinations: [OperandId::NONE].into(),
            ..OperationData::default()
        }];
        blocks[3].operations_first = OperationId::new(0);
        blocks[3].operations_last = OperationId::new(0);
        blocks[3].operations_count = 1;

        let entry = BasicBlockId::new(0);
        let last = BasicBlockId::new(3);
        ControlFlowGraph::new(Vec::new(), operations, blocks, entry, entry, last, 4, 0)
    }

    #[test]
    fn dominators_diamond() {
        let mut cfg = make_diamond_cfg();
        find_dominators(&mut cfg);

        // Entry dominates itself.
        let entry = BasicBlockId::new(0);
        assert_eq!(cfg.block(entry).immediate_dominator, entry);

        // A and B are dominated by entry.
        assert_eq!(cfg.block(BasicBlockId::new(1)).immediate_dominator, entry);
        assert_eq!(cfg.block(BasicBlockId::new(2)).immediate_dominator, entry);

        // Exit is dominated by entry (since both A and B lead to it).
        assert_eq!(cfg.block(BasicBlockId::new(3)).immediate_dominator, entry);
    }

    #[test]
    fn dominance_frontiers_diamond() {
        let mut cfg = make_diamond_cfg();
        find_dominators(&mut cfg);
        find_dominance_frontiers(&mut cfg);

        // A and B should have exit (block 3) in their dominance frontiers.
        let exit = BasicBlockId::new(3);
        let a_df = cfg.block(BasicBlockId::new(1)).dominance_frontiers.as_ref();
        assert!(a_df.is_some());
        assert!(a_df.unwrap().contains(&exit));

        let b_df = cfg.block(BasicBlockId::new(2)).dominance_frontiers.as_ref();
        assert!(b_df.is_some());
        assert!(b_df.unwrap().contains(&exit));
    }
}
