// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Block placement optimization.
//!
//! Moves cold blocks to the end of the block list and inverts branch
//! conditions when the true successor is the fall-through block.

use crate::intermediate_repr::{BasicBlockFrequency, BasicBlockId, Instruction, OperandType};
use crate::translation::ControlFlowGraph;

/// Run the block placement pass.
///
/// 1. Move cold blocks to the end of the block list.
/// 2. Invert `BranchIf` conditions where the true successor is the
///    fall-through block, avoiding unnecessary jumps.
pub fn run_pass(cfg: &mut ControlFlowGraph) {
    let mut need_update = false;

    // Phase 1: Move cold blocks to end.
    let last_block = cfg.blocks_last();
    let mut block = cfg.blocks_first();
    while !block.is_none() {
        let next = cfg.block(block).list_next;

        if cfg.block(block).frequency == BasicBlockFrequency::Cold {
            cfg.list_remove(block);
            cfg.list_add_last(block);
        }

        if block == last_block {
            break;
        }
        block = next;
    }

    // Phase 2: Invert branch conditions.
    let block_ids: Vec<BasicBlockId> = cfg.iter_blocks().collect();

    for block in block_ids {
        let succ_count = cfg.block(block).successors_count();
        if succ_count != 2 {
            continue;
        }

        let last_op = cfg.block(block).operations_last;
        if last_op.is_none() {
            continue;
        }

        if cfg.operation(last_op).instruction != Instruction::BranchIf {
            continue;
        }

        let true_succ = cfg.block(block).get_successor(1);
        let list_next = cfg.block(block).list_next;

        // If true successor is the fall-through (next in list), invert.
        if true_succ == list_next {
            let false_succ = cfg.block(block).get_successor(0);

            let op = cfg.operation(last_op);
            if op.sources.len() < 3 {
                continue;
            }
            let comp_value = cfg.operand(op.sources[2]).value;
            let inverted = comp_value ^ 1; // Comparison::inverse()

            let inv_const = cfg.alloc_const(OperandType::I32, inverted);
            cfg.operation_mut(last_op).set_source(2, inv_const);

            // Swap successors: false becomes true_succ, true becomes false_succ.
            cfg.block_mut(block).set_successor(0, true_succ);
            cfg.block_mut(block).set_successor(1, false_succ);

            need_update = true;
        }
    }

    if need_update {
        cfg.update();
    }
}
