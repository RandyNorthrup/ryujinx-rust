// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Branch elimination pass.
//!
//! Removes redundant conditional branches when the next non-empty block
//! unconditionally jumps to the same target.

use crate::ir::{BasicBlock, Instruction, IrNode};

/// Returns `true` if a redundant conditional branch was removed from `blocks[blk_index]`.
///
/// # Panics
///
/// Panics if the block has a branch but `branch()` returns `None`
/// (should never happen if `has_branch` is correct), or if an empty
/// block in the chain has a branch set.
pub fn run_pass(blocks: &mut [BasicBlock], blk_index: usize) -> bool {
    if !blocks[blk_index].has_branch() {
        return false;
    }

    let branch_target = blocks[blk_index].branch().unwrap();

    let Some(next_idx) = find_next_non_empty(blocks, blk_index) else {
        return false;
    };

    if is_redundant_branch(blocks, next_idx, branch_target) {
        blocks[blk_index].set_branch(None);
        return true;
    }

    false
}

/// Checks whether `next_block` starts with an unconditional branch to `target`.
fn is_redundant_branch(blocks: &[BasicBlock], next_idx: usize, target: usize) -> bool {
    let Some(IrNode::Op(first_op)) = blocks[next_idx].operations.first() else {
        return false;
    };

    if first_op.inst != Instruction::BRANCH {
        return false;
    }

    // The unconditional branch in next_block also goes to `target`.
    blocks[next_idx].branch() == Some(target)
}

/// Walks forward from `blk_index` skipping empty blocks; returns the
/// first non-empty block's index.
fn find_next_non_empty(blocks: &[BasicBlock], blk_index: usize) -> Option<usize> {
    let mut idx = blocks[blk_index].next()?;

    while blocks[idx].operations.is_empty() {
        assert!(
            !blocks[idx].has_branch(),
            "found an empty block that has a branch"
        );
        idx = blocks[idx].next()?;
    }

    Some(idx)
}
