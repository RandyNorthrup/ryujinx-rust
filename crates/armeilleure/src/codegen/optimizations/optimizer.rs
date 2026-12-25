// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Main IR optimizer.
//!
//! Iterates over all operations in reverse, running constant folding
//! and simplification, then propagating copies and removing dead code.

use crate::intermediate_repr::{
    BasicBlockId, Comparison, Instruction, OperandId, OperandKind, OperationId,
};
use crate::translation::ControlFlowGraph;

use super::constant_folding;
use super::simplification;

/// Run the full optimization pass over the CFG.
///
/// Iterates until a fixed point is reached (no more changes).
pub fn run_pass(cfg: &mut ControlFlowGraph) {
    let mut modified = true;

    while modified {
        modified = false;

        // Walk blocks in reverse intrusive-list order.
        let block_ids: Vec<BasicBlockId> = cfg.iter_blocks_rev().collect();

        for block_id in block_ids {
            // Walk operations in reverse within this block.
            let mut op_id = cfg.block(block_id).operations_last;

            while !op_id.is_none() {
                let prev_op = cfg.operation(op_id).list_prev;

                if is_unused(cfg, op_id) {
                    remove_node(cfg, block_id, op_id);
                    modified = true;
                    op_id = prev_op;
                    continue;
                }

                if cfg.operation(op_id).instruction == Instruction::Phi {
                    op_id = prev_op;
                    continue;
                }

                constant_folding::run_pass(cfg, op_id);
                simplification::run_pass(cfg, op_id);

                if dest_is_single_local_var(cfg, op_id) {
                    if is_propagable_compare(cfg, op_id) {
                        let did_prop = propagate_compare(cfg, op_id);
                        modified |= did_prop;

                        if did_prop && is_unused(cfg, op_id) {
                            remove_node(cfg, block_id, op_id);
                        }
                    } else if is_propagable_copy(cfg, op_id) {
                        propagate_copy(cfg, op_id);
                        remove_node(cfg, block_id, op_id);
                        modified = true;
                    }
                }

                op_id = prev_op;
            }
        }
    }
}

/// Remove unused nodes only (no folding/simplification).
pub fn remove_unused_nodes(cfg: &mut ControlFlowGraph) {
    let mut modified = true;

    while modified {
        modified = false;

        let block_ids: Vec<BasicBlockId> = cfg.iter_blocks_rev().collect();

        for block_id in block_ids {
            let mut op_id = cfg.block(block_id).operations_last;

            while !op_id.is_none() {
                let prev_op = cfg.operation(op_id).list_prev;

                if is_unused(cfg, op_id) {
                    remove_node(cfg, block_id, op_id);
                    modified = true;
                }

                op_id = prev_op;
            }
        }
    }
}

/// Propagate a Compare's sources into `BranchIf` uses that compare against zero.
fn propagate_compare(cfg: &mut ControlFlowGraph, comp_op_id: OperationId) -> bool {
    let op = cfg.operation(comp_op_id);
    let dest = op.destination();
    let src0 = op.sources[0];
    let src1 = op.sources[1];
    let comp_val = op.sources[2];
    let comp_type = cfg.operand(comp_val).value;

    // Find uses of dest.
    let uses: Vec<OperationId> = cfg.operand(dest).uses.clone();

    let mut modified = false;

    for use_id in uses {
        if let Some(branch_comp) = is_zero_branch(cfg, use_id) {
            let prop_comp = if branch_comp == Comparison::NotEqual as u64 {
                comp_type
            } else if branch_comp == Comparison::Equal as u64 {
                // Invert the comparison.
                comp_type ^ 1 // XOR to invert (matches Comparison::inverse())
            } else {
                continue;
            };

            let const_id = cfg.alloc_const(crate::intermediate_repr::OperandType::I32, prop_comp);
            cfg.operation_mut(use_id).set_source(0, src0);
            cfg.operation_mut(use_id).set_source(1, src1);
            cfg.operation_mut(use_id).set_source(2, const_id);
            modified = true;
        }
    }

    modified
}

/// Check if an operation is a `BranchIf %x, 0, Equal/NotEqual`.
/// Returns the comparison type if so.
fn is_zero_branch(cfg: &ControlFlowGraph, op_id: OperationId) -> Option<u64> {
    let op = cfg.operation(op_id);
    if op.instruction != Instruction::BranchIf || op.sources.len() < 3 {
        return None;
    }

    let src0 = cfg.operand(op.sources[0]);
    let src1 = cfg.operand(op.sources[1]);
    let comp = cfg.operand(op.sources[2]).value;

    let is_zero = (src0.kind == OperandKind::Constant && src0.value == 0)
        || (src1.kind == OperandKind::Constant && src1.value == 0);

    if is_zero { Some(comp) } else { None }
}

/// Propagate a `Copy`'s source to all uses of its destination.
fn propagate_copy(cfg: &mut ControlFlowGraph, copy_op_id: OperationId) {
    let op = cfg.operation(copy_op_id);
    let dest = op.destination();
    let source = op.sources[0];

    let uses: Vec<OperationId> = cfg.operand(dest).uses.clone();

    for use_id in uses {
        let use_op = cfg.operation(use_id);
        let src_count = use_op.sources.len();
        for i in 0..src_count {
            if cfg.operation(use_id).sources[i] == dest {
                cfg.operation_mut(use_id).set_source(i, source);
            }
        }
    }
}

/// Remove a node from its block's operation list and clear its operand links.
fn remove_node(cfg: &mut ControlFlowGraph, block_id: BasicBlockId, op_id: OperationId) {
    // Unlink from doubly-linked list.
    let prev = cfg.operation(op_id).list_prev;
    let next = cfg.operation(op_id).list_next;

    if prev.is_none() {
        cfg.block_mut(block_id).operations_first = next;
    } else {
        cfg.operation_mut(prev).list_next = next;
    }

    if next.is_none() {
        cfg.block_mut(block_id).operations_last = prev;
    } else {
        cfg.operation_mut(next).list_prev = prev;
    }

    let count = cfg.block(block_id).operations_count;
    cfg.block_mut(block_id).operations_count = count.saturating_sub(1);

    // Clear source references.
    let src_count = cfg.operation(op_id).sources.len();
    for i in 0..src_count {
        cfg.operation_mut(op_id).set_source(i, OperandId::NONE);
    }
}

fn is_unused(cfg: &ControlFlowGraph, op_id: OperationId) -> bool {
    dest_is_single_local_var(cfg, op_id)
        && cfg
            .operand(cfg.operation(op_id).destination())
            .uses
            .is_empty()
        && !has_side_effects(cfg, op_id)
}

fn dest_is_single_local_var(cfg: &ControlFlowGraph, op_id: OperationId) -> bool {
    let op = cfg.operation(op_id);
    op.destinations.len() == 1
        && !op.destination().is_none()
        && cfg.operand(op.destination()).kind == OperandKind::LocalVariable
}

fn has_side_effects(cfg: &ControlFlowGraph, op_id: OperationId) -> bool {
    matches!(
        cfg.operation(op_id).instruction,
        Instruction::Call
            | Instruction::GuestCall
            | Instruction::Tailcall
            | Instruction::CompareAndSwap
            | Instruction::CompareAndSwap16
            | Instruction::CompareAndSwap8
    )
}

fn is_propagable_compare(cfg: &ControlFlowGraph, op_id: OperationId) -> bool {
    cfg.operation(op_id).instruction == Instruction::Compare
}

fn is_propagable_copy(cfg: &ControlFlowGraph, op_id: OperationId) -> bool {
    let op = cfg.operation(op_id);
    if op.instruction != Instruction::Copy || op.sources.is_empty() {
        return false;
    }
    let dest = op.destination();
    let src = op.sources[0];
    cfg.operand(dest).ty == cfg.operand(src).ty
}
