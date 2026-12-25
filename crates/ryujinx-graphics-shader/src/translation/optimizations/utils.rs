// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Optimization utility functions.
//!
//! Helpers shared by multiple optimization passes. Mirrors C# `Utils.cs`
//! but adapted for the index-based Rust IR (no direct def-use chains).

use crate::ir::{
    BasicBlock, Instruction, IoVariable, IrNode, Operand, OperandType, Operation, PhiNode,
};

/// Returns `true` if `node` is an input load (`Load` + `StorageKind::Input`).
#[must_use]
pub fn is_input_load(node: &IrNode) -> bool {
    matches!(
        node.as_operation(),
        Some(op) if op.inst == Instruction::LOAD
            && op.storage_kind == crate::ir::StorageKind::Input
    )
}

/// Returns `true` if `node` is an input load of the given `io_variable` and
/// element index.
#[must_use]
pub fn is_input_load_with(node: &IrNode, io_variable: IoVariable, elem_index: i32) -> bool {
    let Some(op) = node.as_operation() else {
        return false;
    };
    if op.inst != Instruction::LOAD
        || op.storage_kind != crate::ir::StorageKind::Input
        || op.sources_count() != 2
    {
        return false;
    }

    let io_src = op.source(0);
    if io_src.op_type != OperandType::Constant || io_src.value != io_variable as i32 {
        return false;
    }

    let elem_src = op.source(1);
    elem_src.op_type == OperandType::Constant && elem_src.value == elem_index
}

/// Returns `true` if two operands are equivalent for optimisation purposes.
///
/// Constants and constant-buffer operands are compared by type+value.
/// `LocalVariable` operands are compared by identity (same variable id).
#[must_use]
pub fn is_same_operand(x: Operand, y: Operand) -> bool {
    if x.op_type != y.op_type || x.value != y.value {
        return false;
    }
    // Constants and cbuf slots are value-equal; locals need identity.
    x == y || x.op_type == OperandType::Constant || x.op_type == OperandType::ConstantBuffer
}

/// Returns `true` if all sources of `node` are the same operand.
#[must_use]
pub fn are_all_sources_the_same_operand(node: &Operation) -> bool {
    if node.sources_count() == 0 {
        return true;
    }
    let first = *node.source(0);
    (1..node.sources_count()).all(|i| is_same_operand(first, *node.source(i)))
}

/// Returns `true` if two operations have identical source operands.
#[must_use]
pub fn are_all_sources_equal(a: &Operation, b: &Operation) -> bool {
    if a.sources_count() != b.sources_count() {
        return false;
    }
    (0..a.sources_count()).all(|i| is_same_operand(*a.source(i), *b.source(i)))
}

/// Returns `true` if `inst` is a conditional branch instruction.
#[must_use]
pub const fn is_conditional_branch(inst: Instruction) -> bool {
    inst.bits() == Instruction::BRANCH_IF_FALSE.bits()
        || inst.bits() == Instruction::BRANCH_IF_TRUE.bits()
}

/// Finds the last operation in the predecessor that branches conditionally
/// to `block`.
///
/// Returns `None` if no matching conditional branch predecessor exists.
#[must_use]
pub fn find_branch_source(blocks: &[BasicBlock], block_index: usize) -> Option<&Operation> {
    let block = &blocks[block_index];
    for &pred_index in &block.predecessors {
        let pred = &blocks[pred_index];
        if let Some(last) = pred.operations.last() {
            if let Some(op) = last.as_operation() {
                if is_conditional_branch(op.inst) && pred.next() == Some(block_index) {
                    return Some(op);
                }
            }
        }
    }
    None
}

/// Finds the defining operation of a `LocalVariable` operand within a block.
///
/// Scans the block's operations for one whose primary destination matches
/// the given variable id. Returns the index into `operations`.
#[must_use]
pub fn find_def_in_block(block: &BasicBlock, var_id: i32) -> Option<usize> {
    block.operations.iter().position(|node| {
        node.dest()
            .is_some_and(|d| d.op_type == OperandType::LocalVariable && d.value == var_id)
    })
}

/// Resolves a phi node, `COPY`, or `CONDITIONAL_SELECT` chain to the most
/// relevant source for `current_block`.
///
/// Prefers sources whose predecessor block or dominating branch condition
/// matches `current_block` (recovering static/indexed handles even when
/// branchless if-conversion or deferred Ampere commits replaced a predicated
/// branch + phi with `CONDITIONAL_SELECT`). If all sources but one are
/// `Undefined`, returns the defined one. Falls back to the original operand.
#[must_use]
pub fn find_last_operation(
    source: Operand,
    blocks: &[BasicBlock],
    current_block_index: usize,
    phi_nodes: &[PhiNode],
    recurse: bool,
) -> Operand {
    find_last_operation_inner(source, blocks, current_block_index, phi_nodes, recurse, 0)
}

fn find_last_operation_inner(
    source: Operand,
    blocks: &[BasicBlock],
    current_block_index: usize,
    phi_nodes: &[PhiNode],
    recurse: bool,
    depth: usize,
) -> Operand {
    if depth >= 8 {
        return source;
    }

    // 1. Resolve `PhiNode` definitions via matching branch conditions or
    //    single-defined-arm elimination.
    if let Some(phi) = find_phi_for_operand(source, phi_nodes) {
        let mut undef_count = 0usize;

        for i in (0..phi.sources_count()).rev() {
            let phi_block = phi.block(i);
            let phi_source = *phi.source(i);

            if block_conditions_match(blocks, current_block_index, phi_block) {
                return if recurse {
                    find_last_operation_inner(
                        phi_source,
                        blocks,
                        current_block_index,
                        phi_nodes,
                        true,
                        depth + 1,
                    )
                } else {
                    phi_source
                };
            }

            if recurse
                && (find_phi_for_operand(phi_source, phi_nodes).is_some()
                    || is_copy_or_select(blocks, phi_source))
            {
                let matched = find_last_operation_inner(
                    phi_source,
                    blocks,
                    current_block_index,
                    phi_nodes,
                    false,
                    depth + 1,
                );
                if matched != phi_source {
                    return matched;
                }
            } else if phi_source.op_type == OperandType::Undefined {
                undef_count += 1;
            }
        }

        // If all sources but one are undefined, use the defined one.
        if undef_count == phi.sources_count().saturating_sub(1) {
            for i in (0..phi.sources_count()).rev() {
                let phi_source = *phi.source(i);
                if phi_source.op_type != OperandType::Undefined {
                    return find_last_operation_inner(
                        phi_source,
                        blocks,
                        current_block_index,
                        phi_nodes,
                        recurse,
                        depth + 1,
                    );
                }
            }
        }

        return source;
    }

    // 2. Resolve `COPY` and branchless `CONDITIONAL_SELECT` definitions
    //    (emitted by predicated if-conversion and deferred Ampere commits).
    let Some(op) = find_def_op_in_blocks(blocks, source) else {
        return source;
    };

    if op.inst == Instruction::COPY && op.sources_count() == 1 {
        return find_last_operation_inner(
            *op.source(0),
            blocks,
            current_block_index,
            phi_nodes,
            recurse,
            depth + 1,
        );
    }

    if op.inst.opcode() == Instruction::CONDITIONAL_SELECT.opcode() && op.sources_count() >= 3 {
        let sel_cond = *op.source(0);
        let t_val = *op.source(1);
        let f_val = *op.source(2);

        let chosen =
            if t_val.op_type == OperandType::Undefined && f_val.op_type != OperandType::Undefined {
                Some(f_val)
            } else if (f_val.op_type == OperandType::Undefined
                && t_val.op_type != OperandType::Undefined)
                || is_same_operand(t_val, f_val)
            {
                Some(t_val)
            } else {
                dominating_condition_truth(blocks, current_block_index, sel_cond)
                    .map(|is_true| if is_true { t_val } else { f_val })
            };

        if let Some(arm) = chosen {
            return find_last_operation_inner(
                arm,
                blocks,
                current_block_index,
                phi_nodes,
                recurse,
                depth + 1,
            );
        }
    }

    source
}

fn is_copy_or_select(blocks: &[BasicBlock], operand: Operand) -> bool {
    find_def_op_in_blocks(blocks, operand).is_some_and(|op| {
        (op.inst == Instruction::COPY && op.sources_count() == 1)
            || (op.inst.opcode() == Instruction::CONDITIONAL_SELECT.opcode()
                && op.sources_count() >= 3)
    })
}

/// Walks single-predecessor (and simple 1-level diamond) dominators of
/// `current_block_index` to determine whether `sel_cond` is statically known
/// to be `true` or `false` on entry to `current_block_index`.
fn dominating_condition_truth(
    blocks: &[BasicBlock],
    current_block_index: usize,
    sel_cond: Operand,
) -> Option<bool> {
    let mut cur = current_block_index;
    for _ in 0..16 {
        let preds = &blocks[cur].predecessors;
        if preds.len() == 1 {
            let pred_idx = preds[0];
            if pred_idx == cur {
                break;
            }
            let pred = &blocks[pred_idx];
            if let Some(op) = pred.operations.last().and_then(IrNode::as_operation) {
                if is_conditional_branch(op.inst) && op.sources_count() >= 1 {
                    let branch_truth = if pred.next() == Some(cur) && pred.branch() != Some(cur) {
                        Some(op.inst.bits() == Instruction::BRANCH_IF_FALSE.bits())
                    } else if pred.branch() == Some(cur) && pred.next() != Some(cur) {
                        Some(op.inst.bits() == Instruction::BRANCH_IF_TRUE.bits())
                    } else {
                        None
                    };
                    if let Some(truth) = branch_truth {
                        if let Some(matched) =
                            match_condition_truth(*op.source(0), truth, sel_cond, blocks, 0)
                        {
                            return Some(matched);
                        }
                    }
                }
            }
            cur = pred_idx;
        } else if preds.len() == 2 {
            let p0 = &blocks[preds[0]].predecessors;
            let p1 = &blocks[preds[1]].predecessors;
            if p0.len() == 1 && p1.len() == 1 && p0[0] == p1[0] && p0[0] != cur {
                cur = p0[0];
            } else {
                break;
            }
        } else {
            break;
        }
    }
    None
}

/// Unwraps `COPY` chains on a condition operand.
fn unwrap_copy(mut operand: Operand, blocks: &[BasicBlock]) -> Operand {
    for _ in 0..8 {
        if let Some(op) = find_def_op_in_blocks(blocks, operand) {
            if op.inst == Instruction::COPY && op.sources_count() == 1 {
                operand = *op.source(0);
                continue;
            }
        }
        break;
    }
    operand
}

/// Determines if knowing `branch_cond == branch_truth` proves `sel_cond` is
/// `true` or `false`.
fn match_condition_truth(
    branch_cond: Operand,
    branch_truth: bool,
    sel_cond: Operand,
    blocks: &[BasicBlock],
    depth: usize,
) -> Option<bool> {
    if depth >= 6 {
        return None;
    }
    let branch_cond = unwrap_copy(branch_cond, blocks);
    let sel_cond = unwrap_copy(sel_cond, blocks);

    if is_same_condition(branch_cond, sel_cond, blocks) {
        return Some(branch_truth);
    }

    if let Some(sel_op) = find_def_op_in_blocks(blocks, sel_cond) {
        if sel_op.inst == Instruction::LOGICAL_NOT && sel_op.sources_count() == 1 {
            if let Some(m) = match_condition_truth(
                branch_cond,
                branch_truth,
                *sel_op.source(0),
                blocks,
                depth + 1,
            ) {
                return Some(!m);
            }
        }
    }

    if let Some(br_op) = find_def_op_in_blocks(blocks, branch_cond) {
        if br_op.inst == Instruction::LOGICAL_NOT && br_op.sources_count() == 1 {
            return match_condition_truth(
                *br_op.source(0),
                !branch_truth,
                sel_cond,
                blocks,
                depth + 1,
            );
        }
        if branch_truth && br_op.inst == Instruction::LOGICAL_AND && br_op.sources_count() >= 2 {
            if let Some(m) =
                match_condition_truth(*br_op.source(0), true, sel_cond, blocks, depth + 1)
            {
                return Some(m);
            }
            if let Some(m) =
                match_condition_truth(*br_op.source(1), true, sel_cond, blocks, depth + 1)
            {
                return Some(m);
            }
        }
        if !branch_truth && br_op.inst == Instruction::LOGICAL_OR && br_op.sources_count() >= 2 {
            if let Some(m) =
                match_condition_truth(*br_op.source(0), false, sel_cond, blocks, depth + 1)
            {
                return Some(m);
            }
            if let Some(m) =
                match_condition_truth(*br_op.source(1), false, sel_cond, blocks, depth + 1)
            {
                return Some(m);
            }
        }
        if let Some(sel_op) = find_def_op_in_blocks(blocks, sel_cond) {
            let is_int_cmp = !br_op.inst.intersects(Instruction::FP32 | Instruction::FP64)
                && !sel_op
                    .inst
                    .intersects(Instruction::FP32 | Instruction::FP64);
            let is_inverted_eq = is_int_cmp
                && ((br_op.inst.opcode() == Instruction::COMPARE_EQUAL.opcode()
                    && sel_op.inst.opcode() == Instruction::COMPARE_NOT_EQUAL.opcode())
                    || (br_op.inst.opcode() == Instruction::COMPARE_NOT_EQUAL.opcode()
                        && sel_op.inst.opcode() == Instruction::COMPARE_EQUAL.opcode()));
            if is_inverted_eq && are_all_sources_equal(br_op, sel_op) {
                return Some(!branch_truth);
            }
        }
    }

    None
}

/// Finds a phi node whose destination matches the given operand.
fn find_phi_for_operand(operand: Operand, phi_nodes: &[PhiNode]) -> Option<&PhiNode> {
    if operand.op_type != OperandType::LocalVariable {
        return None;
    }
    phi_nodes.iter().find(|phi| {
        phi.dest
            .as_ref()
            .is_some_and(|d| d.op_type == OperandType::LocalVariable && d.value == operand.value)
    })
}

/// Returns `true` if the branch conditions for `current` and `query` blocks
/// match (same conditional instruction and same condition operand).
fn block_conditions_match(blocks: &[BasicBlock], current_index: usize, query_index: usize) -> bool {
    let Some(current_branch) = find_branch_source(blocks, current_index) else {
        return false;
    };
    let Some(query_branch) = find_branch_source(blocks, query_index) else {
        return false;
    };

    if current_branch.inst != query_branch.inst {
        return false;
    }

    if current_branch.sources_count() == 0 || query_branch.sources_count() == 0 {
        return false;
    }

    is_same_condition(*current_branch.source(0), *query_branch.source(0), blocks)
}

/// Finds the defining [`Operation`] of a `LocalVariable` operand anywhere in
/// `blocks`.
fn find_def_op_in_blocks(blocks: &[BasicBlock], operand: Operand) -> Option<&Operation> {
    if operand.op_type != OperandType::LocalVariable {
        return None;
    }
    for block in blocks {
        for node in &block.operations {
            if let Some(op) = node.as_operation() {
                if op.dest().is_some_and(|d| {
                    d.op_type == OperandType::LocalVariable && d.value == operand.value
                }) {
                    return Some(op);
                }
            }
        }
    }
    None
}

/// Returns `true` if two condition operands are equivalent (mirrors C#
/// `Utils.IsSameCondition`).
fn is_same_condition(current: Operand, query: Operand, blocks: &[BasicBlock]) -> bool {
    let current = unwrap_copy(current, blocks);
    let query = unwrap_copy(query, blocks);
    if is_same_operand(current, query) {
        return true;
    }
    let (Some(current_op), Some(query_op)) = (
        find_def_op_in_blocks(blocks, current),
        find_def_op_in_blocks(blocks, query),
    ) else {
        return false;
    };
    current_op.inst == query_op.inst && are_all_sources_equal(current_op, query_op)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_last_operation_matches_equivalent_branch_condition_ops() {
        let cond_a = Operand::local(10);
        let cond_b = Operand::local(20);
        let handle_a = Operand::from_cbuf(2, 8);
        let handle_b = Operand::from_cbuf(2, 16);
        let phi_dest = Operand::local(30);

        // Block 0: cond_a = CompareEqual(cbuf(2, 0), 1); BranchIfFalse(cond_a) -> next=1
        let mut b0 = BasicBlock::new();
        b0.index = 0;
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::COMPARE_EQUAL,
            Some(cond_a),
            vec![Operand::from_cbuf(2, 0), Operand::constant(1)],
        )));
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BRANCH_IF_FALSE,
            None,
            vec![cond_a],
        )));
        b0.set_next(Some(1));
        b0.set_branch(Some(2));

        // Block 1 (guarded by cond_a)
        let mut b1 = BasicBlock::new();
        b1.index = 1;
        b1.predecessors.push(0);

        // Block 2 (merge + second identical condition cond_b)
        let mut b2 = BasicBlock::new();
        b2.index = 2;
        b2.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::COMPARE_EQUAL,
            Some(cond_b),
            vec![Operand::from_cbuf(2, 0), Operand::constant(1)],
        )));
        b2.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BRANCH_IF_FALSE,
            None,
            vec![cond_b],
        )));
        b2.set_next(Some(3));

        // Block 3 (guarded by cond_b, uses phi)
        let mut b3 = BasicBlock::new();
        b3.index = 3;
        b3.predecessors.push(2);

        let mut phi = PhiNode::new(phi_dest);
        phi.add_source(2, handle_b);
        phi.add_source(1, handle_a);

        let blocks = vec![b0, b1, b2, b3];
        let resolved = find_last_operation(phi_dest, &blocks, 3, &[phi], true);
        assert_eq!(resolved, handle_a);
    }

    #[test]
    fn find_last_operation_resolves_conditional_select_via_dominating_branch() {
        let pred = Operand::local(10);
        let sel_dest = Operand::local(11);
        let handle_true = Operand::from_cbuf(2, 20);
        let handle_false = Operand::constant(0);

        // Block 0: sel_dest = ConditionalSelect(pred, c[2][20], 0);
        //          BranchIfFalse(pred) -> next=1 (pred==true), branch=2 (pred==false)
        let mut b0 = BasicBlock::new();
        b0.index = 0;
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::CONDITIONAL_SELECT,
            Some(sel_dest),
            vec![pred, handle_true, handle_false],
        )));
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BRANCH_IF_FALSE,
            None,
            vec![pred],
        )));
        b0.set_next(Some(1));
        b0.set_branch(Some(2));

        let mut b1 = BasicBlock::new();
        b1.index = 1;
        b1.predecessors.push(0);

        let mut b2 = BasicBlock::new();
        b2.index = 2;
        b2.predecessors.push(0);

        let blocks = vec![b0, b1, b2];
        assert_eq!(
            find_last_operation(sel_dest, &blocks, 1, &[], true),
            handle_true
        );
        assert_eq!(
            find_last_operation(sel_dest, &blocks, 2, &[], true),
            handle_false
        );
    }
}
