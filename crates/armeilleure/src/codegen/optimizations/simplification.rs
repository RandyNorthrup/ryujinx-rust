// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Algebraic simplification pass.
//!
//! Recognizes patterns like `x + 0 == x`, `x & 0xFF..FF == x`,
//! `x ^ x == 0` etc. and turns the operation into a simple `Copy`.

use crate::intermediate_repr::{Instruction, OperandId, OperandKind, OperandType, OperationId};
use crate::translation::ControlFlowGraph;

/// Try to simplify a single operation.
pub fn run_pass(cfg: &mut ControlFlowGraph, op_id: OperationId) {
    let inst = cfg.operation(op_id).instruction;

    match inst {
        Instruction::Add => {
            let sources: Vec<OperandId> = cfg.operation(op_id).sources.clone();
            if sources.len() >= 2 {
                if cfg.operand(sources[0]).is_relocatable()
                    || cfg.operand(sources[1]).is_relocatable()
                {
                    return;
                }
                try_eliminate_binary_commutative(cfg, op_id, 0);
            }
        }
        Instruction::BitwiseAnd => try_eliminate_bitwise_and(cfg, op_id),
        Instruction::BitwiseOr => try_eliminate_bitwise_or(cfg, op_id),
        Instruction::BitwiseExclusiveOr => try_eliminate_bitwise_xor(cfg, op_id),
        Instruction::ConditionalSelect => try_eliminate_conditional_select(cfg, op_id),
        Instruction::Divide => try_eliminate_binary_op_y(cfg, op_id, 1),
        Instruction::Multiply => try_eliminate_binary_commutative(cfg, op_id, 1),
        Instruction::ShiftLeft
        | Instruction::ShiftRightSI
        | Instruction::ShiftRightUI
        | Instruction::Subtract => try_eliminate_binary_op_y(cfg, op_id, 0),
        _ => {}
    }
}

fn try_eliminate_bitwise_and(cfg: &mut ControlFlowGraph, op_id: OperationId) {
    let sources: Vec<OperandId> = cfg.operation(op_id).sources.clone();
    if sources.len() < 2 {
        return;
    }
    let x = sources[0];
    let y = sources[1];
    let x_ty = cfg.operand(x).ty;
    let y_ty = cfg.operand(y).ty;

    // x & 0xFF..FF == x
    if is_const_equal(cfg, x, all_ones(x_ty)) {
        cfg.operation_mut(op_id).turn_into_copy(y);
    } else if is_const_equal(cfg, y, all_ones(y_ty)) {
        cfg.operation_mut(op_id).turn_into_copy(x);
    } else if is_const_equal(cfg, x, 0) || is_const_equal(cfg, y, 0) {
        let zero = cfg.alloc_const(x_ty, 0);
        cfg.operation_mut(op_id).turn_into_copy(zero);
    }
}

fn try_eliminate_bitwise_or(cfg: &mut ControlFlowGraph, op_id: OperationId) {
    let sources: Vec<OperandId> = cfg.operation(op_id).sources.clone();
    if sources.len() < 2 {
        return;
    }
    let x = sources[0];
    let y = sources[1];
    let x_ty = cfg.operand(x).ty;

    // 0 | y == y
    if is_const_equal(cfg, x, 0) {
        cfg.operation_mut(op_id).turn_into_copy(y);
    } else if is_const_equal(cfg, y, 0) {
        cfg.operation_mut(op_id).turn_into_copy(x);
    } else if is_const_equal(cfg, x, all_ones(x_ty)) || is_const_equal(cfg, y, all_ones(x_ty)) {
        let ones = cfg.alloc_const(x_ty, all_ones(x_ty));
        cfg.operation_mut(op_id).turn_into_copy(ones);
    }
}

fn try_eliminate_bitwise_xor(cfg: &mut ControlFlowGraph, op_id: OperationId) {
    let sources: Vec<OperandId> = cfg.operation(op_id).sources.clone();
    if sources.len() < 2 {
        return;
    }
    let x = sources[0];
    let y = sources[1];
    let x_ty = cfg.operand(x).ty;

    // x ^ x == 0 when x == y (same operand id) and integer type
    if x == y && x_ty.is_integer() {
        let zero = cfg.alloc_const(x_ty, 0);
        cfg.operation_mut(op_id).turn_into_copy(zero);
    } else {
        try_eliminate_binary_commutative(cfg, op_id, 0);
    }
}

fn try_eliminate_binary_op_y(cfg: &mut ControlFlowGraph, op_id: OperationId, comparand: u64) {
    let sources: Vec<OperandId> = cfg.operation(op_id).sources.clone();
    if sources.len() < 2 {
        return;
    }
    let x = sources[0];
    let y = sources[1];

    if is_const_equal(cfg, y, comparand) {
        cfg.operation_mut(op_id).turn_into_copy(x);
    }
}

fn try_eliminate_binary_commutative(
    cfg: &mut ControlFlowGraph,
    op_id: OperationId,
    comparand: u64,
) {
    let sources: Vec<OperandId> = cfg.operation(op_id).sources.clone();
    if sources.len() < 2 {
        return;
    }
    let x = sources[0];
    let y = sources[1];

    if is_const_equal(cfg, x, comparand) {
        cfg.operation_mut(op_id).turn_into_copy(y);
    } else if is_const_equal(cfg, y, comparand) {
        cfg.operation_mut(op_id).turn_into_copy(x);
    }
}

fn try_eliminate_conditional_select(cfg: &mut ControlFlowGraph, op_id: OperationId) {
    let sources: Vec<OperandId> = cfg.operation(op_id).sources.clone();
    if sources.len() < 3 {
        return;
    }
    let cond = sources[0];
    if cfg.operand(cond).kind != OperandKind::Constant {
        return;
    }

    let src_index = if cfg.operand(cond).value != 0 { 1 } else { 2 };
    let source = sources[src_index];
    cfg.operation_mut(op_id).turn_into_copy(source);
}

fn is_const_equal(cfg: &ControlFlowGraph, operand: OperandId, comparand: u64) -> bool {
    let data = cfg.operand(operand);
    data.kind == OperandKind::Constant && data.ty.is_integer() && data.value == comparand
}

fn all_ones(ty: OperandType) -> u64 {
    match ty {
        OperandType::I32 => u64::from(!0u32),
        OperandType::I64 => !0u64,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::{BasicBlock, BasicBlockId, OperandData, OperationData};
    use crate::translation::ControlFlowGraph;

    fn make_cfg(operands: Vec<OperandData>, operations: Vec<OperationData>) -> ControlFlowGraph {
        let mut block = BasicBlock::new(0);
        if !operations.is_empty() {
            block.operations_first = OperationId::new(0);
            block.operations_last = OperationId::new((operations.len() - 1) as u32);
            block.operations_count = operations.len() as u32;
        }
        let b0 = BasicBlockId::new(0);
        ControlFlowGraph::new(operands, operations, vec![block], b0, b0, b0, 1, 0)
    }

    #[test]
    fn simplify_add_zero() {
        // x + 0 => x
        let x = OperandData::new(OperandKind::LocalVariable, OperandType::I32, 0);
        let zero = OperandData::new(OperandKind::Constant, OperandType::I32, 0);
        let dest = OperandData::new(OperandKind::LocalVariable, OperandType::I32, 0);

        let op = OperationData {
            instruction: Instruction::Add,
            sources: vec![OperandId::new(0), OperandId::new(1)],
            destinations: vec![OperandId::new(2)],
            ..OperationData::default()
        };

        let mut cfg = make_cfg(vec![x, zero, dest], vec![op]);
        let op_id = OperationId::new(0);
        run_pass(&mut cfg, op_id);

        assert_eq!(cfg.operation(op_id).instruction, Instruction::Copy);
        assert_eq!(cfg.operation(op_id).sources[0], OperandId::new(0)); // x
    }

    #[test]
    fn simplify_xor_self() {
        // x ^ x => 0
        let x = OperandData::new(OperandKind::LocalVariable, OperandType::I32, 0);
        let dest = OperandData::new(OperandKind::LocalVariable, OperandType::I32, 0);

        let op = OperationData {
            instruction: Instruction::BitwiseExclusiveOr,
            sources: vec![OperandId::new(0), OperandId::new(0)], // x ^ x
            destinations: vec![OperandId::new(1)],
            ..OperationData::default()
        };

        let mut cfg = make_cfg(vec![x, dest], vec![op]);
        let op_id = OperationId::new(0);
        run_pass(&mut cfg, op_id);

        assert_eq!(cfg.operation(op_id).instruction, Instruction::Copy);
        let result_id = cfg.operation(op_id).sources[0];
        assert_eq!(cfg.operand(result_id).kind, OperandKind::Constant);
        assert_eq!(cfg.operand(result_id).value, 0);
    }
}
