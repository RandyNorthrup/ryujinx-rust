// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Constant folding pass.
//!
//! Evaluates operations with all-constant sources at compile time,
//! replacing them with `Copy` of a constant result.

use crate::intermediate_repr::{
    Comparison, Instruction, OperandId, OperandKind, OperandType, OperationId,
};
use crate::translation::ControlFlowGraph;

/// Try to constant-fold a single operation.
///
/// If all sources are constants and the instruction is foldable,
/// the operation is turned into a `Copy` of the computed constant.
pub fn run_pass(cfg: &mut ControlFlowGraph, op_id: OperationId) {
    let op = cfg.operation(op_id);
    let dest = op.destination();
    if dest.is_none() || op.sources.is_empty() {
        return;
    }

    // Check all sources are constants.
    let sources: Vec<OperandId> = op.sources.clone();
    for &src in &sources {
        if cfg.operand(src).kind != OperandKind::Constant {
            return;
        }
    }

    let dest_ty = cfg.operand(dest).ty;
    let inst = cfg.operation(op_id).instruction;

    let folded = fold(cfg, inst, dest_ty, &sources);
    if let Some(value) = folded {
        let const_id = cfg.alloc_const(dest_ty, value);
        cfg.operation_mut(op_id).turn_into_copy(const_id);
    }
}

/// Attempt to evaluate the instruction and return a constant result.
#[allow(clippy::too_many_lines)]
fn fold(
    cfg: &ControlFlowGraph,
    inst: Instruction,
    ty: OperandType,
    sources: &[OperandId],
) -> Option<u64> {
    let s0 = cfg.operand(sources[0]).value;
    let s1 = if sources.len() > 1 {
        cfg.operand(sources[1]).value
    } else {
        0
    };

    match inst {
        Instruction::Add => {
            // Skip if either source is relocatable.
            if cfg.operand(sources[0]).is_relocatable()
                || (sources.len() > 1 && cfg.operand(sources[1]).is_relocatable())
            {
                return None;
            }
            Some(eval_binary(
                ty,
                s0,
                s1,
                i32::wrapping_add,
                i64::wrapping_add,
            ))
        }
        Instruction::BitwiseAnd => Some(eval_binary(ty, s0, s1, |a, b| a & b, |a, b| a & b)),
        Instruction::BitwiseExclusiveOr => {
            Some(eval_binary(ty, s0, s1, |a, b| a ^ b, |a, b| a ^ b))
        }
        Instruction::BitwiseNot => Some(eval_unary(ty, s0, |a| !a, |a| !a)),
        Instruction::BitwiseOr => Some(eval_binary(ty, s0, s1, |a, b| a | b, |a, b| a | b)),
        Instruction::Copy => Some(eval_unary(ty, s0, |a| a, |a| a)),
        Instruction::ConvertI64ToI32 => {
            if ty == OperandType::I32 {
                Some(s0 & 0xFFFF_FFFF)
            } else {
                None
            }
        }
        Instruction::Compare => {
            if ty != OperandType::I32 || sources.len() < 3 {
                return None;
            }
            let src0_ty = cfg.operand(sources[0]).ty;
            let src1_ty = cfg.operand(sources[1]).ty;
            if src0_ty != OperandType::I32 || src1_ty != OperandType::I32 {
                return None;
            }
            let comp_val = cfg.operand(sources[2]).value;
            let comp = comparison_from_u64(comp_val)?;
            let x = s0 as i32;
            let y = s1 as i32;
            let result = match comp {
                Comparison::Equal => i32::from(x == y),
                Comparison::NotEqual => i32::from(x != y),
                Comparison::Greater => i32::from(x > y),
                Comparison::LessOrEqual => i32::from(x <= y),
                Comparison::GreaterUi => i32::from((x as u32) > (y as u32)),
                Comparison::LessOrEqualUi => i32::from((x as u32) <= (y as u32)),
                Comparison::GreaterOrEqual => i32::from(x >= y),
                Comparison::Less => i32::from(x < y),
                Comparison::GreaterOrEqualUi => i32::from((x as u32) >= (y as u32)),
                Comparison::LessUi => i32::from((x as u32) < (y as u32)),
            };
            Some(result as u64)
        }
        Instruction::Divide => Some(eval_binary(
            ty,
            s0,
            s1,
            |x, y| if y != 0 { x.wrapping_div(y) } else { 0 },
            |x, y| if y != 0 { x.wrapping_div(y) } else { 0 },
        )),
        Instruction::DivideUI => Some(eval_binary(
            ty,
            s0,
            s1,
            |x, y| {
                if y != 0 {
                    ((x as u32) / (y as u32)) as i32
                } else {
                    0
                }
            },
            |x, y| {
                if y != 0 {
                    ((x as u64) / (y as u64)) as i64
                } else {
                    0
                }
            },
        )),
        Instruction::Multiply => Some(eval_binary(
            ty,
            s0,
            s1,
            i32::wrapping_mul,
            i64::wrapping_mul,
        )),
        Instruction::Negate => Some(eval_unary(ty, s0, i32::wrapping_neg, i64::wrapping_neg)),
        Instruction::ShiftLeft => Some(eval_binary(
            ty,
            s0,
            s1,
            |a, b| a.wrapping_shl(b as u32),
            |a, b| a.wrapping_shl(b as u32),
        )),
        Instruction::ShiftRightSI => Some(eval_binary(
            ty,
            s0,
            s1,
            |a, b| a.wrapping_shr(b as u32),
            |a, b| a.wrapping_shr(b as u32),
        )),
        Instruction::ShiftRightUI => Some(eval_binary(
            ty,
            s0,
            s1,
            |a, b| ((a as u32).wrapping_shr(b as u32)) as i32,
            |a, b| ((a as u64).wrapping_shr(b as u32)) as i64,
        )),
        Instruction::SignExtend8 => Some(eval_unary(
            ty,
            s0,
            |a| i32::from(a as i8),
            |a| i64::from(a as i8),
        )),
        Instruction::SignExtend16 => Some(eval_unary(
            ty,
            s0,
            |a| i32::from(a as i16),
            |a| i64::from(a as i16),
        )),
        Instruction::SignExtend32 => Some(eval_unary(ty, s0, |a| a, |a| i64::from(a as i32))),
        Instruction::ZeroExtend8 => Some(eval_unary(
            ty,
            s0,
            |a| i32::from(a as u8),
            |a| i64::from(a as u8),
        )),
        Instruction::ZeroExtend16 => Some(eval_unary(
            ty,
            s0,
            |a| i32::from(a as u16),
            |a| i64::from(a as u16),
        )),
        Instruction::ZeroExtend32 => Some(eval_unary(ty, s0, |a| a, |a| i64::from(a as u32))),
        Instruction::Subtract => Some(eval_binary(
            ty,
            s0,
            s1,
            i32::wrapping_sub,
            i64::wrapping_sub,
        )),
        _ => None,
    }
}

fn eval_unary(ty: OperandType, s: u64, f32_op: fn(i32) -> i32, f64_op: fn(i64) -> i64) -> u64 {
    match ty {
        OperandType::I32 => u64::from(f32_op(s as i32) as u32),
        OperandType::I64 => f64_op(s as i64) as u64,
        _ => s,
    }
}

fn eval_binary(
    ty: OperandType,
    s0: u64,
    s1: u64,
    f32_op: fn(i32, i32) -> i32,
    f64_op: fn(i64, i64) -> i64,
) -> u64 {
    match ty {
        OperandType::I32 => u64::from(f32_op(s0 as i32, s1 as i32) as u32),
        OperandType::I64 => f64_op(s0 as i64, s1 as i64) as u64,
        _ => s0,
    }
}

const fn comparison_from_u64(v: u64) -> Option<Comparison> {
    match v {
        0 => Some(Comparison::Equal),
        1 => Some(Comparison::NotEqual),
        2 => Some(Comparison::Greater),
        3 => Some(Comparison::LessOrEqual),
        4 => Some(Comparison::GreaterUi),
        5 => Some(Comparison::LessOrEqualUi),
        6 => Some(Comparison::GreaterOrEqual),
        7 => Some(Comparison::Less),
        8 => Some(Comparison::GreaterOrEqualUi),
        9 => Some(Comparison::LessUi),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::{BasicBlock, BasicBlockId, OperandData, OperationData};
    use crate::translation::ControlFlowGraph;

    fn make_cfg_with_const_add() -> (ControlFlowGraph, OperationId) {
        // Create operands: two constants (5 and 3) and a destination local.
        let op0 = OperandData::new(OperandKind::Constant, OperandType::I32, 5);
        let op1 = OperandData::new(OperandKind::Constant, OperandType::I32, 3);
        let dest = OperandData::new(OperandKind::LocalVariable, OperandType::I32, 0);

        let s0 = OperandId::new(0);
        let s1 = OperandId::new(1);
        let d = OperandId::new(2);

        let add_op = OperationData {
            instruction: Instruction::Add,
            sources: vec![s0, s1],
            destinations: vec![d],
            ..OperationData::default()
        };

        let op_id = OperationId::new(0);
        let mut block = BasicBlock::new(0);
        block.operations_first = op_id;
        block.operations_last = op_id;
        block.operations_count = 1;

        let b0 = BasicBlockId::new(0);
        let cfg = ControlFlowGraph::new(
            vec![op0, op1, dest],
            vec![add_op],
            vec![block],
            b0,
            b0,
            b0,
            1,
            0,
        );
        (cfg, op_id)
    }

    #[test]
    fn constant_fold_add() {
        let (mut cfg, op_id) = make_cfg_with_const_add();
        run_pass(&mut cfg, op_id);

        // Should be turned into Copy of constant 8
        let op = cfg.operation(op_id);
        assert_eq!(op.instruction, Instruction::Copy);
        assert_eq!(op.sources.len(), 1);
        let result = cfg.operand(op.sources[0]);
        assert_eq!(result.kind, OperandKind::Constant);
        assert_eq!(result.value, 8); // 5 + 3
    }
}
