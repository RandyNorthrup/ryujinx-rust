// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! XMAD optimizer.
//!
//! Recognises the XMAD multiply-add pattern emitted by the Maxwell shader
//! compiler and replaces it with plain `Multiply` / `Add` operations.
//!
//! The pattern matching walks operand def chains via a block-local def map
//! (`LocalVariable` id -> operation index).

use std::collections::HashMap;

use crate::ir::{BasicBlock, Instruction, IrNode, Operand, OperandType, Operation};
use crate::translation::emitter_context;

/// Runs the XMAD optimisation over `block`.
pub fn run_pass(block: &mut BasicBlock) {
    let def_map = build_def_map(block);
    let rewrites = collect_rewrites(block, &def_map);
    apply_rewrites(block, rewrites);
}

/// Build `LocalVariable.value -> operation_index` map.
fn build_def_map(block: &BasicBlock) -> HashMap<i32, usize> {
    let mut m = HashMap::new();
    for (i, node) in block.operations.iter().enumerate() {
        if let Some(d) = node.dest() {
            if d.op_type == OperandType::LocalVariable {
                m.insert(d.value, i);
            }
        }
    }
    m
}

/// Lookup defining operation for a `LocalVariable`.
fn def_op<'a>(
    block: &'a BasicBlock,
    dm: &HashMap<i32, usize>,
    op: Operand,
) -> Option<&'a Operation> {
    if op.op_type != OperandType::LocalVariable {
        return None;
    }
    let &idx = dm.get(&op.value)?;
    block.operations[idx].as_operation()
}

/// Rewrite descriptor: index of the original add, and replacement ops.
struct Rewrite {
    node_idx: usize,
    x: Operand,
    y: Operand,
    addend: Option<Operand>,
    dest: Operand,
}

/// Scan for XMAD patterns.
fn collect_rewrites(block: &BasicBlock, dm: &HashMap<i32, usize>) -> Vec<Rewrite> {
    let mut out = Vec::new();
    for (idx, node) in block.operations.iter().enumerate() {
        let Some(op) = node.as_operation() else {
            continue;
        };
        if let Some((x, y, addend)) = try_match_xmad(block, dm, op) {
            let Some(dest) = op.dest().copied() else {
                continue;
            };
            out.push(Rewrite {
                node_idx: idx,
                x,
                y,
                addend,
                dest,
            });
        }
    }
    out
}

/// Apply rewrites in reverse order. Replace original node and insert new ops.
fn apply_rewrites(block: &mut BasicBlock, rewrites: Vec<Rewrite>) {
    for rw in rewrites.into_iter().rev() {
        // Remove original node.
        block.operations.remove(rw.node_idx);

        if let Some(addend) = rw.addend {
            let temp = emitter_context::local();
            let mul_op = Operation::with_dest(Instruction::MULTIPLY, Some(temp), vec![rw.x, rw.y]);
            let add_op = Operation::with_dest(Instruction::ADD, Some(rw.dest), vec![temp, addend]);
            block.operations.insert(rw.node_idx, IrNode::Op(mul_op));
            block.operations.insert(rw.node_idx + 1, IrNode::Op(add_op));
        } else {
            let mul_op =
                Operation::with_dest(Instruction::MULTIPLY, Some(rw.dest), vec![rw.x, rw.y]);
            block.operations.insert(rw.node_idx, IrNode::Op(mul_op));
        }
    }
}

// ---------- pattern matching ----------

fn try_match_xmad(
    block: &BasicBlock,
    dm: &HashMap<i32, usize>,
    op: &Operation,
) -> Option<(Operand, Operand, Option<Operand>)> {
    try_match_32x32(block, dm, op).or_else(|| try_match_32x16(block, dm, op))
}

/// 32x32 XMAD pattern:
/// `result = highTimesHigh + (lowTimesLow + lowTimesHigh)`
fn try_match_32x32(
    block: &BasicBlock,
    dm: &HashMap<i32, usize>,
    op: &Operation,
) -> Option<(Operand, Operand, Option<Operand>)> {
    if op.inst != Instruction::ADD {
        return None;
    }
    let src1 = *op.source(0);
    let src2 = *op.source(1);

    let add_op = def_op(block, dm, src2)?;
    if add_op.inst != Instruction::ADD {
        return None;
    }

    let low_low_result = get_copy_source(block, dm, *add_op.source(0));
    let low_low_op = def_op(block, dm, low_low_result)?;
    let (x, y, addend) = try_match_low_times_low(block, dm, low_low_op)?;

    let shifted = get_shifted_16_source(block, dm, *add_op.source(1), Instruction::SHIFT_LEFT)?;
    let low_high_result = get_copy_source(block, dm, shifted);
    let low_high_op = def_op(block, dm, low_high_result)?;
    if !try_match_low_times_high(block, dm, low_high_op, x, y) {
        return None;
    }

    let high_high_op = def_op(block, dm, src1)?;
    if !try_match_high_times_high(block, dm, high_high_op, x, low_high_result) {
        return None;
    }

    Some((x, y, addend))
}

/// 32x16 XMAD pattern (y fits in 16 bits):
/// `result = highTimesLow + lowTimesLow`
fn try_match_32x16(
    block: &BasicBlock,
    dm: &HashMap<i32, usize>,
    op: &Operation,
) -> Option<(Operand, Operand, Option<Operand>)> {
    if op.inst != Instruction::ADD {
        return None;
    }
    let src1 = *op.source(0);
    let src2 = *op.source(1);

    let low_low_result = get_copy_source(block, dm, src2);
    let low_low_op = def_op(block, dm, low_low_result)?;
    let (x, y, addend) = try_match_low_times_low(block, dm, low_low_op)?;

    let high_low_op = def_op(block, dm, src1)?;
    if !try_match_high_times_low(block, dm, high_low_op, x, y) {
        return None;
    }

    // y must fit in 16 bits.
    if y.op_type != OperandType::Constant || (y.value & 0xFFFF) != y.value {
        return None;
    }

    Some((x, y, addend))
}

/// `lowTimesLow = (x & 0xFFFF) * (y & 0xFFFF) [+ addend]`
fn try_match_low_times_low<'a>(
    block: &'a BasicBlock,
    dm: &HashMap<i32, usize>,
    mut op: &'a Operation,
) -> Option<(Operand, Operand, Option<Operand>)> {
    let mut addend = None;

    if op.inst == Instruction::ADD {
        let inner = def_op(block, dm, *op.source(0))?;
        addend = Some(*op.source(1));
        op = inner;
    }

    if op.inst != Instruction::MULTIPLY {
        return None;
    }

    let s1 = get_masked_16_source(block, dm, *op.source(0))?;
    let s2 = get_masked_16_source(block, dm, *op.source(1))?;

    Some((s1, s2, addend))
}

/// `lowTimesHigh = (xLow * yHigh) | (y << 16)`
fn try_match_low_times_high(
    block: &BasicBlock,
    dm: &HashMap<i32, usize>,
    op: &Operation,
    x: Operand,
    y: Operand,
) -> bool {
    if op.inst != Instruction::BITWISE_OR {
        return false;
    }

    let Some(mul_result) = get_masked_16_source(block, dm, *op.source(0)) else {
        return false;
    };
    let mul_result = get_copy_source(block, dm, mul_result);
    let Some(mul_op) = def_op(block, dm, mul_result) else {
        return false;
    };
    if mul_op.inst != Instruction::MULTIPLY {
        return false;
    }
    if get_masked_16_source(block, dm, *mul_op.source(0)) != Some(x) {
        return false;
    }
    if get_shifted_16_source(block, dm, *mul_op.source(1), Instruction::SHIFT_RIGHT_U32) != Some(y)
    {
        return false;
    }
    get_shifted_16_source(block, dm, *op.source(1), Instruction::SHIFT_LEFT) == Some(y)
}

/// `highTimesLow = (x >> 16) * (y & 0xFFFF) << 16`
fn try_match_high_times_low(
    block: &BasicBlock,
    dm: &HashMap<i32, usize>,
    op: &Operation,
    x: Operand,
    y: Operand,
) -> bool {
    if op.inst != Instruction::SHIFT_LEFT || !is_const(*op.source(1), 16) {
        return false;
    }
    let Some(mul_op) = def_op(block, dm, *op.source(0)) else {
        return false;
    };
    if mul_op.inst != Instruction::MULTIPLY {
        return false;
    }
    if get_shifted_16_source(block, dm, *mul_op.source(0), Instruction::SHIFT_RIGHT_U32) != Some(x)
    {
        return false;
    }
    let Some(s2) = get_masked_16_source(block, dm, *mul_op.source(1)) else {
        return false;
    };
    s2.op_type == y.op_type && s2.value == y.value
}

/// `highTimesHigh = (x >> 16) * (lowTimesHighResult >> 16) << 16`
fn try_match_high_times_high(
    block: &BasicBlock,
    dm: &HashMap<i32, usize>,
    op: &Operation,
    x: Operand,
    low_times_high_result: Operand,
) -> bool {
    if op.inst != Instruction::SHIFT_LEFT || !is_const(*op.source(1), 16) {
        return false;
    }
    let Some(mul_op) = def_op(block, dm, *op.source(0)) else {
        return false;
    };
    if mul_op.inst != Instruction::MULTIPLY {
        return false;
    }
    if get_shifted_16_source(block, dm, *mul_op.source(0), Instruction::SHIFT_RIGHT_U32) != Some(x)
    {
        return false;
    }
    let Some(shifted) =
        get_shifted_16_source(block, dm, *mul_op.source(1), Instruction::SHIFT_RIGHT_U32)
    else {
        return false;
    };
    get_copy_source(block, dm, shifted) == low_times_high_result
}

// ---------- helpers ----------

/// `value & 0xFFFF` -- returns the source before the mask.
fn get_masked_16_source(
    block: &BasicBlock,
    dm: &HashMap<i32, usize>,
    value: Operand,
) -> Option<Operand> {
    let mask_op = def_op(block, dm, value)?;
    if mask_op.inst != Instruction::BITWISE_AND
        || !is_const(*mask_op.source(1), i32::from(u16::MAX))
    {
        return None;
    }
    Some(*mask_op.source(0))
}

/// `value >> 16` or `value << 16` -- returns the source before the shift.
fn get_shifted_16_source(
    block: &BasicBlock,
    dm: &HashMap<i32, usize>,
    value: Operand,
    shift_inst: Instruction,
) -> Option<Operand> {
    let shift_op = def_op(block, dm, value)?;
    if shift_op.inst != shift_inst || !is_const(*shift_op.source(1), 16) {
        return None;
    }
    Some(*shift_op.source(0))
}

/// Follow copy chains (`Copy` or `Add x, 0`).
fn get_copy_source(block: &BasicBlock, dm: &HashMap<i32, usize>, mut value: Operand) -> Operand {
    while let Some(op) = def_op(block, dm, value) {
        if is_copy(op) {
            value = *op.source(0);
        } else {
            break;
        }
    }
    value
}

fn is_copy(op: &Operation) -> bool {
    op.inst == Instruction::COPY || (op.inst == Instruction::ADD && is_const(*op.source(1), 0))
}

fn is_const(operand: Operand, value: i32) -> bool {
    operand.op_type == OperandType::Constant && operand.value == value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xmad_rewrite_allocates_unique_local_ids_via_emitter_context() {
        // Build a 32x16 XMAD pattern with addend:
        //   x_lo = x & 0xFFFF
        //   y_lo = 96 & 0xFFFF
        //   mul0 = x_lo * y_lo
        //   ll   = mul0 + 16
        //   x_hi = x >> 16
        //   y_lo2 = 96 & 0xFFFF
        //   mul1 = x_hi * y_lo2
        //   hl   = mul1 << 16
        //   res  = hl + ll
        let x = emitter_context::local();
        let y = Operand::constant(96);
        let addend = Operand::constant(16);

        let x_lo = emitter_context::local();
        let y_lo = emitter_context::local();
        let mul0 = emitter_context::local();
        let ll = emitter_context::local();
        let x_hi = emitter_context::local();
        let y_lo2 = emitter_context::local();
        let mul1 = emitter_context::local();
        let hl = emitter_context::local();
        let res = emitter_context::local();

        let mut block = BasicBlock::new();
        block.operations = vec![
            IrNode::Op(Operation::with_dest(
                Instruction::BITWISE_AND,
                Some(x_lo),
                vec![x, Operand::constant(0xFFFF)],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::BITWISE_AND,
                Some(y_lo),
                vec![y, Operand::constant(0xFFFF)],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::MULTIPLY,
                Some(mul0),
                vec![x_lo, y_lo],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::ADD,
                Some(ll),
                vec![mul0, addend],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::SHIFT_RIGHT_U32,
                Some(x_hi),
                vec![x, Operand::constant(16)],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::BITWISE_AND,
                Some(y_lo2),
                vec![y, Operand::constant(0xFFFF)],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::MULTIPLY,
                Some(mul1),
                vec![x_hi, y_lo2],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::SHIFT_LEFT,
                Some(hl),
                vec![mul1, Operand::constant(16)],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::ADD,
                Some(res),
                vec![hl, ll],
            )),
        ];

        run_pass(&mut block);

        // The rewritten tail must be: temp = x * 96; res = temp + 16.
        let len = block.operations.len();
        let mul_op = block.operations[len - 2].as_operation().expect("mul op");
        let add_op = block.operations[len - 1].as_operation().expect("add op");
        assert_eq!(mul_op.inst, Instruction::MULTIPLY);
        assert_eq!(add_op.inst, Instruction::ADD);
        let temp = mul_op.dest().copied().expect("temp dest");
        assert_eq!(*add_op.source(0), temp);
        assert_eq!(*add_op.source(1), addend);
        assert_eq!(add_op.dest().copied(), Some(res));

        // Subsequent emitter_context::local() calls (e.g., global_to_storage) must
        // never collide with `temp`.
        let next_from_later_pass = emitter_context::local();
        assert_ne!(
            temp, next_from_later_pass,
            "xmad_optimizer temp local must not collide with later emitter_context::local() allocations"
        );
    }
}
