//! Algebraic simplification pass.
//!
//! Eliminates identity operations such as `x + 0 -> x`, `x & ~0 -> x`,
//! `x * 1 -> x`, constant conditional selects, etc.

use crate::ir::{Instruction, Operand, OperandType, Operation};

/// All bits set (signed -1).
const ALL_ONES: i32 = !0;

/// Runs algebraic simplification on a single operation.
///
/// Replaces identity/absorbing patterns with `Copy` instructions.
pub fn run_pass(operation: &mut Operation) {
    match operation.inst {
        Instruction::ADD | Instruction::BITWISE_EXCLUSIVE_OR => {
            try_eliminate_binary_op_commutative(operation, 0);
        }
        Instruction::BITWISE_AND => try_eliminate_bitwise_and(operation),
        Instruction::BITWISE_OR => try_eliminate_bitwise_or(operation),
        Instruction::CONDITIONAL_SELECT => try_eliminate_conditional_select(operation),
        Instruction::DIVIDE => try_eliminate_binary_op_y(operation, 1),
        Instruction::MULTIPLY => try_eliminate_binary_op_commutative(operation, 1),
        Instruction::SHIFT_LEFT
        | Instruction::SHIFT_RIGHT_S32
        | Instruction::SHIFT_RIGHT_U32
        | Instruction::SUBTRACT => try_eliminate_binary_op_y(operation, 0),
        _ => {}
    }
}

/// `x & ~0 -> x`, `~0 & y -> y`, `x & 0 -> 0`, `0 & y -> 0`.
fn try_eliminate_bitwise_and(operation: &mut Operation) {
    let x = operation.sources[0];
    let y = operation.sources[1];

    if is_const_equal(x, ALL_ONES) {
        operation.turn_into_copy(y);
    } else if is_const_equal(y, ALL_ONES) {
        operation.turn_into_copy(x);
    } else if is_const_equal(x, 0) || is_const_equal(y, 0) {
        operation.turn_into_copy(Operand::constant(0));
    }
}

/// `0 | y -> y`, `x | 0 -> x`, `~0 | y -> ~0`, `x | ~0 -> ~0`.
fn try_eliminate_bitwise_or(operation: &mut Operation) {
    let x = operation.sources[0];
    let y = operation.sources[1];

    if is_const_equal(x, 0) {
        operation.turn_into_copy(y);
    } else if is_const_equal(y, 0) {
        operation.turn_into_copy(x);
    } else if is_const_equal(x, ALL_ONES) || is_const_equal(y, ALL_ONES) {
        operation.turn_into_copy(Operand::constant(ALL_ONES));
    }
}

/// Eliminates a binary op where only the right operand being `comparand`
/// makes it an identity (e.g. `x / 1 -> x`, `x - 0 -> x`).
fn try_eliminate_binary_op_y(operation: &mut Operation, comparand: i32) {
    let x = operation.sources[0];
    let y = operation.sources[1];

    if is_const_equal(y, comparand) {
        operation.turn_into_copy(x);
    }
}

/// Eliminates a commutative binary op where either operand being
/// `comparand` makes it an identity (e.g. `x + 0`, `0 + y`, `x * 1`).
fn try_eliminate_binary_op_commutative(operation: &mut Operation, comparand: i32) {
    let x = operation.sources[0];
    let y = operation.sources[1];

    if is_const_equal(x, comparand) {
        operation.turn_into_copy(y);
    } else if is_const_equal(y, comparand) {
        operation.turn_into_copy(x);
    }
}

/// Folds constant conditional selects: `cond ? x : y` where `cond` is
/// a known constant.
fn try_eliminate_conditional_select(operation: &mut Operation) {
    let cond = operation.sources[0];

    if cond.op_type != OperandType::Constant {
        return;
    }

    let src_index = if cond.value != 0 { 1 } else { 2 };
    let source = operation.sources[src_index];
    operation.turn_into_copy(source);
}

/// Returns `true` if the operand is a constant equal to `comparand`.
const fn is_const_equal(operand: Operand, comparand: i32) -> bool {
    operand.op_type as u8 == OperandType::Constant as u8 && operand.value == comparand
}
