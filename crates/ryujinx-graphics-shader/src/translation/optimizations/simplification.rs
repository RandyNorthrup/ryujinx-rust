// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Algebraic simplification pass.
//!
//! Eliminates identity operations such as `x + 0 -> x`, `x & ~0 -> x`,
//! `x * 1 -> x`, constant conditional selects, etc.

use std::collections::HashSet;
use std::hash::BuildHasher;

use crate::ir::{Instruction, Operand, OperandType, Operation};

/// All bits set (signed -1).
const ALL_ONES: i32 = !0;

/// Runs algebraic simplification on a single operation.
///
/// Replaces identity/absorbing patterns with `Copy` instructions.
/// `comparison_defs` lists local-variable IDs defined by comparison operations
/// so redundant `CompareNotEqual(cmp, 0)` patterns can be folded to `Copy(cmp)`.
pub fn run_pass<S: BuildHasher>(operation: &mut Operation, comparison_defs: &HashSet<i32, S>) {
    match operation.inst {
        Instruction::ADD | Instruction::BITWISE_EXCLUSIVE_OR => {
            try_eliminate_binary_op_commutative(operation, 0);
        }
        Instruction::BITWISE_AND => try_eliminate_bitwise_and(operation),
        Instruction::BITWISE_OR => try_eliminate_bitwise_or(operation),
        Instruction::COMPARE_NOT_EQUAL => {
            try_eliminate_compare_not_equal(operation, comparison_defs);
        }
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

/// Comparison instructions return `0` when false and `-1` when true, so
/// `CompareNotEqual(cmp, 0)` (or `CompareNotEqual(0, cmp)`) is redundant and
/// folds directly into `Copy(cmp)`. Mirrors C# `TryEliminateCompareNotEqual`.
fn try_eliminate_compare_not_equal<S: BuildHasher>(
    operation: &mut Operation,
    comparison_defs: &HashSet<i32, S>,
) {
    let mut lhs = operation.sources[0];
    let mut rhs = operation.sources[1];

    if lhs.op_type == OperandType::Constant {
        std::mem::swap(&mut lhs, &mut rhs);
    }

    if rhs.op_type != OperandType::Constant || rhs.value != 0 {
        return;
    }

    if lhs.op_type != OperandType::LocalVariable || !comparison_defs.contains(&lhs.value) {
        return;
    }

    operation.turn_into_copy(lhs);
}

/// Folds constant or identical conditional selects: `cond ? x : y` where
/// `x == y` or `cond` is a known constant.
fn try_eliminate_conditional_select(operation: &mut Operation) {
    if operation.sources[1] == operation.sources[2] {
        operation.turn_into_copy(operation.sources[1]);
        return;
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_not_equal_zero_of_comparison_folds_to_copy() {
        let mut defs = HashSet::new();
        defs.insert(7);

        let mut op = Operation::with_dest(
            Instruction::COMPARE_NOT_EQUAL,
            Some(Operand::local(8)),
            vec![Operand::local(7), Operand::constant(0)],
        );
        run_pass(&mut op, &defs);
        assert_eq!(op.inst, Instruction::COPY);
        assert_eq!(op.sources, vec![Operand::local(7)]);

        // Commutative form: 0 != cmp.
        let mut op_comm = Operation::with_dest(
            Instruction::COMPARE_NOT_EQUAL,
            Some(Operand::local(9)),
            vec![Operand::constant(0), Operand::local(7)],
        );
        run_pass(&mut op_comm, &defs);
        assert_eq!(op_comm.inst, Instruction::COPY);
        assert_eq!(op_comm.sources, vec![Operand::local(7)]);
    }

    #[test]
    fn compare_not_equal_non_comparison_or_nonzero_preserved() {
        let mut defs = HashSet::new();
        defs.insert(7);

        // Non-comparison local must not be simplified.
        let mut op_other = Operation::with_dest(
            Instruction::COMPARE_NOT_EQUAL,
            Some(Operand::local(10)),
            vec![Operand::local(42), Operand::constant(0)],
        );
        run_pass(&mut op_other, &defs);
        assert_eq!(op_other.inst, Instruction::COMPARE_NOT_EQUAL);

        // Comparing against non-zero constant must not be simplified.
        let mut op_nonzero = Operation::with_dest(
            Instruction::COMPARE_NOT_EQUAL,
            Some(Operand::local(11)),
            vec![Operand::local(7), Operand::constant(1)],
        );
        run_pass(&mut op_nonzero, &defs);
        assert_eq!(op_nonzero.inst, Instruction::COMPARE_NOT_EQUAL);
    }

    #[test]
    fn conditional_select_with_identical_arms_folds_to_copy() {
        let defs: HashSet<i32> = HashSet::new();
        let mut op = Operation::with_dest(
            Instruction::CONDITIONAL_SELECT,
            Some(Operand::local(5)),
            vec![Operand::local(1), Operand::local(2), Operand::local(2)],
        );
        run_pass(&mut op, &defs);
        assert_eq!(op.inst, Instruction::COPY);
        assert_eq!(op.sources, vec![Operand::local(2)]);
    }
}
