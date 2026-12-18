// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Constant folding pass.
//!
//! Evaluates operations whose sources are all constants at compile time,
//! replacing them with a single constant result.

#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::redundant_closure_for_method_calls
)]

use crate::ir::{Instruction, Operand, OperandType, Operation, StorageKind, ir_consts};
use crate::translation::emitter_context;
use crate::translation::resource_manager::ResourceManager;

// FP32-flagged instruction constants.
const FP32_ADD: Instruction = Instruction::FP32.union(Instruction::ADD);
const FP32_CLAMP: Instruction = Instruction::FP32.union(Instruction::CLAMP);
const FP32_COMPARE_EQUAL: Instruction = Instruction::FP32.union(Instruction::COMPARE_EQUAL);
const FP32_COMPARE_GREATER: Instruction = Instruction::FP32.union(Instruction::COMPARE_GREATER);
const FP32_COMPARE_GREATER_OR_EQUAL: Instruction =
    Instruction::FP32.union(Instruction::COMPARE_GREATER_OR_EQUAL);
const FP32_COMPARE_LESS: Instruction = Instruction::FP32.union(Instruction::COMPARE_LESS);
const FP32_COMPARE_LESS_OR_EQUAL: Instruction =
    Instruction::FP32.union(Instruction::COMPARE_LESS_OR_EQUAL);
const FP32_COMPARE_NOT_EQUAL: Instruction = Instruction::FP32.union(Instruction::COMPARE_NOT_EQUAL);
const FP32_DIVIDE: Instruction = Instruction::FP32.union(Instruction::DIVIDE);
const FP32_MULTIPLY: Instruction = Instruction::FP32.union(Instruction::MULTIPLY);
const FP32_NEGATE: Instruction = Instruction::FP32.union(Instruction::NEGATE);
const FP32_SUBTRACT: Instruction = Instruction::FP32.union(Instruction::SUBTRACT);

/// Runs constant folding on a single operation.
///
/// If all sources are constants, the result is computed at compile time
/// and the operation is replaced with a `Copy` of the result.
pub fn run_pass(resource_manager: &ResourceManager, operation: &mut Operation) {
    if !are_all_sources_constant(operation) {
        return;
    }

    match operation.inst {
        Instruction::LOAD => {
            // A constant-buffer load with fully constant indices becomes a
            // `Cbuf` operand copy, so downstream passes (notably the
            // global-to-storage base-address search) see the constant buffer
            // directly (C# `ConstantFolding` `Instruction.Load` case).
            if operation.storage_kind == StorageKind::ConstantBuffer
                && operation.sources_count() == 4
            {
                let binding = operation.source(0).value;
                let field_index = operation.source(1).value;
                if let Some(cbuf_slot) = resource_manager.try_get_constant_buffer_slot(binding) {
                    if field_index == 0 {
                        let vec_index = operation.source(2).value;
                        let elem_index = operation.source(3).value;
                        let cbuf_offset = vec_index * 4 + elem_index;
                        operation.turn_into_copy(emitter_context::cbuf(cbuf_slot, cbuf_offset));
                    }
                }
            }
        }
        Instruction::ADD => eval_binary_i(operation, |x, y| x.wrapping_add(y)),
        Instruction::BIT_COUNT => eval_unary_i(operation, |x| x.count_ones() as i32),
        Instruction::BITWISE_AND => eval_binary_i(operation, |x, y| x & y),
        Instruction::BITWISE_EXCLUSIVE_OR => eval_binary_i(operation, |x, y| x ^ y),
        Instruction::BITWISE_NOT => eval_unary_i(operation, |x| !x),
        Instruction::BITWISE_OR => eval_binary_i(operation, |x, y| x | y),
        Instruction::BITFIELD_EXTRACT_S32 => bitfield_extract_s32(operation),
        Instruction::BITFIELD_EXTRACT_U32 => bitfield_extract_u32(operation),
        Instruction::CLAMP => eval_ternary_i(operation, |x, y, z| x.clamp(y, z)),
        Instruction::CLAMP_U32 => eval_ternary_i(operation, |x, y, z| {
            (x as u32).clamp(y as u32, z as u32) as i32
        }),
        Instruction::COMPARE_EQUAL => eval_binary_cmp(operation, |x, y| x == y),
        Instruction::COMPARE_GREATER => eval_binary_cmp(operation, |x, y| x > y),
        Instruction::COMPARE_GREATER_OR_EQUAL => eval_binary_cmp(operation, |x, y| x >= y),
        Instruction::COMPARE_GREATER_OR_EQUAL_U32 => {
            eval_binary_cmp(operation, |x, y| (x as u32) >= (y as u32));
        }
        Instruction::COMPARE_GREATER_U32 => {
            eval_binary_cmp(operation, |x, y| (x as u32) > (y as u32));
        }
        Instruction::COMPARE_LESS => eval_binary_cmp(operation, |x, y| x < y),
        Instruction::COMPARE_LESS_OR_EQUAL => eval_binary_cmp(operation, |x, y| x <= y),
        Instruction::COMPARE_LESS_OR_EQUAL_U32 => {
            eval_binary_cmp(operation, |x, y| (x as u32) <= (y as u32));
        }
        Instruction::COMPARE_LESS_U32 => {
            eval_binary_cmp(operation, |x, y| (x as u32) < (y as u32));
        }
        Instruction::COMPARE_NOT_EQUAL => eval_binary_cmp(operation, |x, y| x != y),
        Instruction::DIVIDE => eval_binary_i(operation, |x, y| if y != 0 { x / y } else { 0 }),
        Instruction::MAXIMUM => eval_binary_i(operation, |x, y| x.max(y)),
        Instruction::MAXIMUM_U32 => {
            eval_binary_i(operation, |x, y| (x as u32).max(y as u32) as i32);
        }
        Instruction::MINIMUM => eval_binary_i(operation, |x, y| x.min(y)),
        Instruction::MINIMUM_U32 => {
            eval_binary_i(operation, |x, y| (x as u32).min(y as u32) as i32);
        }
        Instruction::MULTIPLY => eval_binary_i(operation, |x, y| x.wrapping_mul(y)),
        Instruction::NEGATE => eval_unary_i(operation, |x| x.wrapping_neg()),
        Instruction::SHIFT_LEFT => eval_binary_i(operation, |x, y| x.wrapping_shl(y as u32)),
        Instruction::SHIFT_RIGHT_S32 => {
            eval_binary_i(operation, |x, y| x.wrapping_shr(y as u32));
        }
        Instruction::SHIFT_RIGHT_U32 => {
            eval_binary_i(operation, |x, y| (x as u32).wrapping_shr(y as u32) as i32);
        }
        Instruction::SUBTRACT => eval_binary_i(operation, |x, y| x.wrapping_sub(y)),
        Instruction::UNPACK_HALF_2X16 => unpack_half2x16(operation),
        inst if inst == FP32_ADD => eval_binary_f(operation, |x, y| x + y),
        inst if inst == FP32_CLAMP => eval_ternary_f(operation, |x, y, z| x.clamp(y, z)),
        inst if inst == FP32_COMPARE_EQUAL => eval_binary_fcmp(operation, |x, y| x == y),
        inst if inst == FP32_COMPARE_GREATER => eval_binary_fcmp(operation, |x, y| x > y),
        inst if inst == FP32_COMPARE_GREATER_OR_EQUAL => {
            eval_binary_fcmp(operation, |x, y| x >= y);
        }
        inst if inst == FP32_COMPARE_LESS => eval_binary_fcmp(operation, |x, y| x < y),
        inst if inst == FP32_COMPARE_LESS_OR_EQUAL => {
            eval_binary_fcmp(operation, |x, y| x <= y);
        }
        inst if inst == FP32_COMPARE_NOT_EQUAL => eval_binary_fcmp(operation, |x, y| x != y),
        inst if inst == FP32_DIVIDE => eval_binary_f(operation, |x, y| x / y),
        inst if inst == FP32_MULTIPLY => eval_binary_f(operation, |x, y| x * y),
        inst if inst == FP32_NEGATE => eval_unary_f(operation, |x| -x),
        inst if inst == FP32_SUBTRACT => eval_binary_f(operation, |x, y| x - y),
        inst if inst == (Instruction::IS_NAN | Instruction::FP32) => {
            eval_unary_fbool(operation, f32::is_nan);
        }
        _ => {}
    }
}

fn are_all_sources_constant(operation: &Operation) -> bool {
    operation
        .sources
        .iter()
        .all(|s| s.op_type == OperandType::Constant)
}

fn bitfield_extract_s32(operation: &mut Operation) {
    let value = get_bitfield_extract_value(operation);
    let length = operation.sources[2].value;
    let shift = 32 - length;
    let result = (value << shift) >> shift;
    operation.turn_into_copy(Operand::constant(result));
}

fn bitfield_extract_u32(operation: &mut Operation) {
    let value = get_bitfield_extract_value(operation);
    operation.turn_into_copy(Operand::constant(value));
}

fn get_bitfield_extract_value(operation: &Operation) -> i32 {
    let value = operation.sources[0].value;
    let lsb = operation.sources[1].value as u32;
    let length = operation.sources[2].value as u32;
    let mask = if length >= 32 {
        !0i32
    } else {
        (1i32 << length) - 1
    };
    (value >> lsb) & mask
}

fn unpack_half2x16(operation: &mut Operation) {
    let value = operation.sources[0].value;
    let shifted = (value >> (operation.index * 16)) & 0xffff;
    let float_val = f16_to_f32(shifted as u16);
    operation.turn_into_copy(Operand::const_f(float_val));
}

/// Converts an IEEE 754 half-precision (16-bit) float to single-precision.
#[must_use]
#[allow(clippy::cast_lossless)]
const fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        // Denormalized
        let mut e = 0i32;
        let mut f = frac;
        while (f & 0x400) == 0 {
            f <<= 1;
            e += 1;
        }
        let f = f & 0x3FF;
        let exp32 = (127 - 14 - e) as u32;
        return f32::from_bits((sign << 31) | (exp32 << 23) | (f << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits((sign << 31) | (0xFF << 23));
        }
        return f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13));
    }
    let exp32 = exp + 127 - 15;
    f32::from_bits((sign << 31) | (exp32 << 23) | (frac << 13))
}

// -- Evaluation helpers --

fn eval_unary_i(operation: &mut Operation, op: impl FnOnce(i32) -> i32) {
    let x = operation.sources[0].value;
    operation.turn_into_copy(Operand::constant(op(x)));
}

fn eval_unary_f(operation: &mut Operation, op: impl FnOnce(f32) -> f32) {
    let x = operation.sources[0].as_float();
    operation.turn_into_copy(Operand::const_f(op(x)));
}

fn eval_unary_fbool(operation: &mut Operation, op: impl FnOnce(f32) -> bool) {
    let x = operation.sources[0].as_float();
    let v = if op(x) {
        ir_consts::TRUE
    } else {
        ir_consts::FALSE
    };
    operation.turn_into_copy(Operand::constant(v));
}

fn eval_binary_i(operation: &mut Operation, op: impl FnOnce(i32, i32) -> i32) {
    let x = operation.sources[0].value;
    let y = operation.sources[1].value;
    operation.turn_into_copy(Operand::constant(op(x, y)));
}

fn eval_binary_cmp(operation: &mut Operation, op: impl FnOnce(i32, i32) -> bool) {
    let x = operation.sources[0].value;
    let y = operation.sources[1].value;
    let v = if op(x, y) {
        ir_consts::TRUE
    } else {
        ir_consts::FALSE
    };
    operation.turn_into_copy(Operand::constant(v));
}

fn eval_binary_f(operation: &mut Operation, op: impl FnOnce(f32, f32) -> f32) {
    let x = operation.sources[0].as_float();
    let y = operation.sources[1].as_float();
    operation.turn_into_copy(Operand::const_f(op(x, y)));
}

fn eval_binary_fcmp(operation: &mut Operation, op: impl FnOnce(f32, f32) -> bool) {
    let x = operation.sources[0].as_float();
    let y = operation.sources[1].as_float();
    let v = if op(x, y) {
        ir_consts::TRUE
    } else {
        ir_consts::FALSE
    };
    operation.turn_into_copy(Operand::constant(v));
}

fn eval_ternary_i(operation: &mut Operation, op: impl FnOnce(i32, i32, i32) -> i32) {
    let x = operation.sources[0].value;
    let y = operation.sources[1].value;
    let z = operation.sources[2].value;
    operation.turn_into_copy(Operand::constant(op(x, y, z)));
}

fn eval_ternary_f(operation: &mut Operation, op: impl FnOnce(f32, f32, f32) -> f32) {
    let x = operation.sources[0].as_float();
    let y = operation.sources[1].as_float();
    let z = operation.sources[2].as_float();
    operation.turn_into_copy(Operand::const_f(op(x, y, z)));
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::run_pass;
    use crate::enums::ShaderStage;
    use crate::gpu_accessor::NullGpuAccessor;
    use crate::ir::{Instruction, Operand, OperandType, Operation, ir_consts};
    use crate::translation::resource_manager::ResourceManager;

    fn test_resource_manager() -> ResourceManager {
        ResourceManager::new(ShaderStage::Fragment, Arc::new(NullGpuAccessor), None)
    }

    fn dest() -> Operand {
        Operand::with_value(OperandType::LocalVariable, 0)
    }

    /// Build an operation with constant sources, fold it, and return it.
    fn fold(inst: Instruction, sources: Vec<Operand>) -> Operation {
        let mut op = Operation::new(inst, 0, vec![dest()], sources);
        run_pass(&test_resource_manager(), &mut op);
        op
    }

    fn fold_bin(inst: Instruction, a: i32, b: i32) -> Operation {
        fold(inst, vec![Operand::constant(a), Operand::constant(b)])
    }

    #[track_caller]
    fn assert_folds_to(op: &Operation, expected: i32) {
        assert_eq!(op.inst, Instruction::COPY, "folded op should become COPY");
        assert_eq!(op.sources.len(), 1, "COPY should have a single source");
        assert_eq!(op.sources[0].op_type, OperandType::Constant);
        assert_eq!(op.sources[0].value, expected);
    }

    #[test]
    fn folds_integer_arithmetic() {
        assert_folds_to(&fold_bin(Instruction::ADD, 2, 3), 5);
        assert_folds_to(&fold_bin(Instruction::SUBTRACT, 10, 4), 6);
        assert_folds_to(&fold_bin(Instruction::MULTIPLY, 6, 7), 42);
        assert_folds_to(&fold_bin(Instruction::MINIMUM, 9, -3), -3);
        assert_folds_to(&fold_bin(Instruction::MAXIMUM, 9, -3), 9);
    }

    #[test]
    fn folds_add_with_wraparound() {
        assert_folds_to(&fold_bin(Instruction::ADD, i32::MAX, 1), i32::MIN);
    }

    #[test]
    fn folds_bitwise_ops() {
        assert_folds_to(&fold_bin(Instruction::BITWISE_AND, 0xF0, 0x0F), 0x00);
        assert_folds_to(&fold_bin(Instruction::BITWISE_OR, 0xF0, 0x0F), 0xFF);
        assert_folds_to(
            &fold_bin(Instruction::BITWISE_EXCLUSIVE_OR, 0xFF, 0x0F),
            0xF0,
        );
        assert_folds_to(&fold_bin(Instruction::SHIFT_LEFT, 1, 4), 16);
    }

    #[test]
    fn folds_integer_unary() {
        assert_folds_to(&fold(Instruction::NEGATE, vec![Operand::constant(5)]), -5);
        assert_folds_to(
            &fold(Instruction::BITWISE_NOT, vec![Operand::constant(0)]),
            -1,
        );
        assert_folds_to(
            &fold(Instruction::BIT_COUNT, vec![Operand::constant(0b1011)]),
            3,
        );
    }

    #[test]
    fn divide_by_zero_folds_to_zero() {
        // The pass guards division so it never panics on a constant zero divisor.
        assert_folds_to(&fold_bin(Instruction::DIVIDE, 10, 0), 0);
        assert_folds_to(&fold_bin(Instruction::DIVIDE, 10, 2), 5);
    }

    #[test]
    fn folds_comparisons_to_bool_consts() {
        assert_folds_to(&fold_bin(Instruction::COMPARE_LESS, 2, 3), ir_consts::TRUE);
        assert_folds_to(&fold_bin(Instruction::COMPARE_LESS, 3, 2), ir_consts::FALSE);
        assert_folds_to(&fold_bin(Instruction::COMPARE_EQUAL, 4, 4), ir_consts::TRUE);
    }

    #[test]
    fn folds_ternary_clamp() {
        let op = fold(
            Instruction::CLAMP,
            vec![
                Operand::constant(15),
                Operand::constant(0),
                Operand::constant(10),
            ],
        );
        assert_folds_to(&op, 10);
    }

    #[test]
    fn folds_fp32_arithmetic() {
        let fp32_add = Instruction::FP32.union(Instruction::ADD);
        let mut op = Operation::new(
            fp32_add,
            0,
            vec![dest()],
            vec![Operand::const_f(1.5), Operand::const_f(2.5)],
        );
        run_pass(&test_resource_manager(), &mut op);
        assert_eq!(op.inst, Instruction::COPY);
        assert!((op.sources[0].as_float() - 4.0).abs() < f32::EPSILON);
    }

    #[test]
    fn does_not_fold_non_constant_sources() {
        // A register source means the operation cannot be evaluated at compile
        // time; it must be left untouched.
        let mut op = Operation::new(
            Instruction::ADD,
            0,
            vec![dest()],
            vec![
                Operand::constant(2),
                Operand::with_value(OperandType::Register, 7),
            ],
        );
        run_pass(&test_resource_manager(), &mut op);
        assert_eq!(
            op.inst,
            Instruction::ADD,
            "non-constant op must be unchanged"
        );
        assert_eq!(op.sources.len(), 2);
    }
}
