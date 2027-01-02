// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ALU-specific helpers for instruction emitters.
//!
//! Provides integer min/max ranges, predicate logic, vector-select extension,
//! condition-code flag setting, and carry arithmetic.

#![allow(clippy::cast_possible_wrap)]

use crate::decoders::operand_enums::{BoolOp, IDstFmt, ISrcDstFmt, VectorSelect};
use crate::ir::{Instruction, Operand, OperandType};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_helper::{get_nf, get_zf, sign_extend_to_32, zero_extend_to_32};

// ---------------------------------------------------------------------------
// Multiply-zero mode
// ---------------------------------------------------------------------------

/// Applies `.FMZ` to `res`, which is the product of `a` and `b`, plus an addend if there is
/// one.
///
/// The product of zero and any value is zero then, even for infinity and NaN, so the result
/// is `zero_res`. Factors that are normal constants need no check, as the product of these
/// and zero is zero anyway.
#[must_use]
pub fn fp_multiply_zero_cond(
    context: &mut EmitterContext,
    a: Operand,
    b: Operand,
    res: Operand,
    zero_res: Operand,
    fmz: bool,
) -> Operand {
    let is_normal_const =
        |factor: Operand| factor.op_type == OperandType::Constant && factor.as_float().is_normal();
    if !fmz || is_normal_const(a) || is_normal_const(b) {
        return res;
    }
    let zero = emitter_context::const_f(0.0);
    let a_zero = context.fp_compare_equal(a, zero, Instruction::FP32);
    let b_zero = context.fp_compare_equal(b, zero, Instruction::FP32);
    let any_zero = context.bitwise_or(a_zero, b_zero);
    context.conditional_select(any_zero, zero_res, res)
}

// ---------------------------------------------------------------------------
// Integer range helpers
// ---------------------------------------------------------------------------

/// Minimum value representable by the given integer destination format.
#[must_use]
pub const fn get_int_min_dst(fmt: IDstFmt) -> i64 {
    match fmt {
        IDstFmt::U16 | IDstFmt::U64 => u16::MIN as i64,
        IDstFmt::S16 | IDstFmt::S64 => i16::MIN as i64,
        IDstFmt::U32 => u32::MIN as i64,
        IDstFmt::S32 => i32::MIN as i64,
        IDstFmt::Unknown(_) => 0,
    }
}

/// Maximum value representable by the given integer destination format.
#[must_use]
pub const fn get_int_max_dst(fmt: IDstFmt) -> i64 {
    match fmt {
        IDstFmt::U16 => u16::MAX as i64,
        IDstFmt::S16 => i16::MAX as i64,
        IDstFmt::U32 => u32::MAX as i64,
        IDstFmt::S32 => i32::MAX as i64,
        IDstFmt::U64 | IDstFmt::S64 => i64::MAX,
        IDstFmt::Unknown(_) => 0,
    }
}

/// Minimum value for a source/destination format.
#[must_use]
pub const fn get_int_min_src_dst(fmt: ISrcDstFmt) -> i64 {
    match fmt {
        ISrcDstFmt::U8 => u8::MIN as i64,
        ISrcDstFmt::S8 => i8::MIN as i64,
        ISrcDstFmt::U16 => u16::MIN as i64,
        ISrcDstFmt::S16 => i16::MIN as i64,
        ISrcDstFmt::U32 => u32::MIN as i64,
        ISrcDstFmt::S32 => i32::MIN as i64,
        ISrcDstFmt::Unknown(_) => 0,
    }
}

/// Maximum value for a source/destination format.
#[must_use]
pub const fn get_int_max_src_dst(fmt: ISrcDstFmt) -> i64 {
    match fmt {
        ISrcDstFmt::U8 => u8::MAX as i64,
        ISrcDstFmt::S8 => i8::MAX as i64,
        ISrcDstFmt::U16 => u16::MAX as i64,
        ISrcDstFmt::S16 => i16::MAX as i64,
        ISrcDstFmt::U32 => u32::MAX as i64,
        ISrcDstFmt::S32 => i32::MAX as i64,
        ISrcDstFmt::Unknown(_) => 0,
    }
}

// ---------------------------------------------------------------------------
// Predicate logic
// ---------------------------------------------------------------------------

/// Apply a boolean logic operation to combine two predicate operands.
#[must_use]
pub fn get_pred_logical_op(
    context: &mut EmitterContext,
    logic_op: BoolOp,
    input: Operand,
    pred: Operand,
) -> Operand {
    match logic_op {
        BoolOp::And => context.bitwise_and(input, pred),
        BoolOp::Or => context.bitwise_or(input, pred),
        BoolOp::Xor => context.bitwise_exclusive_or(input, pred),
        BoolOp::Unknown(v) => {
            context.log(&format!("Unsupported boolean-op encoding {v:#x}."));
            input
        }
    }
}

// ---------------------------------------------------------------------------
// Vector-select extend
// ---------------------------------------------------------------------------

/// Extend a sub-word value selected by `VectorSelect`.
#[must_use]
pub fn extend(context: &mut EmitterContext, src: Operand, select: VectorSelect) -> Operand {
    let shifted = |ctx: &mut EmitterContext, shift: i32| -> Operand {
        ctx.shift_right_u32(src, emitter_context::const_val(shift))
    };
    match select {
        VectorSelect::U8B0 => {
            let v = shifted(context, 0);
            zero_extend_to_32(context, v, 8)
        }
        VectorSelect::U8B1 => {
            let v = shifted(context, 8);
            zero_extend_to_32(context, v, 8)
        }
        VectorSelect::U8B2 => {
            let v = shifted(context, 16);
            zero_extend_to_32(context, v, 8)
        }
        VectorSelect::U8B3 => {
            let v = shifted(context, 24);
            zero_extend_to_32(context, v, 8)
        }
        VectorSelect::U16H0 => {
            let v = shifted(context, 0);
            zero_extend_to_32(context, v, 16)
        }
        VectorSelect::U16H1 => {
            let v = shifted(context, 16);
            zero_extend_to_32(context, v, 16)
        }
        VectorSelect::S8B0 => {
            let v = shifted(context, 0);
            sign_extend_to_32(context, v, 8)
        }
        VectorSelect::S8B1 => {
            let v = shifted(context, 8);
            sign_extend_to_32(context, v, 8)
        }
        VectorSelect::S8B2 => {
            let v = shifted(context, 16);
            sign_extend_to_32(context, v, 8)
        }
        VectorSelect::S8B3 => {
            let v = shifted(context, 24);
            sign_extend_to_32(context, v, 8)
        }
        VectorSelect::S16H0 => {
            let v = shifted(context, 0);
            sign_extend_to_32(context, v, 16)
        }
        VectorSelect::S16H1 => {
            let v = shifted(context, 16);
            sign_extend_to_32(context, v, 16)
        }
        _ => src,
    }
}

// ---------------------------------------------------------------------------
// Condition-code flag setting
// ---------------------------------------------------------------------------

/// Set integer zero and negative flags from `dest`.
pub fn set_zn_flags(context: &mut EmitterContext, dest: Operand, set_cc: bool, extended: bool) {
    if !set_cc {
        return;
    }

    if extended {
        // Extended: AND the new ZF result with the old ZF
        let old_zf = get_zf();
        let new_zf = context.i_compare_equal(dest, emitter_context::const_val(0));
        let res = context.bitwise_and(new_zf, old_zf);
        context.copy_to(get_zf(), res);
    } else {
        let zf = context.i_compare_equal(dest, emitter_context::const_val(0));
        context.copy_to(get_zf(), zf);
    }

    let nf = context.i_compare_less(dest, emitter_context::const_val(0));
    context.copy_to(get_nf(), nf);
}

/// Set floating-point zero and negative flags from `dest`.
pub fn set_fp_zn_flags(
    context: &mut EmitterContext,
    dest: Operand,
    set_cc: bool,
    fp_type: Instruction,
) {
    if !set_cc {
        return;
    }

    let mut zero = emitter_context::const_f(0.0);

    if fp_type == Instruction::FP64 {
        zero = context.fp32_convert_to_fp64(zero);
    }

    let zf = context.fp_compare_equal(dest, zero, fp_type);
    context.copy_to(get_zf(), zf);

    let nf = context.fp_compare_less(dest, zero, fp_type);
    context.copy_to(get_nf(), nf);
}

// ---------------------------------------------------------------------------
// Extended arithmetic
// ---------------------------------------------------------------------------

/// Negate a 64-bit value (low, high) and return (`result_low`, `result_high`).
#[must_use]
pub fn negate_long(
    context: &mut EmitterContext,
    low: Operand,
    high: Operand,
) -> (Operand, Operand) {
    let low = context.bitwise_not(low);
    let high = context.bitwise_not(high);
    let (low, carry_out) = add_with_carry(context, low, emitter_context::const_val(1));
    let high = context.i_add(high, carry_out);
    (low, high)
}

/// Add with carry: returns (result, `carry_out`).
///
/// `carry_out` is -1 (all ones) if carry occurred, 0 otherwise.
#[must_use]
pub fn add_with_carry(
    context: &mut EmitterContext,
    lhs: Operand,
    rhs: Operand,
) -> (Operand, Operand) {
    let result = context.i_add(lhs, rhs);
    // Carry = -(result < lhs), i.e. -1 if true, 0 if false
    let lt = context.i_compare_less_unsigned(result, lhs);
    let carry_out = context.i_negate(lt);
    (result, carry_out)
}
