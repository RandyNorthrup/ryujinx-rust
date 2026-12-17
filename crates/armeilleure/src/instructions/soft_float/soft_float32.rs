// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 32-bit software floating-point operations.
//!
//! Each public function mirrors the corresponding `[UnmanagedCallersOnly]`
//! method from the C# `SoftFloat32` class, but takes an explicit
//! `&mut ExecutionContext` and `Fpcr` instead of reaching through
//! `NativeInterface.GetContext()`.

use super::base::{
    RECIP_ESTIMATE_TABLE, RECIP_SQRT_ESTIMATE_TABLE, fp_process_exception_fpcr, fpcr_rounding_mode,
};
use crate::state::{ExecutionContext, FpException, FpRoundingMode, FpType, Fpcr, Fpsr};

// =========================================================================
// Constants / helpers
// =========================================================================

#[must_use]
pub const fn fp32_default_nan() -> f32 {
    f32::from_bits(0x7fc0_0000)
}

#[must_use]
pub const fn fp32_infinity(sign: bool) -> f32 {
    if sign {
        f32::NEG_INFINITY
    } else {
        f32::INFINITY
    }
}

#[must_use]
pub const fn fp32_zero(sign: bool) -> f32 {
    if sign { -0.0f32 } else { 0.0f32 }
}

#[must_use]
pub const fn fp32_max_normal(sign: bool) -> f32 {
    if sign { f32::MIN } else { f32::MAX }
}

const fn fp32_two(sign: bool) -> f32 {
    if sign { -2.0f32 } else { 2.0f32 }
}

const fn fp32_three(sign: bool) -> f32 {
    if sign { -3.0f32 } else { 3.0f32 }
}

const fn fp32_one_point_five(sign: bool) -> f32 {
    if sign { -1.5f32 } else { 1.5f32 }
}

const fn zeros_or_ones(ones: bool) -> f32 {
    f32::from_bits(if ones { 0xFFFF_FFFF } else { 0 })
}

// =========================================================================
// Unpack / NaN processing
// =========================================================================

pub fn fp32_unpack(
    value: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> (f32, FpType, bool, u32) {
    let bits = value.to_bits();
    let sign = ((!bits) & 0x8000_0000) == 0;

    if (bits & 0x7F80_0000) == 0 {
        // Exponent is zero.
        if bits.trailing_zeros() >= 23 || fpcr.contains(Fpcr::FZ) {
            if (bits & 0x007F_FFFF) != 0 {
                fp_process_exception_fpcr(FpException::InputDenorm, context, fpcr);
            }
            (fp32_zero(sign), FpType::Zero, sign, bits)
        } else {
            (value, FpType::Nonzero, sign, bits)
        }
    } else if ((!bits) & 0x7F80_0000) == 0 {
        // Exponent is all ones.
        if bits.trailing_zeros() >= 23 {
            (value, FpType::Infinity, sign, bits)
        } else {
            let tp = if ((!bits) & 0x0040_0000) == 0 {
                FpType::QNaN
            } else {
                FpType::SNaN
            };
            (fp32_zero(sign), tp, sign, bits)
        }
    } else {
        (value, FpType::Nonzero, sign, bits)
    }
}

fn fp32_process_nan(tp: FpType, mut op: u32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    if tp == FpType::SNaN {
        op |= 1 << 22;
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
    }
    if fpcr.contains(Fpcr::DN) {
        fp32_default_nan()
    } else {
        f32::from_bits(op)
    }
}

fn fp32_process_nans(
    type1: FpType,
    type2: FpType,
    op1: u32,
    op2: u32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> (f32, bool) {
    if type1 == FpType::SNaN {
        (fp32_process_nan(type1, op1, context, fpcr), true)
    } else if type2 == FpType::SNaN {
        (fp32_process_nan(type2, op2, context, fpcr), true)
    } else if type1 == FpType::QNaN {
        (fp32_process_nan(type1, op1, context, fpcr), true)
    } else if type2 == FpType::QNaN {
        (fp32_process_nan(type2, op2, context, fpcr), true)
    } else {
        (fp32_zero(false), false)
    }
}

fn fp32_process_nans3(
    type1: FpType,
    type2: FpType,
    type3: FpType,
    op1: u32,
    op2: u32,
    op3: u32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> (f32, bool) {
    if type1 == FpType::SNaN {
        (fp32_process_nan(type1, op1, context, fpcr), true)
    } else if type2 == FpType::SNaN {
        (fp32_process_nan(type2, op2, context, fpcr), true)
    } else if type3 == FpType::SNaN {
        (fp32_process_nan(type3, op3, context, fpcr), true)
    } else if type1 == FpType::QNaN {
        (fp32_process_nan(type1, op1, context, fpcr), true)
    } else if type2 == FpType::QNaN {
        (fp32_process_nan(type2, op2, context, fpcr), true)
    } else if type3 == FpType::QNaN {
        (fp32_process_nan(type3, op3, context, fpcr), true)
    } else {
        (fp32_zero(false), false)
    }
}

/// Flush subnormal result to zero if FZ is set.
fn fp32_flush_to_zero(result: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    if fpcr.contains(Fpcr::FZ) && result.is_subnormal() {
        context.fpsr |= Fpsr::UFC;
        fp32_zero(result.is_sign_negative())
    } else {
        result
    }
}

// =========================================================================
// Arithmetic operations
// =========================================================================

pub fn fp32_add(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if inf1 && inf2 && sign1 != sign2 {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp32_default_nan()
    } else if (inf1 && !sign1) || (inf2 && !sign2) {
        fp32_infinity(false)
    } else if (inf1 && sign1) || (inf2 && sign2) {
        fp32_infinity(true)
    } else if zero1 && zero2 && sign1 == sign2 {
        fp32_zero(sign1)
    } else {
        fp32_flush_to_zero(value1 + value2, context, fpcr)
    }
}

pub fn fp32_sub(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if inf1 && inf2 && sign1 == sign2 {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp32_default_nan()
    } else if (inf1 && !sign1) || (inf2 && sign2) {
        fp32_infinity(false)
    } else if (inf1 && sign1) || (inf2 && !sign2) {
        fp32_infinity(true)
    } else if zero1 && zero2 && sign1 != sign2 {
        fp32_zero(sign1)
    } else {
        fp32_flush_to_zero(value1 - value2, context, fpcr)
    }
}

pub fn fp32_mul(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && zero2) || (zero1 && inf2) {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp32_default_nan()
    } else if inf1 || inf2 {
        fp32_infinity(sign1 ^ sign2)
    } else if zero1 || zero2 {
        fp32_zero(sign1 ^ sign2)
    } else {
        fp32_flush_to_zero(value1 * value2, context, fpcr)
    }
}

pub fn fp32_div(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && inf2) || (zero1 && zero2) {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp32_default_nan()
    } else if inf1 || zero2 {
        if !inf1 {
            fp_process_exception_fpcr(FpException::DivideByZero, context, fpcr);
        }
        fp32_infinity(sign1 ^ sign2)
    } else if zero1 || inf2 {
        fp32_zero(sign1 ^ sign2)
    } else {
        fp32_flush_to_zero(value1 / value2, context, fpcr)
    }
}

pub fn fp32_sqrt(value: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (value, tp, sign, op) = fp32_unpack(value, context, fpcr);

    if matches!(tp, FpType::SNaN | FpType::QNaN) {
        fp32_process_nan(tp, op, context, fpcr)
    } else if tp == FpType::Zero {
        fp32_zero(sign)
    } else if tp == FpType::Infinity && !sign {
        fp32_infinity(sign)
    } else if sign {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp32_default_nan()
    } else {
        fp32_flush_to_zero(value.sqrt(), context, fpcr)
    }
}

// =========================================================================
// Comparisons
// =========================================================================

pub fn fp32_compare(
    value1: f32,
    value2: f32,
    signal_nans: bool,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> i32 {
    let (value1, type1, _, _) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, _, _) = fp32_unpack(value2, context, fpcr);

    if matches!(type1, FpType::SNaN | FpType::QNaN) || matches!(type2, FpType::SNaN | FpType::QNaN)
    {
        if type1 == FpType::SNaN || type2 == FpType::SNaN || signal_nans {
            fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        }
        0b0011
    } else if value1 == value2 {
        0b0110
    } else if value1 < value2 {
        0b1000
    } else {
        0b0010
    }
}

pub fn fp32_compare_eq(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    let (value1, type1, _, _) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, _, _) = fp32_unpack(value2, context, fpcr);

    if matches!(type1, FpType::SNaN | FpType::QNaN) || matches!(type2, FpType::SNaN | FpType::QNaN)
    {
        if type1 == FpType::SNaN || type2 == FpType::SNaN {
            fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        }
        zeros_or_ones(false)
    } else {
        zeros_or_ones(value1 == value2)
    }
}

pub fn fp32_compare_ge(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    let (value1, type1, _, _) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, _, _) = fp32_unpack(value2, context, fpcr);

    if matches!(type1, FpType::SNaN | FpType::QNaN) || matches!(type2, FpType::SNaN | FpType::QNaN)
    {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        zeros_or_ones(false)
    } else {
        zeros_or_ones(value1 >= value2)
    }
}

pub fn fp32_compare_gt(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    let (value1, type1, _, _) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, _, _) = fp32_unpack(value2, context, fpcr);

    if matches!(type1, FpType::SNaN | FpType::QNaN) || matches!(type2, FpType::SNaN | FpType::QNaN)
    {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        zeros_or_ones(false)
    } else {
        zeros_or_ones(value1 > value2)
    }
}

pub fn fp32_compare_le(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    fp32_compare_ge(value2, value1, context, fpcr)
}

pub fn fp32_compare_lt(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    fp32_compare_gt(value2, value1, context, fpcr)
}

// =========================================================================
// Min / Max
// =========================================================================

pub fn fp32_max(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    if value1 > value2 {
        if type1 == FpType::Infinity {
            fp32_infinity(sign1)
        } else if type1 == FpType::Zero {
            fp32_zero(sign1 && sign2)
        } else {
            fp32_flush_to_zero(value1, context, fpcr)
        }
    } else {
        if type2 == FpType::Infinity {
            fp32_infinity(sign2)
        } else if type2 == FpType::Zero {
            fp32_zero(sign1 && sign2)
        } else {
            fp32_flush_to_zero(value2, context, fpcr)
        }
    }
}

pub fn fp32_min(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    if value1 < value2 {
        if type1 == FpType::Infinity {
            fp32_infinity(sign1)
        } else if type1 == FpType::Zero {
            fp32_zero(sign1 || sign2)
        } else {
            fp32_flush_to_zero(value1, context, fpcr)
        }
    } else {
        if type2 == FpType::Infinity {
            fp32_infinity(sign2)
        } else if type2 == FpType::Zero {
            fp32_zero(sign1 || sign2)
        } else {
            fp32_flush_to_zero(value2, context, fpcr)
        }
    }
}

pub fn fp32_max_num(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (_, type1, _, _) = fp32_unpack(value1, context, fpcr);
    let (_, type2, _, _) = fp32_unpack(value2, context, fpcr);

    if type1 == FpType::QNaN && type2 != FpType::QNaN {
        fp32_max(value2, value2, context, fpcr)
    } else if type1 != FpType::QNaN && type2 == FpType::QNaN {
        fp32_max(value1, value1, context, fpcr)
    } else {
        fp32_max(value1, value2, context, fpcr)
    }
}

pub fn fp32_min_num(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (_, type1, _, _) = fp32_unpack(value1, context, fpcr);
    let (_, type2, _, _) = fp32_unpack(value2, context, fpcr);

    if type1 == FpType::QNaN && type2 != FpType::QNaN {
        fp32_min(value2, value2, context, fpcr)
    } else if type1 != FpType::QNaN && type2 == FpType::QNaN {
        fp32_min(value1, value1, context, fpcr)
    } else {
        fp32_min(value1, value2, context, fpcr)
    }
}

// =========================================================================
// Multiply-accumulate variants
// =========================================================================

pub fn fp32_mul_add(
    value_a: f32,
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (value_a, type_a, sign_a, op_a) = fp32_unpack(value_a, context, fpcr);

    let (result, mut done) =
        fp32_process_nans3(type_a, type1, type2, op_a, op1, op2, context, fpcr);

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if !done && ((inf1 && zero2) || (zero1 && inf2)) {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        done = true;
    }

    if done {
        return result;
    }

    let inf_a = type_a == FpType::Infinity;
    let sign_p = sign1 ^ sign2;
    let inf_p = inf1 || inf2;
    let zero_p = zero1 || zero2;
    let zero_a = type_a == FpType::Zero;

    if inf_a && inf_p && sign_a != sign_p {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp32_default_nan()
    } else if (inf_a && !sign_a) || (inf_p && !sign_p) {
        fp32_infinity(false)
    } else if (inf_a && sign_a) || (inf_p && sign_p) {
        fp32_infinity(true)
    } else if zero_a && zero_p && sign_a == sign_p {
        fp32_zero(sign_a)
    } else {
        fp32_flush_to_zero(value1.mul_add(value2, value_a), context, fpcr)
    }
}

pub fn fp32_mul_sub(
    value_a: f32,
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    fp32_mul_add(value_a, -value1, value2, context, fpcr)
}

pub fn fp32_mul_x(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && zero2) || (zero1 && inf2) {
        fp32_two(sign1 ^ sign2)
    } else if inf1 || inf2 {
        fp32_infinity(sign1 ^ sign2)
    } else if zero1 || zero2 {
        fp32_zero(sign1 ^ sign2)
    } else {
        fp32_flush_to_zero(value1 * value2, context, fpcr)
    }
}

pub fn fp32_neg_mul_add(
    value_a: f32,
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    fp32_mul_add(-value_a, -value1, value2, context, fpcr)
}

pub fn fp32_neg_mul_sub(
    value_a: f32,
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    fp32_mul_add(-value_a, value1, value2, context, fpcr)
}

// =========================================================================
// Reciprocal / RSqrt estimates
// =========================================================================

pub fn fp32_recip_estimate(value: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (value, tp, sign, op) = fp32_unpack(value, context, fpcr);

    if matches!(tp, FpType::SNaN | FpType::QNaN) {
        return fp32_process_nan(tp, op, context, fpcr);
    }
    if tp == FpType::Infinity {
        return fp32_zero(sign);
    }
    if tp == FpType::Zero {
        fp_process_exception_fpcr(FpException::DivideByZero, context, fpcr);
        return fp32_infinity(sign);
    }
    if value.abs() < 2.0f32.powi(-128) {
        let overflow_to_inf = match fpcr_rounding_mode(fpcr) {
            FpRoundingMode::ToNearest => true,
            FpRoundingMode::TowardsPlusInfinity => !sign,
            FpRoundingMode::TowardsMinusInfinity => sign,
            FpRoundingMode::TowardsZero => false,
            _ => panic!("Invalid rounding mode"),
        };
        let result = if overflow_to_inf {
            fp32_infinity(sign)
        } else {
            fp32_max_normal(sign)
        };
        fp_process_exception_fpcr(FpException::Overflow, context, fpcr);
        fp_process_exception_fpcr(FpException::Inexact, context, fpcr);
        return result;
    }
    if fpcr.contains(Fpcr::FZ) && value.abs() >= 2.0f32.powi(126) {
        context.fpsr |= Fpsr::UFC;
        return fp32_zero(sign);
    }

    let mut fraction = (u64::from(op) & 0x007F_FFFF) << 29;
    let mut exp = (op & 0x7F80_0000) >> 23;

    if exp == 0 {
        if (fraction & 0x0008_0000_0000_0000) == 0 {
            fraction = (fraction & 0x0003_FFFF_FFFF_FFFF) << 2;
            exp = exp.wrapping_sub(1);
        } else {
            fraction = (fraction & 0x0007_FFFF_FFFF_FFFF) << 1;
        }
    }

    let scaled = ((fraction & 0x000F_F000_0000_0000) | 0x0010_0000_0000_0000) >> 44;
    let result_exp = 253u32.wrapping_sub(exp);
    let estimate = u32::from(RECIP_ESTIMATE_TABLE[scaled as usize - 256]) + 256;
    let mut frac_out = u64::from(estimate & 0xFF) << 44;

    let result_exp = if result_exp == 0 {
        frac_out = ((frac_out & 0x000F_FFFF_FFFF_FFFE) | 0x0010_0000_0000_0000) >> 1;
        0u32
    } else if result_exp.wrapping_add(1) == 0 {
        frac_out = ((frac_out & 0x000F_FFFF_FFFF_FFFC) | 0x0010_0000_0000_0000) >> 2;
        0u32
    } else {
        result_exp
    };

    f32::from_bits(
        u32::from(sign) << 31 | (result_exp & 0xFF) << 23 | (frac_out >> 29) as u32 & 0x007F_FFFF,
    )
}

pub fn fp32_rsqrt_estimate(value: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (_, tp, sign, op) = fp32_unpack(value, context, fpcr);

    if matches!(tp, FpType::SNaN | FpType::QNaN) {
        return fp32_process_nan(tp, op, context, fpcr);
    }
    if tp == FpType::Zero {
        fp_process_exception_fpcr(FpException::DivideByZero, context, fpcr);
        return fp32_infinity(sign);
    }
    if sign {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        return fp32_default_nan();
    }
    if tp == FpType::Infinity {
        return fp32_zero(false);
    }

    let mut fraction = (u64::from(op) & 0x007F_FFFF) << 29;
    let mut exp = (op & 0x7F80_0000) >> 23;

    if exp == 0 {
        while (fraction & 0x0008_0000_0000_0000) == 0 {
            fraction = (fraction & 0x0007_FFFF_FFFF_FFFF) << 1;
            exp = exp.wrapping_sub(1);
        }
        fraction = (fraction & 0x0007_FFFF_FFFF_FFFF) << 1;
    }

    let scaled = if (exp & 1) == 0 {
        ((fraction & 0x000F_F000_0000_0000) | 0x0010_0000_0000_0000) >> 44
    } else {
        ((fraction & 0x000F_E000_0000_0000) | 0x0010_0000_0000_0000) >> 45
    };

    let result_exp = (380u32.wrapping_sub(exp)) >> 1;
    let estimate = u32::from(RECIP_SQRT_ESTIMATE_TABLE[scaled as usize - 128]) + 256;

    f32::from_bits((result_exp & 0xFF) << 23 | (estimate & 0xFF) << 15)
}

pub fn fp32_recip_step(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    let (value1, type1, _, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, _, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    let product = if (inf1 && zero2) || (zero1 && inf2) {
        fp32_zero(false)
    } else {
        fp32_mul(value1, value2, context, fpcr)
    };

    fp32_sub(fp32_two(false), product, context, fpcr)
}

pub fn fp32_recip_step_fused(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    let value1 = -value1;
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && zero2) || (zero1 && inf2) {
        fp32_two(false)
    } else if inf1 || inf2 {
        fp32_infinity(sign1 ^ sign2)
    } else {
        fp32_flush_to_zero(value1.mul_add(value2, 2.0f32), context, fpcr)
    }
}

pub fn fp32_recpx(value: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    let (_, tp, sign, op) = fp32_unpack(value, context, fpcr);

    if matches!(tp, FpType::SNaN | FpType::QNaN) {
        return fp32_process_nan(tp, op, context, fpcr);
    }

    let not_exp = (!op >> 23) & 0xFF;
    let max_exp = 0xFEu32;
    let result_exp = if not_exp == 0xFF { max_exp } else { not_exp };

    f32::from_bits(u32::from(sign) << 31 | result_exp << 23)
}

pub fn fp32_rsqrt_step(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    let (value1, type1, _, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, _, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    let product = if (inf1 && zero2) || (zero1 && inf2) {
        fp32_zero(false)
    } else {
        fp32_mul(value1, value2, context, fpcr)
    };

    fp32_halved_sub(fp32_three(false), product, context, fpcr)
}

pub fn fp32_halved_sub(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if inf1 && inf2 && sign1 == sign2 {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp32_default_nan()
    } else if (inf1 && !sign1) || (inf2 && sign2) {
        fp32_infinity(false)
    } else if (inf1 && sign1) || (inf2 && !sign2) {
        fp32_infinity(true)
    } else if zero1 && zero2 && sign1 != sign2 {
        fp32_zero(sign1)
    } else {
        fp32_flush_to_zero((value1 - value2) / 2.0f32, context, fpcr)
    }
}

pub fn fp32_rsqrt_step_fused(
    value1: f32,
    value2: f32,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f32 {
    let value1 = -value1;
    let (value1, type1, sign1, op1) = fp32_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp32_unpack(value2, context, fpcr);
    let (result, done) = fp32_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && zero2) || (zero1 && inf2) {
        fp32_one_point_five(false)
    } else if inf1 || inf2 {
        fp32_infinity(sign1 ^ sign2)
    } else {
        fp32_flush_to_zero(value1.mul_add(value2, 3.0f32) / 2.0f32, context, fpcr)
    }
}

// =========================================================================
// Absolute difference
// =========================================================================

pub fn fp32_abd(value1: f32, value2: f32, context: &mut ExecutionContext, fpcr: Fpcr) -> f32 {
    fp32_sub(value1, value2, context, fpcr).abs()
}
