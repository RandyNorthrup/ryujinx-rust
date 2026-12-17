// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 64-bit software floating-point operations.
//!
//! Mirrors `SoftFloat32` but for `f64`.  Each public function corresponds to
//! a C# `[UnmanagedCallersOnly]` entry point in `SoftFloat64`.

use super::base::{
    RECIP_ESTIMATE_TABLE, RECIP_SQRT_ESTIMATE_TABLE, fp_process_exception_fpcr, fpcr_rounding_mode,
};
use crate::state::{ExecutionContext, FpException, FpRoundingMode, FpType, Fpcr, Fpsr};

// =========================================================================
// Constants / helpers
// =========================================================================

#[must_use]
pub const fn fp64_default_nan() -> f64 {
    f64::from_bits(0x7ff8_0000_0000_0000)
}

#[must_use]
pub const fn fp64_infinity(sign: bool) -> f64 {
    if sign {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    }
}

#[must_use]
pub const fn fp64_zero(sign: bool) -> f64 {
    if sign { -0.0f64 } else { 0.0f64 }
}

#[must_use]
pub const fn fp64_max_normal(sign: bool) -> f64 {
    if sign { f64::MIN } else { f64::MAX }
}

const fn fp64_two(sign: bool) -> f64 {
    if sign { -2.0f64 } else { 2.0f64 }
}

const fn fp64_three(sign: bool) -> f64 {
    if sign { -3.0f64 } else { 3.0f64 }
}

const fn fp64_one_point_five(sign: bool) -> f64 {
    if sign { -1.5f64 } else { 1.5f64 }
}

const fn zeros_or_ones(ones: bool) -> f64 {
    f64::from_bits(if ones { 0xFFFF_FFFF_FFFF_FFFF } else { 0 })
}

// =========================================================================
// Unpack / NaN processing
// =========================================================================

pub fn fp64_unpack(
    value: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> (f64, FpType, bool, u64) {
    let bits = value.to_bits();
    let sign = ((!bits) & 0x8000_0000_0000_0000) == 0;

    if (bits & 0x7FF0_0000_0000_0000) == 0 {
        if bits.trailing_zeros() >= 52 || fpcr.contains(Fpcr::FZ) {
            if (bits & 0x000F_FFFF_FFFF_FFFF) != 0 {
                fp_process_exception_fpcr(FpException::InputDenorm, context, fpcr);
            }
            (fp64_zero(sign), FpType::Zero, sign, bits)
        } else {
            (value, FpType::Nonzero, sign, bits)
        }
    } else if ((!bits) & 0x7FF0_0000_0000_0000) == 0 {
        if bits.trailing_zeros() >= 52 {
            (value, FpType::Infinity, sign, bits)
        } else {
            let tp = if ((!bits) & 0x0008_0000_0000_0000) == 0 {
                FpType::QNaN
            } else {
                FpType::SNaN
            };
            (fp64_zero(sign), tp, sign, bits)
        }
    } else {
        (value, FpType::Nonzero, sign, bits)
    }
}

fn fp64_process_nan(tp: FpType, mut op: u64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    if tp == FpType::SNaN {
        op |= 1u64 << 51;
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
    }
    if fpcr.contains(Fpcr::DN) {
        fp64_default_nan()
    } else {
        f64::from_bits(op)
    }
}

fn fp64_process_nans(
    type1: FpType,
    type2: FpType,
    op1: u64,
    op2: u64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> (f64, bool) {
    if type1 == FpType::SNaN {
        (fp64_process_nan(type1, op1, context, fpcr), true)
    } else if type2 == FpType::SNaN {
        (fp64_process_nan(type2, op2, context, fpcr), true)
    } else if type1 == FpType::QNaN {
        (fp64_process_nan(type1, op1, context, fpcr), true)
    } else if type2 == FpType::QNaN {
        (fp64_process_nan(type2, op2, context, fpcr), true)
    } else {
        (fp64_zero(false), false)
    }
}

fn fp64_process_nans3(
    type1: FpType,
    type2: FpType,
    type3: FpType,
    op1: u64,
    op2: u64,
    op3: u64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> (f64, bool) {
    if type1 == FpType::SNaN {
        (fp64_process_nan(type1, op1, context, fpcr), true)
    } else if type2 == FpType::SNaN {
        (fp64_process_nan(type2, op2, context, fpcr), true)
    } else if type3 == FpType::SNaN {
        (fp64_process_nan(type3, op3, context, fpcr), true)
    } else if type1 == FpType::QNaN {
        (fp64_process_nan(type1, op1, context, fpcr), true)
    } else if type2 == FpType::QNaN {
        (fp64_process_nan(type2, op2, context, fpcr), true)
    } else if type3 == FpType::QNaN {
        (fp64_process_nan(type3, op3, context, fpcr), true)
    } else {
        (fp64_zero(false), false)
    }
}

fn fp64_flush_to_zero(result: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    if fpcr.contains(Fpcr::FZ) && result.is_subnormal() {
        context.fpsr |= Fpsr::UFC;
        fp64_zero(result.is_sign_negative())
    } else {
        result
    }
}

// =========================================================================
// Arithmetic operations
// =========================================================================

pub fn fp64_add(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if inf1 && inf2 && sign1 != sign2 {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp64_default_nan()
    } else if (inf1 && !sign1) || (inf2 && !sign2) {
        fp64_infinity(false)
    } else if (inf1 && sign1) || (inf2 && sign2) {
        fp64_infinity(true)
    } else if zero1 && zero2 && sign1 == sign2 {
        fp64_zero(sign1)
    } else {
        fp64_flush_to_zero(value1 + value2, context, fpcr)
    }
}

pub fn fp64_sub(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if inf1 && inf2 && sign1 == sign2 {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp64_default_nan()
    } else if (inf1 && !sign1) || (inf2 && sign2) {
        fp64_infinity(false)
    } else if (inf1 && sign1) || (inf2 && !sign2) {
        fp64_infinity(true)
    } else if zero1 && zero2 && sign1 != sign2 {
        fp64_zero(sign1)
    } else {
        fp64_flush_to_zero(value1 - value2, context, fpcr)
    }
}

pub fn fp64_mul(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && zero2) || (zero1 && inf2) {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp64_default_nan()
    } else if inf1 || inf2 {
        fp64_infinity(sign1 ^ sign2)
    } else if zero1 || zero2 {
        fp64_zero(sign1 ^ sign2)
    } else {
        fp64_flush_to_zero(value1 * value2, context, fpcr)
    }
}

pub fn fp64_div(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && inf2) || (zero1 && zero2) {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp64_default_nan()
    } else if inf1 || zero2 {
        if !inf1 {
            fp_process_exception_fpcr(FpException::DivideByZero, context, fpcr);
        }
        fp64_infinity(sign1 ^ sign2)
    } else if zero1 || inf2 {
        fp64_zero(sign1 ^ sign2)
    } else {
        fp64_flush_to_zero(value1 / value2, context, fpcr)
    }
}

pub fn fp64_sqrt(value: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (value, tp, sign, op) = fp64_unpack(value, context, fpcr);

    if matches!(tp, FpType::SNaN | FpType::QNaN) {
        fp64_process_nan(tp, op, context, fpcr)
    } else if tp == FpType::Zero {
        fp64_zero(sign)
    } else if tp == FpType::Infinity && !sign {
        fp64_infinity(sign)
    } else if sign {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp64_default_nan()
    } else {
        fp64_flush_to_zero(value.sqrt(), context, fpcr)
    }
}

// =========================================================================
// Comparisons
// =========================================================================

pub fn fp64_compare(
    value1: f64,
    value2: f64,
    signal_nans: bool,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> i32 {
    let (value1, type1, _, _) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, _, _) = fp64_unpack(value2, context, fpcr);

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

pub fn fp64_compare_eq(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    let (value1, type1, _, _) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, _, _) = fp64_unpack(value2, context, fpcr);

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

pub fn fp64_compare_ge(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    let (value1, type1, _, _) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, _, _) = fp64_unpack(value2, context, fpcr);

    if matches!(type1, FpType::SNaN | FpType::QNaN) || matches!(type2, FpType::SNaN | FpType::QNaN)
    {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        zeros_or_ones(false)
    } else {
        zeros_or_ones(value1 >= value2)
    }
}

pub fn fp64_compare_gt(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    let (value1, type1, _, _) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, _, _) = fp64_unpack(value2, context, fpcr);

    if matches!(type1, FpType::SNaN | FpType::QNaN) || matches!(type2, FpType::SNaN | FpType::QNaN)
    {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        zeros_or_ones(false)
    } else {
        zeros_or_ones(value1 > value2)
    }
}

pub fn fp64_compare_le(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    fp64_compare_ge(value2, value1, context, fpcr)
}

pub fn fp64_compare_lt(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    fp64_compare_gt(value2, value1, context, fpcr)
}

// =========================================================================
// Min / Max
// =========================================================================

pub fn fp64_max(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    if value1 > value2 {
        if type1 == FpType::Infinity {
            fp64_infinity(sign1)
        } else if type1 == FpType::Zero {
            fp64_zero(sign1 && sign2)
        } else {
            fp64_flush_to_zero(value1, context, fpcr)
        }
    } else {
        if type2 == FpType::Infinity {
            fp64_infinity(sign2)
        } else if type2 == FpType::Zero {
            fp64_zero(sign1 && sign2)
        } else {
            fp64_flush_to_zero(value2, context, fpcr)
        }
    }
}

pub fn fp64_min(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    if value1 < value2 {
        if type1 == FpType::Infinity {
            fp64_infinity(sign1)
        } else if type1 == FpType::Zero {
            fp64_zero(sign1 || sign2)
        } else {
            fp64_flush_to_zero(value1, context, fpcr)
        }
    } else {
        if type2 == FpType::Infinity {
            fp64_infinity(sign2)
        } else if type2 == FpType::Zero {
            fp64_zero(sign1 || sign2)
        } else {
            fp64_flush_to_zero(value2, context, fpcr)
        }
    }
}

pub fn fp64_max_num(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (_, type1, _, _) = fp64_unpack(value1, context, fpcr);
    let (_, type2, _, _) = fp64_unpack(value2, context, fpcr);

    if type1 == FpType::QNaN && type2 != FpType::QNaN {
        fp64_max(value2, value2, context, fpcr)
    } else if type1 != FpType::QNaN && type2 == FpType::QNaN {
        fp64_max(value1, value1, context, fpcr)
    } else {
        fp64_max(value1, value2, context, fpcr)
    }
}

pub fn fp64_min_num(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (_, type1, _, _) = fp64_unpack(value1, context, fpcr);
    let (_, type2, _, _) = fp64_unpack(value2, context, fpcr);

    if type1 == FpType::QNaN && type2 != FpType::QNaN {
        fp64_min(value2, value2, context, fpcr)
    } else if type1 != FpType::QNaN && type2 == FpType::QNaN {
        fp64_min(value1, value1, context, fpcr)
    } else {
        fp64_min(value1, value2, context, fpcr)
    }
}

// =========================================================================
// Multiply-accumulate variants
// =========================================================================

pub fn fp64_mul_add(
    value_a: f64,
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (value_a, type_a, sign_a, op_a) = fp64_unpack(value_a, context, fpcr);

    let (result, mut done) =
        fp64_process_nans3(type_a, type1, type2, op_a, op1, op2, context, fpcr);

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
        fp64_default_nan()
    } else if (inf_a && !sign_a) || (inf_p && !sign_p) {
        fp64_infinity(false)
    } else if (inf_a && sign_a) || (inf_p && sign_p) {
        fp64_infinity(true)
    } else if zero_a && zero_p && sign_a == sign_p {
        fp64_zero(sign_a)
    } else {
        fp64_flush_to_zero(value1.mul_add(value2, value_a), context, fpcr)
    }
}

pub fn fp64_mul_sub(
    value_a: f64,
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    fp64_mul_add(value_a, -value1, value2, context, fpcr)
}

pub fn fp64_mul_x(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && zero2) || (zero1 && inf2) {
        fp64_two(sign1 ^ sign2)
    } else if inf1 || inf2 {
        fp64_infinity(sign1 ^ sign2)
    } else if zero1 || zero2 {
        fp64_zero(sign1 ^ sign2)
    } else {
        fp64_flush_to_zero(value1 * value2, context, fpcr)
    }
}

pub fn fp64_neg_mul_add(
    value_a: f64,
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    fp64_mul_add(-value_a, -value1, value2, context, fpcr)
}

pub fn fp64_neg_mul_sub(
    value_a: f64,
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    fp64_mul_add(-value_a, value1, value2, context, fpcr)
}

// =========================================================================
// Reciprocal / RSqrt estimates
// =========================================================================

pub fn fp64_recip_estimate(value: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (value, tp, sign, op) = fp64_unpack(value, context, fpcr);

    if matches!(tp, FpType::SNaN | FpType::QNaN) {
        return fp64_process_nan(tp, op, context, fpcr);
    }
    if tp == FpType::Infinity {
        return fp64_zero(sign);
    }
    if tp == FpType::Zero {
        fp_process_exception_fpcr(FpException::DivideByZero, context, fpcr);
        return fp64_infinity(sign);
    }
    if value.abs() < 2.0f64.powi(-1024) {
        let overflow_to_inf = match fpcr_rounding_mode(fpcr) {
            FpRoundingMode::ToNearest => true,
            FpRoundingMode::TowardsPlusInfinity => !sign,
            FpRoundingMode::TowardsMinusInfinity => sign,
            FpRoundingMode::TowardsZero => false,
            _ => panic!("Invalid rounding mode"),
        };
        let result = if overflow_to_inf {
            fp64_infinity(sign)
        } else {
            fp64_max_normal(sign)
        };
        fp_process_exception_fpcr(FpException::Overflow, context, fpcr);
        fp_process_exception_fpcr(FpException::Inexact, context, fpcr);
        return result;
    }
    if fpcr.contains(Fpcr::FZ) && value.abs() >= 2.0f64.powi(1022) {
        context.fpsr |= Fpsr::UFC;
        return fp64_zero(sign);
    }

    let mut fraction = op & 0x000F_FFFF_FFFF_FFFF;
    let mut exp = ((op & 0x7FF0_0000_0000_0000) >> 52) as u32;

    if exp == 0 {
        if (fraction & 0x0008_0000_0000_0000) == 0 {
            fraction = (fraction & 0x0003_FFFF_FFFF_FFFF) << 2;
            exp = exp.wrapping_sub(1);
        } else {
            fraction = (fraction & 0x0007_FFFF_FFFF_FFFF) << 1;
        }
    }

    let scaled = ((fraction & 0x000F_F000_0000_0000) | 0x0010_0000_0000_0000) >> 44;
    let result_exp = 2045u32.wrapping_sub(exp);
    let estimate = u32::from(RECIP_ESTIMATE_TABLE[scaled as usize - 256]) + 256;
    let mut frac_out = (u64::from(estimate) & 0xFF) << 44;

    let result_exp = if result_exp == 0 {
        frac_out = ((frac_out & 0x000F_FFFF_FFFF_FFFE) | 0x0010_0000_0000_0000) >> 1;
        0u32
    } else if result_exp.wrapping_add(1) == 0 {
        frac_out = ((frac_out & 0x000F_FFFF_FFFF_FFFC) | 0x0010_0000_0000_0000) >> 2;
        0u32
    } else {
        result_exp
    };

    f64::from_bits(
        u64::from(sign) << 63
            | (u64::from(result_exp) & 0x7FF) << 52
            | (frac_out & 0x000F_FFFF_FFFF_FFFF),
    )
}

pub fn fp64_rsqrt_estimate(value: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (_, tp, sign, op) = fp64_unpack(value, context, fpcr);

    if matches!(tp, FpType::SNaN | FpType::QNaN) {
        return fp64_process_nan(tp, op, context, fpcr);
    }
    if tp == FpType::Zero {
        fp_process_exception_fpcr(FpException::DivideByZero, context, fpcr);
        return fp64_infinity(sign);
    }
    if sign {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        return fp64_default_nan();
    }
    if tp == FpType::Infinity {
        return fp64_zero(false);
    }

    let mut fraction = op & 0x000F_FFFF_FFFF_FFFF;
    let mut exp = ((op & 0x7FF0_0000_0000_0000) >> 52) as u32;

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

    let result_exp = (3068u32.wrapping_sub(exp)) >> 1;
    let estimate = u32::from(RECIP_SQRT_ESTIMATE_TABLE[scaled as usize - 128]) + 256;

    f64::from_bits((u64::from(result_exp) & 0x7FF) << 52 | (u64::from(estimate) & 0xFF) << 44)
}

pub fn fp64_recip_step(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    let (value1, type1, _, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, _, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    let product = if (inf1 && zero2) || (zero1 && inf2) {
        fp64_zero(false)
    } else {
        fp64_mul(value1, value2, context, fpcr)
    };

    fp64_sub(fp64_two(false), product, context, fpcr)
}

pub fn fp64_recip_step_fused(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    let value1 = -value1;
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && zero2) || (zero1 && inf2) {
        fp64_two(false)
    } else if inf1 || inf2 {
        fp64_infinity(sign1 ^ sign2)
    } else {
        fp64_flush_to_zero(value1.mul_add(value2, 2.0f64), context, fpcr)
    }
}

pub fn fp64_recpx(value: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    let (_, tp, sign, op) = fp64_unpack(value, context, fpcr);

    if matches!(tp, FpType::SNaN | FpType::QNaN) {
        return fp64_process_nan(tp, op, context, fpcr);
    }

    let not_exp = (!op >> 52) & 0x7FF;
    let max_exp = 0x7FEu64;
    let result_exp = if not_exp == 0x7FF { max_exp } else { not_exp };

    f64::from_bits(u64::from(sign) << 63 | result_exp << 52)
}

pub fn fp64_rsqrt_step(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    let (value1, type1, _, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, _, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    let product = if (inf1 && zero2) || (zero1 && inf2) {
        fp64_zero(false)
    } else {
        fp64_mul(value1, value2, context, fpcr)
    };

    fp64_halved_sub(fp64_three(false), product, context, fpcr)
}

pub fn fp64_halved_sub(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if inf1 && inf2 && sign1 == sign2 {
        fp_process_exception_fpcr(FpException::InvalidOp, context, fpcr);
        fp64_default_nan()
    } else if (inf1 && !sign1) || (inf2 && sign2) {
        fp64_infinity(false)
    } else if (inf1 && sign1) || (inf2 && !sign2) {
        fp64_infinity(true)
    } else if zero1 && zero2 && sign1 != sign2 {
        fp64_zero(sign1)
    } else {
        fp64_flush_to_zero((value1 - value2) / 2.0f64, context, fpcr)
    }
}

pub fn fp64_rsqrt_step_fused(
    value1: f64,
    value2: f64,
    context: &mut ExecutionContext,
    fpcr: Fpcr,
) -> f64 {
    let value1 = -value1;
    let (value1, type1, sign1, op1) = fp64_unpack(value1, context, fpcr);
    let (value2, type2, sign2, op2) = fp64_unpack(value2, context, fpcr);
    let (result, done) = fp64_process_nans(type1, type2, op1, op2, context, fpcr);

    if done {
        return result;
    }

    let inf1 = type1 == FpType::Infinity;
    let zero1 = type1 == FpType::Zero;
    let inf2 = type2 == FpType::Infinity;
    let zero2 = type2 == FpType::Zero;

    if (inf1 && zero2) || (zero1 && inf2) {
        fp64_one_point_five(false)
    } else if inf1 || inf2 {
        fp64_infinity(sign1 ^ sign2)
    } else {
        fp64_flush_to_zero(value1.mul_add(value2, 3.0f64) / 2.0f64, context, fpcr)
    }
}

// =========================================================================
// Absolute difference
// =========================================================================

pub fn fp64_abd(value1: f64, value2: f64, context: &mut ExecutionContext, fpcr: Fpcr) -> f64 {
    fp64_sub(value1, value2, context, fpcr).abs()
}
