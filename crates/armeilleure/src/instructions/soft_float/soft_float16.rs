// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Half-precision (f16) software float helpers.

use super::base::{fp_process_exception, fpcr_rounding_mode};
use crate::state::{ExecutionContext, FpException, FpRoundingMode, FpType, Fpcr};

#[must_use]
pub const fn fp16_default_nan() -> u16 {
    0x7E00
}

#[must_use]
pub const fn fp16_infinity(sign: bool) -> u16 {
    if sign { 0xFC00 } else { 0x7C00 }
}

#[must_use]
pub const fn fp16_zero(sign: bool) -> u16 {
    if sign { 0x8000 } else { 0x0000 }
}

#[must_use]
pub const fn fp16_max_normal(sign: bool) -> u16 {
    if sign { 0xFBFF } else { 0x7BFF }
}

#[must_use]
pub fn fp16_unpack_cv(value_bits: u16, context: &ExecutionContext) -> (FpType, bool, f64) {
    let sign = (!u32::from(value_bits) & 0x8000) == 0;
    let exp16 = (u32::from(value_bits) & 0x7C00) >> 10;
    let frac16 = u32::from(value_bits) & 0x03FF;

    let (fp_type, real) = if exp16 == 0 {
        if frac16 == 0 {
            (FpType::Zero, 0.0f64)
        } else {
            // Subnormal
            let real = 2.0f64.powi(-14) * (f64::from(frac16) * 2.0f64.powi(-10));
            (FpType::Nonzero, real)
        }
    } else if exp16 == 0x1F && !context.fpcr.contains(Fpcr::AHP) {
        if frac16 == 0 {
            (FpType::Infinity, 2.0f64.powi(1000))
        } else {
            let tp = if (!frac16 & 0x0200) == 0 {
                FpType::QNaN
            } else {
                FpType::SNaN
            };
            (tp, 0.0f64)
        }
    } else {
        // Normal
        let real =
            2.0f64.powi(exp16 as i32 - 15) * f64::from(frac16).mul_add(2.0f64.powi(-10), 1.0);
        (FpType::Nonzero, real)
    };

    let real = if sign { -real } else { real };
    (fp_type, sign, real)
}

pub fn fp16_round_cv(real: f64, context: &mut ExecutionContext) -> u16 {
    const MINIMUM_EXP: i32 = -14;
    const E: u32 = 5;
    const F: i32 = 10;

    let (sign, mut mantissa) = if real < 0.0 {
        (true, -real)
    } else {
        (false, real)
    };

    let mut exponent: i32 = 0;
    while mantissa < 1.0 {
        mantissa *= 2.0;
        exponent -= 1;
    }
    while mantissa >= 2.0 {
        mantissa /= 2.0;
        exponent += 1;
    }

    let mut biased_exp = (exponent - MINIMUM_EXP + 1).max(0) as u32;

    if biased_exp == 0 {
        mantissa /= 2.0f64.powi(MINIMUM_EXP - exponent);
    }

    let mut int_mant = (mantissa * 2.0f64.powi(F)).floor() as u32;
    let error = mantissa.mul_add(2.0f64.powi(F), -f64::from(int_mant));

    if biased_exp == 0 && (error != 0.0 || context.fpcr.contains(Fpcr::UFE)) {
        fp_process_exception(FpException::Underflow, context);
    }

    let (overflow_to_inf, round_up) = match fpcr_rounding_mode(context.fpcr) {
        FpRoundingMode::ToNearest => (true, error > 0.5 || (error == 0.5 && (int_mant & 1) == 1)),
        FpRoundingMode::TowardsPlusInfinity => (!sign, error != 0.0 && !sign),
        FpRoundingMode::TowardsMinusInfinity => (sign, error != 0.0 && sign),
        FpRoundingMode::TowardsZero => (false, false),
        _ => panic!("Invalid rounding mode"),
    };

    if round_up {
        int_mant += 1;
        if int_mant == 1 << F {
            biased_exp = 1;
        }
        if int_mant == 1 << (F + 1) {
            biased_exp += 1;
            int_mant >>= 1;
        }
    }

    let result_bits;
    let mut final_error = error;

    if context.fpcr.contains(Fpcr::AHP) {
        if biased_exp >= 1u32 << E {
            result_bits = (u32::from(sign) << 15 | 0x7FFF) as u16;
            fp_process_exception(FpException::InvalidOp, context);
            final_error = 0.0;
        } else {
            result_bits =
                (u32::from(sign) << 15 | (biased_exp & 0x1F) << 10 | (int_mant & 0x03FF)) as u16;
        }
    } else {
        if biased_exp >= (1u32 << E) - 1 {
            result_bits = if overflow_to_inf {
                fp16_infinity(sign)
            } else {
                fp16_max_normal(sign)
            };
            fp_process_exception(FpException::Overflow, context);
            final_error = 1.0;
        } else {
            result_bits =
                (u32::from(sign) << 15 | (biased_exp & 0x1F) << 10 | (int_mant & 0x03FF)) as u16;
        }
    }

    if final_error != 0.0 {
        fp_process_exception(FpException::Inexact, context);
    }

    result_bits
}
