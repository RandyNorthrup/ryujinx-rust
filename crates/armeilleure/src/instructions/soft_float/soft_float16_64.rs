// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Half-precision to double-precision conversion.

use super::base::fp_process_exception;
use super::soft_float16::fp16_unpack_cv;
use super::soft_float64::{fp64_default_nan, fp64_infinity, fp64_max_normal, fp64_zero};
use crate::state::{ExecutionContext, FpException, FpRoundingMode, FpType, Fpcr, Fpsr};

pub fn fp16_to_fp64(value_bits: u16, context: &mut ExecutionContext) -> f64 {
    let (tp, sign, real) = fp16_unpack_cv(value_bits, context);

    match tp {
        FpType::SNaN | FpType::QNaN => {
            let result = if context.fpcr.contains(Fpcr::DN) {
                fp64_default_nan()
            } else {
                fp_convert_nan_16_to_64(value_bits)
            };
            if tp == FpType::SNaN {
                fp_process_exception(FpException::InvalidOp, context);
            }
            result
        }
        FpType::Infinity => fp64_infinity(sign),
        FpType::Zero => fp64_zero(sign),
        _ => fp_round_cv_to_f64(real, context),
    }
}

fn fp_round_cv_to_f64(real: f64, context: &mut ExecutionContext) -> f64 {
    const MINIMUM_EXP: i32 = -1022;
    const E: u32 = 11;
    const F: i32 = 52;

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

    if context.fpcr.contains(Fpcr::FZ) && exponent < MINIMUM_EXP {
        context.fpsr |= Fpsr::UFC;
        return fp64_zero(sign);
    }

    let mut biased_exp = (exponent - MINIMUM_EXP + 1).max(0) as u32;

    if biased_exp == 0 {
        mantissa /= 2.0f64.powi(MINIMUM_EXP - exponent);
    }

    let mut int_mant = (mantissa * 2.0f64.powi(F)).floor() as u64;
    let error = mantissa.mul_add(2.0f64.powi(F), -(int_mant as f64));

    if biased_exp == 0 && (error != 0.0 || context.fpcr.contains(Fpcr::UFE)) {
        fp_process_exception(FpException::Underflow, context);
    }

    let rounding_mode = context.rounding_mode();
    let (overflow_to_inf, round_up) = match rounding_mode {
        FpRoundingMode::ToNearest => (true, error > 0.5 || (error == 0.5 && (int_mant & 1) == 1)),
        FpRoundingMode::TowardsPlusInfinity => (!sign, error != 0.0 && !sign),
        FpRoundingMode::TowardsMinusInfinity => (sign, error != 0.0 && sign),
        FpRoundingMode::TowardsZero => (false, false),
        _ => panic!("Invalid rounding mode"),
    };

    if round_up {
        int_mant += 1;
        if int_mant == 1u64 << F {
            biased_exp = 1;
        }
        if int_mant == 1u64 << (F + 1) {
            biased_exp += 1;
            int_mant >>= 1;
        }
    }

    let (result, final_error) = if biased_exp >= (1u32 << E) - 1 {
        let result = if overflow_to_inf {
            fp64_infinity(sign)
        } else {
            fp64_max_normal(sign)
        };
        fp_process_exception(FpException::Overflow, context);
        (result, 1.0)
    } else {
        let result = f64::from_bits(
            u64::from(sign) << 63
                | (u64::from(biased_exp) & 0x7FF) << 52
                | (int_mant & 0x000F_FFFF_FFFF_FFFF),
        );
        (result, error)
    };

    if final_error != 0.0 {
        fp_process_exception(FpException::Inexact, context);
    }

    result
}

fn fp_convert_nan_16_to_64(value_bits: u16) -> f64 {
    f64::from_bits(
        (u64::from(value_bits) & 0x8000) << 48
            | 0x7FF8_0000_0000_0000
            | (u64::from(value_bits) & 0x01FF) << 42,
    )
}
