// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Half-precision to single-precision conversion.

use super::base::fp_process_exception;
use super::soft_float16::fp16_unpack_cv;
use super::soft_float32::{fp32_default_nan, fp32_infinity, fp32_max_normal, fp32_zero};
use crate::state::{ExecutionContext, FpException, FpRoundingMode, FpType, Fpcr, Fpsr};

pub fn fp16_to_fp32(value_bits: u16, context: &mut ExecutionContext) -> f32 {
    let (tp, sign, real) = fp16_unpack_cv(value_bits, context);

    match tp {
        FpType::SNaN | FpType::QNaN => {
            let result = if context.fpcr.contains(Fpcr::DN) {
                fp32_default_nan()
            } else {
                fp_convert_nan_16_to_32(value_bits)
            };
            if tp == FpType::SNaN {
                fp_process_exception(FpException::InvalidOp, context);
            }
            result
        }
        FpType::Infinity => fp32_infinity(sign),
        FpType::Zero => fp32_zero(sign),
        _ => fp_round_cv_to_f32(real, context),
    }
}

fn fp_round_cv_to_f32(real: f64, context: &mut ExecutionContext) -> f32 {
    const MINIMUM_EXP: i32 = -126;
    const E: u32 = 8;
    const F: i32 = 23;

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
        return fp32_zero(sign);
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
        if int_mant == 1 << F {
            biased_exp = 1;
        }
        if int_mant == 1 << (F + 1) {
            biased_exp += 1;
            int_mant >>= 1;
        }
    }

    let (result, final_error) = if biased_exp >= (1u32 << E) - 1 {
        let result = if overflow_to_inf {
            fp32_infinity(sign)
        } else {
            fp32_max_normal(sign)
        };
        fp_process_exception(FpException::Overflow, context);
        (result, 1.0)
    } else {
        let result = f32::from_bits(
            u32::from(sign) << 31 | (biased_exp & 0xFF) << 23 | (int_mant & 0x007F_FFFF),
        );
        (result, error)
    };

    if final_error != 0.0 {
        fp_process_exception(FpException::Inexact, context);
    }

    result
}

fn fp_convert_nan_16_to_32(value_bits: u16) -> f32 {
    f32::from_bits(
        (u32::from(value_bits) & 0x8000) << 16
            | 0x7FC0_0000
            | (u32::from(value_bits) & 0x01FF) << 13,
    )
}
