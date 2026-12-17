// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Double-precision to half-precision conversion.

use super::base::fp_process_exception;
use super::soft_float16::{fp16_default_nan, fp16_infinity, fp16_round_cv, fp16_zero};
use crate::state::{ExecutionContext, FpException, FpType, Fpcr};

pub fn fp64_to_fp16(value: f64, context: &mut ExecutionContext) -> u16 {
    let (real, tp, sign, value_bits) = fp64_unpack_cv(value, context);

    let alt_hp = context.fpcr.contains(Fpcr::AHP);

    match tp {
        FpType::SNaN | FpType::QNaN => {
            let result_bits = if alt_hp {
                fp16_zero(sign)
            } else if context.fpcr.contains(Fpcr::DN) {
                fp16_default_nan()
            } else {
                fp_convert_nan_64_to_16(value_bits)
            };
            if tp == FpType::SNaN || alt_hp {
                fp_process_exception(FpException::InvalidOp, context);
            }
            result_bits
        }
        FpType::Infinity => {
            if alt_hp {
                let result_bits = (u32::from(sign) << 15 | 0x7FFF) as u16;
                fp_process_exception(FpException::InvalidOp, context);
                result_bits
            } else {
                fp16_infinity(sign)
            }
        }
        FpType::Zero => fp16_zero(sign),
        _ => fp16_round_cv(real, context),
    }
}

fn fp64_unpack_cv(value: f64, context: &mut ExecutionContext) -> (f64, FpType, bool, u64) {
    let bits = value.to_bits();
    let sign = ((!bits) & 0x8000_0000_0000_0000) == 0;
    let exp64 = (bits & 0x7FF0_0000_0000_0000) >> 52;
    let frac64 = bits & 0x000F_FFFF_FFFF_FFFF;

    let (tp, real) = if exp64 == 0 {
        if frac64 == 0 || context.fpcr.contains(Fpcr::FZ) {
            if frac64 != 0 {
                fp_process_exception(FpException::InputDenorm, context);
            }
            (FpType::Zero, 0.0f64)
        } else {
            // Subnormal
            let real = 2.0f64.powi(-1022) * (frac64 as f64 * 2.0f64.powi(-52));
            (FpType::Nonzero, real)
        }
    } else if exp64 == 0x7FF {
        if frac64 == 0 {
            (FpType::Infinity, 2.0f64.powi(1000))
        } else {
            let tp = if (!frac64 & 0x0008_0000_0000_0000) == 0 {
                FpType::QNaN
            } else {
                FpType::SNaN
            };
            (tp, 0.0f64)
        }
    } else {
        // Normal
        let real =
            2.0f64.powi(exp64 as i32 - 1023) * (frac64 as f64).mul_add(2.0f64.powi(-52), 1.0);
        (FpType::Nonzero, real)
    };

    let real = if sign { -real } else { real };
    (real, tp, sign, bits)
}

const fn fp_convert_nan_64_to_16(value_bits: u64) -> u16 {
    ((value_bits & 0x8000_0000_0000_0000) >> 48
        | 0x7E00
        | (value_bits & 0x0007_FC00_0000_0000) >> 42) as u16
}
