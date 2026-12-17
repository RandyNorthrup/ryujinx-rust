// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Single-precision to half-precision conversion.

use super::base::fp_process_exception;
use super::soft_float16::{fp16_default_nan, fp16_infinity, fp16_round_cv, fp16_zero};
use crate::state::{ExecutionContext, FpException, FpType, Fpcr};

pub fn fp32_to_fp16(value: f32, context: &mut ExecutionContext) -> u16 {
    let (real, tp, sign, value_bits) = fp32_unpack_cv(value, context);

    let alt_hp = context.fpcr.contains(Fpcr::AHP);

    match tp {
        FpType::SNaN | FpType::QNaN => {
            let result_bits = if alt_hp {
                fp16_zero(sign)
            } else if context.fpcr.contains(Fpcr::DN) {
                fp16_default_nan()
            } else {
                fp_convert_nan_32_to_16(value_bits)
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

fn fp32_unpack_cv(value: f32, context: &mut ExecutionContext) -> (f64, FpType, bool, u32) {
    let bits = value.to_bits();
    let sign = ((!bits) & 0x8000_0000) == 0;
    let exp32 = (bits & 0x7F80_0000) >> 23;
    let frac32 = bits & 0x007F_FFFF;

    let (tp, real) = if exp32 == 0 {
        if frac32 == 0 || context.fpcr.contains(Fpcr::FZ) {
            if frac32 != 0 {
                fp_process_exception(FpException::InputDenorm, context);
            }
            (FpType::Zero, 0.0f64)
        } else {
            // Subnormal
            let real = 2.0f64.powi(-126) * (f64::from(frac32) * 2.0f64.powi(-23));
            (FpType::Nonzero, real)
        }
    } else if exp32 == 0xFF {
        if frac32 == 0 {
            (FpType::Infinity, 2.0f64.powi(1000))
        } else {
            let tp = if (!frac32 & 0x0040_0000) == 0 {
                FpType::QNaN
            } else {
                FpType::SNaN
            };
            (tp, 0.0f64)
        }
    } else {
        // Normal
        let real =
            2.0f64.powi(exp32 as i32 - 127) * f64::from(frac32).mul_add(2.0f64.powi(-23), 1.0);
        (FpType::Nonzero, real)
    };

    let real = if sign { -real } else { real };
    (real, tp, sign, bits)
}

const fn fp_convert_nan_32_to_16(value_bits: u32) -> u16 {
    ((value_bits & 0x8000_0000) >> 16 | 0x7E00 | (value_bits & 0x003F_E000) >> 13) as u16
}
