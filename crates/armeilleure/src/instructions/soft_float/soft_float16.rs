// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Half-precision (f16) software float helpers.

use super::base::{fp_process_exception, fpcr_rounding_mode};
use crate::state::{ExecutionContext, FpException, FpRoundingMode, FpType, Fpcr};
use std::cmp::Ordering;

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

// =========================================================================
// Arithmetic (FEAT_FP16)
//
// Every finite half is an integer multiple of 2^-24 below 2^16, so sums,
// products and fused multiply-adds are computed exactly in fixed point and then
// rounded once. Only integer operations are used: the results do not depend on
// the host rounding mode. `FPCR.FZ` and `FPCR.AHP` do not apply to these
// instructions. Like the host instructions that implement single and double
// arithmetic, they do not accumulate FPSR exceptions.
// =========================================================================

/// Fraction bits of [`fp16_to_fixed`].
const FIXED_FRACTION_BITS: u32 = 24;

const fn fp16_is_nan(value: u16) -> bool {
    value & 0x7FFF > 0x7C00
}

const fn fp16_is_signaling(value: u16) -> bool {
    fp16_is_nan(value) && value & 0x0200 == 0
}

const fn fp16_is_infinity(value: u16) -> bool {
    value & 0x7FFF == 0x7C00
}

const fn fp16_is_zero(value: u16) -> bool {
    matches!(value, 0 | 0x8000)
}

const fn fp16_is_negative(value: u16) -> bool {
    value & 0x8000 != 0
}

/// A finite half times 2^24.
fn fp16_to_fixed(value: u16) -> i128 {
    let exponent = (value >> 10) & 0x1F;
    let fraction = i128::from(value & 0x03FF);
    let magnitude = if exponent == 0 {
        fraction
    } else {
        (fraction | 0x0400) << (exponent - 1)
    };
    if fp16_is_negative(value) {
        -magnitude
    } else {
        magnitude
    }
}

/// ARM `FPProcessNaNs`: the first signaling NaN, else the first quiet NaN, made
/// quiet, or the default NaN if `FPCR.DN` is set. `None` without NaN operands.
fn fp16_process_nans(operands: &[u16], fpcr: Fpcr) -> Option<u16> {
    let signaling = operands.iter().find(|&&value| fp16_is_signaling(value));
    let nan = signaling.or_else(|| operands.iter().find(|&&value| fp16_is_nan(value)))?;
    Some(if fpcr.contains(Fpcr::DN) {
        fp16_default_nan()
    } else {
        nan | 0x0200
    })
}

/// Round `magnitude * 2^-fraction_bits` (at least 24 of them), plus something
/// smaller than one unit of `magnitude` if `sticky`, to a half with `sign`.
fn fp16_round_fixed(
    sign: bool,
    magnitude: u128,
    fraction_bits: u32,
    sticky: bool,
    fpcr: Fpcr,
) -> u16 {
    // Keep 11 significant bits, but none below 2^-24.
    let shift = (128 - magnitude.leading_zeros())
        .saturating_sub(11)
        .max(fraction_bits - FIXED_FRACTION_BITS);
    let mantissa = (magnitude >> shift) as u32;
    let rest = magnitude & ((1 << shift) - 1);

    let inexact = rest != 0 || sticky;
    let (round_up, overflow_to_infinity) = match fpcr_rounding_mode(fpcr) {
        FpRoundingMode::TowardsPlusInfinity => (inexact && !sign, !sign),
        FpRoundingMode::TowardsMinusInfinity => (inexact && sign, sign),
        FpRoundingMode::TowardsZero => (false, false),
        _ => {
            let above_half = match (rest << 1).cmp(&(1 << shift)) {
                Ordering::Less => false,
                Ordering::Equal => sticky || mantissa & 1 != 0,
                Ordering::Greater => true,
            };
            (above_half, true)
        }
    };

    // The implicit bit of `mantissa` adds one to the exponent field, and so does
    // a carry out of rounding.
    let exponent = shift + FIXED_FRACTION_BITS - fraction_bits;
    let result = (exponent << 10) + mantissa + u32::from(round_up);
    let result = if result < 0x7C00 {
        result as u16
    } else if overflow_to_infinity {
        fp16_infinity(false)
    } else {
        fp16_max_normal(false)
    };
    u16::from(sign) << 15 | result
}

/// Round a sum of two terms with the given signs.
fn fp16_round_sum(
    sum: i128,
    fraction_bits: u32,
    (sign_1, sign_2): (bool, bool),
    fpcr: Fpcr,
) -> u16 {
    if sum != 0 {
        fp16_round_fixed(sum < 0, sum.unsigned_abs(), fraction_bits, false, fpcr)
    } else if sign_1 == sign_2 {
        // Terms of the same sign cancel only if both are zero.
        fp16_zero(sign_1)
    } else {
        fp16_zero(fpcr_rounding_mode(fpcr) == FpRoundingMode::TowardsMinusInfinity)
    }
}

/// `n + m`.
#[must_use]
pub fn fp16_add(n: u16, m: u16, fpcr: Fpcr) -> u16 {
    if let Some(nan) = fp16_process_nans(&[n, m], fpcr) {
        return nan;
    }
    match (fp16_is_infinity(n), fp16_is_infinity(m)) {
        (true, true) if n != m => fp16_default_nan(),
        (true, _) => n,
        (_, true) => m,
        _ => fp16_round_sum(
            fp16_to_fixed(n) + fp16_to_fixed(m),
            FIXED_FRACTION_BITS,
            (fp16_is_negative(n), fp16_is_negative(m)),
            fpcr,
        ),
    }
}

/// `n - m`.
#[must_use]
pub fn fp16_sub(n: u16, m: u16, fpcr: Fpcr) -> u16 {
    // Negating a NaN would change the result.
    fp16_process_nans(&[n, m], fpcr).unwrap_or_else(|| fp16_add(n, m ^ 0x8000, fpcr))
}

/// `n * m`.
#[must_use]
pub fn fp16_mul(n: u16, m: u16, fpcr: Fpcr) -> u16 {
    if let Some(nan) = fp16_process_nans(&[n, m], fpcr) {
        return nan;
    }
    let sign = fp16_is_negative(n ^ m);
    match (
        fp16_is_infinity(n) || fp16_is_infinity(m),
        fp16_is_zero(n) || fp16_is_zero(m),
    ) {
        (true, true) => fp16_default_nan(),
        (true, false) => fp16_infinity(sign),
        (false, true) => fp16_zero(sign),
        (false, false) => fp16_round_fixed(
            sign,
            (fp16_to_fixed(n) * fp16_to_fixed(m)).unsigned_abs(),
            2 * FIXED_FRACTION_BITS,
            false,
            fpcr,
        ),
    }
}

/// `n / m`.
#[must_use]
pub fn fp16_div(n: u16, m: u16, fpcr: Fpcr) -> u16 {
    // No quotient is below 2^-40, which leaves it at least 8 bits, and the
    // remainder decides what those cannot.
    const QUOTIENT_FRACTION_BITS: u32 = 48;

    if let Some(nan) = fp16_process_nans(&[n, m], fpcr) {
        return nan;
    }
    let sign = fp16_is_negative(n ^ m);
    if fp16_is_infinity(n) && fp16_is_infinity(m) || fp16_is_zero(n) && fp16_is_zero(m) {
        return fp16_default_nan();
    }
    if fp16_is_infinity(n) || fp16_is_zero(m) {
        return fp16_infinity(sign);
    }
    if fp16_is_zero(n) || fp16_is_infinity(m) {
        return fp16_zero(sign);
    }
    let dividend = fp16_to_fixed(n).unsigned_abs() << QUOTIENT_FRACTION_BITS;
    let divisor = fp16_to_fixed(m).unsigned_abs();
    fp16_round_fixed(
        sign,
        dividend / divisor,
        QUOTIENT_FRACTION_BITS,
        dividend % divisor != 0,
        fpcr,
    )
}

/// `a + n * m`, rounded once.
#[must_use]
pub fn fp16_mul_add(a: u16, n: u16, m: u16, fpcr: Fpcr) -> u16 {
    let infinite_product = fp16_is_infinity(n) || fp16_is_infinity(m);
    let invalid_product = infinite_product && (fp16_is_zero(n) || fp16_is_zero(m));
    // Even a quiet NaN addend does not hide an invalid product.
    if invalid_product && !fp16_is_signaling(a) {
        return fp16_default_nan();
    }
    if let Some(nan) = fp16_process_nans(&[a, n, m], fpcr) {
        return nan;
    }
    let product_sign = fp16_is_negative(n ^ m);
    if infinite_product {
        let product = fp16_infinity(product_sign);
        return if fp16_is_infinity(a) && a != product {
            fp16_default_nan()
        } else {
            product
        };
    }
    if fp16_is_infinity(a) {
        return a;
    }
    fp16_round_sum(
        (fp16_to_fixed(a) << FIXED_FRACTION_BITS) + fp16_to_fixed(n) * fp16_to_fixed(m),
        2 * FIXED_FRACTION_BITS,
        (fp16_is_negative(a), product_sign),
        fpcr,
    )
}

/// The greater of two numbers, or the lesser. `+0` is greater than `-0`.
fn fp16_select(n: u16, m: u16, greater: bool) -> u16 {
    // Maps the halves to integers in the same order.
    let key = |value: u16| {
        let magnitude = i32::from(value & 0x7FFF);
        if fp16_is_negative(value) {
            -1 - magnitude
        } else {
            magnitude
        }
    };
    if (key(n) > key(m)) == greater { n } else { m }
}

/// `FMAX`.
#[must_use]
pub fn fp16_max(n: u16, m: u16, fpcr: Fpcr) -> u16 {
    fp16_process_nans(&[n, m], fpcr).unwrap_or_else(|| fp16_select(n, m, true))
}

/// `FMIN`.
#[must_use]
pub fn fp16_min(n: u16, m: u16, fpcr: Fpcr) -> u16 {
    fp16_process_nans(&[n, m], fpcr).unwrap_or_else(|| fp16_select(n, m, false))
}

/// The number, if the operands are a number and a quiet NaN.
fn fp16_number_over_quiet_nan(n: u16, m: u16) -> Option<u16> {
    let is_quiet = |value| fp16_is_nan(value) && !fp16_is_signaling(value);
    match (fp16_is_nan(n), fp16_is_nan(m)) {
        (false, true) if is_quiet(m) => Some(n),
        (true, false) if is_quiet(n) => Some(m),
        _ => None,
    }
}

/// `FMAXNM`.
#[must_use]
pub fn fp16_max_num(n: u16, m: u16, fpcr: Fpcr) -> u16 {
    fp16_number_over_quiet_nan(n, m).unwrap_or_else(|| fp16_max(n, m, fpcr))
}

/// `FMINNM`.
#[must_use]
pub fn fp16_min_num(n: u16, m: u16, fpcr: Fpcr) -> u16 {
    fp16_number_over_quiet_nan(n, m).unwrap_or_else(|| fp16_min(n, m, fpcr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instructions::soft_float::fp64_to_fp16;

    const ROUNDING_MODES: [u32; 4] = [0, 1 << 22, 2 << 22, 3 << 22];

    fn to_f64(value: u16) -> f64 {
        fp16_to_fixed(value) as f64 / f64::from(1 << FIXED_FRACTION_BITS)
    }

    /// Finite halves of every exponent and both signs.
    fn samples() -> impl Iterator<Item = u16> + Clone {
        let fractions = [0, 1, 2, 0x155, 0x1FF, 0x200, 0x2AB, 0x3FE, 0x3FF];
        (0..0x3F)
            .filter(|exponent| exponent & 0x1F != 0x1F)
            .flat_map(move |sign_exponent: u16| {
                fractions.map(|fraction| sign_exponent << 10 | fraction)
            })
    }

    #[test]
    fn fp16_rounding_agrees_with_the_double_to_half_conversion() {
        // Sums and products of halves are exact in double precision, and a
        // quotient keeps enough bits there for the second rounding not to matter.
        for bits in ROUNDING_MODES {
            let fpcr = Fpcr::from_bits_retain(bits);
            let mut context = ExecutionContext {
                fpcr,
                ..ExecutionContext::default()
            };
            for (n, m) in samples().flat_map(|n| samples().map(move |m| (n, m))) {
                let (x, y) = (to_f64(n), to_f64(m));
                if x + y != 0.0 {
                    assert_eq!(fp16_add(n, m, fpcr), fp64_to_fp16(x + y, &mut context));
                }
                if x - y != 0.0 {
                    assert_eq!(fp16_sub(n, m, fpcr), fp64_to_fp16(x - y, &mut context));
                }
                if x * y != 0.0 {
                    assert_eq!(fp16_mul(n, m, fpcr), fp64_to_fp16(x * y, &mut context));
                }
                if x != 0.0 && y != 0.0 {
                    assert_eq!(fp16_div(n, m, fpcr), fp64_to_fp16(x / y, &mut context));
                }
            }
        }
    }

    #[test]
    fn fp16_multiply_add_rounds_once() {
        let nearest = Fpcr::empty();
        // 1 + 2^-10 squared is 1 + 2^-9 + 2^-20, which rounds to 0x3C02. Only the
        // fused form still sees the 2^-20.
        assert_eq!(fp16_mul(0x3C01, 0x3C01, nearest), 0x3C02);
        assert_eq!(fp16_mul_add(0xBC02, 0x3C01, 0x3C01, nearest), 0x0010);
        // A tiny addend decides a tie.
        assert_eq!(fp16_mul_add(0x0001, 0x3C01, 0x3E00, nearest), 0x3E02);
        assert_eq!(fp16_mul_add(0x8001, 0x3C01, 0x3E00, nearest), 0x3E01);
    }

    #[test]
    fn fp16_zero_signs_follow_the_rounding_mode() {
        for bits in ROUNDING_MODES {
            let fpcr = Fpcr::from_bits_retain(bits);
            let cancelled = if bits == 2 << 22 { 0x8000 } else { 0 };
            assert_eq!(fp16_add(0x3C00, 0xBC00, fpcr), cancelled);
            assert_eq!(fp16_sub(0x3C00, 0x3C00, fpcr), cancelled);
            assert_eq!(fp16_mul_add(0xBC00, 0x3C00, 0x3C00, fpcr), cancelled);
            assert_eq!(fp16_add(0, 0x8000, fpcr), cancelled);
            assert_eq!(fp16_add(0x8000, 0x8000, fpcr), 0x8000);
            assert_eq!(fp16_add(0, 0, fpcr), 0);
        }
    }

    #[test]
    fn fp16_overflow_and_underflow_follow_the_rounding_mode() {
        let modes = ROUNDING_MODES.map(Fpcr::from_bits_retain);
        let results = |op: fn(u16, u16, Fpcr) -> u16, n, m| modes.map(|fpcr| op(n, m, fpcr));
        assert_eq!(
            results(fp16_add, 0x7BFF, 0x7BFF),
            [0x7C00, 0x7C00, 0x7BFF, 0x7BFF]
        );
        assert_eq!(
            results(fp16_mul, 0x7BFF, 0xFBFF),
            [0xFC00, 0xFBFF, 0xFC00, 0xFBFF]
        );
        // The smallest subnormal times one half is a tie; over the largest half
        // it is far below.
        assert_eq!(results(fp16_mul, 1, 0x3800), [0, 1, 0, 0]);
        assert_eq!(
            results(fp16_div, 1, 0xFBFF),
            [0x8000, 0x8000, 0x8001, 0x8000]
        );
    }

    #[test]
    fn fp16_special_operands() {
        const INF: u16 = 0x7C00;
        const QUIET: u16 = 0x7E12;
        const SIGNALING: u16 = 0xFC34;
        let none = Fpcr::empty();
        assert_eq!(fp16_add(INF, 0xFC00, none), 0x7E00);
        assert_eq!(fp16_sub(INF, INF, none), 0x7E00);
        assert_eq!(fp16_mul(INF, 0x8000, none), 0x7E00);
        assert_eq!(fp16_div(0, 0x8000, none), 0x7E00);
        assert_eq!(fp16_div(INF, INF, none), 0x7E00);
        assert_eq!(fp16_div(0xBC00, 0, none), 0xFC00);
        assert_eq!(fp16_div(0xBC00, INF, none), 0x8000);
        // A signaling NaN comes first, and keeps its sign even when subtracted.
        assert_eq!(fp16_sub(QUIET, SIGNALING, none), 0xFE34);
        assert_eq!(fp16_add(QUIET, SIGNALING, Fpcr::DN), 0x7E00);
        assert_eq!(fp16_mul_add(QUIET, INF, 0, none), 0x7E00);
        assert_eq!(fp16_mul_add(SIGNALING, INF, 0, none), 0xFE34);
        assert_eq!(fp16_max(QUIET, 0x3C00, none), QUIET);
        assert_eq!(fp16_max_num(QUIET, 0x3C00, none), 0x3C00);
        assert_eq!(fp16_min_num(0x3C00, SIGNALING, none), 0xFE34);
        assert_eq!(fp16_max(0x8000, 0, none), 0);
        assert_eq!(fp16_min(0, 0x8000, none), 0x8000);
    }
}
