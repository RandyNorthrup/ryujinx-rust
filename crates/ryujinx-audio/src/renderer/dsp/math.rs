// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Scalar helpers for the renderer's innermost loops.
//!
//! Release builds target baseline `x86-64`, which has neither FMA nor
//! `roundps`. There `f32::mul_add` and `f32::round_ties_even` each compile to an
//! out-of-line libm call per sample, which also stops LLVM vectorising the
//! surrounding loop. These helpers express the same arithmetic in plain
//! operations that inline and vectorise on every target.

/// `2^23`: from here up every finite `f32` is already an integer.
const INTEGER_THRESHOLD: f32 = 8_388_608.0;

/// Rounds to the nearest integer, ties to even; bit-identical to
/// [`f32::round_ties_even`] for every input (signed zeros, infinities, and NaN
/// included).
///
/// Adding then subtracting `2^23` (with the sign of `value`) pushes the fraction
/// out of the mantissa, so the FPU's default ties-to-even rounding does the work.
#[inline]
pub fn round_even(value: f32) -> f32 {
    let bias = INTEGER_THRESHOLD.copysign(value);
    let rounded = ((value + bias) - bias).copysign(value);
    if value.abs() < INTEGER_THRESHOLD {
        rounded
    } else {
        value
    }
}

/// `a * b + c`: fused where the target has FMA in hardware, otherwise two
/// ordinary (inlinable) operations rather than a libm `fmaf` call.
#[inline]
#[allow(clippy::suboptimal_flops)]
pub fn madd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Splits a non-negative resampler position into whole source samples and the
/// remaining sub-sample fraction (`position.trunc()` and what is left).
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn split_position(position: f32) -> (usize, f32) {
    if (0.0..INTEGER_THRESHOLD).contains(&position) {
        // In range, so the i32 round trip is exact (one `cvttss2si`).
        let whole = position as i32;
        (whole as usize, position - whole as f32)
    } else {
        let whole = position.trunc();
        (
            num_traits::cast::<f32, usize>(whole).unwrap_or(0),
            position - whole,
        )
    }
}

/// Whether every sample is (positive or negative) zero. Written as a fold over
/// the magnitude bits so it vectorises.
#[inline]
pub fn is_silent(samples: &[f32]) -> bool {
    samples
        .iter()
        .fold(0u32, |bits, sample| bits | (sample.to_bits() << 1))
        == 0
}

#[cfg(test)]
mod tests {
    use super::{is_silent, madd, round_even, split_position};

    #[test]
    fn is_silent_ignores_the_sign_of_zero() {
        assert!(is_silent(&[]));
        assert!(is_silent(&[0.0, -0.0, 0.0]));
        assert!(!is_silent(&[0.0, f32::MIN_POSITIVE]));
        assert!(!is_silent(&[f32::NAN, 0.0]));
    }

    #[test]
    fn round_even_is_bit_identical_to_std() {
        let specials = [
            0.0f32,
            -0.0,
            0.5,
            -0.5,
            1.5,
            2.5,
            -2.5,
            0.499_999_97,
            8_388_607.5,
            8_388_608.0,
            -8_388_609.0,
            1.0e30,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for v in specials {
            assert_eq!(
                round_even(v).to_bits(),
                v.round_ties_even().to_bits(),
                "{v}"
            );
        }
        assert!(round_even(f32::NAN).is_nan());
        // A stride coprime to 2^32 visits signs, exponents, and mantissas evenly.
        let mut bits = 0u32;
        for _ in 0..500_000 {
            bits = bits.wrapping_add(2_654_435_761);
            let v = f32::from_bits(bits);
            if !v.is_nan() {
                assert_eq!(
                    round_even(v).to_bits(),
                    v.round_ties_even().to_bits(),
                    "{v}"
                );
            }
        }
    }

    #[test]
    fn madd_multiplies_then_adds() {
        assert_eq!(madd(3.0, 4.0, 5.0), 17.0);
        assert_eq!(madd(-0.5, 8.0, 1.0), -3.0);
    }

    #[test]
    fn split_position_matches_trunc() {
        for p in [0.0f32, 0.25, 0.999_999_9, 1.0, 1.75, 240.5, 8_388_607.5] {
            let (whole, fraction) = split_position(p);
            assert_eq!(
                whole,
                num_traits::cast::<f32, usize>(p.trunc()).unwrap(),
                "{p}"
            );
            assert_eq!(fraction, p - p.trunc(), "{p}");
        }
        // Positions beyond the exact range take the general path.
        assert_eq!(split_position(16_777_216.0), (16_777_216, 0.0));
    }
}
