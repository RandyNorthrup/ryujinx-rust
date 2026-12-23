// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sample-rate conversion for voice playback. Mirrors C#
//! `Renderer/Dsp/ResamplerHelper`:
//! - `Low` (`resample_low_quality`): linear interpolation / zero-lag fast path.
//! - `Default` (`resample_default_quality`): 4-point windowed-sinc polyphase
//!   interpolation (matching Switch's 4-tap `ResamplerHelper.ResampleDefault`).
//! - `High` (`resample_high_quality`): 8-point windowed-sinc polyphase
//!   interpolation (matching Switch's 8-tap `ResamplerHelper.ResampleHigh`).
//!
//! The renderer's mix buffers hold sample values as `f32` (the `i16` value
//! carried as a float, not normalized), so the resampler reads `i16` source
//! samples and writes value-preserving `f32`.

use core::f32::consts::PI;

/// Resamples `input` (`i16` source samples) into `output` at `ratio` starting
/// at `start_offset` using fast 2-point linear interpolation.
pub fn resample_low_quality_with_offset(
    output: &mut [f32],
    input: &[i16],
    start_offset: usize,
    ratio: f32,
    fraction: &mut f32,
) -> usize {
    let mut index = start_offset;
    for slot in output.iter_mut() {
        let s0 = f32::from(input.get(index).copied().unwrap_or(0));
        let s1 = f32::from(input.get(index + 1).copied().unwrap_or(0));
        let t = fraction.clamp(0.0, 1.0);
        *slot = (s1 - s0).mul_add(t, s0);

        *fraction += ratio;
        let step = fraction.trunc();
        index += num_traits::cast::<f32, usize>(step).unwrap_or(0);
        *fraction -= step;
    }
    index.saturating_sub(start_offset)
}

/// Resamples `input` (`i16` source samples) into `output` at `ratio` using
/// fast 2-point linear interpolation (`SampleRateConversionQuality::Low`).
///
/// `ratio = source_rate / target_rate`; `fraction` is the sub-sample position
/// carried across calls for drift-free continuity. One output sample is produced
/// per `output` slot. Returns the number of `input` samples consumed.
pub fn resample_low_quality(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    fraction: &mut f32,
) -> usize {
    resample_low_quality_with_offset(output, input, 0, ratio, fraction)
}

/// Evaluates a normalized Blackman-windowed sinc kernel for a `taps`-point
/// polyphase filter at sub-sample offset `frac` in `[0, 1)`.
fn polyphase_sinc_sample(input: &[i16], index: usize, frac: f32, taps: usize, cutoff: f32) -> f32 {
    let half = i32::try_from(taps / 2).unwrap_or(2);
    let half_f = f32::from(i16::try_from(half).unwrap_or(2));
    let mut acc = 0.0f32;
    let mut weight_sum = 0.0f32;
    for k in 0..taps {
        // Center the kernel around `index + frac` using available look-behind
        // and look-ahead samples, clamping cleanly at buffer boundaries.
        let rel = i32::try_from(k).unwrap_or(0) - (half - 1);
        let pos = index
            .saturating_add_signed(isize::try_from(rel).unwrap_or(0))
            .min(input.len().saturating_sub(1));
        let sample = input.get(pos).copied().map_or(0.0, f32::from);

        let x = f32::from(i16::try_from(rel).unwrap_or(0)) - frac;
        let sinc = if x.abs() < 1.0e-5 {
            1.0
        } else {
            let px = PI * cutoff * x;
            px.sin() / px
        };
        // Blackman window over `[-half, +half]`.
        let u = (x + half_f) / (2.0 * half_f);
        let window = if (0.0..=1.0).contains(&u) {
            0.08f32.mul_add(
                (4.0 * PI * u).cos(),
                0.5f32.mul_add(-(2.0 * PI * u).cos(), 0.42),
            )
        } else {
            0.0
        };
        let w = sinc * window;
        acc = sample.mul_add(w, acc);
        weight_sum += w;
    }
    if weight_sum.abs() > 1.0e-6 {
        acc / weight_sum
    } else {
        input.get(index).copied().map_or(0.0, f32::from)
    }
}

/// Resamples `input` starting at `start_offset` with an `N`-tap sinc filter.
///
/// Allowing `start_offset` lookbehind samples from the preceding 5 ms frame
/// prevents polyphase taps from clamping across frame boundaries (`taps = 4`
/// for `Default`, `taps = 8` for `High`).
pub fn resample_polyphase_with_offset(
    output: &mut [f32],
    input: &[i16],
    start_offset: usize,
    ratio: f32,
    fraction: &mut f32,
    taps: usize,
) -> usize {
    let taps = taps.clamp(2, 8);
    let cutoff = if ratio > 1.0 {
        (0.92 / ratio).clamp(0.15, 1.0)
    } else {
        1.0
    };
    let mut index = start_offset;
    for slot in output.iter_mut() {
        let frac = fraction.clamp(0.0, 1.0);
        *slot = if input.is_empty() {
            0.0
        } else {
            polyphase_sinc_sample(input, index, frac, taps, cutoff)
        };

        *fraction += ratio;
        let step = fraction.trunc();
        index += num_traits::cast::<f32, usize>(step).unwrap_or(0);
        *fraction -= step;
    }
    index.saturating_sub(start_offset)
}

/// Resamples `input` into `output` using an `N`-tap Blackman-windowed sinc
/// polyphase filter (`taps = 4` for `Default`, `taps = 8` for `High`).
///
/// Automatically scales the low-pass cutoff `min(1.0, 0.92 / ratio)` when
/// downsampling (`ratio > 1.0`) to suppress high-frequency aliasing while
/// preserving exact DC unity gain and exact sample consumption.
pub fn resample_polyphase(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    fraction: &mut f32,
    taps: usize,
) -> usize {
    resample_polyphase_with_offset(output, input, 0, ratio, fraction, taps)
}

/// 4-point windowed-sinc resampling (`SampleRateConversionQuality::Default`).
pub fn resample_default_quality(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    fraction: &mut f32,
) -> usize {
    resample_polyphase(output, input, ratio, fraction, 4)
}

/// 8-point windowed-sinc resampling (`SampleRateConversionQuality::High`).
pub fn resample_high_quality(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    fraction: &mut f32,
) -> usize {
    resample_polyphase(output, input, ratio, fraction, 8)
}

#[cfg(test)]
mod tests {
    use super::{resample_default_quality, resample_high_quality, resample_low_quality};

    fn approx(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} != {y}");
        }
    }

    #[test]
    fn unit_ratio_passes_samples_through() {
        let input = [10i16, 20, 30, 40];
        let mut output = [0.0f32; 4];
        let mut fraction = 0.0;
        let consumed = resample_low_quality(&mut output, &input, 1.0, &mut fraction);
        approx(&output, &[10.0, 20.0, 30.0, 40.0]);
        assert_eq!(consumed, 4);
    }

    #[test]
    fn downsample_by_two_skips_every_other_sample() {
        let input = [1i16, 2, 3, 4, 5, 6, 7, 8];
        let mut output = [0.0f32; 4];
        let mut fraction = 0.0;
        let consumed = resample_low_quality(&mut output, &input, 2.0, &mut fraction);
        assert_eq!(consumed, 8);
        approx(&output, &[1.0, 3.0, 5.0, 7.0]);
    }

    #[test]
    fn upsample_interpolates_smoothly() {
        let input = [100i16, 200, 300, 400];
        let mut output = [0.0f32; 6];
        let mut fraction = 0.0;
        resample_low_quality(&mut output, &input, 0.5, &mut fraction);
        assert!(output.iter().all(|&s| (100.0..=400.0).contains(&s)));
        assert!((output[0] - 100.0).abs() < 1e-4);
        assert!((output[1] - 150.0).abs() < 1e-4);
    }

    #[test]
    fn polyphase_preserves_dc_and_matches_sample_consumption() {
        let dc = [1234i16; 32];
        let mut out4 = [0.0f32; 12];
        let mut out8 = [0.0f32; 12];
        let mut f4 = 0.0;
        let mut f8 = 0.0;
        let c4 = resample_default_quality(&mut out4, &dc, 1.5, &mut f4);
        let c8 = resample_high_quality(&mut out8, &dc, 1.5, &mut f8);
        assert_eq!(c4, 18);
        assert_eq!(c8, 18);
        for (&a, &b) in out4.iter().zip(&out8) {
            assert!((a - 1234.0).abs() < 1e-2, "4-tap DC drift: {a}");
            assert!((b - 1234.0).abs() < 1e-2, "8-tap DC drift: {b}");
        }
    }

    #[test]
    fn fraction_carries_across_calls() {
        let input: Vec<i16> = (0..16).collect();
        let mut frac_split = 0.0;
        let mut out_a = [0.0f32; 4];
        let consumed_a = resample_low_quality(&mut out_a, &input, 1.5, &mut frac_split);
        let mut out_b = [0.0f32; 4];
        let consumed_b =
            resample_low_quality(&mut out_b, &input[consumed_a..], 1.5, &mut frac_split);

        let mut frac_whole = 0.0;
        let mut out_whole = [0.0f32; 8];
        resample_low_quality(&mut out_whole, &input, 1.5, &mut frac_whole);

        let combined: Vec<f32> = out_a.iter().chain(&out_b).copied().collect();
        approx(&combined, &out_whole);
        assert!(consumed_b > 0);
    }
}
