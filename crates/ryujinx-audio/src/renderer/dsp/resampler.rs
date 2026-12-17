// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sample-rate conversion for voice playback. Mirrors the low-quality path of
//! C# `Renderer/Dsp/ResamplerHelper` (the windowed-sinc Default/High qualities
//! are a follow-up).
//!
//! The renderer's mix buffers hold sample values as `f32` (the `i16` value
//! carried as a float, not normalized), so the resampler reads `i16` source
//! samples and writes value-preserving `f32`.

/// Resamples `input` (`i16` source samples) into `output` at `ratio`.
///
/// `ratio = source_rate / target_rate`; `fraction` is the sub-sample position
/// carried across calls for drift-free continuity. One output sample is produced
/// per `output` slot. Mirrors C# `ResamplerHelper.ResampleLowQuality`. Returns
/// the number of `input` samples consumed (so the caller can advance the voice
/// by exactly that much).
pub fn resample_low_quality(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    fraction: &mut f32,
) -> usize {
    let mut index = 0usize;
    for slot in output.iter_mut() {
        // Hold the current source sample, or step to the next when the fraction
        // has advanced past it.
        let sample = if *fraction > 1.0 {
            input.get(index + 1).copied()
        } else {
            input.get(index).copied()
        }
        .unwrap_or(0);

        *slot = f32::from(sample);

        *fraction += ratio;
        // `trunc` of a non-negative ratio accumulator is the whole-sample step.
        let step = fraction.trunc();
        index += num_traits::cast::<f32, usize>(step).unwrap_or(0);
        *fraction -= step;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::resample_low_quality;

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
        // ratio 1.0: each output advances one input sample (value-preserving).
        approx(&output, &[10.0, 20.0, 30.0, 40.0]);
        assert_eq!(consumed, 4);
    }

    #[test]
    fn downsample_by_two_skips_every_other_sample() {
        // ratio 2.0: consume two input samples per output.
        let input = [1i16, 2, 3, 4, 5, 6, 7, 8];
        let mut output = [0.0f32; 4];
        let mut fraction = 0.0;
        let consumed = resample_low_quality(&mut output, &input, 2.0, &mut fraction);
        assert_eq!(consumed, 8);
        // First output is input[0]; then index advances by 2 each step.
        approx(&output, &[1.0, 3.0, 5.0, 7.0]);
    }

    #[test]
    fn upsample_holds_and_repeats_samples() {
        // ratio 0.5: ~two outputs per input; the fraction carries continuity.
        let input = [100i16, 200, 300];
        let mut output = [0.0f32; 6];
        let mut fraction = 0.0;
        resample_low_quality(&mut output, &input, 0.5, &mut fraction);
        // Output stays bounded by the input range (no out-of-bounds, holds last).
        assert!(output.iter().all(|&s| (0.0..=300.0).contains(&s)));
        assert!((output[0] - 100.0).abs() < 1e-4);
    }

    #[test]
    fn fraction_carries_across_calls() {
        // Two half-frames at ratio 1.5 should consume the same total as one full
        // frame -- the fraction state makes the boundary seamless.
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
