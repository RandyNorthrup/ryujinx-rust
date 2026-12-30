// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The biquad filter used by voices and the biquad effect. Mirrors C#
//! `Renderer/Dsp/BiquadFilterHelper.ProcessBiquadFilter` (transposed direct
//! form II, the canonical float path).

use super::math::madd;

/// Biquad filter coefficients in the renderer's convention: `numerator`
/// `[a0, a1, a2]` is the feed-forward path, `denominator` `[b1, b2]` the
/// feedback path. Mirrors the float `BiquadFilterParameter`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiquadFilter {
    /// Feed-forward coefficients `[a0, a1, a2]`.
    pub numerator: [f32; 3],
    /// Feedback coefficients `[b1, b2]`.
    pub denominator: [f32; 2],
}

impl BiquadFilter {
    /// A pass-through filter (output equals input).
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            numerator: [1.0, 0.0, 0.0],
            denominator: [0.0, 0.0],
        }
    }

    /// Creates a filter from explicit coefficients.
    #[must_use]
    pub const fn new(numerator: [f32; 3], denominator: [f32; 2]) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    /// Filters `input` into `output` (which must be at least as long as
    /// `input`), advancing `state`. Mirrors C#
    /// `BiquadFilterHelper.ProcessBiquadFilter`.
    pub fn process(&self, state: &mut BiquadState, input: &[f32], output: &mut [f32]) {
        let output = &mut output[..input.len()];
        let mut local = *state;
        for (y, &x) in output.iter_mut().zip(input) {
            *y = self.step(&mut local, x);
        }
        *state = local;
    }

    /// Filters `buffer` in place, advancing `state`.
    pub fn process_in_place(&self, state: &mut BiquadState, buffer: &mut [f32]) {
        let mut local = *state;
        for x in buffer.iter_mut() {
            *x = self.step(&mut local, *x);
        }
        *state = local;
    }

    /// One transposed-direct-form-II step: filters one sample, advancing `state`.
    #[inline]
    fn step(&self, state: &mut BiquadState, x: f32) -> f32 {
        let [a0, a1, a2] = self.numerator;
        let [b1, b2] = self.denominator;
        let y = madd(x, a0, state.s0);
        state.s0 = madd(x, a1, madd(y, b1, state.s1));
        state.s1 = madd(x, a2, y * b2);
        y
    }
}

/// The two-element filter state (transposed direct form II). Mirrors the float
/// part of C# `BiquadFilterState`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BiquadState {
    /// First delay element.
    pub s0: f32,
    /// Second delay element.
    pub s1: f32,
}

impl BiquadState {
    /// Resets the filter memory to silence.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::{BiquadFilter, BiquadState};

    #[test]
    fn identity_filter_passes_signal_through() {
        let filter = BiquadFilter::identity();
        let mut state = BiquadState::default();
        let input = [0.0, 1.0, -0.5, 0.25, 0.0];
        let mut output = [0.0f32; 5];
        filter.process(&mut state, &input, &mut output);
        for (o, i) in output.iter().zip(&input) {
            assert!((o - i).abs() < f32::EPSILON, "{o} != {i}");
        }
    }

    #[test]
    fn impulse_response_matches_first_coefficient() {
        // For a filter with no feedback, the impulse response is the numerator.
        let filter = BiquadFilter::new([0.5, 0.25, 0.125], [0.0, 0.0]);
        let mut state = BiquadState::default();
        let impulse = [1.0, 0.0, 0.0, 0.0];
        let mut output = [0.0f32; 4];
        filter.process(&mut state, &impulse, &mut output);
        assert!((output[0] - 0.5).abs() < 1e-6);
        assert!((output[1] - 0.25).abs() < 1e-6);
        assert!((output[2] - 0.125).abs() < 1e-6);
        assert!(output[3].abs() < 1e-6);
    }

    #[test]
    fn in_place_matches_out_of_place() {
        let filter = BiquadFilter::new([0.3, -0.2, 0.1], [0.4, -0.15]);
        let signal = [0.1, 0.9, -0.4, 0.7, -0.2, 0.05];

        let mut s1 = BiquadState::default();
        let mut out = [0.0f32; 6];
        filter.process(&mut s1, &signal, &mut out);

        let mut s2 = BiquadState::default();
        let mut buffer = signal;
        filter.process_in_place(&mut s2, &mut buffer);

        for (a, b) in out.iter().zip(&buffer) {
            assert!((a - b).abs() < f32::EPSILON);
        }
        assert_eq!(s1, s2);
    }

    #[test]
    fn dc_gain_of_a_one_pole_lowpass_is_unity() {
        // y[n] = (1-a) x[n] + a y[n-1]: numerator [1-a,0,0], denominator [a,0].
        let a = 0.9f32;
        let filter = BiquadFilter::new([1.0 - a, 0.0, 0.0], [a, 0.0]);
        let mut state = BiquadState::default();
        // Long DC input -> output converges to the input level (unity DC gain).
        let input = vec![1.0f32; 4096];
        let mut output = vec![0.0f32; 4096];
        filter.process(&mut state, &input, &mut output);
        assert!((output[4095] - 1.0).abs() < 1e-3, "got {}", output[4095]);
    }
}
