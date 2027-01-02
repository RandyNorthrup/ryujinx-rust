// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The biquad filter used by voices and the biquad effect. Mirrors C#
//! `Renderer/Dsp/BiquadFilterHelper.ProcessBiquadFilter` (transposed direct
//! form II, the canonical float path).

use super::math::{finite_or, flush_state, madd};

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
    ///
    /// The output and the stored state are always finite (see [`BiquadState`]).
    pub fn process(&self, state: &mut BiquadState, input: &[f32], output: &mut [f32]) {
        let output = &mut output[..input.len()];
        let mut local = *state;
        for (y, &x) in output.iter_mut().zip(input) {
            *y = self.step(&mut local, x);
        }
        *state = local.settle(output);
    }

    /// Filters `buffer` in place, advancing `state`, with the same guarantees as
    /// [`process`](Self::process).
    pub fn process_in_place(&self, state: &mut BiquadState, buffer: &mut [f32]) {
        let mut local = *state;
        for x in buffer.iter_mut() {
            *x = self.step(&mut local, *x);
        }
        *state = local.settle(buffer);
    }

    /// One transposed-direct-form-II step: filters one sample, advancing `state`.
    /// A non-finite input sample is treated as silence.
    #[inline]
    fn step(&self, state: &mut BiquadState, x: f32) -> f32 {
        let x = finite_or(x, 0.0);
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
///
/// After every processed block a non-finite state (an unstable filter) restarts
/// from silence and a vanishing one is flushed to zero, so neither NaN nor
/// subnormals ever carry over into the next block.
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

    /// The state to carry out of a block that produced `output`.
    fn settle(self, output: &mut [f32]) -> Self {
        if self.s0.is_finite() && self.s1.is_finite() {
            return Self {
                s0: flush_state(self.s0),
                s1: flush_state(self.s1),
            };
        }
        // A non-finite output always feeds back into the state and stays there,
        // so the output only needs scrubbing when the state is poisoned.
        for y in output.iter_mut() {
            *y = finite_or(*y, 0.0);
        }
        Self::default()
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

    #[test]
    fn a_non_finite_sample_is_dropped_without_poisoning_the_filter() {
        let filter = BiquadFilter::new([0.3, -0.2, 0.1], [1.2, -0.5]);
        let clean: Vec<f32> = (0..64u16).map(|i| f32::from(i % 9) * 100.0).collect();
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            // The reference hears silence in place of the bad sample.
            let mut silenced = clean.clone();
            silenced[20] = 0.0;
            let mut poisoned = clean.clone();
            poisoned[20] = poison;

            let mut expected_state = BiquadState::default();
            filter.process_in_place(&mut expected_state, &mut silenced);

            let mut state = BiquadState::default();
            let mut out = vec![0.0f32; 64];
            filter.process(&mut state, &poisoned, &mut out);
            assert_eq!(out, silenced);
            assert_eq!(state, expected_state);

            let mut state = BiquadState::default();
            filter.process_in_place(&mut state, &mut poisoned);
            assert_eq!(poisoned, silenced);
            assert_eq!(state, expected_state);
        }
    }

    #[test]
    fn a_poisoned_state_recovers_on_the_next_block() {
        let filter = BiquadFilter::new([0.3, -0.2, 0.1], [1.2, -0.5]);
        let input = [100.0f32; 32];
        let mut expected = input;
        filter.process_in_place(&mut BiquadState::default(), &mut expected);
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (s0, s1) in [(poison, 0.0), (0.0, poison)] {
                let mut state = BiquadState { s0, s1 };
                let mut block = input;
                filter.process_in_place(&mut state, &mut block);
                assert!(block.iter().all(|s| s.is_finite()));
                assert_eq!(state, BiquadState::default());

                let mut block = input;
                filter.process_in_place(&mut state, &mut block);
                assert_eq!(block, expected);
            }
        }
    }

    #[test]
    fn an_unstable_filter_stays_finite_and_recovers() {
        // A pole at 8 overflows f32 within ~43 samples.
        let unstable = BiquadFilter::new([1.0, 0.0, 0.0], [8.0, 0.0]);
        let mut state = BiquadState::default();
        let mut block = [1.0f32; 64];
        unstable.process_in_place(&mut state, &mut block);
        assert!(block.iter().all(|s| s.is_finite()));
        assert_eq!(state, BiquadState::default());

        let mut block = [0.5f32; 8];
        BiquadFilter::identity().process_in_place(&mut state, &mut block);
        assert_eq!(block, [0.5; 8]);
    }

    #[test]
    fn decaying_tails_never_leave_subnormal_state() {
        let filter = BiquadFilter::new([1.0, 0.5, 0.25], [0.9, -0.1]);
        let mut state = BiquadState::default();
        filter.process_in_place(&mut state, &mut [32_767.0f32; 64]);
        for _ in 0..40 {
            filter.process_in_place(&mut state, &mut [0.0f32; 64]);
            assert!(!state.s0.is_subnormal() && !state.s1.is_subnormal());
        }
        assert_eq!(state, BiquadState::default());

        let mut block = [f32::MIN_POSITIVE * 0.5; 16];
        filter.process_in_place(&mut state, &mut block);
        assert_eq!(state, BiquadState::default());
    }
}
