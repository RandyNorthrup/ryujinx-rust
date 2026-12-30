// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The renderer's fixed-ratio polyphase upsampler (port of C#
//! `Renderer/Dsp/UpsamplerHelper`).
//!
//! The Switch audio renderer can run its DSP graph at a lower sample rate
//! (8/16/32 kHz) than the 48 kHz output; this band-limited upsampler converts a
//! rendered frame up to the output rate by a fixed integer-ish ratio (6×, 3×, or
//! 3/2×). It is a windowed-sinc polyphase filter: each output phase applies one
//! of six precomputed fractional-delay filter banks (a Blackman-windowed sinc)
//! to a 20-sample history, with phase 0 passing the input sample through
//! unchanged.

use std::f32::consts::PI;
use std::fmt;
use std::sync::LazyLock;

use super::math::madd;

/// Length of the per-channel sample history (and of each filter bank).
const HISTORY_LENGTH: usize = 20;
/// Number of taps in a filter bank (equal to the history length).
const FILTER_BANK_LENGTH: usize = 20;
/// The "centre" history tap: bank 0 is a unit delta here, so phase 0 passes the
/// input sample straight through.
const BANK0_CENTER_INDEX: usize = 9;
/// `FILTER_BANK_LENGTH` as `f32` (kept in step with the constant above).
const FILTER_BANK_LENGTH_F: f32 = 20.0;

/// The five fractional-delay filter banks for phases 1..=5, precomputed from
/// `PrecomputeFilterBank(n / 6)` for `n` in 1..=5. (Phase 0 is the implicit
/// unit-delta bank, handled by reading the centre history tap directly.)
static FILTER_BANKS: LazyLock<[[f32; FILTER_BANK_LENGTH]; 5]> = LazyLock::new(|| {
    [
        precompute_filter_bank(1.0 / 6.0),
        precompute_filter_bank(2.0 / 6.0),
        precompute_filter_bank(3.0 / 6.0),
        precompute_filter_bank(4.0 / 6.0),
        precompute_filter_bank(5.0 / 6.0),
    ]
});

/// `sinc(x) = sin(pi x) / (pi x)`, with `sinc(0) = 1`.
fn sinc(x: f32) -> f32 {
    if x == 0.0 {
        1.0
    } else {
        let pi_x = PI * x;
        pi_x.sin() / pi_x
    }
}

/// The Blackman window (with the renderer's `A = 0.18` coefficient) evaluated at
/// `x` in `[0, 1]`. Mirrors `UpsamplerHelper.BlackmanWindow`.
fn blackman_window(x: f32) -> f32 {
    const A: f32 = 0.18;
    const A0: f32 = 0.5 - 0.5 * A;
    const A1: f32 = -0.5;
    const A2: f32 = 0.5 * A;
    let cos1 = (2.0 * PI * x).cos();
    let cos2 = (4.0 * PI * x).cos();
    A2.mul_add(cos2, A1.mul_add(cos1, A0))
}

/// Precomputes one fractional-delay filter bank for the given sub-sample
/// `offset`. Mirrors `UpsamplerHelper.PrecomputeFilterBank`.
fn precompute_filter_bank(offset: f32) -> [f32; FILTER_BANK_LENGTH] {
    // The indices stay tiny (0..20, centre 9), so the conversions are lossless.
    let center = i16::try_from(BANK0_CENTER_INDEX).unwrap_or(0);
    let mut result = [0.0f32; FILTER_BANK_LENGTH];
    for (i, slot) in result.iter_mut().enumerate() {
        let idx = i16::try_from(i).unwrap_or(0);
        let x = f32::from(center - idx) + offset;
        *slot = sinc(x) * blackman_window(x / FILTER_BANK_LENGTH_F + 0.5);
    }
    result
}

/// The fixed upsampling ratio, selected from the input frame size. Storing the
/// ratio as an enum (rather than C#'s `float Scale`) keeps the per-frame
/// dispatch exact-comparison-free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ratio {
    /// 6× (40-sample, 8 kHz input frame).
    Six,
    /// 3× (80-sample, 16 kHz input frame).
    Three,
    /// 3/2× (160-sample, 32 kHz input frame): upsample by 3, decimate by 2.
    ThreeHalves,
}

impl Ratio {
    /// Selects the ratio from the input frame's sample count, or `None` if the
    /// renderer would never produce that size.
    const fn from_input_sample_count(count: usize) -> Option<Self> {
        match count {
            40 => Some(Self::Six),
            80 => Some(Self::Three),
            160 => Some(Self::ThreeHalves),
            _ => None,
        }
    }
}

/// Persistent per-channel upsampler state.
///
/// Holds the filter history, the locked-in ratio, and the polyphase phase
/// (mirrors C# `UpsamplerBufferState`). Carry one per channel across frames so
/// the filter history stays continuous.
#[derive(Debug, Clone, Default)]
pub struct UpsamplerBufferState {
    ratio: Option<Ratio>,
    history: [f32; HISTORY_LENGTH],
    phase: usize,
}

impl UpsamplerBufferState {
    /// Shifts the history left by one and appends `value` (the newest sample).
    fn push_input(&mut self, value: f32) {
        self.history.copy_within(1.., 0);
        self.history[HISTORY_LENGTH - 1] = value;
    }
}

/// The dot product of a filter `bank` with the current `history` (one polyphase
/// output sample). Mirrors `UpsamplerHelper.DoFilterBank`.
fn do_filter_bank(history: &[f32; HISTORY_LENGTH], bank: &[f32; FILTER_BANK_LENGTH]) -> f32 {
    // Four independent partial sums, so the taps vectorise.
    let mut lanes = [0.0f32; 4];
    for (b, h) in bank.chunks_exact(4).zip(history.chunks_exact(4)) {
        for (lane, (&b, &h)) in lanes.iter_mut().zip(b.iter().zip(h)) {
            *lane = madd(b, h, *lane);
        }
    }
    lanes.iter().sum()
}

/// Error: the upsampler input frame size is not one the renderer produces.
///
/// The renderer only ever upsamples 40, 80, or 160-sample frames; anything else
/// is rejected rather than guessed at, mirroring the
/// `ArgumentOutOfRangeException` that C# `Upsample` throws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnsupportedInputSampleCount(pub usize);

impl fmt::Display for UnsupportedInputSampleCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unsupported upsampler input frame size {} (expected 40, 80, or 160)",
            self.0
        )
    }
}

impl std::error::Error for UnsupportedInputSampleCount {}

/// Upsamples `input` into `output` (which must already be sized to the target
/// frame length, e.g. 240 samples) carrying `state` across frames.
///
/// The ratio is locked in from `input.len()` on the first call for a given
/// `state`; later frames keep using it. If `input` runs short for the chosen
/// ratio the missing input samples are read as silence rather than panicking.
///
/// # Errors
///
/// Returns [`UnsupportedInputSampleCount`] if `input.len()` is not one of the
/// renderer's frame sizes (40, 80, or 160) on the first (initialising) call.
pub fn upsample(
    output: &mut [f32],
    input: &[f32],
    state: &mut UpsamplerBufferState,
) -> Result<(), UnsupportedInputSampleCount> {
    let ratio = if let Some(ratio) = state.ratio {
        ratio
    } else {
        let ratio = Ratio::from_input_sample_count(input.len())
            .ok_or(UnsupportedInputSampleCount(input.len()))?;
        state.ratio = Some(ratio);
        ratio
    };

    if output.is_empty() {
        return Ok(());
    }

    let banks = &*FILTER_BANKS;
    let next = |input_index: &mut usize| -> f32 {
        let value = input.get(*input_index).copied().unwrap_or(0.0);
        *input_index += 1;
        value
    };

    let mut input_index = 0usize;
    match ratio {
        Ratio::Six => {
            for out in output.iter_mut() {
                *out = match state.phase {
                    0 => {
                        let value = next(&mut input_index);
                        state.push_input(value);
                        state.history[BANK0_CENTER_INDEX]
                    }
                    1 => do_filter_bank(&state.history, &banks[0]),
                    2 => do_filter_bank(&state.history, &banks[1]),
                    3 => do_filter_bank(&state.history, &banks[2]),
                    4 => do_filter_bank(&state.history, &banks[3]),
                    _ => do_filter_bank(&state.history, &banks[4]),
                };
                state.phase = (state.phase + 1) % 6;
            }
        }
        Ratio::Three => {
            for out in output.iter_mut() {
                *out = match state.phase {
                    0 => {
                        let value = next(&mut input_index);
                        state.push_input(value);
                        state.history[BANK0_CENTER_INDEX]
                    }
                    1 => do_filter_bank(&state.history, &banks[1]),
                    _ => do_filter_bank(&state.history, &banks[3]),
                };
                state.phase = (state.phase + 1) % 3;
            }
        }
        Ratio::ThreeHalves => {
            // Upsample by 3 then decimate by 2: phases 0 and 2 consume input.
            for out in output.iter_mut() {
                *out = match state.phase {
                    0 => {
                        let value = next(&mut input_index);
                        state.push_input(value);
                        state.history[BANK0_CENTER_INDEX]
                    }
                    1 => do_filter_bank(&state.history, &banks[3]),
                    _ => {
                        let value = next(&mut input_index);
                        state.push_input(value);
                        do_filter_bank(&state.history, &banks[1])
                    }
                };
                state.phase = (state.phase + 1) % 3;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        BANK0_CENTER_INDEX, FILTER_BANKS, UnsupportedInputSampleCount, UpsamplerBufferState,
        do_filter_bank, upsample,
    };

    #[test]
    fn unsupported_input_size_is_rejected() {
        let mut state = UpsamplerBufferState::default();
        let mut out = [0.0f32; 240];
        let input = [1.0f32; 50];
        assert_eq!(
            upsample(&mut out, &input, &mut state),
            Err(UnsupportedInputSampleCount(50))
        );
        // The ratio is not locked in after a rejected call.
        assert!(state.ratio.is_none());
    }

    #[test]
    fn empty_output_is_a_noop_but_locks_the_ratio() {
        let mut state = UpsamplerBufferState::default();
        let input = [0.0f32; 40];
        assert!(upsample(&mut [], &input, &mut state).is_ok());
        assert!(state.ratio.is_some());
    }

    /// Each fractional-delay bank has near-unity DC gain (its taps sum to ~1),
    /// which is what makes the upsampler preserve signal level.
    #[test]
    fn filter_banks_have_unity_dc_gain() {
        for bank in &*FILTER_BANKS {
            let sum: f32 = bank.iter().sum();
            assert!((sum - 1.0).abs() < 0.02, "bank DC gain {sum} != ~1");
        }
        // A flat history of ones run through a bank reproduces that DC gain.
        let history = [1.0f32; 20];
        let dot = do_filter_bank(&history, &FILTER_BANKS[2]);
        let sum: f32 = FILTER_BANKS[2].iter().sum();
        assert!((dot - sum).abs() < 1e-5);
    }

    fn assert_ratio(input_len: usize, period: usize) {
        // A constant input must upsample to (after warm-up) that same constant:
        // phase-0 outputs are exact passthroughs and the filtered phases have
        // ~unity DC gain.
        let level = 100.0f32;
        let input = vec![level; input_len];
        let mut state = UpsamplerBufferState::default();
        let mut out = vec![0.0f32; 240];
        upsample(&mut out, &input, &mut state).unwrap();
        assert_eq!(out.len(), 240);

        // Late in the frame the history is fully primed with `level`.
        // A phase-0 sample (every `period` outputs) is an exact passthrough.
        let last_phase0 = (239 / period) * period;
        assert!(
            (out[last_phase0] - level).abs() < 1e-3,
            "phase-0 passthrough {} != {level}",
            out[last_phase0]
        );
        // Every warmed-up output is within ~2% of the DC level.
        for (i, &s) in out.iter().enumerate().skip(120) {
            assert!((s - level).abs() < 2.0, "sample {i} = {s} far from {level}");
        }
    }

    #[test]
    fn upsamples_each_supported_ratio_preserving_dc() {
        assert_ratio(40, 6); // 6x
        assert_ratio(80, 3); // 3x
        assert_ratio(160, 3); // 3/2x (period 3, two inputs consumed per period)
    }

    #[test]
    fn phase_zero_is_an_exact_input_delta() {
        // Bank 0 is a unit delta at the centre tap: the very first phase-0
        // output equals whatever the centre tap holds (0 before warm-up).
        let mut state = UpsamplerBufferState::default();
        let input = [7.0f32; 40];
        let mut out = [0.0f32; 240];
        upsample(&mut out, &input, &mut state).unwrap();
        // After 10 phase-0 events (60 outputs) the first input has reached the
        // centre tap, so phase-0 outputs read exactly 7.0 thereafter.
        assert!((out[60] - 7.0).abs() < 1e-4);
        assert!((out[120] - 7.0).abs() < 1e-4);
    }

    #[test]
    fn state_carries_across_frames() {
        // Two consecutive DC frames: by the second frame the history is fully
        // primed, so even the filtered phases sit right on the DC level.
        let level = 50.0f32;
        let input = vec![level; 40];
        let mut state = UpsamplerBufferState::default();
        let mut out = vec![0.0f32; 240];
        upsample(&mut out, &input, &mut state).unwrap();
        upsample(&mut out, &input, &mut state).unwrap();
        for (i, &s) in out.iter().enumerate() {
            assert!((s - level).abs() < 1.0, "frame-2 sample {i} = {s}");
        }
        // The centre tap holds the steady DC value.
        assert!((state.history[BANK0_CENTER_INDEX] - level).abs() < 1e-4);
    }
}
