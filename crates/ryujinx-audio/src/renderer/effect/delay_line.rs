// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shared circular delay-line primitives for the renderer effects.
//!
//! [`DelayLine`] is the basic circular delay buffer used by both the delay and
//! reverb effects (mirrors C# `Renderer/Dsp/Effect/DelayLine`), and
//! [`DecayDelay`] is the decaying all-pass-style line the reverb's
//! feedback-delay network is built from (mirrors `Renderer/Dsp/Effect/DecayDelay`).

use crate::renderer::dsp::math::{flush_state, madd};

/// Highest sample rate (kHz) an effect runs at. The renderer itself only uses
/// 32 and 48 kHz; the headroom matches the 3D reverb's parameter parser.
pub(crate) const MAX_SAMPLE_RATE_KHZ: u32 = 96;
/// Longest delay (ms) a line can hold. Together with [`MAX_SAMPLE_RATE_KHZ`]
/// this caps a line at 960,000 samples (under 4 MiB), whatever the guest asks
/// for.
pub(crate) const MAX_DELAY_TIME_MS: f32 = 10_000.0;

/// A sample rate in samples-per-millisecond (kHz) as `f32`, capped at
/// [`MAX_SAMPLE_RATE_KHZ`].
pub(crate) fn rate_khz(sample_rate_khz: u32) -> f32 {
    num_traits::cast::<u32, f32>(sample_rate_khz.min(MAX_SAMPLE_RATE_KHZ)).unwrap_or(1.0)
}

/// `delay_time_ms` limited to zero through [`MAX_DELAY_TIME_MS`] (NaN is no delay).
pub(crate) const fn clamp_delay_time(delay_time_ms: f32) -> f32 {
    if delay_time_ms.is_nan() {
        0.0
    } else {
        delay_time_ms.clamp(0.0, MAX_DELAY_TIME_MS)
    }
}

/// Number of delay samples for `delay_time_ms` at `sample_rate_khz`. Mirrors C#
/// `IDelayLine.GetSampleCount` (`(uint)MathF.Round(sampleRate * delayTime)`).
///
/// Single-argument `MathF.Round` rounds half to *even* (`MidpointRounding.ToEven`,
/// banker's rounding), not half away from zero, so this uses `round_ties_even`
/// to match -- the same choice the mix path's `multiply_round_up` makes. The two
/// modes diverge only at an exact even+0.5 sample product (e.g. a runtime reverb
/// pre-delay landing on a half-sample), where this returns one sample fewer than
/// `f32::round` would.
///
/// Both factors are capped first, so the product can neither overflow nor size
/// an unreasonable allocation.
pub(crate) fn sample_count_for(sample_rate_khz: u32, delay_time_ms: f32) -> usize {
    let samples = rate_khz(sample_rate_khz) * clamp_delay_time(delay_time_ms);
    num_traits::cast::<f32, usize>(samples.round_ties_even()).unwrap_or(0)
}

/// A single circular delay line. Mirrors C# `DelayLine`.
#[derive(Debug, Clone)]
pub struct DelayLine {
    buffer: Vec<f32>,
    current_index: usize,
    last_index: usize,
    sample_count: usize,
    sample_rate_khz: u32,
}

impl DelayLine {
    /// Creates a delay line sized for `delay_time_max_ms` (at most ten seconds),
    /// initially set to the maximum delay.
    #[must_use]
    pub fn new(sample_rate_khz: u32, delay_time_max_ms: f32) -> Self {
        let max = sample_count_for(sample_rate_khz, delay_time_max_ms);
        let mut line = Self {
            buffer: vec![0.0; max + 1],
            current_index: 0,
            last_index: 0,
            sample_count: 0,
            sample_rate_khz,
        };
        line.set_delay(delay_time_max_ms);
        line
    }

    /// The maximum number of delay samples this line can hold (C#
    /// `SampleCountMax`).
    #[must_use]
    pub fn sample_count_max(&self) -> usize {
        self.buffer.len() - 1
    }

    /// The current configured delay length in samples (C# `CurrentSampleCount`).
    #[must_use]
    pub const fn current_sample_count(&self) -> usize {
        self.sample_count
    }

    /// Sets the current delay to `delay_time_ms` (clamped to the maximum).
    /// Preserves the live circular cursor when the target sample length is
    /// unchanged so per-frame parameter refreshes never reset delay/reverb phase.
    pub fn set_delay(&mut self, delay_time_ms: f32) {
        let target = sample_count_for(self.sample_rate_khz, delay_time_ms);
        let clamped = target.min(self.sample_count_max());
        if clamped != self.sample_count {
            self.sample_count = clamped;
            self.last_index = self.sample_count.saturating_sub(1);
            if self.sample_count == 0 || self.current_index >= self.sample_count {
                self.current_index = 0;
            }
        }
    }

    /// Reads the delayed sample currently at the cursor.
    #[must_use]
    pub fn read(&self) -> f32 {
        self.buffer[self.current_index]
    }

    /// Writes `value` at the cursor and advances it across all `sample_count`
    /// slots (wrapping at `sample_count`), returning the sample that was there.
    /// Mirrors C# `DelayLine.Update` without leaving slot `sample_count - 1`
    /// permanently unwritten.
    ///
    /// Effects feed a line's output back into it, so a non-finite or vanishing
    /// `value` is stored as zero: the line never holds NaN or subnormals.
    pub fn update(&mut self, value: f32) -> f32 {
        let value = flush_state(value);
        if self.sample_count == 0 {
            return value;
        }
        let output = self.read();
        self.buffer[self.current_index] = value;
        self.current_index += 1;
        if self.current_index >= self.sample_count {
            self.current_index = 0;
        }
        output
    }

    /// Reads the sample `sample_index + offset` steps behind the write cursor,
    /// wrapping once within the current delay length. Mirrors C#
    /// `DelayLine.TapUnsafe` (via the static `IDelayLine.Tap`).
    #[must_use]
    pub fn tap_unsafe(&self, sample_index: usize, offset: i32) -> f32 {
        self.buffer[self.tap_index(sample_index, offset)]
    }

    /// Like [`tap_unsafe`](Self::tap_unsafe) with `offset = -1`, clamping
    /// `sample_index` to the current delay length. Mirrors C# `DelayLine.Tap`.
    #[must_use]
    pub fn tap(&self, sample_index: usize) -> f32 {
        let clamped = if sample_index >= self.sample_count {
            self.sample_count.saturating_sub(1)
        } else {
            sample_index
        };
        self.tap_unsafe(clamped, -1)
    }

    /// Every stored sample.
    #[cfg(test)]
    pub(crate) fn samples(&self) -> &[f32] {
        &self.buffer
    }

    /// `targetIndex = currentIndex - (sampleIndex + offset)`, wrapped once by
    /// `+CurrentSampleCount` if negative (mirrors `IDelayLine.Tap`). In-design
    /// taps always land inside the buffer; the final clamp only guards against
    /// out-of-design parameters so a tap can never index out of bounds.
    fn tap_index(&self, sample_index: usize, offset: i32) -> usize {
        let base = i64::try_from(self.current_index).unwrap_or(0);
        let shift = i64::try_from(sample_index).unwrap_or(0) + i64::from(offset);
        let mut target = base - shift;
        if target < 0 {
            target += i64::try_from(self.sample_count).unwrap_or(0);
        }
        let max = i64::try_from(self.buffer.len()).unwrap_or(1) - 1;
        usize::try_from(target.clamp(0, max)).unwrap_or(0)
    }
}

/// A decaying all-pass-style delay line wrapping a [`DelayLine`]. Mirrors C#
/// `DecayDelay`; the reverb's feedback-delay network is built from four of
/// these.
#[derive(Debug, Clone)]
pub struct DecayDelay {
    line: DelayLine,
    decay_rate: f32,
}

impl DecayDelay {
    /// Wraps `line` with a zero initial decay rate.
    #[must_use]
    pub const fn new(line: DelayLine) -> Self {
        Self {
            line,
            decay_rate: 0.0,
        }
    }

    /// Sets the all-pass decay coefficient.
    pub const fn set_decay_rate(&mut self, decay_rate: f32) {
        self.decay_rate = decay_rate;
    }

    /// Sets the wrapped line's delay to `delay_time_ms`.
    pub fn set_delay(&mut self, delay_time_ms: f32) {
        self.line.set_delay(delay_time_ms);
    }

    /// The wrapped line's current delay length in samples.
    #[must_use]
    pub const fn current_sample_count(&self) -> usize {
        self.line.current_sample_count()
    }

    /// Reads the wrapped line's current delayed sample.
    #[must_use]
    pub fn read(&self) -> f32 {
        self.line.read()
    }

    /// The wrapped line.
    #[cfg(test)]
    pub(crate) const fn line(&self) -> &DelayLine {
        &self.line
    }

    /// All-pass decay update. Mirrors C# `DecayDelay.Update`:
    /// `processed = value - decay * read()`, then
    /// `return line.update(processed) + processed * decay`.
    pub fn update(&mut self, value: f32) -> f32 {
        let delayed = self.line.read();
        let processed = madd(self.decay_rate, -delayed, value);
        let out = self.line.update(processed);
        madd(self.decay_rate, processed, out)
    }
}

#[cfg(test)]
mod tests {
    use super::{DecayDelay, DelayLine, clamp_delay_time, sample_count_for};

    fn approx(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-3, "{a} != {b}");
    }

    /// C# `IDelayLine.GetSampleCount` uses single-arg `MathF.Round`, which rounds
    /// half to *even*, not half away from zero. At an exact even+0.5 sample product
    /// the two modes diverge by one sample. These products are all exact in `f32`.
    #[test]
    fn sample_count_rounds_half_to_even_like_mathf_round() {
        // 48 kHz * 0.09375 ms == 4.5 samples exactly -> 4 (nearest even), NOT 5.
        assert_eq!(sample_count_for(48, 0.093_75), 4);
        // 48 kHz * 2.09375 ms == 100.5 -> 100 (even), NOT 101 (the reverb pre-delay
        // corner case the audit identified).
        assert_eq!(sample_count_for(48, 2.093_75), 100);
        // An odd+0.5 product (7.5) rounds to 8 under BOTH modes -- a control proving
        // the change leaves the agreeing midpoints untouched.
        assert_eq!(sample_count_for(48, 0.156_25), 8);
        // Non-midpoint values round to nearest exactly as before.
        assert_eq!(sample_count_for(48, 1.0), 48);
        assert_eq!(sample_count_for(1, 5.0), 5);
    }

    /// Hostile delay times and sample rates are capped instead of overflowing or
    /// allocating gigabytes.
    #[test]
    fn extreme_delay_times_and_rates_are_bounded() {
        const MAX_SAMPLES: usize = 960_000; // 96 kHz * 10 s
        for rate in [0, 1, 48, 96, 262_143, u32::MAX] {
            for time in [f32::MAX, f32::INFINITY, 4_294_967_295.0, 1.0e9] {
                let count = sample_count_for(rate, time);
                let line = DelayLine::new(rate, time);
                assert!(count <= MAX_SAMPLES, "{rate} kHz, {time} ms: {count}");
                assert_eq!(line.sample_count_max(), count);
            }
            for time in [f32::NAN, f32::NEG_INFINITY, f32::MIN, -1.0] {
                assert_eq!(DelayLine::new(rate, time).sample_count_max(), 0);
            }
        }
        assert_eq!(sample_count_for(u32::MAX, f32::MAX), MAX_SAMPLES);
        assert_eq!(clamp_delay_time(250.0), 250.0);
    }

    /// Neither a plain nor a decaying line ever stores NaN, infinity, or a
    /// subnormal.
    #[test]
    fn bad_samples_are_never_stored() {
        for bad in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE * 0.5,
        ] {
            let mut line = DelayLine::new(1, 3.0);
            line.update(bad);
            assert!(line.samples().iter().all(|&s| s == 0.0), "{bad}");

            let mut decay = DecayDelay::new(DelayLine::new(1, 3.0));
            decay.set_decay_rate(0.5);
            decay.update(bad);
            assert!(decay.line().samples().iter().all(|&s| s == 0.0), "{bad}");
        }
    }

    /// Push 10,20,30,40,50 into a 5-sample line, then verify the exact tap wrap
    /// arithmetic against hand-computed buffer indices with zero unwritten slots.
    #[test]
    fn taps_read_the_expected_wrapped_indices() {
        let mut line = DelayLine::new(1, 5.0); // round(1*5) = 5 samples, buffer len 6
        assert_eq!(line.sample_count_max(), 5);
        assert_eq!(line.current_sample_count(), 5);
        for v in [10.0, 20.0, 30.0, 40.0, 50.0] {
            line.update(v);
        }
        // Buffer is now [10,20,30,40,50,0] with the cursor wrapped cleanly back to 0.
        approx(line.tap_unsafe(0, 0), 10.0); // index 0
        approx(line.tap_unsafe(1, 0), 50.0); // -1 -> +5 = index 4 (most recent sample, not 0!)
        approx(line.tap_unsafe(3, 0), 30.0); // -3 -> +5 = index 2
        approx(line.tap_unsafe(0, -1), 20.0); // +1 = index 1
        approx(line.tap(3), 40.0); // tap_unsafe(3,-1): -2 -> +5 = index 3
        approx(line.tap(10), 30.0); // clamped to 4, tap_unsafe(4,-1): -3 -> +5 = index 2
        // Re-applying the same delay must NOT reset the circular cursor or inject clicks.
        line.update(60.0); // cursor -> 1
        line.set_delay(5.0);
        approx(line.read(), 20.0); // still at cursor 1
    }

    /// The decaying all-pass update matches the upstream formula sample by
    /// sample.
    #[test]
    fn decay_delay_matches_the_allpass_formula() {
        let mut decay = DecayDelay::new(DelayLine::new(1, 1.0)); // 1-sample line
        decay.set_decay_rate(0.5);
        // update(100): delayed=0, processed=100, line returns old 0, +0.5*100 = 50.
        approx(decay.update(100.0), 50.0);
        // update(200): delayed=100, processed=200-50=150, line returns old 100,
        //              +0.5*150 = 175.
        approx(decay.update(200.0), 175.0);
    }

    /// With a zero decay rate the all-pass degenerates to a plain delay line:
    /// `update` returns the sample stored `sample_count` calls earlier.
    #[test]
    fn decay_delay_with_zero_rate_is_a_plain_delay() {
        let mut decay = DecayDelay::new(DelayLine::new(1, 2.0));
        decay.set_decay_rate(0.0);
        assert_eq!(decay.current_sample_count(), 2);
        approx(decay.update(7.0), 0.0); // t=0: stores 7.0 at slot 0
        approx(decay.update(9.0), 0.0); // t=1: stores 9.0 at slot 1
        approx(decay.update(11.0), 7.0); // t=2: returns 7.0 (exact 2-sample delay)
        approx(decay.update(13.0), 9.0); // t=3: returns 9.0
    }
}
