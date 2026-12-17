// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shared circular delay-line primitives for the renderer effects.
//!
//! [`DelayLine`] is the basic circular delay buffer used by both the delay and
//! reverb effects (mirrors C# `Renderer/Dsp/Effect/DelayLine`), and
//! [`DecayDelay`] is the decaying all-pass-style line the reverb's
//! feedback-delay network is built from (mirrors `Renderer/Dsp/Effect/DecayDelay`).

/// A sample rate in samples-per-millisecond (kHz) as `f32`.
pub(crate) fn rate_khz(sample_rate_khz: u32) -> f32 {
    num_traits::cast::<u32, f32>(sample_rate_khz).unwrap_or(1.0)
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
pub(crate) fn sample_count_for(sample_rate_khz: u32, delay_time_ms: f32) -> usize {
    num_traits::cast::<f32, usize>((rate_khz(sample_rate_khz) * delay_time_ms).round_ties_even())
        .unwrap_or(0)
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
    /// Creates a delay line sized for `delay_time_max_ms`, initially set to the
    /// maximum delay.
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

    /// Sets the current delay to `delay_time_ms` (clamped to the maximum),
    /// resetting the read/write cursor.
    pub fn set_delay(&mut self, delay_time_ms: f32) {
        let target = sample_count_for(self.sample_rate_khz, delay_time_ms);
        self.sample_count = target.min(self.sample_count_max());
        self.current_index = 0;
        self.last_index = self.sample_count.saturating_sub(1);
    }

    /// Reads the delayed sample currently at the cursor.
    #[must_use]
    pub fn read(&self) -> f32 {
        self.buffer[self.current_index]
    }

    /// Writes `value` at the cursor and advances it (wrapping), returning the
    /// sample that was there. Mirrors C# `DelayLine.Update`.
    pub fn update(&mut self, value: f32) -> f32 {
        let output = self.read();
        self.buffer[self.current_index] = value;
        self.current_index += 1;
        if self.current_index >= self.last_index {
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

    /// All-pass decay update. Mirrors C# `DecayDelay.Update`:
    /// `processed = value - decay * read()`, then
    /// `return line.update(processed) + processed * decay`.
    pub fn update(&mut self, value: f32) -> f32 {
        let delayed = self.line.read();
        let processed = self.decay_rate.mul_add(-delayed, value);
        let out = self.line.update(processed);
        self.decay_rate.mul_add(processed, out)
    }
}

#[cfg(test)]
mod tests {
    use super::{DecayDelay, DelayLine, sample_count_for};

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

    /// Push 10,20,30,40 into a 5-sample line, then verify the exact tap wrap
    /// arithmetic against hand-computed buffer indices.
    #[test]
    fn taps_read_the_expected_wrapped_indices() {
        let mut line = DelayLine::new(1, 5.0); // round(1*5) = 5 samples, buffer len 6
        assert_eq!(line.sample_count_max(), 5);
        assert_eq!(line.current_sample_count(), 5);
        for v in [10.0, 20.0, 30.0, 40.0] {
            line.update(v);
        }
        // Buffer is now [10,20,30,40,0,0] with the cursor wrapped back to 0.
        approx(line.tap_unsafe(0, 0), 10.0); // index 0
        approx(line.tap_unsafe(1, 0), 0.0); // -1 -> +5 = index 4
        approx(line.tap_unsafe(3, 0), 30.0); // -3 -> +5 = index 2
        approx(line.tap_unsafe(0, -1), 20.0); // +1 = index 1
        approx(line.tap(3), 40.0); // tap_unsafe(3,-1): -2 -> +5 = index 3
        approx(line.tap(10), 30.0); // clamped to 4, tap_unsafe(4,-1): -3 -> +5 = index 2
    }

    /// The decaying all-pass update matches the upstream formula sample by
    /// sample.
    #[test]
    fn decay_delay_matches_the_allpass_formula() {
        let mut decay = DecayDelay::new(DelayLine::new(1, 2.0)); // 2-sample line
        decay.set_decay_rate(0.5);
        // update(100): delayed=0, processed=100, line returns old 0, +0.5*100 = 50.
        approx(decay.update(100.0), 50.0);
        // update(200): delayed=100, processed=200-50=150, line returns old 100,
        //              +0.5*150 = 175.
        approx(decay.update(200.0), 175.0);
    }

    /// With a zero decay rate the all-pass degenerates to a plain delay line:
    /// `update` returns the previously stored sample unchanged.
    #[test]
    fn decay_delay_with_zero_rate_is_a_plain_delay() {
        let mut decay = DecayDelay::new(DelayLine::new(1, 2.0));
        decay.set_decay_rate(0.0);
        assert_eq!(decay.current_sample_count(), 2);
        approx(decay.update(7.0), 0.0); // returns the old (zero) sample
        approx(decay.update(9.0), 7.0); // returns the 7.0 stored last call
    }
}
