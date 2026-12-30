// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The delay effect: a per-channel circular delay line with feedback.
//!
//! Each channel has a circular delay line with a low-pass filter in the feedback
//! path and (for stereo) cross-channel feedback. Mirrors C#
//! `Renderer/Dsp/Command/DelayCommand` (the mono and stereo paths); the
//! [`DelayLine`] primitive itself lives in
//! [`delay_line`](super::delay_line).

use super::delay_line::DelayLine;
use crate::renderer::dsp::math::madd;

/// The renderer scales delay I/O by this factor internally (matches the Switch).
const INTERNAL_GAIN: f32 = 64.0;
/// Feedback is attenuated by this factor for the multi-channel paths.
const MULTI_FEEDBACK_ATTENUATION: f32 = 0.98;
/// The low-pass feedback gain is scaled by this factor.
const LOW_PASS_SCALE: f32 = 0.95;

/// Delay-effect parameters (linear gains in `[0, 1]`, times in ms). Mirrors the
/// float form of C# `DelayParameter`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DelayParameters {
    /// Channel count (1 = mono, 2 = stereo).
    pub channel_count: usize,
    /// Sample rate in kHz (samples per ms).
    pub sample_rate_khz: u32,
    /// Current delay time, ms.
    pub delay_time_ms: f32,
    /// Maximum delay time, ms (sizes the line).
    pub delay_time_max_ms: f32,
    /// Input gain.
    pub in_gain: f32,
    /// Feedback gain.
    pub feedback_gain: f32,
    /// Dry (unprocessed) gain.
    pub dry_gain: f32,
    /// Wet (delayed) output gain.
    pub out_gain: f32,
    /// Low-pass amount in the feedback path (`0` = none).
    pub low_pass_amount: f32,
    /// Stereo channel spread (cross-feedback amount).
    pub channel_spread: f32,
}

impl Default for DelayParameters {
    fn default() -> Self {
        Self {
            channel_count: 1,
            sample_rate_khz: 48,
            delay_time_ms: 100.0,
            delay_time_max_ms: 100.0,
            in_gain: 1.0,
            feedback_gain: 0.0,
            dry_gain: 1.0,
            out_gain: 1.0,
            low_pass_amount: 0.0,
            channel_spread: 0.0,
        }
    }
}

/// The delay effect: per-channel delay lines plus the derived feedback/low-pass
/// gains, applied to mix buffers in place.
#[derive(Debug, Clone)]
pub struct DelayEffect {
    lines: Vec<DelayLine>,
    low_pass_z: Vec<f32>,
    params: DelayParameters,
    feedback_base_gain: f32,
    feedback_cross_gain: f32,
    low_pass_feedback_gain: f32,
    low_pass_base_gain: f32,
    use_new_channel_mapping: bool,
}

impl DelayEffect {
    /// Creates a delay effect for the given parameters (1, 2, 4, or 6 channels).
    ///
    /// # Panics
    ///
    /// Panics if `channel_count` is not 1, 2, 4, or 6.
    #[must_use]
    pub fn new(params: DelayParameters) -> Self {
        assert!(
            matches!(params.channel_count, 1 | 2 | 4 | 6),
            "delay supports 1, 2, 4, or 6 channels"
        );
        let mut lines = Vec::with_capacity(params.channel_count);
        for _ in 0..params.channel_count {
            let mut line = DelayLine::new(params.sample_rate_khz, params.delay_time_max_ms);
            line.set_delay(params.delay_time_ms);
            lines.push(line);
        }
        let mut effect = Self {
            lines,
            low_pass_z: vec![0.0; params.channel_count],
            params,
            feedback_base_gain: 0.0,
            feedback_cross_gain: 0.0,
            low_pass_feedback_gain: 0.0,
            low_pass_base_gain: 0.0,
            use_new_channel_mapping: true,
        };
        effect.update_gains();
        effect
    }

    /// Configured channel count.
    #[must_use]
    pub const fn channel_count(&self) -> usize {
        self.params.channel_count
    }

    /// Configures whether 5.1 surround uses REV11+ channel ordering
    /// (`FL, FR, FC, LFE, RL, RR`) vs legacy pre-REV11 ordering (`FL, FR, RL, RR, FC, LFE`).
    pub const fn set_new_channel_mapping(&mut self, use_new: bool) {
        self.use_new_channel_mapping = use_new;
    }

    /// Dynamically updates delay parameters (time, gains, spread, low-pass)
    /// without clearing delay-line contents or resetting cursor phase unless
    /// the delay length actually changes. Mirrors C# `DelayState.UpdateParameter`.
    pub fn update_parameter(&mut self, params: DelayParameters) {
        let delay_changed = (params.delay_time_ms - self.params.delay_time_ms).abs() > f32::EPSILON
            || params.sample_rate_khz != self.params.sample_rate_khz;
        self.params = params;
        if delay_changed {
            for line in &mut self.lines {
                line.set_delay(params.delay_time_ms);
            }
        }
        self.update_gains();
    }

    /// Recomputes the derived feedback/low-pass gains. Mirrors C#
    /// `DelayState.UpdateParameter`.
    fn update_gains(&mut self) {
        let feedback = self.params.feedback_gain * MULTI_FEEDBACK_ATTENUATION;
        self.feedback_base_gain = (1.0 - self.params.channel_spread) * feedback;
        self.feedback_cross_gain = self.params.channel_spread * feedback;
        self.low_pass_feedback_gain = LOW_PASS_SCALE * self.params.low_pass_amount;
        self.low_pass_base_gain = 1.0 - self.low_pass_feedback_gain;
    }

    /// One-channel low-pass-and-store: filters `pre_feedback` into the delay line
    /// of channel `ch`. Mirrors C# `DelayState.UpdateLowPassFilter` per channel.
    fn low_pass_store(&mut self, ch: usize, pre_feedback: f32) {
        let low_pass = madd(
            self.low_pass_feedback_gain,
            self.low_pass_z[ch],
            pre_feedback * self.low_pass_base_gain,
        );
        self.low_pass_z[ch] = low_pass;
        self.lines[ch].update(low_pass);
    }

    /// Processes `channels` (one buffer per channel, all the same length) in
    /// place. The channel count must match the configured parameters.
    ///
    /// # Panics
    ///
    /// Panics if `channels.len()` does not match the configured channel count.
    pub fn process(&mut self, channels: &mut [&mut [f32]]) {
        assert_eq!(channels.len(), self.params.channel_count);
        match channels.len() {
            1 => self.process_mono(channels[0]),
            2 => {
                let (left, right) = channels.split_at_mut(1);
                self.process_stereo(left[0], right[0]);
            }
            4 => self.process_quad(channels),
            6 => self.process_surround_51(channels),
            _ => unreachable!("DelayEffect only accepts 1, 2, 4, or 6 channels"),
        }
    }

    fn process_quad(&mut self, channels: &mut [&mut [f32]]) {
        let sample_count = channels.iter().map(|c| c.len()).min().unwrap_or(0);
        let (in_gain, dry_gain, out_gain) = (
            self.params.in_gain,
            self.params.dry_gain,
            self.params.out_gain,
        );
        let (base, cross) = (self.feedback_base_gain, self.feedback_cross_gain * 0.5);
        for i in 0..sample_count {
            let input = [
                channels[0][i] * INTERNAL_GAIN,
                channels[1][i] * INTERNAL_GAIN,
                channels[2][i] * INTERNAL_GAIN,
                channels[3][i] * INTERNAL_GAIN,
            ];
            let delayed = [
                self.lines[0].read(),
                self.lines[1].read(),
                self.lines[2].read(),
                self.lines[3].read(),
            ];
            // Quad (FL, FR, RL, RR): adjacent pair cross-coupling matching Switch DelayCommand.
            let pre = [
                madd(
                    input[0],
                    in_gain,
                    madd(base, delayed[0], cross * (delayed[1] + delayed[2])),
                ),
                madd(
                    input[1],
                    in_gain,
                    madd(base, delayed[1], cross * (delayed[0] + delayed[3])),
                ),
                madd(
                    input[2],
                    in_gain,
                    madd(base, delayed[2], cross * (delayed[0] + delayed[3])),
                ),
                madd(
                    input[3],
                    in_gain,
                    madd(base, delayed[3], cross * (delayed[1] + delayed[2])),
                ),
            ];
            for ch in 0..4 {
                self.low_pass_store(ch, pre[ch]);
                channels[ch][i] = madd(input[ch], dry_gain, delayed[ch] * out_gain) / INTERNAL_GAIN;
            }
        }
    }

    fn process_surround_51(&mut self, channels: &mut [&mut [f32]]) {
        let sample_count = channels.iter().map(|c| c.len()).min().unwrap_or(0);
        let (in_gain, dry_gain, out_gain, raw_fb) = (
            self.params.in_gain,
            self.params.dry_gain,
            self.params.out_gain,
            self.params.feedback_gain,
        );
        let (base, cross) = (self.feedback_base_gain, self.feedback_cross_gain * 0.5);
        for i in 0..sample_count {
            let mut input = [0.0f32; 6];
            let mut delayed = [0.0f32; 6];
            for ch in 0..6 {
                input[ch] = channels[ch][i] * INTERNAL_GAIN;
                delayed[ch] = self.lines[ch].read();
            }
            // 5.1 channel indices depend on REV11+ (`FL, FR, FC, LFE, RL, RR`) vs
            // pre-REV11 (`FL, FR, RL, RR, FC, LFE`).
            let (fc, lfe, rl, rr) = if self.use_new_channel_mapping {
                (2, 3, 4, 5)
            } else {
                (4, 5, 2, 3)
            };
            let mut pre = [0.0f32; 6];
            pre[0] = madd(
                input[0],
                in_gain,
                madd(base, delayed[0], cross * (delayed[fc] + delayed[rl])),
            );
            pre[1] = madd(
                input[1],
                in_gain,
                madd(base, delayed[1], cross * (delayed[fc] + delayed[rr])),
            );
            pre[fc] = madd(
                input[fc],
                in_gain,
                madd(base, delayed[fc], cross * (delayed[0] + delayed[1])),
            );
            pre[lfe] = madd(input[lfe], in_gain, raw_fb * delayed[lfe]);
            pre[rl] = madd(
                input[rl],
                in_gain,
                madd(base, delayed[rl], cross * (delayed[0] + delayed[rr])),
            );
            pre[rr] = madd(
                input[rr],
                in_gain,
                madd(base, delayed[rr], cross * (delayed[1] + delayed[rl])),
            );
            for ch in 0..6 {
                self.low_pass_store(ch, pre[ch]);
                channels[ch][i] = madd(input[ch], dry_gain, delayed[ch] * out_gain) / INTERNAL_GAIN;
            }
        }
    }

    fn process_mono(&mut self, buffer: &mut [f32]) {
        let (in_gain, dry_gain, out_gain, feedback) = (
            self.params.in_gain,
            self.params.dry_gain,
            self.params.out_gain,
            self.params.feedback_gain,
        );
        for sample in buffer.iter_mut() {
            let input = *sample * INTERNAL_GAIN;
            let delayed = self.lines[0].read();
            // Mono: raw feedback gain, no cross-channel mixing.
            let pre_feedback = madd(input, in_gain, delayed * feedback);
            self.low_pass_store(0, pre_feedback);
            *sample = madd(input, dry_gain, delayed * out_gain) / INTERNAL_GAIN;
        }
    }

    fn process_stereo(&mut self, left: &mut [f32], right: &mut [f32]) {
        let (in_gain, dry_gain, out_gain) = (
            self.params.in_gain,
            self.params.dry_gain,
            self.params.out_gain,
        );
        let (base, cross) = (self.feedback_base_gain, self.feedback_cross_gain);

        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let input = [*l * INTERNAL_GAIN, *r * INTERNAL_GAIN];
            let delayed = [self.lines[0].read(), self.lines[1].read()];

            // Stereo: a 2x2 feedback matrix (base on the diagonal, cross off).
            let pre_l = madd(
                input[0],
                in_gain,
                madd(base, delayed[0], cross * delayed[1]),
            );
            let pre_r = madd(
                input[1],
                in_gain,
                madd(base, delayed[1], cross * delayed[0]),
            );
            self.low_pass_store(0, pre_l);
            self.low_pass_store(1, pre_r);

            *l = madd(input[0], dry_gain, delayed[0] * out_gain) / INTERNAL_GAIN;
            *r = madd(input[1], dry_gain, delayed[1] * out_gain) / INTERNAL_GAIN;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DelayEffect, DelayLine, DelayParameters};

    fn approx(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-3, "{a} != {b}");
    }

    #[test]
    fn delay_line_reads_back_after_the_configured_delay() {
        // 48 kHz, 3-sample delay (delay_time chosen so round(48*ms) == 3).
        let mut line = DelayLine::new(48, 1.0); // max ~48 samples
        line.set_delay(3.0 / 48.0); // round(48 * 0.0625) = 3
        assert_eq!(line.sample_count_max(), 48);

        // Push an impulse then zeros; it reappears after the delay length.
        let outputs: Vec<f32> = [1.0, 0.0, 0.0, 0.0, 0.0]
            .iter()
            .map(|&v| line.update(v))
            .collect();
        // The impulse comes back out within the small cycle (len = sample_count-1).
        assert!(outputs.iter().any(|&o| (o - 1.0).abs() < 1e-6));
    }

    #[test]
    fn mono_dry_only_passes_input_through() {
        let params = DelayParameters {
            channel_count: 1,
            dry_gain: 1.0,
            out_gain: 0.0,
            feedback_gain: 0.0,
            ..DelayParameters::default()
        };
        let mut effect = DelayEffect::new(params);
        let mut buf = [0.1, 0.2, -0.3, 0.4];
        effect.process(&mut [&mut buf]);
        // out = (input*64 * dry) / 64 = input.
        approx(buf[0], 0.1);
        approx(buf[1], 0.2);
        approx(buf[2], -0.3);
        approx(buf[3], 0.4);
    }

    #[test]
    fn mono_produces_a_delayed_echo() {
        // A short delay with wet output: a leading impulse echoes later.
        let params = DelayParameters {
            channel_count: 1,
            delay_time_ms: 2.0 / 48.0, // ~2 samples
            delay_time_max_ms: 1.0,
            dry_gain: 1.0,
            out_gain: 1.0,
            feedback_gain: 0.0,
            ..DelayParameters::default()
        };
        let mut effect = DelayEffect::new(params);
        let mut buf = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        effect.process(&mut [&mut buf]);
        assert!((buf[0] - 1.0).abs() < 1e-3, "dry impulse present");
        // The wet (delayed) copy appears in a later slot.
        assert!(buf[1..].iter().any(|&s| s.abs() > 1e-3), "echo present");
    }

    #[test]
    fn stereo_cross_feedback_leaks_between_channels() {
        let params = DelayParameters {
            channel_count: 2,
            delay_time_ms: 1.0 / 48.0,
            delay_time_max_ms: 1.0,
            dry_gain: 1.0,
            out_gain: 1.0,
            feedback_gain: 0.8,
            channel_spread: 1.0, // all feedback crosses to the other channel
            ..DelayParameters::default()
        };
        let mut effect = DelayEffect::new(params);
        let mut left = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut right = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        effect.process(&mut [&mut left, &mut right]);
        // Energy injected on the left appears on the right via cross-feedback.
        assert!(right.iter().any(|&s| s.abs() > 1e-3), "cross-feed to right");
    }
}
