// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The limiter effect: a look-ahead peak limiter that attenuates a channel when
//! its smoothed level exceeds a threshold. Mirrors C#
//! `Renderer/Dsp/Command/LimiterCommandVersion1` + `State/LimiterState`.
//!
//! Per channel and sample: the absolute input level feeds an
//! [`ExponentialMovingAverage`] *detector* (rising fast on attack, falling on
//! release); when the detector exceeds the threshold, a target attenuation
//! `threshold / level` is applied, itself smoothed by a *compression-gain*
//! average. The dry input is delayed by a small look-ahead so the gain reduction
//! lands slightly before the peak.

use crate::renderer::dsp::ExponentialMovingAverage;

/// The renderer mix buffers hold `i16`-scaled values; the limiter works in
/// normalized `[-1, 1]` space, so it divides in and multiplies out by this.
const I16_SCALE: f32 = i16::MAX as f32;

/// Limiter parameters (linear gains, normalized threshold). Mirrors the float
/// form of C# `LimiterParameter`.
#[derive(Debug, Clone, Copy)]
pub struct LimiterParameters {
    /// Channel count.
    pub channel_count: usize,
    /// Detector/gain smoothing on a rising level.
    pub attack_coefficient: f32,
    /// Detector/gain smoothing on a falling level.
    pub release_coefficient: f32,
    /// Normalized level above which attenuation kicks in.
    pub threshold: f32,
    /// Input gain.
    pub input_gain: f32,
    /// Output gain.
    pub output_gain: f32,
    /// Look-ahead delay length in samples (the active delay).
    pub delay_sample_count: usize,
    /// Maximum look-ahead delay length in samples (sizes the buffer).
    pub delay_sample_count_max: usize,
}

impl Default for LimiterParameters {
    fn default() -> Self {
        Self {
            channel_count: 1,
            attack_coefficient: 1.0,
            release_coefficient: 1.0,
            threshold: 1.0,
            input_gain: 1.0,
            output_gain: 1.0,
            delay_sample_count: 1,
            delay_sample_count_max: 1,
        }
    }
}

/// The limiter effect state: per-channel detector and compression-gain averages,
/// and the look-ahead delay buffer.
#[derive(Debug, Clone)]
pub struct LimiterEffect {
    params: LimiterParameters,
    detector: Vec<ExponentialMovingAverage>,
    compression_gain: Vec<ExponentialMovingAverage>,
    delay_buffer: Vec<f32>,
    delay_position: Vec<usize>,
}

impl LimiterEffect {
    /// Creates a limiter for the given parameters.
    #[must_use]
    pub fn new(params: LimiterParameters) -> Self {
        let channels = params.channel_count;
        let delay_max = params.delay_sample_count_max;
        let clamped_params = LimiterParameters {
            delay_sample_count: params.delay_sample_count.min(delay_max),
            ..params
        };
        Self {
            detector: vec![ExponentialMovingAverage::new(0.0); channels],
            compression_gain: vec![ExponentialMovingAverage::new(1.0); channels],
            delay_buffer: vec![0.0; channels.saturating_mul(delay_max)],
            delay_position: vec![0; channels],
            params: clamped_params,
        }
    }

    /// Configured channel count.
    #[must_use]
    pub const fn channel_count(&self) -> usize {
        self.params.channel_count
    }

    /// Dynamically updates limiter parameters while preserving live detector
    /// envelopes and look-ahead delay history.
    pub fn update_parameter(&mut self, params: LimiterParameters) {
        let max_len = self.params.delay_sample_count_max;
        self.params = LimiterParameters {
            delay_sample_count_max: max_len,
            delay_sample_count: params.delay_sample_count.min(max_len),
            ..params
        };
    }

    /// Processes `channels` (one buffer per channel) in place.
    ///
    /// # Panics
    ///
    /// Panics if `channels.len()` does not match the configured channel count.
    pub fn process(&mut self, channels: &mut [&mut [f32]]) {
        assert_eq!(channels.len(), self.params.channel_count);
        for (channel_index, buffer) in channels.iter_mut().enumerate() {
            self.process_channel(channel_index, buffer);
        }
    }

    fn process_channel(&mut self, channel: usize, buffer: &mut [f32]) {
        let delay_max = self.params.delay_sample_count_max;
        let delay_len = self.params.delay_sample_count.min(delay_max);

        for sample in buffer.iter_mut() {
            let input = (*sample / I16_SCALE) * self.params.input_gain;
            let level = input.abs();

            // Detector: fast on attack (rising), slow on release.
            let detector_alpha = if level > self.detector[channel].read() {
                self.params.attack_coefficient
            } else {
                self.params.release_coefficient
            };
            let detector_value = self.detector[channel].update(level, detector_alpha);

            let attenuation = if detector_value > self.params.threshold && detector_value > 0.0 {
                self.params.threshold / detector_value
            } else {
                1.0
            };

            // Compression gain tracks the attenuation (fast when reducing gain).
            let gain_alpha = if self.compression_gain[channel].read() > attenuation {
                self.params.attack_coefficient
            } else {
                self.params.release_coefficient
            };
            let compression_gain = self.compression_gain[channel].update(attenuation, gain_alpha);

            if delay_max == 0 || delay_len == 0 {
                *sample = input * compression_gain * self.params.output_gain * I16_SCALE;
            } else {
                // Output the look-ahead-delayed sample with the computed gain.
                let pos = self.delay_position[channel] % delay_len;
                let slot = channel * delay_max + pos;
                let delayed = self.delay_buffer[slot];
                *sample = delayed * compression_gain * self.params.output_gain * I16_SCALE;

                self.delay_buffer[slot] = input;
                self.delay_position[channel] = (pos + 1) % delay_len;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LimiterEffect, LimiterParameters};

    #[test]
    fn loud_signal_is_limited_toward_the_threshold() {
        // Instant attack/release (alpha 1) makes the steady state exact.
        let params = LimiterParameters {
            channel_count: 1,
            attack_coefficient: 1.0,
            release_coefficient: 1.0,
            threshold: 0.25,
            delay_sample_count: 2,
            delay_sample_count_max: 4,
            ..LimiterParameters::default()
        };
        let mut limiter = LimiterEffect::new(params);
        // Constant 0.5 (normalized) -> i16-scaled input.
        let level = 0.5 * f32::from(i16::MAX);
        let mut buf = vec![level; 8];
        limiter.process(&mut [&mut buf]);
        // After the 2-sample look-ahead, |output| settles to threshold * scale.
        let expected = 0.25 * f32::from(i16::MAX);
        for &s in &buf[2..] {
            assert!((s - expected).abs() < 1.0, "{s} != {expected}");
        }
    }

    #[test]
    fn quiet_signal_passes_through_unattenuated() {
        let params = LimiterParameters {
            channel_count: 1,
            attack_coefficient: 1.0,
            release_coefficient: 1.0,
            threshold: 0.5,
            delay_sample_count: 1,
            delay_sample_count_max: 2,
            ..LimiterParameters::default()
        };
        let mut limiter = LimiterEffect::new(params);
        let level = 0.1 * f32::from(i16::MAX); // below threshold
        let mut buf = vec![level; 6];
        limiter.process(&mut [&mut buf]);
        // No attenuation -> the (delayed) input level is preserved.
        for &s in &buf[1..] {
            assert!((s - level).abs() < 1.0, "{s} != {level}");
        }
    }

    #[test]
    fn look_ahead_delays_the_output() {
        let params = LimiterParameters {
            channel_count: 1,
            threshold: 10.0, // never attenuate
            delay_sample_count: 3,
            delay_sample_count_max: 4,
            ..LimiterParameters::default()
        };
        let mut limiter = LimiterEffect::new(params);
        let mut buf = vec![0.0f32; 8];
        buf[0] = f32::from(i16::MAX); // an impulse
        limiter.process(&mut [&mut buf]);
        // The impulse is delayed by the look-ahead length, not at index 0.
        assert!(buf[0].abs() < 1.0);
        assert!(
            buf.iter().any(|&s| s.abs() > 1.0),
            "impulse reappears delayed"
        );
    }

    #[test]
    fn two_channels_are_limited_independently() {
        let params = LimiterParameters {
            channel_count: 2,
            attack_coefficient: 1.0,
            release_coefficient: 1.0,
            threshold: 0.25,
            delay_sample_count: 1,
            delay_sample_count_max: 2,
            ..LimiterParameters::default()
        };
        let mut limiter = LimiterEffect::new(params);
        let mut loud = vec![0.5 * f32::from(i16::MAX); 4];
        let mut quiet = vec![0.1 * f32::from(i16::MAX); 4];
        limiter.process(&mut [&mut loud, &mut quiet]);
        // Loud channel limited toward threshold; quiet channel untouched.
        let threshold_level = 0.25 * f32::from(i16::MAX);
        let quiet_level = 0.1 * f32::from(i16::MAX);
        assert!((loud[3] - threshold_level).abs() < 1.0);
        assert!((quiet[3] - quiet_level).abs() < 1.0);
    }
}
