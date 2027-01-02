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

use super::CHANNEL_COUNT_MAX;
use crate::renderer::dsp::ExponentialMovingAverage;
use crate::renderer::dsp::math::{finite_or, flush_state};

/// The renderer mix buffers hold `i16`-scaled values; the limiter works in
/// normalized `[-1, 1]` space, so it divides in and multiplies out by this.
const I16_SCALE: f32 = i16::MAX as f32;
/// Longest look-ahead in samples: 50 ms at 96 kHz (100 ms at the renderer's own
/// 48 kHz). A sanity cap on the guest-supplied count, not a hardware constant.
const LOOK_AHEAD_SAMPLES_MAX: usize = 50 * 96;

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

impl LimiterParameters {
    /// These parameters with the channel count and look-ahead capped (they size
    /// the limiter's buffers) and each non-finite value replaced by its default.
    pub(crate) fn sanitized(self) -> Self {
        let default = Self::default();
        let delay_sample_count_max = self.delay_sample_count_max.min(LOOK_AHEAD_SAMPLES_MAX);
        Self {
            channel_count: self.channel_count.min(CHANNEL_COUNT_MAX),
            attack_coefficient: finite_or(self.attack_coefficient, default.attack_coefficient),
            release_coefficient: finite_or(self.release_coefficient, default.release_coefficient),
            threshold: finite_or(self.threshold, default.threshold),
            input_gain: finite_or(self.input_gain, default.input_gain),
            output_gain: finite_or(self.output_gain, default.output_gain),
            delay_sample_count: self.delay_sample_count.min(delay_sample_count_max),
            delay_sample_count_max,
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
    /// Creates a limiter for the given parameters. The channel count is capped at
    /// six and the look-ahead at 4800 samples.
    #[must_use]
    pub fn new(params: LimiterParameters) -> Self {
        let params = params.sanitized();
        let channels = params.channel_count;
        let delay_max = params.delay_sample_count_max;
        Self {
            detector: vec![ExponentialMovingAverage::new(0.0); channels],
            compression_gain: vec![ExponentialMovingAverage::new(1.0); channels],
            delay_buffer: vec![0.0; channels.saturating_mul(delay_max)],
            delay_position: vec![0; channels],
            params,
        }
    }

    /// Configured channel count.
    #[must_use]
    pub const fn channel_count(&self) -> usize {
        self.params.channel_count
    }

    /// Dynamically updates limiter parameters while preserving live detector
    /// envelopes and look-ahead delay history. The channel count and maximum
    /// look-ahead stay as constructed, since they size that state.
    pub fn update_parameter(&mut self, params: LimiterParameters) {
        let params = params.sanitized();
        let max_len = self.params.delay_sample_count_max;
        self.params = LimiterParameters {
            channel_count: self.params.channel_count,
            delay_sample_count_max: max_len,
            delay_sample_count: params.delay_sample_count.min(max_len),
            ..params
        };
    }

    /// Processes `channels` (one buffer per channel) in place. Buffers beyond the
    /// configured channel count are left untouched.
    ///
    /// The output is always finite, and bad samples or parameters never outlive
    /// the block they appear in.
    pub fn process(&mut self, channels: &mut [&mut [f32]]) {
        let channel_count = self.params.channel_count;
        for (channel_index, buffer) in channels.iter_mut().take(channel_count).enumerate() {
            self.process_channel(channel_index, buffer);
        }
    }

    fn process_channel(&mut self, channel: usize, buffer: &mut [f32]) {
        let delay_max = self.params.delay_sample_count_max;
        let delay_len = self.params.delay_sample_count.min(delay_max);

        for sample in buffer.iter_mut() {
            let input = flush_state((*sample / I16_SCALE) * self.params.input_gain);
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

            let delayed = if delay_len == 0 {
                input
            } else {
                // Output the look-ahead-delayed sample with the computed gain.
                let pos = self.delay_position[channel] % delay_len;
                let slot = channel * delay_max + pos;
                self.delay_position[channel] = (pos + 1) % delay_len;
                std::mem::replace(&mut self.delay_buffer[slot], input)
            };
            let output = delayed * compression_gain * self.params.output_gain * I16_SCALE;
            *sample = finite_or(output, 0.0);
        }

        self.detector[channel].settle(0.0);
        self.compression_gain[channel].settle(1.0);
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

    /// Runs one mono block.
    fn run(limiter: &mut LimiterEffect, input: &[f32]) -> Vec<f32> {
        let mut buf = input.to_vec();
        limiter.process(&mut [&mut buf]);
        buf
    }

    /// A limiter with slow envelopes and a short look-ahead.
    fn smooth() -> LimiterEffect {
        LimiterEffect::new(LimiterParameters {
            attack_coefficient: 0.5,
            release_coefficient: 0.1,
            threshold: 0.25,
            delay_sample_count: 4,
            delay_sample_count_max: 8,
            ..LimiterParameters::default()
        })
    }

    #[test]
    fn mismatched_channel_counts_never_panic() {
        for configured in [0, 1, 3, 6, 7, 255, usize::MAX] {
            let mut limiter = LimiterEffect::new(LimiterParameters {
                channel_count: configured,
                threshold: 0.25,
                delay_sample_count: 0,
                ..LimiterParameters::default()
            });
            let processed = configured.min(6);
            assert_eq!(limiter.channel_count(), processed);
            let level = 0.5 * f32::from(i16::MAX);
            for supplied in [0, 1, 6, 9] {
                let mut buffers = vec![vec![level; 4]; supplied];
                let mut views: Vec<&mut [f32]> =
                    buffers.iter_mut().map(Vec::as_mut_slice).collect();
                limiter.process(&mut views);
                for (channel, buffer) in buffers.iter().enumerate() {
                    assert_eq!(buffer[3] < level, channel < processed, "{channel}");
                }
            }
            // The state is sized for the original count, so an update keeps it.
            limiter.update_parameter(LimiterParameters {
                channel_count: 255,
                ..LimiterParameters::default()
            });
            assert_eq!(limiter.channel_count(), processed);
        }
    }

    #[test]
    fn look_ahead_allocation_is_bounded() {
        let huge = LimiterParameters {
            channel_count: usize::MAX,
            delay_sample_count: usize::MAX,
            delay_sample_count_max: usize::MAX,
            ..LimiterParameters::default()
        };
        let mut limiter = LimiterEffect::new(huge);
        assert_eq!(limiter.delay_buffer.len(), 6 * 4800);
        limiter.update_parameter(huge);
        assert_eq!(limiter.params.delay_sample_count, 4800);
        let out = run(&mut limiter, &[1.0; 8]);
        assert!(out.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn a_non_finite_sample_is_dropped_without_poisoning_the_envelopes() {
        let level = 0.5 * f32::from(i16::MAX);
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            // The reference hears silence in place of the bad sample.
            let mut silenced = [level; 32];
            silenced[10] = 0.0;
            let mut poisoned = silenced;
            poisoned[10] = poison;

            let (mut reference, mut limiter) = (smooth(), smooth());
            assert_eq!(run(&mut limiter, &poisoned), run(&mut reference, &silenced));
            assert_eq!(
                run(&mut limiter, &[level; 32]),
                run(&mut reference, &[level; 32])
            );
        }
    }

    #[test]
    fn extreme_parameters_stay_finite_and_recover() {
        let params = smooth().params;
        let input = [1000.0f32; 32];
        for bad in [f32::NAN, f32::INFINITY, f32::MAX, f32::MIN, -1.0, 1.0e30] {
            let mut limiter = LimiterEffect::new(LimiterParameters {
                attack_coefficient: bad,
                release_coefficient: bad,
                threshold: bad,
                input_gain: bad,
                output_gain: bad,
                ..params
            });
            let out = run(&mut limiter, &input);
            assert!(out.iter().all(|s| s.is_finite()), "{bad}");
            assert!(limiter.detector[0].read().is_finite(), "{bad}");
            assert!(limiter.compression_gain[0].read().is_finite(), "{bad}");
        }
        // Envelopes that overflowed restart at rest: no lasting mute.
        let mut limiter = smooth();
        limiter.detector[0].update(f32::NAN, 1.0);
        limiter.compression_gain[0].update(f32::NAN, 1.0);
        let out = run(&mut limiter, &input);
        assert!(out.iter().all(|s| s.is_finite()));
        let out = run(&mut limiter, &input);
        assert!(out.iter().all(|s| (s - 1000.0).abs() < 0.1), "{out:?}");
    }

    #[test]
    fn a_silent_detector_never_rests_on_a_subnormal() {
        let mut limiter = smooth();
        run(&mut limiter, &[32_767.0; 32]);
        for _ in 0..80 {
            run(&mut limiter, &[0.0; 32]);
            assert!(!limiter.detector[0].read().is_subnormal());
        }
        assert_eq!(limiter.detector[0].read(), 0.0);
        run(&mut limiter, &[f32::MIN_POSITIVE * 0.5; 32]);
        assert!(limiter.delay_buffer.iter().all(|&s| s == 0.0));
    }
}
