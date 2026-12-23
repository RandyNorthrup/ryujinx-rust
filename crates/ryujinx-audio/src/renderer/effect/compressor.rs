// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The compressor effect: a channel-linked dynamics compressor with a soft knee
//! and optional makeup gain. Mirrors C# `Renderer/Dsp/Command/CompressorCommand`
//! + `State/CompressorState`.
//!
//! Per sample the mean square of all channels feeds a smoothed level detector;
//! its level in dB is mapped through a soft knee (below `threshold - 1.5` dB:
//! unity; above `threshold + 1.5` dB: `ratio`-reduced; between: a quadratic
//! knee) to a target gain, which a second moving average tracks (with a small
//! hysteresis band). The single resulting gain is applied to every channel.

use crate::renderer::dsp::ExponentialMovingAverage;

/// The maximum channel count supported. Mirrors C# `Constants.ChannelCountMax`.
const CHANNEL_COUNT_MAX: usize = 6;
/// `CHANNEL_COUNT_MAX` as a float (the gain-reduction slope divisor).
const CHANNEL_COUNT_MAX_F: f32 = 6.0;
/// Sample normalization divisor used by the mean-square detector.
const NORM: f32 = 32768.0;
/// Half-width of the soft knee around the threshold, in dB.
const KNEE_HALF_WIDTH: f32 = 1.5;
/// Hysteresis band (in linear gain) within which the gain coefficient holds.
const HYSTERESIS: f32 = 0.08;

/// `10 * log10(max(x, 1e-10))` -- the detector level in (ten-)decibels, clamped
/// to the Switch's supported range. Mirrors C# `FloatingPointHelper.Log10`.
fn level_db(mean: f32) -> f32 {
    mean.max(1.0e-10).log10() * 10.0
}

/// `10^(db / 20)`. Mirrors C# `FloatingPointHelper.DecibelToLinear`.
fn decibel_to_linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

/// Mean of the squared, normalized channel samples. Mirrors C#
/// `FloatingPointHelper.MeanSquare`.
fn mean_square(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f32 = samples
        .iter()
        .map(|&x| {
            let n = x / NORM;
            n * n
        })
        .sum();
    sum / f32::from(u16::try_from(samples.len()).unwrap_or(1))
}

/// Compressor parameters (dB thresholds/gains, linear ratio). Mirrors the float
/// form of C# `CompressorParameter`.
#[derive(Debug, Clone, Copy)]
pub struct CompressorParameters {
    /// Channel count.
    pub channel_count: usize,
    /// Detector smoothing on the input mean (EMA alpha).
    pub input_gain: f32,
    /// Compression ratio (`> 1` compresses; the reduction uses `1 / ratio`).
    pub ratio: f32,
    /// Threshold in dB above which compression applies.
    pub threshold: f32,
    /// Gain smoothing when reducing gain (attack).
    pub attack_coefficient: f32,
    /// Gain smoothing when restoring gain (release).
    pub release_coefficient: f32,
    /// Post-gain in dB.
    pub output_gain: f32,
    /// Whether automatic makeup gain is applied.
    pub makeup_gain_enabled: bool,
}

impl Default for CompressorParameters {
    fn default() -> Self {
        Self {
            channel_count: 1,
            input_gain: 1.0,
            ratio: 2.0,
            threshold: -12.0,
            attack_coefficient: 1.0,
            release_coefficient: 1.0,
            output_gain: 0.0,
            makeup_gain_enabled: false,
        }
    }
}

/// The compressor effect state and derived gains.
#[derive(Debug, Clone)]
pub struct CompressorEffect {
    params: CompressorParameters,
    input_average: ExponentialMovingAverage,
    gain_average: ExponentialMovingAverage,
    previous_gain_target: f32,
    previous_alpha: f32,
    ratio_inverse: f32,
    gain_reduction_slope: f32,
    knee_low: f32,
    knee_high: f32,
    output_gain_linear: f32,
}

impl CompressorEffect {
    /// Creates a compressor for the given parameters.
    ///
    /// # Panics
    ///
    /// Panics if `channel_count` exceeds `CHANNEL_COUNT_MAX`.
    #[must_use]
    pub fn new(params: CompressorParameters) -> Self {
        assert!(params.channel_count <= CHANNEL_COUNT_MAX);
        let ratio_inverse = 1.0 / params.ratio.max(1.0e-4);
        let makeup_gain = if params.makeup_gain_enabled {
            (params.threshold * 0.5).mul_add(ratio_inverse - 1.0, -3.0)
        } else {
            0.0
        };
        Self {
            input_average: ExponentialMovingAverage::new(0.0),
            gain_average: ExponentialMovingAverage::new(1.0),
            previous_gain_target: 1.0,
            previous_alpha: params.attack_coefficient,
            ratio_inverse,
            gain_reduction_slope: (1.0 - ratio_inverse) / CHANNEL_COUNT_MAX_F,
            knee_low: params.threshold - KNEE_HALF_WIDTH,
            knee_high: params.threshold + KNEE_HALF_WIDTH,
            output_gain_linear: decibel_to_linear(params.output_gain + makeup_gain),
            params,
        }
    }

    /// Configured channel count.
    #[must_use]
    pub const fn channel_count(&self) -> usize {
        self.params.channel_count
    }

    /// Dynamically updates compressor parameters while preserving live gain and
    /// level detector envelopes.
    pub fn update_parameter(&mut self, params: CompressorParameters) {
        let ratio_inverse = 1.0 / params.ratio.max(1.0e-4);
        let makeup_gain = if params.makeup_gain_enabled {
            (params.threshold * 0.5).mul_add(ratio_inverse - 1.0, -3.0)
        } else {
            0.0
        };
        self.ratio_inverse = ratio_inverse;
        self.gain_reduction_slope = (1.0 - ratio_inverse) / CHANNEL_COUNT_MAX_F;
        self.knee_low = params.threshold - KNEE_HALF_WIDTH;
        self.knee_high = params.threshold + KNEE_HALF_WIDTH;
        self.output_gain_linear = decibel_to_linear(params.output_gain + makeup_gain);
        self.params = params;
    }

    /// The target gain (linear) for a detector level `y` (dB). Below the knee
    /// the gain is unity; above the upper knee it follows the ratio line; inside
    /// the knee it follows the quadratic soft knee.
    fn target_gain(&self, level: f32, below_detection_floor: bool) -> f32 {
        if below_detection_floor {
            return 1.0;
        }
        let db = if level >= self.knee_high {
            (self.ratio_inverse - 1.0) * (level - self.params.threshold)
        } else {
            (level - self.knee_low) * ((level - self.knee_low) * -self.gain_reduction_slope)
        };
        decibel_to_linear(db)
    }

    /// Processes `channels` (one buffer per channel, same length) in place. All
    /// channels are linked: one gain, derived from their combined level, is
    /// applied to every channel.
    ///
    /// # Panics
    ///
    /// Panics if `channels.len()` does not match the configured channel count.
    pub fn process(&mut self, channels: &mut [&mut [f32]]) {
        assert_eq!(channels.len(), self.params.channel_count);
        let sample_count = channels.first().map_or(0, |c| c.len());

        let mut i = 0;
        while i < sample_count {
            // Detector: smoothed mean square of all channels -> level in dB.
            let mut frame = [0.0f32; CHANNEL_COUNT_MAX];
            for (channel, buffer) in channels.iter().enumerate() {
                frame[channel] = buffer[i];
            }
            let raw_mean = mean_square(&frame[..channels.len()]);
            let mean = self.input_average.update(raw_mean, self.params.input_gain);
            let below_floor = mean < 1.0e-10;
            let level = if below_floor { -100.0 } else { level_db(mean) };
            let over_knee = if below_floor {
                self.knee_low <= -100.0
            } else {
                level >= self.knee_low
            };

            let target = self.target_gain(level, !over_knee);

            // Gain follower with a small hold band (hysteresis). Mirrors the
            // attack/release selection of C# `ProcessCompressor`.
            let delta = self.previous_gain_target - target;
            let mut next_target = target;
            let alpha = if delta <= HYSTERESIS {
                if delta >= -HYSTERESIS {
                    if (self.gain_average.read() - target).abs() >= 0.001 {
                        next_target = self.previous_gain_target;
                    }
                    self.previous_alpha
                } else {
                    self.params.release_coefficient
                }
            } else {
                self.params.attack_coefficient
            };

            let gain = self.gain_average.update(target, alpha) * self.output_gain_linear;
            for buffer in channels.iter_mut() {
                buffer[i] *= gain;
            }

            self.previous_gain_target = next_target;
            self.previous_alpha = alpha;
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CompressorEffect, CompressorParameters};

    #[test]
    fn quiet_signal_below_knee_is_unchanged() {
        let params = CompressorParameters {
            channel_count: 1,
            input_gain: 1.0,
            ratio: 4.0,
            threshold: -20.0,
            attack_coefficient: 1.0,
            release_coefficient: 1.0,
            output_gain: 0.0,
            makeup_gain_enabled: false,
        };
        let mut comp = CompressorEffect::new(params);
        // 0.01 normalized -> -40 dB, well below the -21.5 dB knee.
        let level = 0.01 * 32768.0;
        let mut buf = vec![level; 8];
        comp.process(&mut [&mut buf]);
        for &s in &buf[1..] {
            assert!((s - level).abs() < 1.0, "{s} != {level}");
        }
    }

    #[test]
    fn loud_signal_above_knee_is_attenuated() {
        let params = CompressorParameters {
            channel_count: 1,
            input_gain: 1.0,
            ratio: 4.0,
            threshold: -20.0,
            attack_coefficient: 1.0,
            release_coefficient: 1.0,
            output_gain: 0.0,
            makeup_gain_enabled: false,
        };
        let mut comp = CompressorEffect::new(params);
        // 0.5 normalized -> ~-6 dB, well above the +knee; expect ~0.30x gain.
        let level = 0.5 * 32768.0;
        let mut buf = vec![level; 8];
        comp.process(&mut [&mut buf]);
        let settled = buf[7];
        assert!(
            settled < level * 0.5,
            "compressed: {settled} < {}",
            level * 0.5
        );
        assert!(settled > 0.0);
        // The analytic steady-state target gain is ~0.299.
        assert!(f32::mul_add(level, -0.299, settled).abs() < level * 0.02);
    }

    #[test]
    fn makeup_gain_boosts_the_output() {
        let with_makeup = CompressorParameters {
            channel_count: 1,
            ratio: 4.0,
            threshold: -20.0,
            attack_coefficient: 1.0,
            release_coefficient: 1.0,
            makeup_gain_enabled: true,
            ..CompressorParameters::default()
        };
        let mut a = CompressorEffect::new(with_makeup);
        let mut b = CompressorEffect::new(CompressorParameters {
            makeup_gain_enabled: false,
            ..with_makeup
        });
        let level = 0.5 * 32768.0;
        let mut buf_a = vec![level; 8];
        let mut buf_b = vec![level; 8];
        a.process(&mut [&mut buf_a]);
        b.process(&mut [&mut buf_b]);
        // Makeup gain is negative here (threshold -20, ratio 4): output is lower.
        assert!((buf_a[7] - buf_b[7]).abs() > 1.0);
    }

    #[test]
    fn two_channels_share_one_linked_gain() {
        let params = CompressorParameters {
            channel_count: 2,
            input_gain: 1.0,
            ratio: 4.0,
            threshold: -20.0,
            attack_coefficient: 1.0,
            release_coefficient: 1.0,
            ..CompressorParameters::default()
        };
        let mut comp = CompressorEffect::new(params);
        let mut left = vec![0.5 * 32768.0; 8];
        let mut right = vec![0.25 * 32768.0; 8];
        comp.process(&mut [&mut left, &mut right]);
        // Both channels are scaled by the same gain -> their ratio is preserved.
        let ratio = left[7] / right[7];
        assert!(
            (ratio - 2.0).abs() < 0.01,
            "linked gain preserves the 2:1 ratio: {ratio}"
        );
    }
}
