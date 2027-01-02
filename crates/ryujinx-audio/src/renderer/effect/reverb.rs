// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The reverb effect: a feedback-delay-network reverberator.
//!
//! Mirrors C# `Renderer/Dsp/State/ReverbState` + `Renderer/Dsp/Command/ReverbCommand`
//! (the standard, non-3D reverb). Holds the constant delay-time/gain tables, the
//! float-form [`ReverbParameter`], the [`ReverbState`] that derives the per-line
//! gains from a parameter set, and [`ReverbEffect`] -- the per-sample
//! feedback-delay-network process core with its mono/stereo/quad/surround
//! channel routing.

use super::delay_line::{DecayDelay, DelayLine, rate_khz, sample_count_for};
use crate::renderer::dsp::math::{finite_or, flush_state, madd};

/// The renderer scales reverb I/O by this factor internally (matches the Switch).
const INTERNAL_SCALE: f32 = 64.0;

/// The four FDN line delay times (ms) per late-reflection mode. Rows:
/// Room, Hall, Plate, Cathedral, Max (the max-delay row used to size the lines;
/// identical to Hall). Mirrors C# `ReverbState._fdnDelayTimes`.
const FDN_DELAY_TIMES: [[f32; 4]; 5] = [
    [53.953_247, 79.192_566, 116.238_77, 130.6153],
    [53.953_247, 79.192_566, 116.238_77, 170.6153],
    [5.0, 10.0, 5.0, 10.0],
    [47.03, 71.0, 103.0, 170.0],
    [53.953_247, 79.192_566, 116.238_77, 170.6153],
];

/// The four decay-delay (all-pass) times (ms) per late-reflection mode. Same row
/// order as [`FDN_DELAY_TIMES`]. Mirrors C# `ReverbState._decayDelayTimes`.
const DECAY_DELAY_TIMES: [[f32; 4]; 5] = [
    [7.0, 9.0, 13.0, 17.0],
    [7.0, 9.0, 13.0, 17.0],
    [1.0, 1.0, 1.0, 1.0],
    [7.0, 7.0, 13.0, 9.0],
    [7.0, 9.0, 13.0, 17.0],
];

/// The ten early-reflection tap times (ms) per early-reflection mode. Rows:
/// Room, Chamber, Hall, Cathedral, Disabled. Mirrors C#
/// `ReverbState._earlyDelayTimes`.
const EARLY_DELAY_TIMES: [[f32; 10]; 5] = [
    [0.0, 3.5, 2.8, 3.9, 2.7, 13.4, 7.9, 8.4, 9.9, 12.0],
    [0.0, 11.8, 5.5, 11.2, 10.4, 38.1, 22.2, 29.6, 21.2, 24.8],
    [0.0, 41.5, 20.5, 41.3, 0.0, 29.5, 33.8, 45.2, 46.8, 0.0],
    [33.1, 43.3, 22.8, 37.9, 14.9, 35.3, 17.9, 34.2, 0.0, 43.3],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
];

/// The ten early-reflection base gains per early-reflection mode. Same row order
/// as [`EARLY_DELAY_TIMES`]. Mirrors C# `ReverbState._earlyGainBase`.
const EARLY_GAIN_BASE: [[f32; 10]; 5] = [
    [0.70, 0.68, 0.70, 0.68, 0.70, 0.68, 0.70, 0.68, 0.68, 0.68],
    [0.70, 0.68, 0.70, 0.68, 0.70, 0.68, 0.68, 0.68, 0.68, 0.68],
    [0.50, 0.70, 0.70, 0.68, 0.50, 0.68, 0.68, 0.70, 0.68, 0.00],
    [0.93, 0.92, 0.87, 0.86, 0.94, 0.81, 0.80, 0.77, 0.76, 0.65],
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
];

/// The pre-delay time (ms) per early-reflection mode (Room, Chamber, Hall,
/// Cathedral, Disabled). Mirrors C# `ReverbState._preDelayTimes`.
const PRE_DELAY_TIMES: [f32; 5] = [12.5, 40.0, 50.0, 50.0, 0.0];

/// Number of early reflections (taps) per mode.
const EARLY_MODE_COUNT: usize = 10;
/// Number of FDN lines.
const FDN_LINE_COUNT: usize = 4;
/// At or above this high-frequency-decay ratio the HF decay filter is disabled.
const HIGH_FREQUENCY_DECAY_DISABLED_THRESHOLD: f32 = 0.995;
/// Scaling applied to every FDN line's direct gain. The Switch uses the literal
/// `0.7071` (a 4-digit approximation of the -3 dB half-power gain), deliberately
/// *not* the exact `FRAC_1_SQRT_2`; written as a ratio to keep that exact value.
const HIGH_FREQUENCY_DECAY_GAIN_SCALE: f32 = 7071.0 / 10000.0;

/// The early-reflection (initial-echo) pattern. Mirrors C# `ReverbEarlyMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReverbEarlyMode {
    /// Small acoustic space, fast reflection.
    #[default]
    Room,
    /// Bigger than `Room`, short reflection.
    Chamber,
    /// Large acoustic space, warm reflection.
    Hall,
    /// Very large acoustic space, pronounced bright reflection.
    Cathedral,
    /// No early reflection.
    Disabled,
}

impl ReverbEarlyMode {
    /// The mode's row index into the early-reflection tables.
    const fn index(self) -> usize {
        match self {
            Self::Room => 0,
            Self::Chamber => 1,
            Self::Hall => 2,
            Self::Cathedral => 3,
            Self::Disabled => 4,
        }
    }
}

/// The late-reflection (tail) pattern. Mirrors C# `ReverbLateMode` (its `Limit`
/// alias for the max-delay row is [`ReverbLateMode::NoDelay`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReverbLateMode {
    /// Small acoustic space, fast reflection.
    #[default]
    Room,
    /// Large acoustic space, warm reflection.
    Hall,
    /// Clean, distinctive plate reverb.
    Plate,
    /// Very large acoustic space, pronounced bright reflection.
    Cathedral,
    /// Max delay (used to size the delay lines; C# `Limit`).
    NoDelay,
}

impl ReverbLateMode {
    /// The mode's row index into the FDN/decay tables.
    const fn index(self) -> usize {
        match self {
            Self::Room => 0,
            Self::Hall => 1,
            Self::Plate => 2,
            Self::Cathedral => 3,
            Self::NoDelay => 4,
        }
    }
}

/// Reverb parameters in float form (the wire `ReverbParameter` is fixed-point
/// Q14; the eventual `audren:u` service converts it). Mirrors the converted
/// values C# `ReverbState.UpdateParameter` works with.
#[derive(Debug, Clone, Copy)]
pub struct ReverbParameter {
    /// Active channel count (1, 2, 4, or 6).
    pub channel_count: usize,
    /// Render sample rate in kHz (samples per ms), e.g. 48 or 32.
    pub sample_rate_khz: u32,
    /// Early-reflection pattern.
    pub early_mode: ReverbEarlyMode,
    /// Late-reflection (tail) pattern.
    pub late_mode: ReverbLateMode,
    /// Gain applied to the early reflections.
    pub early_gain: f32,
    /// User pre-delay time, ms.
    pub pre_delay_time_ms: f32,
    /// Gain applied to the late (tail) reflections.
    pub late_gain: f32,
    /// Decay time (the reverb tail length control).
    pub decay_time: f32,
    /// High-frequency decay ratio; `>= 0.995` disables the HF decay filter.
    pub high_frequency_decay_ratio: f32,
    /// Decay coloration (`0` = brightest); sets the all-pass decay rate.
    pub coloration: f32,
    /// Input gain into the reverb (the wet send).
    pub reverb_gain: f32,
    /// Output (wet) gain.
    pub out_gain: f32,
    /// Dry (unprocessed) gain.
    pub dry_gain: f32,
}

impl Default for ReverbParameter {
    fn default() -> Self {
        Self {
            channel_count: 2,
            sample_rate_khz: 48,
            early_mode: ReverbEarlyMode::Room,
            late_mode: ReverbLateMode::Room,
            early_gain: 1.0,
            pre_delay_time_ms: 0.0,
            late_gain: 1.0,
            decay_time: 1.0,
            high_frequency_decay_ratio: 1.0,
            coloration: 0.0,
            reverb_gain: 1.0,
            out_gain: 1.0,
            dry_gain: 1.0,
        }
    }
}

/// `FloatingPointHelper.Pow10`: `10^x` for `x` in `(-5.3, 0)`, clamped to `1.0`
/// at or above zero and `0.0` at or below `-5.3` (matching the Switch's
/// Q15/LUT-limited range). Mirrors C# exactly.
fn pow10(x: f32) -> f32 {
    if x >= 0.0 {
        1.0
    } else if x <= -5.3 {
        0.0
    } else {
        10.0_f32.powf(x)
    }
}

/// `FloatingPointHelper.Cos`: cosine of an angle given in degrees. Mirrors C#.
fn cos_degrees(degrees: f32) -> f32 {
    degrees.to_radians().cos()
}

/// The persistent state of one reverb instance: the delay lines plus the gains
/// derived from a [`ReverbParameter`]. Mirrors C# `ReverbState`.
#[derive(Debug, Clone)]
pub struct ReverbState {
    fdn_delay_lines: [DelayLine; FDN_LINE_COUNT],
    decay_delays: [DecayDelay; FDN_LINE_COUNT],
    pre_delay_line: DelayLine,
    front_center_delay_line: DelayLine,
    early_delay_time: [usize; EARLY_MODE_COUNT],
    early_gain: [f32; EARLY_MODE_COUNT],
    pre_delay_line_delay_time: usize,
    high_frequency_decay_direct_gain: [f32; FDN_LINE_COUNT],
    high_frequency_decay_previous_gain: [f32; FDN_LINE_COUNT],
    previous_feedback_output: [f32; FDN_LINE_COUNT],
}

impl ReverbState {
    /// Builds the reverb state for `parameter`. The delay lines are sized for the
    /// maximum late mode and pre-delay (`350 ms` when long pre-delay is
    /// supported, else `150 ms`), then [`update_parameter`](Self::update_parameter)
    /// derives the per-line delays and gains. Mirrors the C# `ReverbState`
    /// constructor.
    #[must_use]
    pub fn new(parameter: &ReverbParameter, is_long_size_pre_delay_supported: bool) -> Self {
        let sample_rate = parameter.sample_rate_khz;
        // Size the lines for the worst case (the max-delay row).
        let fdn_delay_times = FDN_DELAY_TIMES[ReverbLateMode::NoDelay.index()];
        let decay_delay_times = DECAY_DELAY_TIMES[ReverbLateMode::NoDelay.index()];

        let fdn_delay_lines =
            std::array::from_fn(|i| DelayLine::new(sample_rate, fdn_delay_times[i]));
        let decay_delays = std::array::from_fn(|i| {
            DecayDelay::new(DelayLine::new(sample_rate, decay_delay_times[i]))
        });

        let pre_delay_time_max = if is_long_size_pre_delay_supported {
            350.0
        } else {
            150.0
        };

        let mut state = Self {
            fdn_delay_lines,
            decay_delays,
            pre_delay_line: DelayLine::new(sample_rate, pre_delay_time_max),
            front_center_delay_line: DelayLine::new(sample_rate, 5.0),
            early_delay_time: [0; EARLY_MODE_COUNT],
            early_gain: [0.0; EARLY_MODE_COUNT],
            pre_delay_line_delay_time: 0,
            high_frequency_decay_direct_gain: [0.0; FDN_LINE_COUNT],
            high_frequency_decay_previous_gain: [0.0; FDN_LINE_COUNT],
            previous_feedback_output: [0.0; FDN_LINE_COUNT],
        };
        state.update_parameter(parameter);
        state
    }

    /// Re-derives the per-line delays and gains from `parameter`. Mirrors C#
    /// `ReverbState.UpdateParameter`.
    ///
    /// Note: unlike upstream Ryujinx -- which indexes the early-reflection tables
    /// with `[i]` and so always uses the `Room` pattern regardless of
    /// `EarlyMode` (an apparent bug: the all-zero `Disabled` row would never take
    /// effect) -- this indexes by `EarlyMode`, as the 5-row table layout
    /// intends, so each mode (including `Disabled`) gets its own pattern.
    pub fn update_parameter(&mut self, parameter: &ReverbParameter) {
        let sample_rate = parameter.sample_rate_khz;
        let sample_rate_f = rate_khz(sample_rate);
        let pre_delay_time_ms = parameter.pre_delay_time_ms;
        let pre_delay_max = self.pre_delay_line.sample_count_max();
        let early_index = parameter.early_mode.index();

        for i in 0..EARLY_MODE_COUNT {
            let tap_time = EARLY_DELAY_TIMES[early_index][i] + pre_delay_time_ms;
            self.early_delay_time[i] =
                sample_count_for(sample_rate, tap_time).min(pre_delay_max.saturating_sub(1)) + 1;
            self.early_gain[i] = EARLY_GAIN_BASE[early_index][i] * parameter.early_gain;
        }

        if parameter.channel_count == 2 {
            self.early_gain[4] *= 0.5;
            self.early_gain[5] *= 0.5;
        }

        let pre_delay_tap = PRE_DELAY_TIMES[early_index] + pre_delay_time_ms;
        self.pre_delay_line_delay_time =
            sample_count_for(sample_rate, pre_delay_tap).min(pre_delay_max);

        let late_index = parameter.late_mode.index();
        let fdn_delay_times = FDN_DELAY_TIMES[late_index];
        let decay_delay_times = DECAY_DELAY_TIMES[late_index];

        let decay_time = if parameter.decay_time.is_finite() {
            parameter.decay_time.max(0.01)
        } else {
            1.0
        };
        let high_frequency_decay_ratio = if parameter.high_frequency_decay_ratio.is_finite() {
            parameter.high_frequency_decay_ratio.clamp(1.0e-4, 1.0)
        } else {
            1.0
        };
        let high_frequency_unknown_value = cos_degrees(1280.0 / sample_rate_f.max(1.0));

        for i in 0..FDN_LINE_COUNT {
            self.fdn_delay_lines[i].set_delay(fdn_delay_times[i]);
            self.decay_delays[i].set_delay(decay_delay_times[i]);

            let samples = self.decay_delays[i].current_sample_count()
                + self.fdn_delay_lines[i].current_sample_count();
            let samples_f = num_traits::cast::<usize, f32>(samples).unwrap_or(0.0);
            let temp_a = -3.0 * samples_f;
            let temp_b = temp_a / (decay_time * sample_rate_f.max(1.0));

            let (temp_c, temp_d) =
                if high_frequency_decay_ratio < HIGH_FREQUENCY_DECAY_DISABLED_THRESHOLD {
                    let exponent = (((1.0 / high_frequency_decay_ratio) - 1.0) * 2.0) / 100.0
                        * (temp_b / 10.0);
                    let temp_e = pow10(exponent);
                    let temp_f = 1.0 - temp_e;
                    if temp_f.abs() < 1.0e-6 {
                        (0.0, 1.0)
                    } else {
                        let temp_g = (temp_e * 2.0).mul_add(-high_frequency_unknown_value, 2.0);
                        let disc = (temp_f * temp_f * 4.0)
                            .mul_add(-1.0, temp_g * temp_g)
                            .max(0.0);
                        let temp_h = disc.sqrt();
                        let c = ((temp_g - temp_h) / (temp_f * 2.0)).clamp(-0.9999, 0.9999);
                        (c, 1.0 - c)
                    }
                } else {
                    // No high-frequency decay.
                    (0.0, 1.0)
                };

            let direct = pow10(temp_b / 1000.0) * temp_d * HIGH_FREQUENCY_DECAY_GAIN_SCALE;
            self.high_frequency_decay_direct_gain[i] =
                if direct.is_finite() { direct } else { 0.0 };
            self.high_frequency_decay_previous_gain[i] =
                if temp_c.is_finite() { temp_c } else { 0.0 };

            let coloration = if parameter.coloration.is_finite() {
                parameter.coloration.clamp(0.0, 1.0)
            } else {
                0.5
            };
            self.decay_delays[i].set_decay_rate(0.6 * (1.0 - coloration));
        }
    }

    /// The early-reflection tap delays, in samples (one per early reflection).
    #[must_use]
    pub const fn early_delay_times(&self) -> &[usize] {
        &self.early_delay_time
    }

    /// The early-reflection gains (one per early reflection).
    #[must_use]
    pub const fn early_gains(&self) -> &[f32] {
        &self.early_gain
    }

    /// The pre-delay-line tap delay feeding the late (tail) reflections, in
    /// samples.
    #[must_use]
    pub const fn pre_delay_line_delay_time(&self) -> usize {
        self.pre_delay_line_delay_time
    }

    /// The per-FDN-line direct gains of the high-frequency-decay one-pole.
    #[must_use]
    pub const fn high_frequency_decay_direct_gains(&self) -> &[f32] {
        &self.high_frequency_decay_direct_gain
    }

    /// The per-FDN-line feedback gains of the high-frequency-decay one-pole.
    #[must_use]
    pub const fn high_frequency_decay_previous_gains(&self) -> &[f32] {
        &self.high_frequency_decay_previous_gain
    }
}

/// The per-channel-count routing tables that map FDN/early outputs onto the
/// output channels. Mirrors the `*Table*` constants in C# `ReverbCommand`.
struct Routing {
    /// Output channel each early reflection accumulates into.
    early_output_channels: &'static [usize],
    /// Early-reflection (tap) index each entry uses.
    early_taps: &'static [usize],
    /// FDN line each output entry reads (`-1` = none). Surround uses `-1`.
    feedback_sources: &'static [i32],
    /// Output channel each FDN output entry accumulates into.
    output_channels: &'static [usize],
}

/// Selects the routing tables for `channel_count` (1, 2, 4, or 6) and REV11+
/// channel-mapping flag (`true` = `FL, FR, FC, LFE, BL, BR`; `false` = legacy
/// pre-REV11 `FL, FR, BL, BR, FC, LFE`). Mirrors `ProcessReverb{Mono,Stereo,Quadraphonic,Surround}`.
const fn routing(channel_count: usize, use_new_channel_mapping: bool) -> Routing {
    match channel_count {
        1 => Routing {
            early_output_channels: &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            early_taps: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            feedback_sources: &[0, 1, 2, 3],
            output_channels: &[0, 0, 0, 0],
        },
        2 => Routing {
            early_output_channels: &[0, 0, 1, 1, 0, 1, 0, 0, 1, 1],
            early_taps: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            feedback_sources: &[2, 0, 3, 1],
            output_channels: &[0, 0, 1, 1],
        },
        4 => Routing {
            early_output_channels: &[0, 0, 1, 1, 0, 1, 2, 2, 3, 3],
            early_taps: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            feedback_sources: &[0, 1, 2, 3],
            output_channels: &[0, 1, 2, 3],
        },
        // 6 (surround): REV11+ uses FL=0, FR=1, FC=2, LFE=3, BL=4, BR=5.
        _ if use_new_channel_mapping => Routing {
            early_output_channels: &[0, 3, 0, 3, 1, 3, 1, 3, 2, 3, 2, 3, 4, 3, 4, 3, 5, 3, 5, 3],
            early_taps: &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9],
            feedback_sources: &[0, 1, -1, 3, 2, 3],
            output_channels: &[0, 1, 2, 3, 4, 5],
        },
        // Legacy pre-REV11 5.1: FL=0, FR=1, BL=2, BR=3, FC=4, LFE=5.
        _ => Routing {
            early_output_channels: &[0, 5, 0, 5, 1, 5, 1, 5, 4, 5, 4, 5, 2, 5, 2, 5, 3, 5, 3, 5],
            early_taps: &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9],
            feedback_sources: &[0, 1, 2, 3, -1, 3],
            output_channels: &[0, 1, 2, 3, 4, 5],
        },
    }
}

/// A reverb instance: a [`ReverbState`] plus the parameter-derived process gains
/// and channel count. Mirrors the processing side of C# `ReverbCommand`.
#[derive(Debug, Clone)]
pub struct ReverbEffect {
    state: ReverbState,
    channel_count: usize,
    reverb_gain: f32,
    late_gain: f32,
    out_gain: f32,
    dry_gain: f32,
    use_new_channel_mapping: bool,
}

impl ReverbEffect {
    /// Creates a reverb effect for `parameter`.
    #[must_use]
    pub fn new(parameter: &ReverbParameter, is_long_size_pre_delay_supported: bool) -> Self {
        Self {
            state: ReverbState::new(parameter, is_long_size_pre_delay_supported),
            channel_count: parameter.channel_count,
            reverb_gain: parameter.reverb_gain,
            late_gain: parameter.late_gain,
            out_gain: parameter.out_gain,
            dry_gain: parameter.dry_gain,
            use_new_channel_mapping: true,
        }
    }

    /// Configures whether 5.1 surround uses REV11+ (`FL, FR, FC, LFE, BL, BR`)
    /// or legacy pre-REV11 (`FL, FR, BL, BR, FC, LFE`) channel ordering.
    pub const fn set_new_channel_mapping(&mut self, use_new: bool) {
        self.use_new_channel_mapping = use_new;
    }

    /// Re-derives the state and process gains from `parameter`.
    pub fn update_parameter(&mut self, parameter: &ReverbParameter) {
        self.state.update_parameter(parameter);
        self.channel_count = parameter.channel_count;
        self.reverb_gain = parameter.reverb_gain;
        self.late_gain = parameter.late_gain;
        self.out_gain = parameter.out_gain;
        self.dry_gain = parameter.dry_gain;
    }

    /// The reverb's configured channel count.
    #[must_use]
    pub const fn channel_count(&self) -> usize {
        self.channel_count
    }

    /// Processes one frame: reads `inputs` (one buffer per channel, all the same
    /// length) and writes the reverberated result to `outputs`. Mirrors C#
    /// `ReverbCommand.ProcessReverbGeneric`.
    ///
    /// Non-finite input samples are treated as silence, and everything fed back
    /// into the network is flushed (see [`DelayLine::update`]), so the output is
    /// always finite and no bad sample can circulate.
    ///
    /// # Panics
    ///
    /// Panics if `inputs`/`outputs` do not both have the configured channel
    /// count, or if that count is not 1, 2, 4, or 6.
    pub fn process(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) {
        assert_eq!(inputs.len(), self.channel_count);
        assert_eq!(outputs.len(), self.channel_count);
        assert!(
            matches!(self.channel_count, 1 | 2 | 4 | 6),
            "reverb supports 1, 2, 4, or 6 channels"
        );

        let routing = routing(self.channel_count, self.use_new_channel_mapping);
        let is_surround = self.channel_count == 6;
        let (fc_ch, lfe_ch) = if self.use_new_channel_mapping {
            (2usize, 3usize)
        } else {
            (4usize, 5usize)
        };
        let sample_count = inputs.first().map_or(0, |b| b.len());

        let mut channel_input = [0.0f32; 6];
        for sample_index in 0..sample_count {
            let mut output_values = [0.0f32; 6];

            // Early reflections: tap the pre-delay line at each early delay.
            for (&early_index, &output_index) in
                routing.early_taps.iter().zip(routing.early_output_channels)
            {
                let tap = self
                    .state
                    .pre_delay_line
                    .tap_unsafe(self.state.early_delay_time[early_index], 0);
                output_values[output_index] = madd(
                    tap,
                    self.state.early_gain[early_index],
                    output_values[output_index],
                );
            }

            if is_surround {
                output_values[lfe_ch] *= 0.2;
            }

            // Feed the (scaled) channel inputs into the pre-delay line.
            let mut target_pre_delay_value = 0.0f32;
            for channel in 0..self.channel_count {
                let scaled = finite_or(inputs[channel][sample_index] * INTERNAL_SCALE, 0.0);
                channel_input[channel] = scaled;
                target_pre_delay_value = madd(scaled, self.reverb_gain, target_pre_delay_value);
            }
            self.state.pre_delay_line.update(target_pre_delay_value);

            let late_value = self
                .state
                .pre_delay_line
                .tap(self.state.pre_delay_line_delay_time)
                * self.late_gain;

            // FDN feedback read with the high-frequency-decay one-pole.
            let mut feedback_output = [0.0f32; FDN_LINE_COUNT];
            for (i, fb) in feedback_output.iter_mut().enumerate() {
                let direct = self.state.fdn_delay_lines[i].read();
                let previous = self.state.previous_feedback_output[i];
                *fb = flush_state(madd(
                    direct,
                    self.state.high_frequency_decay_direct_gain[i],
                    previous * self.state.high_frequency_decay_previous_gain[i],
                ));
                self.state.previous_feedback_output[i] = *fb;
            }

            // The fixed FDN feedback (mixing) matrix.
            let feedback_values = [
                feedback_output[2] + feedback_output[1],
                -feedback_output[0] - feedback_output[3],
                feedback_output[0] - feedback_output[3],
                feedback_output[1] - feedback_output[2],
            ];

            // Decay all-pass + write the FDN lines.
            for i in 0..FDN_LINE_COUNT {
                feedback_output[i] =
                    self.state.decay_delays[i].update(feedback_values[i] + late_value);
                self.state.fdn_delay_lines[i].update(feedback_output[i]);
            }

            // Route FDN outputs to the output channels.
            for (&feedback_index, &output_index) in
                routing.feedback_sources.iter().zip(routing.output_channels)
            {
                if feedback_index >= 0 {
                    let idx = usize::try_from(feedback_index).unwrap_or(0);
                    output_values[output_index] += feedback_output[idx];
                }
            }

            if is_surround {
                let front_center = (feedback_output[2] - feedback_output[3]) * 0.5;
                output_values[fc_ch] += self.state.front_center_delay_line.update(front_center);
            }

            // Mix wet (out gain) and dry (dry gain) back down to the output.
            for channel in 0..self.channel_count {
                let wet = madd(
                    output_values[channel],
                    self.out_gain,
                    channel_input[channel] * self.dry_gain,
                );
                outputs[channel][sample_index] = finite_or(wet / INTERNAL_SCALE, 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DecayDelay, DelayLine, EARLY_GAIN_BASE, HIGH_FREQUENCY_DECAY_GAIN_SCALE, ReverbEarlyMode,
        ReverbEffect, ReverbLateMode, ReverbParameter, ReverbState,
    };

    fn rms(samples: &[f32]) -> f32 {
        let sum: f32 = samples.iter().map(|&s| s * s).sum();
        (sum / num_traits::cast::<usize, f32>(samples.len().max(1)).unwrap_or(1.0)).sqrt()
    }

    #[test]
    fn reverb_of_silence_is_silence() {
        // Default parameter is stereo.
        let mut effect = ReverbEffect::new(&ReverbParameter::default(), false);
        let input = vec![0.0f32; 256];
        let inputs: [&[f32]; 2] = [&input, &input];
        let mut out0 = vec![0.0f32; 256];
        let mut out1 = vec![0.0f32; 256];
        let mut outputs: [&mut [f32]; 2] = [&mut out0, &mut out1];
        effect.process(&inputs, &mut outputs);
        assert!(out0.iter().all(|&s| s == 0.0));
        assert!(out1.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn dry_passthrough_when_wet_disabled() {
        // reverb_gain = 0 (no wet send) + out_gain = 0 (no wet out) + dry = 1
        // makes the output exactly the dry input.
        let param = ReverbParameter {
            channel_count: 1,
            reverb_gain: 0.0,
            out_gain: 0.0,
            dry_gain: 1.0,
            ..ReverbParameter::default()
        };
        let mut effect = ReverbEffect::new(&param, false);
        let input = vec![0.1, -0.2, 0.3, -0.4, 0.5, 0.0, 0.25, -0.75];
        let mut out = vec![0.0f32; input.len()];
        {
            let inputs: [&[f32]; 1] = [&input];
            let mut outputs: [&mut [f32]; 1] = [&mut out];
            effect.process(&inputs, &mut outputs);
        }
        for (o, i) in out.iter().zip(&input) {
            assert!((o - i).abs() < 1e-4, "{o} != {i}");
        }
    }

    #[test]
    fn mono_impulse_produces_a_bounded_decaying_tail() {
        let param = ReverbParameter {
            channel_count: 1,
            reverb_gain: 1.0,
            out_gain: 1.0,
            dry_gain: 0.0, // wet only -- observe the reverb tail
            decay_time: 1.0,
            ..ReverbParameter::default()
        };
        let mut effect = ReverbEffect::new(&param, false);

        // Frame 1: a single impulse, then silence.
        let mut impulse = vec![0.0f32; 4800];
        impulse[0] = 1.0;
        let mut tail1 = vec![0.0f32; 4800];
        {
            let inputs: [&[f32]; 1] = [&impulse];
            let mut outputs: [&mut [f32]; 1] = [&mut tail1];
            effect.process(&inputs, &mut outputs);
        }
        // A reverb tail is produced and every sample is finite and bounded.
        assert!(tail1.iter().any(|&s| s.abs() > 1e-6), "tail present");
        assert!(
            tail1.iter().all(|&s| s.is_finite() && s.abs() < 10.0),
            "bounded"
        );

        // Frame 2: pure silence -- the tail must keep decaying (stable FDN).
        let silence = vec![0.0f32; 4800];
        let mut tail2 = vec![0.0f32; 4800];
        {
            let inputs: [&[f32]; 1] = [&silence];
            let mut outputs: [&mut [f32]; 1] = [&mut tail2];
            effect.process(&inputs, &mut outputs);
        }
        let first_half = rms(&tail2[..2400]);
        let second_half = rms(&tail2[2400..]);
        assert!(
            second_half < first_half,
            "tail decays: {second_half} !< {first_half}"
        );
    }

    #[test]
    fn runs_for_every_channel_count_without_blowing_up() {
        for &channels in &[1usize, 2, 4, 6] {
            let param = ReverbParameter {
                channel_count: channels,
                reverb_gain: 1.0,
                out_gain: 1.0,
                dry_gain: 0.5,
                ..ReverbParameter::default()
            };
            let mut effect = ReverbEffect::new(&param, false);
            // One impulse per channel.
            let mut ins: Vec<Vec<f32>> = (0..channels).map(|_| vec![0.0f32; 512]).collect();
            for buf in &mut ins {
                buf[0] = 1.0;
            }
            let mut outs: Vec<Vec<f32>> = (0..channels).map(|_| vec![0.0f32; 512]).collect();
            {
                let inputs: Vec<&[f32]> = ins.iter().map(Vec::as_slice).collect();
                let mut outputs: Vec<&mut [f32]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
                effect.process(&inputs, &mut outputs);
            }
            for buf in &outs {
                assert!(buf.iter().all(|&s| s.is_finite() && s.abs() < 10.0));
                assert!(
                    buf.iter().any(|&s| s.abs() > 1e-6),
                    "{channels}ch produced output"
                );
            }
        }
    }

    #[test]
    fn constructs_for_every_channel_count_and_mode() {
        for &channels in &[1usize, 2, 4, 6] {
            for early in [
                ReverbEarlyMode::Room,
                ReverbEarlyMode::Chamber,
                ReverbEarlyMode::Hall,
                ReverbEarlyMode::Cathedral,
                ReverbEarlyMode::Disabled,
            ] {
                for late in [
                    ReverbLateMode::Room,
                    ReverbLateMode::Hall,
                    ReverbLateMode::Plate,
                    ReverbLateMode::Cathedral,
                    ReverbLateMode::NoDelay,
                ] {
                    let param = ReverbParameter {
                        channel_count: channels,
                        early_mode: early,
                        late_mode: late,
                        ..ReverbParameter::default()
                    };
                    // Both pre-delay sizings must build without panicking.
                    let _ = ReverbState::new(&param, false);
                    let _ = ReverbState::new(&param, true);
                }
            }
        }
    }

    #[test]
    fn early_delay_sample_counts_match_the_table() {
        let param = ReverbParameter {
            sample_rate_khz: 48,
            early_mode: ReverbEarlyMode::Room,
            pre_delay_time_ms: 0.0,
            ..ReverbParameter::default()
        };
        let state = ReverbState::new(&param, false);
        // tap 0 = 0 ms -> 0 samples + 1; tap 1 = 3.5 ms -> round(48*3.5)=168, +1.
        assert_eq!(state.early_delay_times()[0], 1);
        assert_eq!(state.early_delay_times()[1], 169);
        // pre-delay for Room (12.5 ms) -> round(48*12.5) = 600 samples.
        assert_eq!(state.pre_delay_line_delay_time(), 600);
    }

    #[test]
    fn early_gains_scale_by_the_table_with_stereo_halving() {
        let param = ReverbParameter {
            channel_count: 2,
            early_mode: ReverbEarlyMode::Room,
            early_gain: 1.0,
            ..ReverbParameter::default()
        };
        let state = ReverbState::new(&param, false);
        let base = EARLY_GAIN_BASE[ReverbEarlyMode::Room.index()];
        for (i, &gain) in state.early_gains().iter().enumerate() {
            // Stereo halves taps 4 and 5.
            let expected = if i == 4 || i == 5 {
                base[i] * 0.5
            } else {
                base[i]
            };
            assert!((gain - expected).abs() < 1e-6, "tap {i}");
        }
    }

    #[test]
    fn disabled_early_mode_zeroes_every_early_gain() {
        // The correctness fix over upstream: selecting Disabled must produce no
        // early reflections (upstream's [i] indexing would leave Room gains in).
        let param = ReverbParameter {
            early_mode: ReverbEarlyMode::Disabled,
            early_gain: 1.0,
            ..ReverbParameter::default()
        };
        let state = ReverbState::new(&param, false);
        assert!(state.early_gains().iter().all(|&g| g == 0.0));
    }

    #[test]
    fn high_frequency_decay_disabled_has_zero_previous_gain() {
        // ratio >= 0.995 disables the HF decay filter: previous gain 0, direct
        // gain = pow10(negative)*1*0.7071 which is in (0, 0.7071].
        let param = ReverbParameter {
            high_frequency_decay_ratio: 1.0,
            decay_time: 2.0,
            ..ReverbParameter::default()
        };
        let state = ReverbState::new(&param, false);
        for (i, &direct) in state.high_frequency_decay_direct_gains().iter().enumerate() {
            assert!((state.high_frequency_decay_previous_gains()[i] - 0.0).abs() < 1e-9);
            assert!(
                direct > 0.0 && direct <= HIGH_FREQUENCY_DECAY_GAIN_SCALE + 1e-6,
                "direct gain {direct} out of (0, 0.7071]"
            );
        }
    }

    #[test]
    fn high_frequency_decay_enabled_produces_a_previous_gain() {
        // ratio < 0.995 engages the one-pole HF decay: a non-zero previous gain.
        let param = ReverbParameter {
            high_frequency_decay_ratio: 0.5,
            decay_time: 2.0,
            ..ReverbParameter::default()
        };
        let state = ReverbState::new(&param, false);
        assert!(
            state
                .high_frequency_decay_previous_gains()
                .iter()
                .any(|&g| g != 0.0)
        );
    }

    /// Runs one block with every channel set to `input`.
    fn run(effect: &mut ReverbEffect, input: &[f32]) -> Vec<Vec<f32>> {
        let channels = effect.channel_count();
        let mut outs = vec![vec![0.0f32; input.len()]; channels];
        let mut outputs: Vec<&mut [f32]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        effect.process(&vec![input; channels], &mut outputs);
        outs
    }

    /// Every sample of feedback memory in the network.
    fn feedback_memory(state: &ReverbState) -> impl Iterator<Item = f32> + '_ {
        let decay_lines = state.decay_delays.iter().map(DecayDelay::line);
        state
            .fdn_delay_lines
            .iter()
            .chain(decay_lines)
            .chain([&state.pre_delay_line, &state.front_center_delay_line])
            .flat_map(DelayLine::samples)
            .chain(&state.previous_feedback_output)
            .copied()
    }

    /// A short plate with the high-frequency decay filter engaged.
    fn plate(channel_count: usize) -> ReverbEffect {
        let param = ReverbParameter {
            channel_count,
            late_mode: ReverbLateMode::Plate,
            high_frequency_decay_ratio: 0.5,
            decay_time: 0.1,
            ..ReverbParameter::default()
        };
        ReverbEffect::new(&param, false)
    }

    #[test]
    fn a_non_finite_sample_is_dropped_without_poisoning_the_network() {
        for channels in [1, 2, 4, 6] {
            for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
                // The reference hears silence in place of the bad sample.
                let mut silenced = [100.0f32; 960];
                silenced[20] = 0.0;
                let mut poisoned = silenced;
                poisoned[20] = poison;

                let (mut reference, mut effect) = (plate(channels), plate(channels));
                assert_eq!(run(&mut effect, &poisoned), run(&mut reference, &silenced));
                let clean = [50.0f32; 960];
                assert_eq!(run(&mut effect, &clean), run(&mut reference, &clean));
                assert!(feedback_memory(&effect.state).all(f32::is_finite));
            }
        }
    }

    #[test]
    fn poisoned_filter_memory_and_gains_recover_on_the_next_frame() {
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut effect = plate(2);
            effect.state.previous_feedback_output = [poison; 4];
            let out = run(&mut effect, &[100.0; 240]);
            assert!(out.iter().flatten().all(|s| s.is_finite()));
            assert!(feedback_memory(&effect.state).all(f32::is_finite));

            effect.update_parameter(&ReverbParameter {
                early_gain: poison,
                late_gain: poison,
                reverb_gain: poison,
                out_gain: poison,
                dry_gain: poison,
                ..ReverbParameter::default()
            });
            let out = run(&mut effect, &[100.0; 240]);
            assert!(out.iter().flatten().all(|s| s.is_finite()));
            assert!(feedback_memory(&effect.state).all(f32::is_finite));

            effect.update_parameter(&ReverbParameter::default());
            let out = run(&mut effect, &[100.0; 240]);
            assert!(out.iter().flatten().all(|s| s.is_finite() && *s != 0.0));
        }
    }

    #[test]
    fn decaying_tails_never_leave_subnormals() {
        for channels in [1, 2, 4, 6] {
            let mut effect = plate(channels);
            run(&mut effect, &[32_767.0; 480]);
            let mut last = Vec::new();
            for _ in 0..200 {
                last = run(&mut effect, &[0.0; 480]);
                assert!(!feedback_memory(&effect.state).any(f32::is_subnormal));
            }
            // The tail reaches true silence instead of a subnormal limit cycle.
            assert!(last.iter().flatten().all(|&s| s == 0.0));

            run(&mut effect, &[f32::MIN_POSITIVE * 0.5; 480]);
            assert!(feedback_memory(&effect.state).all(|s| s == 0.0));
        }
    }

    #[test]
    fn extreme_parameters_are_bounded() {
        let rates = [0, 48, 262_143, u32::MAX];
        let values = [
            2_147_483_647.0,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -1.0,
        ];
        for (rate, value) in rates
            .into_iter()
            .flat_map(|rate| values.map(|value| (rate, value)))
        {
            let param = ReverbParameter {
                sample_rate_khz: rate,
                pre_delay_time_ms: value,
                decay_time: value,
                high_frequency_decay_ratio: value,
                coloration: value,
                ..ReverbParameter::default()
            };
            let mut effect = ReverbEffect::new(&param, true);
            // The longest line is the 350 ms pre-delay, at no more than 96 kHz.
            assert!(effect.state.pre_delay_line.sample_count_max() <= 350 * 96);
            let out = run(&mut effect, &[100.0; 64]);
            assert!(out.iter().flatten().all(|s| s.is_finite()), "{value}");
        }
    }
}
