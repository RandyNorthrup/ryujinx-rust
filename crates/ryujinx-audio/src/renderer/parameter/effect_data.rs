// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Parsers for the effect type-specific data carried in an effect parameter.
//!
//! Each effect type stores its own parameter struct in
//! [`EffectInParameter::specific_data`](super::EffectInParameter) (C#
//! `Renderer/Parameter/Effect`); these convert the fixed-point wire form to the
//! renderer's float effect parameters.

use crate::renderer::effect::{
    CompressorParameters, DelayParameters, LimiterParameters, ReverbEarlyMode, ReverbLateMode,
    ReverbParameter,
};

/// Fixed-point precision (Q14) of the effect gain fields.
const EFFECT_PARAMETER_Q_BITS: u32 = 14;
/// Q14 divisor as `f32`.
const Q14_DIVISOR: f32 = 16384.0;

const fn read_u16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

const fn read_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

const fn read_i32(data: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

/// Q14 fixed-point `u32` -> linear `f32` gain.
fn q14(value: u32) -> f32 {
    num_traits::cast::<u32, f32>(value).unwrap_or(0.0) / Q14_DIVISOR
}

/// Q14 fixed-point `i32` -> linear `f32` gain.
fn q14i(value: i32) -> f32 {
    num_traits::cast::<i32, f32>(value).unwrap_or(0.0) / Q14_DIVISOR
}

const fn read_f32(data: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

/// `u32` (raw, e.g. a millisecond count) -> `f32`.
fn raw_f32(value: u32) -> f32 {
    num_traits::cast::<u32, f32>(value).unwrap_or(0.0)
}

/// Parses the [`DelayParameters`] from a Delay effect's type-specific data
/// (C# `Renderer/Parameter/Effect/DelayParameter`). Returns `None` if the data
/// is too short.
///
/// The gains are Q14 fixed-point; the sample rate is a Q14 Hz value reduced to
/// kHz (`(rate >> 14) / 1000`), matching C# `DelayState.UpdateParameter`. The
/// `0.98`/`0.95` feedback/low-pass scalings are applied by the runtime
/// [`DelayEffect`](crate::renderer::effect::DelayEffect), so the raw gains are
/// passed through here.
#[must_use]
pub fn delay_parameters(data: &[u8]) -> Option<DelayParameters> {
    // Fields up to LowPassAmount end at offset 52.
    if data.len() < 52 {
        return None;
    }
    debug_assert_eq!(EFFECT_PARAMETER_Q_BITS, 14);
    Some(DelayParameters {
        channel_count: usize::from(read_u16(data, 14)),
        sample_rate_khz: (read_u32(data, 24) >> EFFECT_PARAMETER_Q_BITS) / 1000,
        delay_time_max_ms: raw_f32(read_u32(data, 16)),
        delay_time_ms: raw_f32(read_u32(data, 20)),
        in_gain: q14(read_u32(data, 28)),
        feedback_gain: q14(read_u32(data, 32)),
        out_gain: q14(read_u32(data, 36)),
        dry_gain: q14(read_u32(data, 40)),
        channel_spread: q14(read_u32(data, 44)),
        low_pass_amount: q14(read_u32(data, 48)),
    })
}

/// Parses the [`ReverbParameter`] from a Reverb effect's type-specific data
/// (C# `Renderer/Parameter/Effect/ReverbParameter`). Returns `None` if the data
/// is too short.
///
/// All gains/times are Q14; the sample rate is `SampleRate >> 14` kHz; the
/// early/late modes are `u32` enum values. Mirrors C#
/// `ReverbState.UpdateParameter`'s conversions.
#[must_use]
pub fn reverb_parameter(data: &[u8]) -> Option<ReverbParameter> {
    // Fields end at DryGain (offset 60..64).
    if data.len() < 64 {
        return None;
    }
    let early_mode = match read_u32(data, 20) {
        1 => ReverbEarlyMode::Chamber,
        2 => ReverbEarlyMode::Hall,
        3 => ReverbEarlyMode::Cathedral,
        4 => ReverbEarlyMode::Disabled,
        _ => ReverbEarlyMode::Room,
    };
    let late_mode = match read_u32(data, 32) {
        1 => ReverbLateMode::Hall,
        2 => ReverbLateMode::Plate,
        3 => ReverbLateMode::Cathedral,
        4 => ReverbLateMode::NoDelay,
        _ => ReverbLateMode::Room,
    };
    Some(ReverbParameter {
        channel_count: usize::from(read_u16(data, 14)),
        sample_rate_khz: read_u32(data, 16) >> EFFECT_PARAMETER_Q_BITS,
        early_mode,
        late_mode,
        early_gain: q14i(read_i32(data, 24)),
        pre_delay_time_ms: q14i(read_i32(data, 28)),
        late_gain: q14i(read_i32(data, 36)),
        decay_time: q14i(read_i32(data, 40)),
        high_frequency_decay_ratio: q14i(read_i32(data, 44)),
        coloration: q14i(read_i32(data, 48)),
        reverb_gain: q14i(read_i32(data, 52)),
        out_gain: q14i(read_i32(data, 56)),
        dry_gain: q14i(read_i32(data, 60)),
    })
}

/// Parses the [`LimiterParameters`] from a Limiter effect's type-specific data.
///
/// Mirrors C# `Renderer/Parameter/Effect/LimiterParameter`. The attack/release
/// coefficients are already-computed `f32` on the wire; the look-ahead delay is
/// `DelayBufferSampleCountMin`/`Max`. Returns `None` if too short.
#[must_use]
pub fn limiter_parameters(data: &[u8]) -> Option<LimiterParameters> {
    if data.len() < 64 {
        return None;
    }
    Some(LimiterParameters {
        channel_count: usize::from(read_u16(data, 14)),
        attack_coefficient: read_f32(data, 36),
        release_coefficient: read_f32(data, 40),
        threshold: read_f32(data, 44),
        input_gain: read_f32(data, 48),
        output_gain: read_f32(data, 52),
        delay_sample_count: usize::try_from(read_i32(data, 56)).unwrap_or(0),
        delay_sample_count_max: usize::try_from(read_i32(data, 60)).unwrap_or(0),
    })
}

/// Parses the [`CompressorParameters`] from a Compressor effect's type-specific
/// data.
///
/// Mirrors C# `Renderer/Parameter/Effect/CompressorParameter`. The
/// attack/release coefficients are already-computed `f32` on the wire. Returns
/// `None` if too short.
#[must_use]
pub fn compressor_parameters(data: &[u8]) -> Option<CompressorParameters> {
    if data.len() < 54 {
        return None;
    }
    Some(CompressorParameters {
        channel_count: usize::from(read_u16(data, 14)),
        threshold: read_f32(data, 20),
        ratio: read_f32(data, 24),
        input_gain: read_f32(data, 36),
        attack_coefficient: read_f32(data, 40),
        release_coefficient: read_f32(data, 44),
        output_gain: read_f32(data, 48),
        makeup_gain_enabled: data[53] != 0,
    })
}

#[cfg(test)]
mod tests {
    use super::{compressor_parameters, delay_parameters, limiter_parameters, reverb_parameter};
    use crate::renderer::effect::{ReverbEarlyMode, ReverbLateMode};

    #[test]
    fn delay_parameters_convert_q14_fields() {
        let mut data = [0u8; 160];
        data[14..16].copy_from_slice(&2u16.to_le_bytes()); // channel_count = 2
        data[16..20].copy_from_slice(&100u32.to_le_bytes()); // delay_time_max = 100 ms
        data[20..24].copy_from_slice(&50u32.to_le_bytes()); // delay_time = 50 ms
        data[24..28].copy_from_slice(&(48_000u32 << 14).to_le_bytes()); // sample rate (Q14 Hz)
        data[28..32].copy_from_slice(&16_384u32.to_le_bytes()); // in_gain = 1.0
        data[32..36].copy_from_slice(&8_192u32.to_le_bytes()); // feedback_gain = 0.5
        data[40..44].copy_from_slice(&16_384u32.to_le_bytes()); // dry_gain = 1.0

        let params = delay_parameters(&data).unwrap();
        assert_eq!(params.channel_count, 2);
        assert_eq!(params.sample_rate_khz, 48);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} != {b}");
        approx(params.delay_time_max_ms, 100.0);
        approx(params.delay_time_ms, 50.0);
        approx(params.in_gain, 1.0);
        approx(params.feedback_gain, 0.5);
        approx(params.dry_gain, 1.0);
    }

    #[test]
    fn reverb_parameters_convert_q14_and_modes() {
        let mut data = [0u8; 160];
        data[14..16].copy_from_slice(&2u16.to_le_bytes()); // channel_count = 2
        data[16..20].copy_from_slice(&(48u32 << 14).to_le_bytes()); // sample rate (kHz, Q14)
        data[20..24].copy_from_slice(&2u32.to_le_bytes()); // early mode = Hall
        data[24..28].copy_from_slice(&16_384i32.to_le_bytes()); // early_gain = 1.0
        data[32..36].copy_from_slice(&3u32.to_le_bytes()); // late mode = Cathedral
        data[40..44].copy_from_slice(&(16_384i32 * 2).to_le_bytes()); // decay_time = 2.0
        data[52..56].copy_from_slice(&16_384i32.to_le_bytes()); // reverb_gain = 1.0

        let params = reverb_parameter(&data).unwrap();
        assert_eq!(params.channel_count, 2);
        assert_eq!(params.sample_rate_khz, 48);
        assert_eq!(params.early_mode, ReverbEarlyMode::Hall);
        assert_eq!(params.late_mode, ReverbLateMode::Cathedral);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} != {b}");
        approx(params.early_gain, 1.0);
        approx(params.decay_time, 2.0);
        approx(params.reverb_gain, 1.0);
    }

    #[test]
    fn limiter_parameters_read_coefficients_and_delay() {
        let mut data = [0u8; 160];
        data[14..16].copy_from_slice(&2u16.to_le_bytes()); // channel_count = 2
        data[36..40].copy_from_slice(&0.25f32.to_le_bytes()); // attack_coefficient
        data[40..44].copy_from_slice(&0.5f32.to_le_bytes()); // release_coefficient
        data[44..48].copy_from_slice(&0.8f32.to_le_bytes()); // threshold
        data[48..52].copy_from_slice(&1.0f32.to_le_bytes()); // input_gain
        data[52..56].copy_from_slice(&1.0f32.to_le_bytes()); // output_gain
        data[56..60].copy_from_slice(&160i32.to_le_bytes()); // delay min
        data[60..64].copy_from_slice(&320i32.to_le_bytes()); // delay max

        let p = limiter_parameters(&data).unwrap();
        assert_eq!(p.channel_count, 2);
        assert_eq!(p.delay_sample_count, 160);
        assert_eq!(p.delay_sample_count_max, 320);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} != {b}");
        approx(p.attack_coefficient, 0.25);
        approx(p.release_coefficient, 0.5);
        approx(p.threshold, 0.8);
    }

    #[test]
    fn compressor_parameters_read_ratio_and_makeup() {
        let mut data = [0u8; 160];
        data[14..16].copy_from_slice(&2u16.to_le_bytes()); // channel_count = 2
        data[20..24].copy_from_slice(&0.5f32.to_le_bytes()); // threshold
        data[24..28].copy_from_slice(&4.0f32.to_le_bytes()); // ratio
        data[36..40].copy_from_slice(&1.0f32.to_le_bytes()); // input_gain
        data[40..44].copy_from_slice(&0.3f32.to_le_bytes()); // attack_coefficient
        data[44..48].copy_from_slice(&0.6f32.to_le_bytes()); // release_coefficient
        data[48..52].copy_from_slice(&1.0f32.to_le_bytes()); // output_gain
        data[53] = 1; // makeup_gain_enabled

        let p = compressor_parameters(&data).unwrap();
        assert_eq!(p.channel_count, 2);
        assert!(p.makeup_gain_enabled);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} != {b}");
        approx(p.threshold, 0.5);
        approx(p.ratio, 4.0);
        approx(p.attack_coefficient, 0.3);
    }

    #[test]
    fn rejects_short_data() {
        assert!(delay_parameters(&[0u8; 51]).is_none());
        assert!(reverb_parameter(&[0u8; 63]).is_none());
        assert!(limiter_parameters(&[0u8; 63]).is_none());
        assert!(compressor_parameters(&[0u8; 53]).is_none());
    }
}
