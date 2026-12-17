// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sample-format conversion between the renderer's normalized `f32` mix buffers
//! and `i16` PCM voice/sink data. Mirrors C# `Renderer/Dsp/PcmHelper`.

/// Normalizes a 16-bit PCM `sample` to `f32` in `[-1, 1]`. Mirrors C#
/// `PcmHelper.ConvertSampleToPcmFloat`.
#[must_use]
pub fn pcm16_to_f32(sample: i16) -> f32 {
    f32::from(sample) / f32::from(i16::MAX)
}

/// Converts a normalized `f32` `sample` back to saturated 16-bit PCM. Mirrors C#
/// `PcmHelper.ConvertSampleToPcmInt16` (`Saturate(sample * short.MaxValue)`).
#[must_use]
pub fn f32_to_pcm16(sample: f32) -> i16 {
    saturate_to_i16(sample * f32::from(i16::MAX))
}

/// Saturating round-to-`i16` of a float sample. Mirrors C# `PcmHelper.Saturate`
/// (clamp to the `i16` range, then truncate toward zero).
///
/// This is the value-preserving sink conversion: the renderer's mix buffers hold
/// sample values directly as `f32` (not normalized), so the final
/// mix-buffer-to-`i16` step is just this saturation (no scaling).
#[must_use]
pub fn saturate_to_i16(value: f32) -> i16 {
    let clamped = value.clamp(f32::from(i16::MIN), f32::from(i16::MAX));
    // `clamped` is within the i16 range, so the narrowing cast is exact.
    num_traits::cast::<f32, i16>(clamped).unwrap_or(0)
}

/// Decodes interleaved little-endian PCM16 bytes to `i16` samples.
#[must_use]
pub fn decode_pcm16(input: &[u8]) -> Vec<i16> {
    input
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// Normalizes a slice of `i16` samples to `f32` in `[-1, 1]`.
#[must_use]
pub fn samples_to_f32(samples: &[i16]) -> Vec<f32> {
    samples.iter().copied().map(pcm16_to_f32).collect()
}

/// Converts a slice of normalized `f32` samples back to saturated `i16`.
#[must_use]
pub fn samples_to_pcm16(samples: &[f32]) -> Vec<i16> {
    samples.iter().copied().map(f32_to_pcm16).collect()
}

#[cfg(test)]
mod tests {
    use super::{decode_pcm16, f32_to_pcm16, pcm16_to_f32, samples_to_f32, samples_to_pcm16};

    #[test]
    fn pcm16_float_round_trip_is_near_identity() {
        for s in [-32767i16, -16384, -1, 0, 1, 16384, 32767] {
            let back = f32_to_pcm16(pcm16_to_f32(s));
            assert!((i32::from(back) - i32::from(s)).abs() <= 1, "{s} -> {back}");
        }
    }

    #[test]
    fn float_to_pcm16_saturates() {
        assert_eq!(f32_to_pcm16(2.0), i16::MAX);
        assert_eq!(f32_to_pcm16(-2.0), i16::MIN);
        assert_eq!(f32_to_pcm16(0.0), 0);
    }

    #[test]
    fn pcm16_decode_is_little_endian() {
        // 0x0100 = 256, 0xFFFF = -1.
        assert_eq!(decode_pcm16(&[0x00, 0x01, 0xFF, 0xFF]), vec![256, -1]);
    }

    #[test]
    fn bulk_conversions_round_trip() {
        let pcm = vec![0i16, 8192, -8192, 32767, -32767];
        let f = samples_to_f32(&pcm);
        let back = samples_to_pcm16(&f);
        for (a, b) in pcm.iter().zip(&back) {
            assert!((i32::from(*a) - i32::from(*b)).abs() <= 1);
        }
    }
}
