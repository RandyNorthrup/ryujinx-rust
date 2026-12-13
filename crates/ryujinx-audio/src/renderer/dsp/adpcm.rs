//! GC-ADPCM decoding. Mirrors C# `Renderer/Dsp/AdpcmHelper`.
//!
//! GC-ADPCM packs audio in 8-byte frames: a 1-byte header (low nibble = scale
//! shift, high nibble = coefficient-pair index) followed by 7 bytes holding 14
//! 4-bit samples. Each sample is reconstructed from a 2-tap predictor over the
//! previous two output samples, scaled by the frame scale, in Q11 fixed point.

/// Samples encoded per 8-byte frame.
const SAMPLES_PER_FRAME: usize = 14;
/// Bytes per encoded frame (1 header + 7 data).
const BYTES_PER_FRAME: usize = 8;
/// Nibbles per frame (header occupies 2 nibbles).
const NIBBLES_PER_FRAME: usize = SAMPLES_PER_FRAME + 2;
/// Fixed-point precision of the predictor arithmetic (Q11).
const FIXED_POINT_PRECISION: u32 = 11;
/// `ToFixed(1.0, 11)` == `1 << 11`.
/// `1.0` in Q11 fixed point, as a 32-bit `int` (the C# `ToFixed(1.0, 11)`).
const ONE_Q11_I32: i32 = 1 << FIXED_POINT_PRECISION;

/// The running GC-ADPCM predictor state (the previous two output samples).
/// Mirrors the history fields of C# `AdpcmLoopContext`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdpcmState {
    /// Most recent decoded sample (`y[n-1]`).
    pub history0: i16,
    /// Second most recent decoded sample (`y[n-2]`).
    pub history1: i16,
}

impl AdpcmState {
    /// Resets the predictor history to silence.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Rounds a Q`q` fixed-point `value` up to the nearest integer. Mirrors C#
/// `FixedPointHelper.RoundUpAndToInt`.
const fn round_up_and_to_int(value: i64, q: u32) -> i64 {
    let half = 1i64 << (q - 1);
    (value + half) >> q
}

/// The number of bytes an ADPCM stream of `sample_count` samples occupies.
/// Mirrors C# `AdpcmHelper.GetAdpcmDataSize`.
#[must_use]
pub const fn adpcm_data_size(sample_count: usize) -> usize {
    let frames = sample_count / SAMPLES_PER_FRAME;
    let remainder = sample_count % SAMPLES_PER_FRAME;
    let extra = if remainder == 0 {
        0
    } else {
        remainder / 2 + 1 + (sample_count % 2)
    };
    BYTES_PER_FRAME * frames + extra
}

/// The number of nibbles `sample_count` samples occupy (including frame
/// headers). Mirrors C# `AdpcmHelper.GetNibblesFromSampleCount`.
#[must_use]
pub const fn nibbles_from_sample_count(sample_count: usize) -> usize {
    let header = if sample_count % SAMPLES_PER_FRAME != 0 {
        2
    } else {
        0
    };
    sample_count % SAMPLES_PER_FRAME
        + NIBBLES_PER_FRAME * (sample_count / SAMPLES_PER_FRAME)
        + header
}

/// Decodes a GC-ADPCM byte stream into `i16` samples.
///
/// Uses `coefficients` (the 8 predictor pairs from the voice/wave-buffer info)
/// and the running `state`, which is updated so successive calls continue
/// seamlessly. Mirrors the core of C# `AdpcmHelper.Decode` (whole-buffer form;
/// the voice-streaming sample-offset/loop bookkeeping is the data-source layer).
#[must_use]
pub fn decode_adpcm(input: &[u8], coefficients: &[i16], state: &mut AdpcmState) -> Vec<i16> {
    let mut output = Vec::with_capacity(input.len() / BYTES_PER_FRAME * SAMPLES_PER_FRAME);

    for frame in input.chunks(BYTES_PER_FRAME) {
        let Some((&header, data)) = frame.split_first() else {
            break;
        };
        let scale = u32::from(header & 0xF);
        let pair = usize::from((header >> 4) & 0xF);
        let coef = [
            i32::from(coefficients.get(pair * 2).copied().unwrap_or(0)),
            i32::from(coefficients.get(pair * 2 + 1).copied().unwrap_or(0)),
        ];
        // `scaleFixedPoint = ToFixed(1.0, 11) << scale`, computed as a 32-bit `int`
        // in the C#; `scale` is a masked 4-bit value (<= 15), so the shift never
        // exceeds 2^26.
        let scale_fixed = ONE_Q11_I32 << scale;

        let sample_count = (data.len() * 2).min(SAMPLES_PER_FRAME);
        for i in 0..sample_count {
            let byte = i32::from(data[i / 2]);
            // Sign-extend the high (even) or low (odd) 4-bit nibble.
            let nibble = if i % 2 == 0 {
                (byte << 24) >> 28
            } else {
                (byte << 28) >> 28
            };

            // The predictor accumulator is 32-bit with two's-complement wraparound,
            // matching the C# `int` arithmetic (the predictor sum and the
            // `nibble*scale + prediction` overflow silently before the Q11 shift).
            // Real Q11 coefficients never reach the wrap, but bit-exact reproduction
            // of corrupt/hostile coefficient data requires it. The `coef * history`
            // products are i16*i16 and cannot overflow i32.
            let prediction = (coef[0] * i32::from(state.history0))
                .wrapping_add(coef[1] * i32::from(state.history1));
            let acc = nibble.wrapping_mul(scale_fixed).wrapping_add(prediction);
            let sample = round_up_and_to_int(i64::from(acc), FIXED_POINT_PRECISION);
            let saturated =
                i16::try_from(sample.clamp(i64::from(i16::MIN), i64::from(i16::MAX))).unwrap_or(0);

            state.history1 = state.history0;
            state.history0 = saturated;
            output.push(saturated);
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::{AdpcmState, adpcm_data_size, decode_adpcm, nibbles_from_sample_count};

    #[test]
    fn predictor_accumulator_wraps_at_32_bits_like_the_reference() {
        // The C# predictor accumulator is 32-bit `int` and overflows silently
        // before the Q11 shift. With pathological coefficients (only reachable via
        // corrupt coefficient data) the accumulator wraps to the opposite rail.
        // Frame header 0x0C: scale = 12, coefficient pair 0. One data byte 0x10:
        // its high nibble is 1. With coef pair 0 = (32767, 32767) and a saturated
        // history of (32767, 32767):
        //   prediction = 32767*32767 + 32767*32767 = 2_147_352_578
        //   acc        = 1*(2048<<12) + prediction = 2_155_741_186 -> wraps i32 ->
        //                -2_139_226_110
        //   (acc + 1024) >> 11 = -1_044_544 -> saturate -> -32768
        // A non-wrapping i64 accumulator would instead clamp to +32767.
        let coefficients = [32767i16, 32767];
        let mut state = AdpcmState {
            history0: 32767,
            history1: 32767,
        };
        let out = decode_adpcm(&[0x0C, 0x10], &coefficients, &mut state);
        assert_eq!(
            out[0], -32768,
            "the 32-bit predictor wrap rails to the negative extreme"
        );
    }

    #[test]
    fn data_size_and_nibbles_match_reference() {
        // 14 samples = exactly one 8-byte frame.
        assert_eq!(adpcm_data_size(14), 8);
        assert_eq!(adpcm_data_size(28), 16);
        // A partial trailing frame adds a header nibble + data.
        assert_eq!(adpcm_data_size(15), 8 + 2);
        assert_eq!(nibbles_from_sample_count(14), 16);
        assert_eq!(nibbles_from_sample_count(0), 0);
    }

    #[test]
    fn zero_coefficients_scale_the_raw_nibbles() {
        // With both predictor coefficients zero, each output sample is just the
        // signed nibble scaled by 2^scale, Q11-rounded -> nibble << scale.
        // Header: scale = 3 (low nibble), coefficient index 0 (high nibble).
        let mut input = vec![0x03u8];
        // 7 data bytes: high nibble then low nibble per byte.
        // byte 0x12 -> nibbles 1, 2 ; byte 0xF0 -> nibbles -1, 0 ; rest zero.
        input.extend_from_slice(&[0x12, 0xF0, 0x00, 0x00, 0x00, 0x00, 0x00]);
        let coefficients = [0i16; 16];
        let mut state = AdpcmState::default();
        let out = decode_adpcm(&input, &coefficients, &mut state);

        assert_eq!(out.len(), 14);
        // nibble << scale, with Q11 round-up of (nibble<<11)<<3 >> 11 == nibble<<3.
        assert_eq!(out[0], 1 << 3); // nibble 1
        assert_eq!(out[1], 2 << 3); // nibble 2
        assert_eq!(out[2], -(1 << 3)); // nibble -1 (0xF)
        assert_eq!(out[3], 0); // nibble 0
        assert!(out[4..].iter().all(|&s| s == 0));
    }

    #[test]
    fn predictor_uses_history_and_state_carries_across_calls() {
        // coefficient pair 0 = (2048, 0) == Q11 1.0 on history0: each sample adds
        // the previous output (a leaky integrator of the nibble deltas).
        let coefficients = {
            let mut c = [0i16; 16];
            c[0] = 2048; // coefficient0 = 1.0 in Q11
            c
        };
        // scale 0, coefficient index 0; nibbles all 1 for the first 2 samples.
        let input = [0x00u8, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let mut state = AdpcmState::default();
        let out = decode_adpcm(&input, &coefficients, &mut state);

        // sample0 = round(1*1 + 1.0*0) = 1; sample1 = round(1 + 1.0*1) = 2.
        assert_eq!(out[0], 1);
        assert_eq!(out[1], 2);
        // The running history persists in the state for the next call.
        assert_eq!(state.history0, out[13]);
    }

    #[test]
    fn empty_input_decodes_to_nothing() {
        let mut state = AdpcmState::default();
        assert!(decode_adpcm(&[], &[0; 16], &mut state).is_empty());
    }
}
