// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Pure DSP primitives used by the audio renderer.
//!
//! Sample-format conversion (`sample`), GC-ADPCM decoding (`adpcm`), the
//! biquad filter (`biquad`), and the fixed-ratio polyphase `upsampler`.
//! Mirrors the helpers in C# `Renderer/Dsp`. All are pure functions over sample
//! buffers -- no I/O, no command list -- so they are exhaustively unit-testable.

mod adpcm;
mod biquad;
mod ema;
pub(crate) mod math;
mod resampler;
mod sample;
mod upsampler;

pub use adpcm::{
    AdpcmLoopContext, AdpcmState, adpcm_data_size, adpcm_max_samples, decode_adpcm,
    decode_adpcm_slice, nibbles_from_sample_count,
};
pub use biquad::{BiquadFilter, BiquadState};
pub use ema::ExponentialMovingAverage;
pub use resampler::{
    ResamplePlan, advance_resampler, prepare_polyphase_tables, resample_default_quality,
    resample_high_quality, resample_low_quality, resample_low_quality_with_offset,
    resample_polyphase, resample_polyphase_with_offset,
};
pub use sample::{
    decode_pcm16, f32_to_pcm16, pcm16_to_f32, samples_to_f32, samples_to_pcm16, saturate_to_i16,
};
pub use upsampler::{UnsupportedInputSampleCount, UpsamplerBufferState, upsample};
