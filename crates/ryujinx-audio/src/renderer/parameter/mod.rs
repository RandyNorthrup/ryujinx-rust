// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The audio-renderer wire parameters: the packed, little-endian structs the
//! guest exchanges with the renderer. Port of C# `Renderer/Parameter`.
//!
//! This currently holds the entry-point [`AudioRendererConfiguration`] (used by
//! `OpenAudioRenderer`/`GetWorkBufferSize`) and the [`UpdateDataHeader`] of the
//! per-frame `RequestUpdate` blob; the per-update voice/mix/effect parameter
//! structs are follow-ups.

pub mod biquad_filter;
pub mod config;
pub mod effect;
pub mod effect_data;
pub mod memory_pool;
pub mod mix;
pub mod sink;
pub mod splitter;
pub mod update;
pub mod voice;
pub mod voice_channel_resource;

pub use biquad_filter::{BiquadFilterParameter1, BiquadFilterParameter2};
pub use config::{AudioRendererConfiguration, ExecutionMode, RenderingDevice};
pub use effect::{EffectInParameter, EffectOutStatus, EffectState, EffectType};
pub use effect_data::{
    compressor_parameters, delay_parameters, limiter_parameters, reverb_parameter,
};
pub use memory_pool::{MemoryPoolInParameter, MemoryPoolOutStatus, MemoryPoolUserState};
pub use mix::MixParameter;
pub use sink::{SinkInParameter, SinkType};
pub use splitter::{SplitterInParameter, SplitterInParameterHeader};
pub use update::UpdateDataHeader;
pub use voice::{
    PlayState, SampleFormat, SampleRateConversionQuality, VoiceInParameter, VoiceOutStatus,
    WaveBufferInternal,
};
pub use voice_channel_resource::VoiceChannelResourceInParameter;

/// Reads a little-endian `u32` at `offset`, or `None` if out of bounds. Shared
/// by the packed wire-parameter parsers.
fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

/// Reads a little-endian `i32` at `offset`, or `None` if out of bounds.
fn read_i32(bytes: &[u8], offset: usize) -> Option<i32> {
    Some(i32::from_le_bytes(
        bytes.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

/// Reads a little-endian `u64` at `offset`, or `None` if out of bounds.
fn read_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(offset..offset + 8)?.try_into().ok()?,
    ))
}

/// Reads a little-endian `i16` at `offset`, or `None` if out of bounds.
fn read_i16(bytes: &[u8], offset: usize) -> Option<i16> {
    Some(i16::from_le_bytes(
        bytes.get(offset..offset + 2)?.try_into().ok()?,
    ))
}

/// Reads a little-endian `u16` at `offset`, or `None` if out of bounds.
fn read_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes.get(offset..offset + 2)?.try_into().ok()?,
    ))
}

/// Reads a little-endian `f32` at `offset`, or `None` if out of bounds.
fn read_f32(bytes: &[u8], offset: usize) -> Option<f32> {
    Some(f32::from_le_bytes(
        bytes.get(offset..offset + 4)?.try_into().ok()?,
    ))
}
