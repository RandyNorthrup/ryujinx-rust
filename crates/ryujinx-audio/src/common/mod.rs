// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Common audio types shared across the renderer, backends, and services.
//! Mirrors C# `Ryujinx.Audio.Common`.

mod audio_buffer;
mod device_state;
mod sample_format;

pub use audio_buffer::AudioBuffer;
pub use device_state::AudioDeviceState;
pub use sample_format::SampleFormat;
