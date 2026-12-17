// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Audio core for the Ryujinx emulator (Phase 11, port of `Ryujinx.Audio`).
//!
//! This crate provides the host-independent audio plumbing the Switch audio
//! services sit on:
//! - [`common`] -- sample formats, audio buffers, device state.
//! - [`integration`] -- the hardware-device driver/session abstraction the
//!   output/input managers and audio renderer drive.
//! - [`backends`] -- the shared backend machinery (the growable ring buffer,
//!   sample conversion) plus concrete drivers (the always-available
//!   [`backends::dummy`] driver; the real [`backends::cpal`] output backend
//!   behind the `backend-cpal` feature).
//!
//! Mirrors the C# `Ryujinx.Audio` project layout (`Common`, `Integration`,
//! `Backends`), adapted to Rust traits.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// Note: unsafe_code is allowed in this crate for FFI / low-level ops.
// Individual modules should use #![deny(unsafe_code)] where possible.

pub mod backends;
#[cfg(feature = "codec-opus")]
pub mod codec;
pub mod common;
pub mod input;
pub mod integration;
pub mod output;
pub mod renderer;
pub mod session;

pub use common::{AudioBuffer, AudioDeviceState, SampleFormat};
pub use input::{AudioInputManager, AudioInputSystem};
pub use integration::{Direction, HardwareDeviceDriver, HardwareDeviceSession};
pub use output::{AudioOutputManager, AudioOutputSystem};
pub use session::{AudioSessionResult, SignalCounter};

/// Constants used across the audio system. Mirrors C# `Ryujinx.Audio.Constants`.
pub mod constants {
    /// The default device output name.
    pub const DEFAULT_DEVICE_OUTPUT_NAME: &str = "DeviceOut";
    /// The default device input name.
    pub const DEFAULT_DEVICE_INPUT_NAME: &str = "BuiltInHeadset";
    /// The maximum number of channels supported (6 for 5.1 surround).
    pub const CHANNEL_COUNT_MAX: u32 = 6;
    /// The target (native) sample rate of the Switch audio system, in Hz.
    pub const TARGET_SAMPLE_RATE: u32 = 48000;
    /// The number of samples processed per audio-renderer update, per channel.
    pub const TARGET_SAMPLE_COUNT: u32 = 240;
    /// The maximum count of wave buffers per voice.
    pub const VOICE_WAVE_BUFFER_COUNT: usize = 4;
}
