// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Audio backends and the machinery they share. Mirrors C#
//! `Ryujinx.Audio.Backends`.
//!
//! [`dummy`] is always available; `cpal` and `sdl3` are real host-output
//! backends behind the `backend-cpal` / `backend-sdl3` features.

pub mod dummy;
mod ring_buffer;
pub mod sample;
pub mod time_stretcher;

#[cfg(feature = "backend-cpal")]
pub mod cpal;

#[cfg(feature = "backend-sdl3")]
pub mod sdl3;

pub use dummy::DummyHardwareDeviceDriver;
pub use ring_buffer::DynamicRingBuffer;
pub use time_stretcher::AdaptiveTimeStretcher;
