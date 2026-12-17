// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The hardware-device driver interface a backend implements. Mirrors C#
//! `IHardwareDeviceDriver`.

use std::sync::Arc;

use crate::common::SampleFormat;
use crate::integration::error::AudioError;
use crate::integration::event::ResetEvent;
use crate::integration::memory::AudioMemoryManager;
use crate::integration::session::HardwareDeviceSession;

/// The direction of an audio device session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Capture (microphone) -- `audin`.
    Input,
    /// Playback (speakers) -- `audout`/`audren`.
    Output,
}

/// A host audio backend: opens device sessions and reports its capabilities.
///
/// Mirrors C# `IHardwareDeviceDriver` (the `static IsSupported` member is a free
/// `is_supported()` associated function on each concrete backend instead).
pub trait HardwareDeviceDriver: Send + Sync {
    /// Opens a session in `direction` over guest memory `memory_manager` with the
    /// requested format/rate/channels (zero rate/channels fall back to the
    /// Switch defaults).
    ///
    /// # Errors
    ///
    /// Returns [`AudioError`] if the backend cannot satisfy the request or the
    /// host device cannot be opened.
    fn open_device_session(
        &self,
        direction: Direction,
        memory_manager: Arc<dyn AudioMemoryManager>,
        sample_format: SampleFormat,
        sample_rate: u32,
        channel_count: u32,
    ) -> Result<Arc<dyn HardwareDeviceSession>, AudioError>;

    /// The event signalled when the backend needs the renderer to provide more
    /// data (a queued buffer was consumed).
    fn update_required_event(&self) -> Arc<ResetEvent>;

    /// The event used to pause/resume the mixing loop.
    fn pause_event(&self) -> Arc<ResetEvent>;

    /// Whether the backend supports the given direction.
    fn supports_direction(&self, direction: Direction) -> bool;

    /// Whether the backend supports the given sample rate.
    fn supports_sample_rate(&self, sample_rate: u32) -> bool;

    /// Whether the backend supports the given sample format.
    fn supports_sample_format(&self, sample_format: SampleFormat) -> bool;

    /// Whether the backend supports the given channel count.
    fn supports_channel_count(&self, channel_count: u32) -> bool;

    /// The driver's master volume (`0.0`..=`1.0`+).
    fn volume(&self) -> f32;

    /// Sets the driver's master volume.
    fn set_volume(&self, volume: f32);
}
