// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A single `audout` output system: configuration validation plus a locked
//! [`AudioDeviceSession`]. Mirrors C# `Ryujinx.Audio.Output.AudioOutputSystem`.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::common::{AudioDeviceState, SampleFormat};
use crate::constants::TARGET_SAMPLE_RATE;
use crate::integration::HardwareDeviceSession;

use crate::session::AudioDeviceSession;
use crate::session::AudioSessionResult;
use crate::session::ReleaseEvent;

/// The negotiated configuration reported back to the game when an output opens.
/// Mirrors C# `AudioOutputConfiguration`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioOutputConfiguration {
    /// The negotiated sample rate (always the target rate).
    pub sample_rate: u32,
    /// The negotiated channel count (2 or 6).
    pub channel_count: u32,
    /// The sample format.
    pub sample_format: SampleFormat,
    /// The initial device state.
    pub state: AudioDeviceState,
}

/// One opened audio output, owning a buffer-lifecycle session behind a lock.
pub struct AudioOutputSystem {
    session_id: usize,
    session: Mutex<AudioDeviceSession>,
    device_name: String,
    sample_rate: u32,
    channel_count: u32,
    sample_format: SampleFormat,
}

impl AudioOutputSystem {
    /// The default output device name. Mirrors C# `GetDeviceDefaultName`.
    #[must_use]
    pub const fn default_device_name() -> &'static str {
        crate::constants::DEFAULT_DEVICE_OUTPUT_NAME
    }

    /// Validates the requested configuration. Mirrors C# `IsConfigurationValid`.
    fn validate(
        device_name: &str,
        sample_rate: u32,
        channel_count: u32,
    ) -> Result<(), AudioSessionResult> {
        if !device_name.is_empty() && device_name != Self::default_device_name() {
            return Err(AudioSessionResult::DeviceNotFound);
        }
        if sample_rate != 0 && sample_rate != TARGET_SAMPLE_RATE {
            return Err(AudioSessionResult::UnsupportedSampleRate);
        }
        if !matches!(channel_count, 0 | 1 | 2 | 6) {
            return Err(AudioSessionResult::UnsupportedChannelConfiguration);
        }
        Ok(())
    }

    /// Opens an output system over `hardware`, validating the requested config.
    ///
    /// # Errors
    ///
    /// Returns an [`AudioSessionResult`] if the device name, sample rate, or channel
    /// configuration is unsupported.
    pub fn open(
        session_id: usize,
        hardware: Arc<dyn HardwareDeviceSession>,
        buffer_event: Arc<dyn ReleaseEvent>,
        device_name: &str,
        sample_format: SampleFormat,
        requested_sample_rate: u32,
        requested_channel_count: u32,
    ) -> Result<Self, AudioSessionResult> {
        Self::validate(device_name, requested_sample_rate, requested_channel_count)?;

        let resolved_name = if device_name.is_empty() {
            Self::default_device_name().to_owned()
        } else {
            device_name.to_owned()
        };
        let channel_count = if requested_channel_count == 6 { 6 } else { 2 };

        Ok(Self {
            session_id,
            session: Mutex::new(AudioDeviceSession::new(hardware, buffer_event)),
            device_name: resolved_name,
            sample_rate: TARGET_SAMPLE_RATE,
            channel_count,
            sample_format,
        })
    }

    /// This output's session id.
    #[must_use]
    pub const fn session_id(&self) -> usize {
        self.session_id
    }

    /// The resolved device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// The negotiated configuration.
    #[must_use]
    pub fn configuration(&self) -> AudioOutputConfiguration {
        AudioOutputConfiguration {
            sample_rate: self.sample_rate,
            channel_count: self.channel_count,
            sample_format: self.sample_format,
            state: self.state(),
        }
    }

    /// Appends a buffer referencing guest sample memory.
    ///
    /// # Errors
    ///
    /// Returns [`AudioSessionResult::BufferRingFull`] if the ring cannot accept it.
    pub fn append_buffer(
        &self,
        buffer_tag: u64,
        data_pointer: u64,
        data_size: u64,
    ) -> Result<(), AudioSessionResult> {
        let buffer = crate::common::AudioBuffer::new(buffer_tag, data_pointer, data_size);
        if self.session.lock().append_buffer(buffer) {
            Ok(())
        } else {
            Err(AudioSessionResult::BufferRingFull)
        }
    }

    /// Pops up to `max` released buffer tags for the game.
    pub fn released_buffer_tags(&self, max: usize) -> Vec<u64> {
        let mut session = self.session.lock();
        let mut tags = Vec::new();
        for _ in 0..max {
            match session.try_pop_released_buffer() {
                Some(buffer) => tags.push(buffer.buffer_tag),
                None => break,
            }
        }
        tags
    }

    /// Pops up to `max` already-released buffer tags and synchronizes
    /// `buffer_event` under a single session lock without forcing an immediate
    /// backend `update()`. Mirrors C# `AudioOutputSystem.GetReleasedBuffer`:
    /// buffer release pacing is driven by the periodic 5 ms update worker,
    /// preventing instant-consuming dummy backends from spinning guest audio
    /// threads at tens of thousands of buffers per second.
    pub fn released_buffer_tags_and_sync_event(&self, max: usize) -> Vec<u64> {
        let mut session = self.session.lock();
        let mut tags = Vec::new();
        for _ in 0..max {
            match session.try_pop_released_buffer() {
                Some(buffer) => tags.push(buffer.buffer_tag),
                None => break,
            }
        }
        session.sync_buffer_event();
        tags
    }

    /// Atomically updates completed buffers, pops up to `max` released buffer
    /// tags, and synchronizes `buffer_event` under a single session lock.
    pub fn update_and_released_buffer_tags(&self, max: usize) -> Vec<u64> {
        let mut session = self.session.lock();
        session.update();
        let mut tags = Vec::new();
        for _ in 0..max {
            match session.try_pop_released_buffer() {
                Some(buffer) => tags.push(buffer.buffer_tag),
                None => break,
            }
        }
        session.sync_buffer_event();
        tags
    }

    /// The current device state.
    #[must_use]
    pub fn state(&self) -> AudioDeviceState {
        self.session.lock().state()
    }

    /// Starts playback.
    ///
    /// # Errors
    ///
    /// Returns [`AudioSessionResult::OperationFailed`] if already started.
    pub fn start(&self) -> Result<(), AudioSessionResult> {
        self.session.lock().start()
    }

    /// Stops playback.
    pub fn stop(&self) {
        self.session.lock().stop();
    }

    /// The session volume.
    #[must_use]
    pub fn volume(&self) -> f32 {
        self.session.lock().volume()
    }

    /// Sets the session volume.
    pub fn set_volume(&self, volume: f32) {
        self.session.lock().set_volume(volume);
    }

    /// Buffers currently in use (server + driver side).
    #[must_use]
    pub fn buffer_count(&self) -> u32 {
        self.session.lock().buffer_count()
    }

    /// Whether a buffer with `buffer_tag` is present.
    #[must_use]
    pub fn contains_buffer(&self, buffer_tag: u64) -> bool {
        self.session.lock().contains_buffer(buffer_tag)
    }

    /// Total frames played in this session.
    #[must_use]
    pub fn played_sample_count(&self) -> u64 {
        self.session.lock().played_sample_count()
    }

    /// Drives the buffer lifecycle one tick.
    pub fn update(&self) {
        self.session.lock().update();
    }

    /// Flushes all in-flight buffers back to the game; returns `true` if any
    /// were flushed.
    pub fn flush_buffers(&self) -> bool {
        self.session.lock().flush_buffers()
    }
}
