// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The audio buffer-lifecycle state machine. Buffers move server -> hardware ->
//! released through a fixed circular slot array, mirroring C#
//! `Ryujinx.Audio.Common.AudioDeviceSession`.
//!
//! Not internally synchronized: the owning [`AudioOutputSystem`] serializes all
//! access under its lock.
//!
//! [`AudioOutputSystem`]: super::AudioOutputSystem

use std::sync::Arc;
use std::time::Instant;

use crate::common::{AudioBuffer, AudioDeviceState};
use crate::integration::HardwareDeviceSession;

use super::AUDIO_DEVICE_BUFFER_COUNT_MAX;
use super::event::ReleaseEvent;
use super::result::AudioSessionResult;

const BUFFER_COUNT: u32 = AUDIO_DEVICE_BUFFER_COUNT_MAX;

/// Tracks queued/playing/released audio buffers for one device session.
pub struct AudioDeviceSession {
    hardware: Arc<dyn HardwareDeviceSession>,
    buffer_event: Arc<dyn ReleaseEvent>,
    buffer_registered_limit: u32,
    started_at: Instant,

    volume: f32,
    state: AudioDeviceState,

    buffers: Vec<Option<AudioBuffer>>,
    server_index: u32,
    hardware_index: u32,
    released_index: u32,

    appended_count: u32,
    registered_count: u32,
    released_count: u32,
}

impl AudioDeviceSession {
    /// Creates a session over `hardware`, signalling `buffer_event` on release.
    #[must_use]
    pub fn new(
        hardware: Arc<dyn HardwareDeviceSession>,
        buffer_event: Arc<dyn ReleaseEvent>,
    ) -> Self {
        let volume = hardware.get_volume();
        Self {
            hardware,
            buffer_event,
            buffer_registered_limit: 4,
            started_at: Instant::now(),
            volume,
            state: AudioDeviceState::Stopped,
            buffers: (0..BUFFER_COUNT).map(|_| None).collect(),
            server_index: 0,
            hardware_index: 0,
            released_index: 0,
            appended_count: 0,
            registered_count: 0,
            released_count: 0,
        }
    }

    /// The current playing/stopped state.
    #[must_use]
    pub const fn state(&self) -> AudioDeviceState {
        self.state
    }

    const fn total_buffer_count(&self) -> u32 {
        self.appended_count + self.registered_count + self.released_count
    }

    /// Buffers currently in use server- and driver-side.
    #[must_use]
    pub const fn buffer_count(&self) -> u32 {
        self.appended_count + self.registered_count
    }

    /// Records `buffer` server-side, returning `false` if the ring is full.
    fn register_server_buffer(&mut self, buffer: AudioBuffer) -> bool {
        if self.total_buffer_count() == BUFFER_COUNT {
            return false;
        }
        self.buffers[self.server_index as usize] = Some(buffer);
        self.server_index = (self.server_index + 1) % BUFFER_COUNT;
        self.appended_count += 1;
        true
    }

    /// Moves up to `min(appended, 4, limit - registered)` server buffers to the
    /// hardware device.
    fn flush_to_hardware(&mut self) {
        let to_flush = self
            .appended_count
            .min(4)
            .min(self.buffer_registered_limit - self.registered_count);

        let mut index = self.hardware_index;
        let mut flushed = Vec::with_capacity(to_flush as usize);
        for _ in 0..to_flush {
            if let Some(buffer) = self.buffers[index as usize].clone() {
                flushed.push(buffer);
            }
            self.appended_count -= 1;
            self.registered_count += 1;
            index = (index + 1) % BUFFER_COUNT;
        }
        self.hardware_index = index;

        for buffer in flushed {
            self.hardware.queue_buffer(buffer);
        }
    }

    /// Index of the buffer currently playing driver-side, if any.
    const fn playing_buffer_index(&self) -> Option<u32> {
        if self.registered_count > 0 {
            Some((self.hardware_index + BUFFER_COUNT - self.registered_count) % BUFFER_COUNT)
        } else {
            None
        }
    }

    /// Pops a released buffer's tag for the game, or `None` if none are ready.
    pub fn try_pop_released_buffer(&mut self) -> Option<AudioBuffer> {
        if self.released_count > 0 {
            let index = (self.released_index + BUFFER_COUNT - self.released_count) % BUFFER_COUNT;
            let buffer = self.buffers[index as usize].take();
            self.released_count -= 1;
            buffer
        } else {
            None
        }
    }

    /// Synchronizes `buffer_event` with whether any released buffers remain in
    /// the ring: signaled iff `released_count > 0`, cleared otherwise.
    ///
    /// Prevents a stale-signaled event from waking `WaitSynchronization` when
    /// the released queue is empty (which causes titles like *Super Smash Bros.
    /// Ultimate* to dereference a null released buffer).
    pub fn sync_buffer_event(&self) {
        if self.released_count > 0 {
            self.buffer_event.signal();
        } else {
            self.buffer_event.clear();
        }
    }

    /// Pops a buffer still registered with the driver (used while flushing).
    fn try_pop_playing_buffer(&mut self) -> Option<AudioBuffer> {
        if self.registered_count > 0 {
            let index = (self.hardware_index + BUFFER_COUNT - self.registered_count) % BUFFER_COUNT;
            let buffer = self.buffers[index as usize].take();
            self.registered_count -= 1;
            buffer
        } else {
            None
        }
    }

    /// Marks the playing buffer at `index` as released.
    fn release_buffer(&mut self, index: u32) {
        if let Some(buffer) = self.buffers[index as usize].as_mut() {
            buffer.played_timestamp =
                u64::try_from(self.started_at.elapsed().as_nanos()).unwrap_or(u64::MAX);
        }
        self.registered_count -= 1;
        self.released_count += 1;
        self.released_index = (self.released_index + 1) % BUFFER_COUNT;
    }

    /// Releases every fully-consumed playing buffer (or all of them when
    /// stopping), signalling the buffer event if any were released.
    fn update_release_buffers(&mut self, update_for_stop: bool) {
        let mut any_released = false;
        while let Some(index) = self.playing_buffer_index() {
            let consumed = self.buffers[index as usize]
                .as_ref()
                .is_some_and(|b| self.hardware.was_buffer_fully_consumed(b));
            if !update_for_stop && !consumed {
                break;
            }
            if update_for_stop {
                if let Some(buffer) = self.buffers[index as usize].as_ref() {
                    self.hardware.unregister_buffer(buffer);
                }
            }
            self.release_buffer(index);
            any_released = true;
        }
        if any_released {
            self.buffer_event.signal();
        }
    }

    /// Appends `buffer`, registering it with the hardware and flushing.
    /// Returns `false` if the ring is full.
    pub fn append_buffer(&mut self, mut buffer: AudioBuffer) -> bool {
        if self.hardware.register_buffer(&mut buffer) {
            if self.register_server_buffer(buffer.clone()) {
                self.flush_to_hardware();
                return true;
            }
            self.hardware.unregister_buffer(&buffer);
        }
        false
    }

    /// Starts playback (idempotent guard: fails if already started).
    ///
    /// # Errors
    ///
    /// Returns [`AudioSessionResult::OperationFailed`] if already started.
    pub fn start(&mut self) -> Result<(), AudioSessionResult> {
        if self.state == AudioDeviceState::Started {
            return Err(AudioSessionResult::OperationFailed);
        }
        self.hardware.start();
        self.state = AudioDeviceState::Started;
        self.flush_to_hardware();
        self.hardware.set_volume(self.volume);
        Ok(())
    }

    /// Stops playback, releasing all registered buffers.
    pub fn stop(&mut self) {
        if self.state == AudioDeviceState::Started {
            self.hardware.stop();
            self.update_release_buffers(true);
            self.state = AudioDeviceState::Stopped;
        }
    }

    /// The session volume.
    #[must_use]
    pub fn volume(&self) -> f32 {
        self.hardware.get_volume()
    }

    /// Sets the session volume (applied to hardware while started).
    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume;
        if self.state == AudioDeviceState::Started {
            self.hardware.set_volume(volume);
        }
    }

    /// Whether a buffer with `buffer_tag` is currently tracked.
    #[must_use]
    pub fn contains_buffer(&self, buffer_tag: u64) -> bool {
        let total = self.total_buffer_count();
        let mut index = (self.released_index + BUFFER_COUNT - self.released_count) % BUFFER_COUNT;
        for _ in 0..total {
            if self.buffers[index as usize]
                .as_ref()
                .is_some_and(|b| b.buffer_tag == buffer_tag)
            {
                return true;
            }
            index = (index + 1) % BUFFER_COUNT;
        }
        false
    }

    /// Total frames played since start (zero while stopped).
    #[must_use]
    pub fn played_sample_count(&self) -> u64 {
        if self.state == AudioDeviceState::Stopped {
            0
        } else {
            self.hardware.get_played_sample_count()
        }
    }

    /// Per-tick update: release consumed buffers and flush more to hardware.
    pub fn update(&mut self) {
        if self.state == AudioDeviceState::Started {
            self.update_release_buffers(false);
            self.flush_to_hardware();
        }
    }

    /// Flushes all in-flight buffers back to the released queue so the game can
    /// reclaim every tag via `GetReleasedAudioOutBuffer` / `GetReleasedAudioInBuffer`.
    /// Returns `true` if any buffers were flushed. Mirrors C# `AudioDeviceSession.FlushBuffers`.
    pub fn flush_buffers(&mut self) -> bool {
        if self.state == AudioDeviceState::Stopped {
            return false;
        }
        let in_flight = self.registered_count + self.appended_count;
        if in_flight == 0 {
            return false;
        }

        // Unregister all currently playing buffers and move them to the released queue
        // without dropping their `AudioBuffer` metadata so tags stay reclaimable.
        while let Some(index) = self.playing_buffer_index() {
            if let Some(buffer) = self.buffers[index as usize].as_ref() {
                self.hardware.unregister_buffer(buffer);
            }
            self.release_buffer(index);
        }

        // Also release any appended-but-not-yet-flushed buffers.
        if self.appended_count > 0 && (self.released_count + self.appended_count) <= BUFFER_COUNT {
            self.released_count += self.appended_count;
            self.released_index = (self.released_index + self.appended_count) % BUFFER_COUNT;
            self.appended_count = 0;
            self.hardware_index = self.server_index;
        }

        self.buffer_event.signal();
        true
    }
}

impl Drop for AudioDeviceSession {
    fn drop(&mut self) {
        self.hardware.prepare_to_close();
        while let Some(buffer) = self.try_pop_released_buffer() {
            self.hardware.unregister_buffer(&buffer);
        }
        while let Some(buffer) = self.try_pop_playing_buffer() {
            self.hardware.unregister_buffer(&buffer);
        }
        self.buffer_event.signal();
    }
}

#[cfg(test)]
mod tests {
    use super::AudioDeviceSession;
    use crate::backends::DummyHardwareDeviceDriver;
    use crate::common::{AudioBuffer, AudioDeviceState, SampleFormat};
    use crate::integration::{AudioMemoryManager, Direction, HardwareDeviceDriver};
    use crate::session::SignalCounter;
    use std::sync::Arc;

    struct ZeroMemory;
    impl AudioMemoryManager for ZeroMemory {
        fn read(&self, _a: u64, data: &mut [u8]) {
            data.fill(0);
        }
        fn write(&self, _a: u64, _d: &[u8]) {}
    }

    fn make_session() -> (AudioDeviceSession, Arc<SignalCounter>) {
        let driver = DummyHardwareDeviceDriver::new();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
        let hw = driver
            .open_device_session(Direction::Output, memory, SampleFormat::PcmInt16, 48000, 2)
            .unwrap();
        let event = Arc::new(SignalCounter::new());
        (AudioDeviceSession::new(hw, Arc::clone(&event) as _), event)
    }

    #[test]
    fn append_start_update_releases_buffers() {
        let (mut session, event) = make_session();
        assert_eq!(session.state(), AudioDeviceState::Stopped);

        session.start().unwrap();
        // Starting again fails.
        assert!(session.start().is_err());

        // Append two buffers (the dummy backend consumes instantly).
        assert!(session.append_buffer(AudioBuffer::new(1, 0x1000, 1920)));
        assert!(session.append_buffer(AudioBuffer::new(2, 0x2000, 1920)));

        // A tick releases the consumed buffers and signals the event.
        session.update();
        assert!(event.count() > 0);
        assert!(session.contains_buffer(1) || session.contains_buffer(2));

        // The game pops the released buffer tags back.
        let mut tags = Vec::new();
        while let Some(b) = session.try_pop_released_buffer() {
            tags.push(b.buffer_tag);
        }
        assert!(tags.contains(&1));
        assert!(tags.contains(&2));

        assert!(session.played_sample_count() >= 960);
        session.stop();
        assert_eq!(session.state(), AudioDeviceState::Stopped);
        assert_eq!(session.played_sample_count(), 0);
    }

    #[test]
    fn ring_is_bounded() {
        let (mut session, _event) = make_session();
        session.start().unwrap();
        // Fill far past capacity without updating: appends eventually fail.
        let mut accepted = 0u32;
        for tag in 0..100 {
            if session.append_buffer(AudioBuffer::new(tag, 0x1000, 16)) {
                accepted += 1;
            }
        }
        assert!(accepted <= super::BUFFER_COUNT + 4);
    }
}
