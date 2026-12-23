// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `audout` session manager: session-id allocation, registry, and the
//! per-tick update fan-out. Mirrors C# `Ryujinx.Audio.Output.AudioOutputManager`.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::common::SampleFormat;
use crate::integration::{AudioMemoryManager, Direction, HardwareDeviceDriver};

use super::AUDIO_OUT_SESSION_COUNT_MAX;
use super::system::{AudioOutputConfiguration, AudioOutputSystem};
use crate::session::AudioSessionResult;
use crate::session::ReleaseEvent;

struct ManagerState {
    /// Free session ids, popped on open and pushed back on close.
    free_ids: Vec<usize>,
    /// Live sessions indexed by session id.
    sessions: Vec<Option<Arc<AudioOutputSystem>>>,
}

/// Owns the audio output driver and all open output sessions.
pub struct AudioOutputManager {
    driver: Arc<dyn HardwareDeviceDriver>,
    state: Mutex<ManagerState>,
}

impl AudioOutputManager {
    /// Creates a manager over `driver` with no open sessions.
    #[must_use]
    pub fn new(driver: Arc<dyn HardwareDeviceDriver>) -> Self {
        Self {
            driver,
            state: Mutex::new(ManagerState {
                // Ids handed out lowest-first.
                free_ids: (0..AUDIO_OUT_SESSION_COUNT_MAX).rev().collect(),
                sessions: (0..AUDIO_OUT_SESSION_COUNT_MAX).map(|_| None).collect(),
            }),
        }
    }

    /// The list of available output device names. Mirrors C# `ListAudioOuts`.
    #[must_use]
    pub fn list_audio_outs() -> Vec<&'static str> {
        vec![crate::constants::DEFAULT_DEVICE_OUTPUT_NAME]
    }

    /// Number of currently open sessions.
    #[must_use]
    pub fn active_session_count(&self) -> usize {
        let state = self.state.lock();
        AUDIO_OUT_SESSION_COUNT_MAX - state.free_ids.len()
    }

    /// Opens a new audio output. Returns the output system and its negotiated
    /// configuration.
    ///
    /// # Errors
    ///
    /// Returns [`AudioSessionResult::OperationFailed`] if all sessions are in use, or
    /// a configuration error from [`AudioOutputSystem::open`].
    pub fn open_audio_out(
        &self,
        memory_manager: Arc<dyn AudioMemoryManager>,
        buffer_event: Arc<dyn ReleaseEvent>,
        device_name: &str,
        sample_format: SampleFormat,
        sample_rate: u32,
        channel_count: u32,
    ) -> Result<(Arc<AudioOutputSystem>, AudioOutputConfiguration), AudioSessionResult> {
        let session_id = {
            let mut state = self.state.lock();
            state
                .free_ids
                .pop()
                .ok_or(AudioSessionResult::OperationFailed)?
        };

        let result = self.open_session(
            session_id,
            memory_manager,
            buffer_event,
            device_name,
            sample_format,
            sample_rate,
            channel_count,
        );

        match result {
            Ok((system, configuration)) => {
                self.state.lock().sessions[session_id] = Some(Arc::clone(&system));
                Ok((system, configuration))
            }
            Err(err) => {
                // Return the id to the pool on failure.
                self.state.lock().free_ids.push(session_id);
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn open_session(
        &self,
        session_id: usize,
        memory_manager: Arc<dyn AudioMemoryManager>,
        buffer_event: Arc<dyn ReleaseEvent>,
        device_name: &str,
        sample_format: SampleFormat,
        sample_rate: u32,
        channel_count: u32,
    ) -> Result<(Arc<AudioOutputSystem>, AudioOutputConfiguration), AudioSessionResult> {
        buffer_event.clear();
        // Coerce channel count consistently with `AudioOutputSystem::open`
        // (1 -> 2 stereo, 0 -> 2, 6 -> 6) BEFORE opening the hardware session so
        // mono requests never open a 1ch hardware sink while reporting 2ch to the guest.
        let resolved_channels = if channel_count == 6 { 6 } else { 2 };
        let resolved_rate = if sample_rate == 0 {
            crate::constants::TARGET_SAMPLE_RATE
        } else {
            sample_rate
        };
        let hardware = self
            .driver
            .open_device_session(
                Direction::Output,
                memory_manager,
                sample_format,
                resolved_rate,
                resolved_channels,
            )
            .map_err(|_| AudioSessionResult::DeviceNotFound)?;

        let system = AudioOutputSystem::open(
            session_id,
            hardware,
            buffer_event,
            device_name,
            sample_format,
            sample_rate,
            channel_count,
        )?;
        let configuration = system.configuration();
        Ok((Arc::new(system), configuration))
    }

    /// Closes the session with `session_id`, releasing its id.
    pub fn close(&self, session_id: usize) {
        let mut state = self.state.lock();
        if session_id < state.sessions.len() && state.sessions[session_id].take().is_some() {
            state.free_ids.push(session_id);
        }
    }

    /// Drives every open session's buffer lifecycle one tick. Mirrors C#
    /// `AudioOutputManager.Update`.
    pub fn update(&self) {
        // Snapshot the live sessions, then tick them without holding the manager
        // lock (each session takes its own lock).
        let live: Vec<Arc<AudioOutputSystem>> = {
            let state = self.state.lock();
            state.sessions.iter().flatten().cloned().collect()
        };
        for system in live {
            system.update();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AudioOutputManager;
    use crate::backends::DummyHardwareDeviceDriver;
    use crate::common::{AudioDeviceState, SampleFormat};
    use crate::integration::{AudioMemoryManager, HardwareDeviceDriver};
    use crate::session::AudioSessionResult;
    use crate::session::SignalCounter;
    use std::sync::Arc;

    struct ZeroMemory;
    impl AudioMemoryManager for ZeroMemory {
        fn read(&self, _a: u64, data: &mut [u8]) {
            data.fill(0);
        }
        fn write(&self, _a: u64, _d: &[u8]) {}
    }

    fn manager() -> AudioOutputManager {
        let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(DummyHardwareDeviceDriver::new());
        AudioOutputManager::new(driver)
    }

    #[test]
    fn open_play_and_close_a_session() {
        let manager = manager();
        assert_eq!(AudioOutputManager::list_audio_outs(), vec!["DeviceOut"]);
        assert_eq!(manager.active_session_count(), 0);

        let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
        let event = Arc::new(SignalCounter::new());
        let (system, config) = manager
            .open_audio_out(
                memory,
                Arc::clone(&event) as _,
                "",
                SampleFormat::PcmInt16,
                48000,
                2,
            )
            .expect("open audio out");

        assert_eq!(manager.active_session_count(), 1);
        assert_eq!(config.sample_rate, 48000);
        assert_eq!(config.channel_count, 2);
        assert_eq!(config.state, AudioDeviceState::Stopped);
        assert_eq!(system.device_name(), "DeviceOut");

        system.start().unwrap();
        system.append_buffer(1, 0x1000, 1920).unwrap();
        manager.update();
        let tags = system.released_buffer_tags(8);
        assert_eq!(tags, vec![1]);
        assert!(event.count() > 0);
        system.stop();

        manager.close(system.session_id());
        assert_eq!(manager.active_session_count(), 0);
    }

    #[test]
    fn rejects_unsupported_sample_rate() {
        let manager = manager();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
        let event = Arc::new(SignalCounter::new());
        let err = manager
            .open_audio_out(memory, event as _, "", SampleFormat::PcmInt16, 44100, 2)
            .err();
        assert_eq!(err, Some(AudioSessionResult::UnsupportedSampleRate));
        // The session id was returned to the pool.
        assert_eq!(manager.active_session_count(), 0);
    }

    #[test]
    fn session_pool_is_bounded() {
        let manager = manager();
        let mut systems = Vec::new();
        for _ in 0..super::AUDIO_OUT_SESSION_COUNT_MAX {
            let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
            let event = Arc::new(SignalCounter::new());
            systems.push(
                manager
                    .open_audio_out(memory, event as _, "", SampleFormat::PcmInt16, 0, 0)
                    .expect("open"),
            );
        }
        assert_eq!(systems.len(), super::AUDIO_OUT_SESSION_COUNT_MAX);
        // One more than the max fails.
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
        let event = Arc::new(SignalCounter::new());
        assert_eq!(
            manager
                .open_audio_out(memory, event as _, "", SampleFormat::PcmInt16, 0, 0)
                .err(),
            Some(AudioSessionResult::OperationFailed)
        );
    }

    #[test]
    fn update_and_released_buffer_tags_syncs_buffer_event() {
        let manager = manager();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
        let event = Arc::new(SignalCounter::new());
        let (system, _) = manager
            .open_audio_out(
                memory,
                Arc::clone(&event) as _,
                "",
                SampleFormat::PcmInt16,
                48000,
                2,
            )
            .expect("open audio out");

        system.start().unwrap();
        system.append_buffer(10, 0x1000, 1920).unwrap();
        system.append_buffer(20, 0x2000, 1920).unwrap();

        // Pop only 1 of 2 released buffers: event stays signaled because tag 20 remains.
        assert_eq!(system.update_and_released_buffer_tags(1), vec![10]);
        assert!(event.count() > 0);

        // Pop the final released buffer: event is cleared atomically so waiters never
        // observe a stale signal with 0 released buffers left.
        assert_eq!(system.update_and_released_buffer_tags(4), vec![20]);
        assert_eq!(event.count(), 0);
        system.stop();
    }

    #[test]
    fn released_buffer_tags_and_sync_event_does_not_synchronously_consume_pending() {
        let manager = manager();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
        let event = Arc::new(SignalCounter::new());
        let (system, _) = manager
            .open_audio_out(
                memory,
                Arc::clone(&event) as _,
                "",
                SampleFormat::PcmInt16,
                48000,
                2,
            )
            .expect("open audio out");

        system.start().unwrap();
        system.append_buffer(77, 0x1000, 1920).unwrap();

        // Without an explicit periodic `update()`, GetReleasedAudioOutBuffers must NOT
        // immediately consume and release a newly appended buffer (otherwise dummy-backend
        // guests like Dark Souls Remastered spin at >30k buffers/s and starve lower-prio threads).
        assert_eq!(
            system.released_buffer_tags_and_sync_event(4),
            [] as [u64; 0]
        );

        // Once the 5 ms update worker runs `update()`, the buffer is released and popped cleanly.
        system.update();
        assert_eq!(system.released_buffer_tags_and_sync_event(4), vec![77]);
        assert_eq!(event.count(), 0);
        system.stop();
    }
}
