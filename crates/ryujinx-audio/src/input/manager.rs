// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `audin` session manager: session-id allocation, registry, and the
//! per-tick update fan-out. Mirrors C# `Ryujinx.Audio.Input.AudioInputManager`.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::common::SampleFormat;
use crate::integration::{AudioMemoryManager, Direction, HardwareDeviceDriver};
use crate::session::{AudioSessionResult, ReleaseEvent};

use super::AUDIO_IN_SESSION_COUNT_MAX;
use super::system::{AudioInputConfiguration, AudioInputSystem};

struct ManagerState {
    free_ids: Vec<usize>,
    sessions: Vec<Option<Arc<AudioInputSystem>>>,
}

/// Owns the audio input driver and all open input sessions.
pub struct AudioInputManager {
    driver: Arc<dyn HardwareDeviceDriver>,
    state: Mutex<ManagerState>,
}

impl AudioInputManager {
    /// Creates a manager over `driver` with no open sessions.
    #[must_use]
    pub fn new(driver: Arc<dyn HardwareDeviceDriver>) -> Self {
        Self {
            driver,
            state: Mutex::new(ManagerState {
                free_ids: (0..AUDIO_IN_SESSION_COUNT_MAX).rev().collect(),
                sessions: (0..AUDIO_IN_SESSION_COUNT_MAX).map(|_| None).collect(),
            }),
        }
    }

    /// The list of available input device names. Mirrors C# `ListAudioIns`.
    #[must_use]
    pub fn list_audio_ins() -> Vec<&'static str> {
        vec![crate::constants::DEFAULT_DEVICE_INPUT_NAME]
    }

    /// Number of currently open sessions.
    #[must_use]
    pub fn active_session_count(&self) -> usize {
        let state = self.state.lock();
        AUDIO_IN_SESSION_COUNT_MAX - state.free_ids.len()
    }

    /// Opens a new audio input. Returns the input system and its negotiated
    /// configuration.
    ///
    /// # Errors
    ///
    /// Returns [`AudioSessionResult::OperationFailed`] if all sessions are in
    /// use, or a configuration error from [`AudioInputSystem::open`].
    pub fn open_audio_in(
        &self,
        memory_manager: Arc<dyn AudioMemoryManager>,
        buffer_event: Arc<dyn ReleaseEvent>,
        device_name: &str,
        sample_format: SampleFormat,
        sample_rate: u32,
        channel_count: u32,
    ) -> Result<(Arc<AudioInputSystem>, AudioInputConfiguration), AudioSessionResult> {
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
    ) -> Result<(Arc<AudioInputSystem>, AudioInputConfiguration), AudioSessionResult> {
        buffer_event.clear();
        let resolved_channels = if channel_count == 6 { 6 } else { 2 };
        let resolved_rate = if sample_rate == 0 {
            crate::constants::TARGET_SAMPLE_RATE
        } else {
            sample_rate
        };
        let hardware = self
            .driver
            .open_device_session(
                Direction::Input,
                memory_manager,
                sample_format,
                resolved_rate,
                resolved_channels,
            )
            .map_err(|_| AudioSessionResult::DeviceNotFound)?;

        let system = AudioInputSystem::open(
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

    /// Drives every open session's buffer lifecycle one tick.
    pub fn update(&self) {
        let live: Vec<Arc<AudioInputSystem>> = {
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
    use super::AudioInputManager;
    use crate::backends::DummyHardwareDeviceDriver;
    use crate::common::{AudioDeviceState, SampleFormat};
    use crate::integration::{AudioMemoryManager, HardwareDeviceDriver};
    use crate::session::{AudioSessionResult, SignalCounter};
    use std::sync::Arc;

    struct ZeroMemory;
    impl AudioMemoryManager for ZeroMemory {
        fn read(&self, _a: u64, data: &mut [u8]) {
            data.fill(0);
        }
        fn write(&self, _a: u64, _d: &[u8]) {}
    }

    fn manager() -> AudioInputManager {
        let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(DummyHardwareDeviceDriver::new());
        AudioInputManager::new(driver)
    }

    #[test]
    fn open_capture_and_close_a_session() {
        let manager = manager();
        assert_eq!(AudioInputManager::list_audio_ins(), vec!["BuiltInHeadset"]);
        assert_eq!(manager.active_session_count(), 0);

        let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
        let event = Arc::new(SignalCounter::new());
        let (system, config) = manager
            .open_audio_in(
                memory,
                Arc::clone(&event) as _,
                "",
                SampleFormat::PcmInt16,
                48000,
                2,
            )
            .expect("open audio in");

        assert_eq!(manager.active_session_count(), 1);
        assert_eq!(config.sample_rate, 48000);
        assert_eq!(config.channel_count, 2);
        assert_eq!(config.state, AudioDeviceState::Stopped);
        assert_eq!(system.device_name(), "BuiltInHeadset");

        system.start().unwrap();
        system.append_buffer(7, 0x1000, 1920).unwrap();
        manager.update();
        assert_eq!(system.released_buffer_tags(8), vec![7]);
        assert!(event.count() > 0);
        system.stop();

        manager.close(system.session_id());
        assert_eq!(manager.active_session_count(), 0);
    }

    #[test]
    fn input_session_pool_is_four() {
        let manager = manager();
        let mut systems = Vec::new();
        for _ in 0..super::AUDIO_IN_SESSION_COUNT_MAX {
            let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
            let event = Arc::new(SignalCounter::new());
            systems.push(
                manager
                    .open_audio_in(memory, event as _, "", SampleFormat::PcmInt16, 0, 0)
                    .expect("open"),
            );
        }
        assert_eq!(systems.len(), 4);
        // The fifth fails (audin allows only 4 concurrent sessions).
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
        let event = Arc::new(SignalCounter::new());
        assert_eq!(
            manager
                .open_audio_in(memory, event as _, "", SampleFormat::PcmInt16, 0, 0)
                .err(),
            Some(AudioSessionResult::OperationFailed)
        );
    }

    #[test]
    fn rejects_unknown_device_name() {
        let manager = manager();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(ZeroMemory);
        let event = Arc::new(SignalCounter::new());
        assert_eq!(
            manager
                .open_audio_in(
                    memory,
                    event as _,
                    "NoSuchMic",
                    SampleFormat::PcmInt16,
                    48000,
                    2
                )
                .err(),
            Some(AudioSessionResult::DeviceNotFound)
        );
    }
}
