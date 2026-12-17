// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The always-available no-op audio backend.
//!
//! By default (`DummyHardwareDeviceDriver::new`), buffers are consumed
//! instantly without sleeping (ideal for deterministic unit tests). For live
//! emulation without a host audio device, [`DummyHardwareDeviceDriver::new_paced`]
//! paces buffer completion in real time against the session's requested sample
//! rate so high-priority guest audio mixer threads never run faster than 1x
//! real time or starve lower-priority game threads on shared CPU cores.
//! Mirrors C# `Ryujinx.Audio.Backends.Dummy`.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::common::{AudioBuffer, SampleFormat};
use crate::constants::TARGET_SAMPLE_RATE;
use crate::integration::{
    AudioError, AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession,
    ResetEvent,
};

use super::sample::read_buffer_samples;

/// The dummy hardware-device driver: supports everything and outputs nothing.
#[derive(Debug)]
pub struct DummyHardwareDeviceDriver {
    update_event: Arc<ResetEvent>,
    pause_event: Arc<ResetEvent>,
    volume: Mutex<f32>,
    paced: bool,
}

impl DummyHardwareDeviceDriver {
    /// Creates an instant-consumption dummy driver (used by synchronous unit tests).
    #[must_use]
    pub fn new() -> Self {
        Self {
            update_event: Arc::new(ResetEvent::new(false)),
            pause_event: Arc::new(ResetEvent::new(true)),
            volume: Mutex::new(1.0),
            paced: false,
        }
    }

    /// Creates a real-time paced dummy driver whose started sessions consume
    /// queued buffers at their exact requested sample rate.
    #[must_use]
    pub fn new_paced() -> Self {
        Self {
            update_event: Arc::new(ResetEvent::new(false)),
            pause_event: Arc::new(ResetEvent::new(true)),
            volume: Mutex::new(1.0),
            paced: true,
        }
    }

    /// The dummy backend is always supported.
    #[must_use]
    pub const fn is_supported() -> bool {
        true
    }
}

impl Default for DummyHardwareDeviceDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareDeviceDriver for DummyHardwareDeviceDriver {
    fn open_device_session(
        &self,
        direction: Direction,
        memory_manager: Arc<dyn AudioMemoryManager>,
        sample_format: SampleFormat,
        sample_rate: u32,
        channel_count: u32,
    ) -> Result<Arc<dyn HardwareDeviceSession>, AudioError> {
        let sample_rate = if sample_rate == 0 {
            TARGET_SAMPLE_RATE
        } else {
            sample_rate
        };
        let channel_count = if channel_count == 0 { 2 } else { channel_count };

        Ok(Arc::new(DummySession {
            _direction: direction,
            memory_manager,
            sample_format,
            sample_rate,
            channel_count,
            paced: self.paced,
            update_event: Arc::clone(&self.update_event),
            volume: Mutex::new(1.0),
            played_sample_count: AtomicU64::new(0),
            pacing: Mutex::new(DummyPacingState::default()),
        }))
    }

    fn update_required_event(&self) -> Arc<ResetEvent> {
        Arc::clone(&self.update_event)
    }

    fn pause_event(&self) -> Arc<ResetEvent> {
        Arc::clone(&self.pause_event)
    }

    fn supports_direction(&self, direction: Direction) -> bool {
        matches!(direction, Direction::Input | Direction::Output)
    }

    fn supports_sample_rate(&self, _sample_rate: u32) -> bool {
        true
    }

    fn supports_sample_format(&self, _sample_format: SampleFormat) -> bool {
        true
    }

    fn supports_channel_count(&self, channel_count: u32) -> bool {
        matches!(channel_count, 1 | 2 | 6)
    }

    fn volume(&self) -> f32 {
        *self.volume.lock()
    }

    fn set_volume(&self, volume: f32) {
        *self.volume.lock() = volume;
    }
}

/// Computes the wall-clock duration of `frames` audio frames at `sample_rate` Hz.
fn frame_duration(frames: u64, sample_rate: u32) -> Duration {
    let rate = u128::from(sample_rate.max(1));
    let nanos = (u128::from(frames) * 1_000_000_000) / rate;
    let clamped = u64::try_from(nanos).unwrap_or(u64::MAX);
    Duration::from_nanos(clamped)
}

/// A single buffer scheduled on a real-time paced [`DummySession`].
struct PacedBuffer {
    tag: u64,
    frames: u64,
    start_at: Option<Instant>,
    complete_at: Option<Instant>,
}

/// Real-time playback timeline for a paced [`DummySession`].
#[derive(Default)]
struct DummyPacingState {
    started: bool,
    playback_cursor: Option<Instant>,
    completed_frames: u64,
    queued: VecDeque<PacedBuffer>,
}

impl DummyPacingState {
    /// Retires all buffers whose completion deadline has passed by `now`.
    /// Returns `true` if at least one buffer completed.
    fn advance(&mut self, now: Instant) -> bool {
        let mut completed_any = false;
        while let Some(front) = self.queued.front() {
            if front.complete_at.is_some_and(|done| done <= now) {
                if let Some(done_buf) = self.queued.pop_front() {
                    self.completed_frames = self.completed_frames.saturating_add(done_buf.frames);
                    completed_any = true;
                }
            } else {
                break;
            }
        }
        if self.queued.is_empty() && self.playback_cursor.is_some_and(|cursor| cursor <= now) {
            self.playback_cursor = None;
        }
        completed_any
    }

    /// Monotonic played frame count including smooth intra-buffer progress.
    fn played_frames(&mut self, now: Instant) -> u64 {
        self.advance(now);
        let mut played = self.completed_frames;
        if self.started {
            if let Some(front) = self.queued.front() {
                if let (Some(start), Some(end)) = (front.start_at, front.complete_at) {
                    if now > start && end > start {
                        let elapsed = now.duration_since(start).as_nanos();
                        let total = end.duration_since(start).as_nanos();
                        let partial = (u128::from(front.frames) * elapsed)
                            .checked_div(total)
                            .unwrap_or(0)
                            .min(u128::from(front.frames));
                        let partial_u64 = u64::try_from(partial).unwrap_or(front.frames);
                        played = played.saturating_add(partial_u64);
                    }
                }
            }
        }
        played
    }
}

/// A dummy session: either instant-consuming (unit tests) or real-time paced
/// at `sample_rate` (live emulation without a host audio device).
struct DummySession {
    _direction: Direction,
    memory_manager: Arc<dyn AudioMemoryManager>,
    sample_format: SampleFormat,
    sample_rate: u32,
    channel_count: u32,
    paced: bool,
    update_event: Arc<ResetEvent>,
    volume: Mutex<f32>,
    played_sample_count: AtomicU64,
    pacing: Mutex<DummyPacingState>,
}

impl DummySession {
    fn frame_count(&self, data_size: u64) -> u64 {
        let size = usize::try_from(data_size).unwrap_or(usize::MAX);
        self.sample_format
            .sample_count(self.channel_count, size)
            .map_or(0, |c| c as u64)
    }
}

impl HardwareDeviceSession for DummySession {
    fn register_buffer(&self, buffer: &mut AudioBuffer) -> bool {
        read_buffer_samples(self.memory_manager.as_ref(), buffer)
    }

    fn unregister_buffer(&self, buffer: &AudioBuffer) {
        if self.paced {
            let mut pacing = self.pacing.lock();
            pacing.queued.retain(|entry| entry.tag != buffer.buffer_tag);
            if pacing.queued.is_empty() {
                pacing.playback_cursor = None;
            }
        }
    }

    fn queue_buffer(&self, buffer: AudioBuffer) {
        let frames = self.frame_count(buffer.data_size);
        if !self.paced {
            self.played_sample_count.fetch_add(frames, Ordering::AcqRel);
            // Wake the renderer: the unpaced dummy backend consumes instantly.
            self.update_event.set();
            return;
        }

        let now = Instant::now();
        let completed_any = {
            let mut pacing = self.pacing.lock();
            let completed = pacing.advance(now);
            if pacing.started {
                let dur = frame_duration(frames, self.sample_rate);
                let start_at = pacing.playback_cursor.map_or(now, |c| c.max(now));
                let complete_at = start_at + dur;
                pacing.playback_cursor = Some(complete_at);
                if frames > 0 {
                    pacing.queued.push_back(PacedBuffer {
                        tag: buffer.buffer_tag,
                        frames,
                        start_at: Some(start_at),
                        complete_at: Some(complete_at),
                    });
                }
            } else if frames > 0 {
                // Queued before `start()`: hold without deadlines until started.
                pacing.queued.push_back(PacedBuffer {
                    tag: buffer.buffer_tag,
                    frames,
                    start_at: None,
                    complete_at: None,
                });
            }
            completed
        };
        if completed_any {
            self.update_event.set();
        }
    }

    fn was_buffer_fully_consumed(&self, buffer: &AudioBuffer) -> bool {
        if !self.paced {
            return true;
        }
        let now = Instant::now();
        let (consumed, completed_any) = {
            let mut pacing = self.pacing.lock();
            let completed = pacing.advance(now);
            let still_playing = pacing
                .queued
                .iter()
                .any(|entry| entry.tag == buffer.buffer_tag);
            drop(pacing);
            (!still_playing, completed)
        };
        if completed_any {
            self.update_event.set();
        }
        consumed
    }

    fn set_volume(&self, volume: f32) {
        *self.volume.lock() = volume;
    }

    fn get_volume(&self) -> f32 {
        *self.volume.lock()
    }

    fn get_played_sample_count(&self) -> u64 {
        if !self.paced {
            return self.played_sample_count.load(Ordering::Acquire);
        }
        self.pacing.lock().played_frames(Instant::now())
    }

    fn start(&self) {
        if !self.paced {
            return;
        }
        let now = Instant::now();
        let mut pacing = self.pacing.lock();
        if pacing.started {
            return;
        }
        pacing.started = true;
        let mut cursor = now;
        for entry in &mut pacing.queued {
            if entry.complete_at.is_none() {
                let dur = frame_duration(entry.frames, self.sample_rate);
                entry.start_at = Some(cursor);
                cursor += dur;
                entry.complete_at = Some(cursor);
            }
        }
        if !pacing.queued.is_empty() {
            pacing.playback_cursor = Some(cursor);
        }
    }

    fn stop(&self) {
        if !self.paced {
            return;
        }
        let now = Instant::now();
        let mut pacing = self.pacing.lock();
        pacing.advance(now);
        pacing.started = false;
        pacing.queued.clear();
        pacing.playback_cursor = None;
    }

    fn prepare_to_close(&self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::DummyHardwareDeviceDriver;
    use crate::common::{AudioBuffer, SampleFormat};
    use crate::integration::{AudioMemoryManager, Direction, HardwareDeviceDriver};
    use parking_lot::Mutex;
    use std::sync::Arc;
    use std::time::Duration;

    struct VecMemory(Mutex<Vec<u8>>);
    impl AudioMemoryManager for VecMemory {
        fn read(&self, address: u64, data: &mut [u8]) {
            let s = usize::try_from(address).unwrap();
            data.copy_from_slice(&self.0.lock()[s..s + data.len()]);
        }
        fn write(&self, address: u64, data: &[u8]) {
            let s = usize::try_from(address).unwrap();
            self.0.lock()[s..s + data.len()].copy_from_slice(data);
        }
    }

    #[test]
    fn supported_capabilities() {
        assert!(DummyHardwareDeviceDriver::is_supported());
        let driver = DummyHardwareDeviceDriver::new();
        assert!(driver.supports_direction(Direction::Output));
        assert!(driver.supports_channel_count(2));
        assert!(!driver.supports_channel_count(3));
        assert!(driver.supports_sample_rate(44100));
    }

    #[test]
    fn queue_advances_played_count_and_signals() {
        let driver = DummyHardwareDeviceDriver::new();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(VecMemory(Mutex::new(vec![0u8; 4096])));
        let session = driver
            .open_device_session(Direction::Output, memory, SampleFormat::PcmInt16, 48000, 2)
            .expect("open session");

        assert!(!driver.update_required_event().is_set());

        // 1920 bytes of stereo PCM16 = 480 frames.
        let mut buffer = AudioBuffer::new(1, 0x100, 1920);
        assert!(session.register_buffer(&mut buffer));
        session.queue_buffer(buffer);

        assert_eq!(session.get_played_sample_count(), 480);
        assert!(driver.update_required_event().is_set());
    }

    #[test]
    fn defaults_rate_and_channels_when_zero() {
        let driver = DummyHardwareDeviceDriver::new();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(VecMemory(Mutex::new(vec![0u8; 16])));
        // rate 0, channels 0 -> defaults (48000, 2).
        let session = driver
            .open_device_session(Direction::Output, memory, SampleFormat::PcmInt16, 0, 0)
            .expect("open session");
        // 16 bytes stereo PCM16 -> 16/2/2 = 4 frames.
        session.queue_buffer(AudioBuffer::new(1, 0, 16));
        assert_eq!(session.get_played_sample_count(), 4);
    }

    #[test]
    fn paced_dummy_session_respects_sample_rate_duration() {
        let driver = DummyHardwareDeviceDriver::new_paced();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(VecMemory(Mutex::new(vec![0u8; 16384])));
        let session = driver
            .open_device_session(Direction::Output, memory, SampleFormat::PcmInt16, 48000, 2)
            .expect("open paced session");

        session.start();
        // 9600 bytes stereo PCM16 = 2400 frames = 50 ms at 48 kHz.
        let mut buffer = AudioBuffer::new(11, 0x100, 9600);
        assert!(session.register_buffer(&mut buffer));
        let probe = buffer.clone();
        session.queue_buffer(buffer);

        assert!(
            !session.was_buffer_fully_consumed(&probe),
            "50 ms buffer must not report consumed immediately"
        );
        std::thread::sleep(Duration::from_millis(75));
        assert!(
            session.was_buffer_fully_consumed(&probe),
            "50 ms buffer should report consumed after 75 ms"
        );
        assert_eq!(session.get_played_sample_count(), 2400);
        assert!(driver.update_required_event().is_set());
    }

    #[test]
    fn paced_dummy_session_handles_buffers_queued_before_start() {
        let driver = DummyHardwareDeviceDriver::new_paced();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(VecMemory(Mutex::new(vec![0u8; 8192])));
        let session = driver
            .open_device_session(Direction::Output, memory, SampleFormat::PcmInt16, 48000, 2)
            .expect("open paced session");

        // 3840 bytes stereo PCM16 = 960 frames = 20 ms at 48 kHz, queued before start().
        let mut buffer = AudioBuffer::new(22, 0x100, 3840);
        assert!(session.register_buffer(&mut buffer));
        let probe = buffer.clone();
        session.queue_buffer(buffer);

        assert!(!session.was_buffer_fully_consumed(&probe));
        assert_eq!(session.get_played_sample_count(), 0);

        session.start();
        std::thread::sleep(Duration::from_millis(45));
        assert!(session.was_buffer_fully_consumed(&probe));
        assert_eq!(session.get_played_sample_count(), 960);
    }

    #[test]
    fn paced_dummy_session_unregister_releases_buffer() {
        let driver = DummyHardwareDeviceDriver::new_paced();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(VecMemory(Mutex::new(vec![0u8; 65536])));
        let session = driver
            .open_device_session(Direction::Output, memory, SampleFormat::PcmInt16, 48000, 2)
            .expect("open paced session");

        session.start();
        // 38400 bytes stereo PCM16 = 9600 frames = 200 ms.
        let mut buffer = AudioBuffer::new(33, 0x100, 38400);
        assert!(session.register_buffer(&mut buffer));
        let probe = buffer.clone();
        session.queue_buffer(buffer);
        assert!(!session.was_buffer_fully_consumed(&probe));

        session.unregister_buffer(&probe);
        assert!(session.was_buffer_fully_consumed(&probe));
    }
}
