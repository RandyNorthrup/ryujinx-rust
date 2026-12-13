//! The always-available no-op audio backend.
//!
//! It accepts and "plays" buffers instantly (advancing the played-sample count)
//! without touching any hardware, so the audio stack runs anywhere. Mirrors C#
//! `Ryujinx.Audio.Backends.Dummy`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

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
}

impl DummyHardwareDeviceDriver {
    /// Creates a dummy driver.
    #[must_use]
    pub fn new() -> Self {
        Self {
            update_event: Arc::new(ResetEvent::new(false)),
            pause_event: Arc::new(ResetEvent::new(true)),
            volume: Mutex::new(1.0),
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

        let _ = sample_rate; // the dummy backend ignores the rate (no real clock)
        Ok(Arc::new(DummySession {
            _direction: direction,
            memory_manager,
            sample_format,
            channel_count,
            update_event: Arc::clone(&self.update_event),
            volume: Mutex::new(1.0),
            played_sample_count: AtomicU64::new(0),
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

/// A dummy session: instantly consumes whatever is queued.
struct DummySession {
    _direction: Direction,
    memory_manager: Arc<dyn AudioMemoryManager>,
    sample_format: SampleFormat,
    channel_count: u32,
    update_event: Arc<ResetEvent>,
    volume: Mutex<f32>,
    played_sample_count: AtomicU64,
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

    fn unregister_buffer(&self, _buffer: &AudioBuffer) {}

    fn queue_buffer(&self, buffer: AudioBuffer) {
        self.played_sample_count
            .fetch_add(self.frame_count(buffer.data_size), Ordering::AcqRel);
        // Wake the renderer: the dummy backend consumes instantly.
        self.update_event.set();
    }

    fn was_buffer_fully_consumed(&self, _buffer: &AudioBuffer) -> bool {
        true
    }

    fn set_volume(&self, volume: f32) {
        *self.volume.lock() = volume;
    }

    fn get_volume(&self) -> f32 {
        *self.volume.lock()
    }

    fn get_played_sample_count(&self) -> u64 {
        self.played_sample_count.load(Ordering::Acquire)
    }

    fn start(&self) {}

    fn stop(&self) {}

    fn prepare_to_close(&self) {}
}

#[cfg(test)]
mod tests {
    use super::DummyHardwareDeviceDriver;
    use crate::common::{AudioBuffer, SampleFormat};
    use crate::integration::{AudioMemoryManager, Direction, HardwareDeviceDriver};
    use parking_lot::Mutex;
    use std::sync::Arc;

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
}
