//! The real host-output backend, built on [`cpal`]. Mirrors the role of the C#
//! SDL2/OpenAL output backends.
//!
//! Queued buffers are converted to interleaved `f32` and pushed into a
//! [`DynamicRingBuffer`]; cpal's high-priority audio callback drains the ring
//! into the device, zero-filling on underflow. Because cpal's `Stream` is not
//! `Send`, every cpal object lives on a dedicated owner thread spawned at
//! `start`; the session shares only the ring buffer and atomic counters with the
//! callback.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::{Condvar, Mutex};

use crate::common::{AudioBuffer, SampleFormat};
use crate::constants::TARGET_SAMPLE_RATE;
use crate::integration::{
    AudioError, AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession,
    ResetEvent,
};

use super::ring_buffer::DynamicRingBuffer;
use super::sample::{read_buffer_samples, to_f32_samples};

/// The cpal-backed hardware-device driver (output only).
pub struct CpalHardwareDeviceDriver {
    update_event: Arc<ResetEvent>,
    pause_event: Arc<ResetEvent>,
    volume: Mutex<f32>,
}

impl CpalHardwareDeviceDriver {
    /// Creates a cpal driver.
    #[must_use]
    pub fn new() -> Self {
        Self {
            update_event: Arc::new(ResetEvent::new(false)),
            pause_event: Arc::new(ResetEvent::new(true)),
            volume: Mutex::new(1.0),
        }
    }

    /// Whether a default host output device is available.
    #[must_use]
    pub fn is_supported() -> bool {
        cpal::default_host().default_output_device().is_some()
    }
}

impl Default for CpalHardwareDeviceDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareDeviceDriver for CpalHardwareDeviceDriver {
    fn open_device_session(
        &self,
        direction: Direction,
        memory_manager: Arc<dyn AudioMemoryManager>,
        sample_format: SampleFormat,
        sample_rate: u32,
        channel_count: u32,
    ) -> Result<Arc<dyn HardwareDeviceSession>, AudioError> {
        if direction != Direction::Output {
            return Err(AudioError::UnsupportedDirection(direction));
        }
        let sample_rate = if sample_rate == 0 {
            TARGET_SAMPLE_RATE
        } else {
            sample_rate
        };
        let channel_count = if channel_count == 0 { 2 } else { channel_count };

        Ok(Arc::new(CpalSession {
            memory_manager,
            sample_format,
            sample_rate,
            channel_count,
            update_event: Arc::clone(&self.update_event),
            ring_buffer: Arc::new(DynamicRingBuffer::default()),
            played_frames: Arc::new(AtomicU64::new(0)),
            written_frames: AtomicU64::new(0),
            queued_buffers: Mutex::new(VecDeque::new()),
            volume: Arc::new(Mutex::new(*self.volume.lock())),
            owner: Mutex::new(None),
        }))
    }

    fn update_required_event(&self) -> Arc<ResetEvent> {
        Arc::clone(&self.update_event)
    }

    fn pause_event(&self) -> Arc<ResetEvent> {
        Arc::clone(&self.pause_event)
    }

    fn supports_direction(&self, direction: Direction) -> bool {
        direction == Direction::Output
    }

    fn supports_sample_rate(&self, _sample_rate: u32) -> bool {
        true
    }

    fn supports_sample_format(&self, sample_format: SampleFormat) -> bool {
        matches!(
            sample_format,
            SampleFormat::PcmInt8
                | SampleFormat::PcmInt16
                | SampleFormat::PcmInt32
                | SampleFormat::PcmFloat
        )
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

/// The owner thread of a running stream and the signal used to stop it.
struct StreamOwner {
    stop: Arc<(Mutex<bool>, Condvar)>,
    handle: std::thread::JoinHandle<()>,
}

/// A cpal output session: a ring buffer fed by `queue_buffer`, drained by the
/// device callback owned by [`StreamOwner`].
struct CpalSession {
    memory_manager: Arc<dyn AudioMemoryManager>,
    sample_format: SampleFormat,
    sample_rate: u32,
    channel_count: u32,
    update_event: Arc<ResetEvent>,
    ring_buffer: Arc<DynamicRingBuffer>,
    played_frames: Arc<AtomicU64>,
    written_frames: AtomicU64,
    /// Pending queued buffers as `(buffer_tag, end_frame)` pairs in FIFO order.
    queued_buffers: Mutex<VecDeque<(u64, u64)>>,
    volume: Arc<Mutex<f32>>,
    owner: Mutex<Option<StreamOwner>>,
}

impl CpalSession {
    /// Spawns the owner thread that builds, plays, and (on stop) drops the cpal
    /// stream. Returns once the stream has been built (or failed to build).
    fn spawn_stream(&self) -> Result<StreamOwner, AudioError> {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let (result_tx, result_rx) = std::sync::mpsc::channel::<Result<(), String>>();

        let ring_buffer = Arc::clone(&self.ring_buffer);
        let played_frames = Arc::clone(&self.played_frames);
        let volume = Arc::clone(&self.volume);
        let update_event = Arc::clone(&self.update_event);
        let channel_count = self.channel_count;
        let sample_rate = self.sample_rate;
        let stop_in_thread = Arc::clone(&stop);

        let handle = std::thread::Builder::new()
            .name("ryujinx-audio-cpal".to_owned())
            .spawn(move || {
                // All cpal objects (host/device/stream -- some not `Send`) live
                // entirely on this thread.
                let stream = build_output_stream(
                    sample_rate,
                    channel_count,
                    ring_buffer,
                    played_frames,
                    volume,
                    update_event,
                );
                let stream = match stream {
                    Ok(stream) => {
                        let _ = result_tx.send(Ok(()));
                        stream
                    }
                    Err(err) => {
                        let _ = result_tx.send(Err(err));
                        return;
                    }
                };
                if let Err(err) = stream.play() {
                    tracing::warn!("cpal stream play failed: {err}");
                }
                // Keep the stream alive until stop is signalled.
                let (lock, cvar) = &*stop_in_thread;
                let mut stopped = lock.lock();
                while !*stopped {
                    cvar.wait(&mut stopped);
                }
                drop(stream);
            })
            .map_err(|e| AudioError::DeviceUnavailable(e.to_string()))?;

        match result_rx.recv() {
            Ok(Ok(())) => Ok(StreamOwner { stop, handle }),
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(AudioError::DeviceUnavailable(err))
            }
            Err(_) => Err(AudioError::DeviceUnavailable(
                "audio owner thread exited".to_owned(),
            )),
        }
    }

    fn frame_count(&self, sample_count: usize) -> u64 {
        (sample_count / self.channel_count.max(1) as usize) as u64
    }
}

impl HardwareDeviceSession for CpalSession {
    fn register_buffer(&self, buffer: &mut AudioBuffer) -> bool {
        read_buffer_samples(self.memory_manager.as_ref(), buffer)
    }

    fn unregister_buffer(&self, _buffer: &AudioBuffer) {}

    fn queue_buffer(&self, buffer: AudioBuffer) {
        let samples = to_f32_samples(self.sample_format, &buffer.data);
        let frames = self.frame_count(samples.len());
        let end_frame = self.written_frames.fetch_add(frames, Ordering::AcqRel) + frames;
        if frames > 0 {
            self.queued_buffers
                .lock()
                .push_back((buffer.buffer_tag, end_frame));
        }
        let mut bytes = Vec::with_capacity(samples.len() * 4);
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        self.ring_buffer.write(&bytes);
    }

    fn was_buffer_fully_consumed(&self, buffer: &AudioBuffer) -> bool {
        let played = self.played_frames.load(Ordering::Acquire);
        let mut queued = self.queued_buffers.lock();
        while let Some(&(_, end_frame)) = queued.front() {
            if end_frame <= played {
                queued.pop_front();
            } else {
                break;
            }
        }
        !queued
            .iter()
            .any(|&(tag, end_frame)| tag == buffer.buffer_tag && end_frame > played)
    }

    fn set_volume(&self, volume: f32) {
        *self.volume.lock() = volume;
    }

    fn get_volume(&self) -> f32 {
        *self.volume.lock()
    }

    fn get_played_sample_count(&self) -> u64 {
        self.played_frames.load(Ordering::Acquire)
    }

    fn start(&self) {
        let mut owner = self.owner.lock();
        if owner.is_none() {
            match self.spawn_stream() {
                Ok(stream_owner) => *owner = Some(stream_owner),
                Err(err) => tracing::warn!("cpal: failed to start output stream: {err}"),
            }
        }
    }

    fn stop(&self) {
        let owner = self.owner.lock().take();
        if let Some(StreamOwner { stop, handle }) = owner {
            {
                let (lock, cvar) = &*stop;
                *lock.lock() = true;
                cvar.notify_all();
            }
            let _ = handle.join();
        }
    }

    fn prepare_to_close(&self) {
        self.ring_buffer.clear();
    }
}

impl Drop for CpalSession {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Builds the f32 output stream on the calling (owner) thread.
fn build_output_stream(
    sample_rate: u32,
    channel_count: u32,
    ring_buffer: Arc<DynamicRingBuffer>,
    played_frames: Arc<AtomicU64>,
    volume: Arc<Mutex<f32>>,
    update_event: Arc<ResetEvent>,
) -> Result<cpal::Stream, String> {
    let device = cpal::default_host()
        .default_output_device()
        .ok_or_else(|| "no default output device".to_owned())?;

    let channels = u16::try_from(channel_count).unwrap_or(2);
    let config = cpal::StreamConfig {
        channels,
        sample_rate,
        buffer_size: cpal::BufferSize::Default,
    };

    let channel_count = channel_count.max(1) as usize;
    let data_callback = move |out: &mut [f32], _: &cpal::OutputCallbackInfo| {
        let mut bytes = vec![0u8; out.len() * 4];
        let read = ring_buffer.read(&mut bytes);
        let filled_samples = read / 4;
        let gain = *volume.lock();
        for (i, slot) in out.iter_mut().enumerate() {
            if i < filled_samples {
                let b = [
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ];
                *slot = f32::from_le_bytes(b) * gain;
            } else {
                *slot = 0.0;
            }
        }
        played_frames.fetch_add((filled_samples / channel_count) as u64, Ordering::AcqRel);
        // Ask the renderer to provide more data.
        update_event.set();
    };
    let error_callback = |err| tracing::warn!("cpal output stream error: {err}");

    device
        .build_output_stream(&config, data_callback, error_callback, None)
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::CpalHardwareDeviceDriver;
    use crate::common::SampleFormat;
    use crate::integration::{AudioMemoryManager, Direction, HardwareDeviceDriver};
    use parking_lot::Mutex;
    use std::sync::Arc;

    struct VecMemory(Mutex<Vec<u8>>);
    impl AudioMemoryManager for VecMemory {
        fn read(&self, address: u64, data: &mut [u8]) {
            let s = usize::try_from(address).unwrap();
            data.copy_from_slice(&self.0.lock()[s..s + data.len()]);
        }
        fn write(&self, _a: u64, _d: &[u8]) {}
    }

    #[test]
    fn driver_capabilities() {
        let driver = CpalHardwareDeviceDriver::new();
        assert!(driver.supports_direction(Direction::Output));
        assert!(!driver.supports_direction(Direction::Input));
        assert!(driver.supports_channel_count(2));
        assert!(!driver.supports_channel_count(4));
        assert!(driver.supports_sample_format(SampleFormat::PcmInt16));
        assert!(!driver.supports_sample_format(SampleFormat::Adpcm));
    }

    #[test]
    fn queue_fills_the_ring_without_a_device() {
        // Without starting the stream, queueing converts and buffers samples --
        // exercisable on headless CI (no audio device needed).
        let driver = CpalHardwareDeviceDriver::new();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(VecMemory(Mutex::new(vec![0u8; 4096])));
        let session = driver
            .open_device_session(Direction::Output, memory, SampleFormat::PcmInt16, 48000, 2)
            .expect("open output session");

        let mut buffer = crate::common::AudioBuffer::new(1, 0x10, 1920);
        assert!(session.register_buffer(&mut buffer));
        let probe = buffer.clone();
        session.queue_buffer(buffer);
        // 1920 bytes PCM16 stereo = 480 frames * 2ch = 960 f32 samples = 3840 bytes.
        assert_eq!(session.get_played_sample_count(), 0);
        // Buffer has NOT played any frames yet -- must NOT report consumed!
        assert!(
            !session.was_buffer_fully_consumed(&probe),
            "queued buffer must not report consumed before its frames play"
        );
    }

    #[test]
    fn rejects_input_direction() {
        let driver = CpalHardwareDeviceDriver::new();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(VecMemory(Mutex::new(vec![0u8; 16])));
        let err = driver
            .open_device_session(Direction::Input, memory, SampleFormat::PcmInt16, 48000, 2)
            .err();
        assert_eq!(
            err,
            Some(crate::integration::AudioError::UnsupportedDirection(
                Direction::Input
            ))
        );
    }
}
