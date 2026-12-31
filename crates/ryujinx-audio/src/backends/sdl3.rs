// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The SDL3 host-output backend. Mirrors the C# SDL2 output backend (and the
//! role of [`super::cpal`]).
//!
//! Queued buffers are converted to interleaved `f32` and pushed into a
//! [`DynamicRingBuffer`]; SDL's audio callback drains the ring into the device
//! stream, zero-filling on underflow. SDL's context objects are not `Send`, so
//! every SDL object lives on a dedicated owner thread spawned at `start`; the
//! session shares only the ring buffer and atomic counters with the callback.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use parking_lot::{Condvar, Mutex};
use sdl3::audio::{AudioCallback, AudioFormat, AudioSpec, AudioStream};

use crate::common::{AudioBuffer, SampleFormat};
use crate::constants::TARGET_SAMPLE_RATE;
use crate::integration::{
    AudioError, AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession,
    ResetEvent,
};

use super::ring_buffer::DynamicRingBuffer;
use super::sample::{read_buffer_samples, to_f32_samples};
use super::time_stretcher::AdaptiveTimeStretcher;

/// The SDL3-backed hardware-device driver (output only).
pub struct Sdl3HardwareDeviceDriver {
    update_event: Arc<ResetEvent>,
    pause_event: Arc<ResetEvent>,
    volume_bits: Arc<AtomicU32>,
}

impl Sdl3HardwareDeviceDriver {
    /// Creates an SDL3 driver.
    #[must_use]
    pub fn new() -> Self {
        Self {
            update_event: Arc::new(ResetEvent::new(false)),
            pause_event: Arc::new(ResetEvent::new(true)),
            volume_bits: Arc::new(AtomicU32::new(1.0f32.to_bits())),
        }
    }

    /// Whether SDL's audio subsystem can be initialised.
    #[must_use]
    pub fn is_supported() -> bool {
        sdl3::init().and_then(|sdl| sdl.audio()).is_ok()
    }
}

impl Default for Sdl3HardwareDeviceDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareDeviceDriver for Sdl3HardwareDeviceDriver {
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

        Ok(Arc::new(Sdl3Session {
            memory_manager,
            sample_format,
            sample_rate,
            channel_count,
            update_event: Arc::clone(&self.update_event),
            ring_buffer: Arc::new(DynamicRingBuffer::default()),
            played_frames: Arc::new(AtomicU64::new(0)),
            written_frames: AtomicU64::new(0),
            queued_buffers: Mutex::new(VecDeque::new()),
            driver_volume_bits: Arc::clone(&self.volume_bits),
            session_volume_bits: Arc::new(AtomicU32::new(1.0f32.to_bits())),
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
                | SampleFormat::PcmInt24
                | SampleFormat::PcmInt32
                | SampleFormat::PcmFloat
        )
    }

    fn supports_channel_count(&self, channel_count: u32) -> bool {
        matches!(channel_count, 1 | 2 | 6)
    }

    fn volume(&self) -> f32 {
        f32::from_bits(self.volume_bits.load(Ordering::Relaxed))
    }

    fn set_volume(&self, volume: f32) {
        let clamped = if volume.is_finite() {
            volume.clamp(0.0, 2.0)
        } else {
            1.0
        };
        self.volume_bits.store(clamped.to_bits(), Ordering::Relaxed);
    }
}

/// The owner thread of a running stream and the signal used to stop it.
struct StreamOwner {
    stop: Arc<(Mutex<bool>, Condvar)>,
    handle: std::thread::JoinHandle<()>,
}

/// An SDL3 output session: a ring buffer fed by `queue_buffer`, drained by the
/// device callback owned by [`StreamOwner`].
struct Sdl3Session {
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
    driver_volume_bits: Arc<AtomicU32>,
    session_volume_bits: Arc<AtomicU32>,
    owner: Mutex<Option<StreamOwner>>,
}

impl Sdl3Session {
    /// Spawns the owner thread that builds, plays, and (on stop) drops the SDL
    /// stream. Returns once the stream has been built (or failed to build).
    fn spawn_stream(&self) -> Result<StreamOwner, AudioError> {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let (result_tx, result_rx) = std::sync::mpsc::channel::<Result<(), String>>();
        let ch = self.channel_count.max(1) as usize;

        let callback = Sdl3Callback {
            ring_buffer: Arc::clone(&self.ring_buffer),
            played_frames: Arc::clone(&self.played_frames),
            driver_volume_bits: Arc::clone(&self.driver_volume_bits),
            session_volume_bits: Arc::clone(&self.session_volume_bits),
            update_event: Arc::clone(&self.update_event),
            channel_count: ch,
            stretcher: AdaptiveTimeStretcher::new(self.sample_rate, self.sample_rate, ch),
            scratch_bytes: vec![0u8; 4096 * ch * 4],
            scratch_f32: Vec::with_capacity(4096 * ch),
            samples_out: vec![0.0f32; 4096 * ch],
        };
        let channel_count = self.channel_count;
        let sample_rate = self.sample_rate;
        let stop_in_thread = Arc::clone(&stop);

        let handle = std::thread::Builder::new()
            .name("ryujinx-audio-sdl3".to_owned())
            .spawn(move || {
                // All SDL objects (Sdl/AudioSubsystem/stream -- not `Send`) live
                // entirely on this thread.
                match build_output_stream(sample_rate, channel_count, callback) {
                    Ok(keep_alive) => {
                        let _ = result_tx.send(Ok(()));
                        let (lock, cvar) = &*stop_in_thread;
                        let mut stopped = lock.lock();
                        while !*stopped {
                            cvar.wait(&mut stopped);
                        }
                        drop(keep_alive);
                    }
                    Err(err) => {
                        let _ = result_tx.send(Err(err));
                    }
                }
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

impl HardwareDeviceSession for Sdl3Session {
    fn register_buffer(&self, buffer: &mut AudioBuffer) -> bool {
        read_buffer_samples(self.memory_manager.as_ref(), buffer)
    }

    fn unregister_buffer(&self, _buffer: &AudioBuffer) {}

    fn queue_buffer(&self, buffer: AudioBuffer) {
        self.queue_buffer_reclaim(buffer);
    }

    fn queue_buffer_reclaim(&self, buffer: AudioBuffer) -> Vec<u8> {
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
        buffer.data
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
        let clamped = if volume.is_finite() {
            volume.clamp(0.0, 2.0)
        } else {
            1.0
        };
        self.session_volume_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    fn get_volume(&self) -> f32 {
        f32::from_bits(self.session_volume_bits.load(Ordering::Relaxed))
    }

    fn get_played_sample_count(&self) -> u64 {
        self.played_frames.load(Ordering::Acquire)
    }

    fn start(&self) {
        let mut owner = self.owner.lock();
        if owner.is_none() {
            match self.spawn_stream() {
                Ok(stream_owner) => *owner = Some(stream_owner),
                Err(err) => tracing::warn!("sdl3: failed to start output stream: {err}"),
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
        self.ring_buffer.clear();
    }

    fn prepare_to_close(&self) {
        self.ring_buffer.clear();
    }
}

impl Drop for Sdl3Session {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The SDL audio callback: drains the ring buffer through the adaptive WSOLA
/// time-stretcher into the device stream with pre-allocated scratch buffers
/// (zero per-callback allocations, bounded latency, clamped DAC samples).
struct Sdl3Callback {
    ring_buffer: Arc<DynamicRingBuffer>,
    played_frames: Arc<AtomicU64>,
    driver_volume_bits: Arc<AtomicU32>,
    session_volume_bits: Arc<AtomicU32>,
    update_event: Arc<ResetEvent>,
    channel_count: usize,
    stretcher: AdaptiveTimeStretcher,
    scratch_bytes: Vec<u8>,
    scratch_f32: Vec<f32>,
    samples_out: Vec<f32>,
}

impl AudioCallback<f32> for Sdl3Callback {
    fn callback(&mut self, stream: &mut AudioStream, requested: i32) {
        let len = usize::try_from(requested).unwrap_or(0); // f32 samples wanted
        if len == 0 {
            return;
        }
        let ch = self.channel_count.max(1);
        let frame_bytes = ch * 4;
        let avail_bytes = self.ring_buffer.len();
        if avail_bytes >= frame_bytes {
            let to_read = (avail_bytes / frame_bytes) * frame_bytes;
            if self.scratch_bytes.len() < to_read {
                self.scratch_bytes.resize(to_read, 0);
            }
            let read = self.ring_buffer.read(&mut self.scratch_bytes[..to_read]);
            let sample_count = (read / frame_bytes) * ch;
            self.scratch_f32.clear();
            for i in 0..sample_count {
                let off = i * 4;
                self.scratch_f32.push(f32::from_le_bytes([
                    self.scratch_bytes[off],
                    self.scratch_bytes[off + 1],
                    self.scratch_bytes[off + 2],
                    self.scratch_bytes[off + 3],
                ]));
            }
            self.stretcher.push_input(&self.scratch_f32);
        }

        let frames_requested = len / ch;
        let dropped_frames = self.stretcher.trim_excess_backlog();
        self.stretcher.update_ratio(
            self.stretcher.total_buffered_frames(),
            frames_requested,
            true,
        );

        let aligned_len = frames_requested * ch;
        if self.samples_out.len() < len {
            self.samples_out.resize(len, 0.0);
        }
        let consumed_frames = self
            .stretcher
            .process(&mut self.samples_out[..aligned_len], true);
        if aligned_len < len {
            self.samples_out[aligned_len..len].fill(0.0);
        }

        let driver_gain = f32::from_bits(self.driver_volume_bits.load(Ordering::Relaxed));
        let session_gain = f32::from_bits(self.session_volume_bits.load(Ordering::Relaxed));
        let gain = (driver_gain * session_gain).clamp(0.0, 2.0);
        for slot in &mut self.samples_out[..len] {
            let s = *slot * gain;
            *slot = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        let _ = stream.put_data_f32(&self.samples_out[..len]);
        let total_advanced = (consumed_frames + dropped_frames) as u64;
        if total_advanced > 0 {
            self.played_frames
                .fetch_add(total_advanced, Ordering::AcqRel);
        }
        // Ask the renderer to provide more data.
        self.update_event.set();
    }
}

/// What the owner thread must keep alive for the stream to play: the SDL context,
/// the audio subsystem, and the callback-driven stream.
type StreamKeepAlive = (
    sdl3::Sdl,
    sdl3::AudioSubsystem,
    sdl3::audio::AudioStreamWithCallback<Sdl3Callback>,
);

/// Builds and starts the SDL callback stream on the calling (owner) thread.
fn build_output_stream(
    sample_rate: u32,
    channel_count: u32,
    callback: Sdl3Callback,
) -> Result<StreamKeepAlive, String> {
    let sdl = sdl3::init().map_err(|e| e.to_string())?;
    let audio = sdl.audio().map_err(|e| e.to_string())?;
    let device = audio.default_playback_device();
    let spec = AudioSpec::new(
        Some(i32::try_from(sample_rate).unwrap_or(48000)),
        Some(i32::try_from(channel_count).unwrap_or(2)),
        Some(AudioFormat::f32_sys()),
    );
    let stream = device
        .open_playback_stream_with_callback(&spec, callback)
        .map_err(|e| e.to_string())?;
    stream.resume().map_err(|e| e.to_string())?;
    Ok((sdl, audio, stream))
}

#[cfg(test)]
mod tests {
    use super::Sdl3HardwareDeviceDriver;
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
        let driver = Sdl3HardwareDeviceDriver::new();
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
        let driver = Sdl3HardwareDeviceDriver::new();
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(VecMemory(Mutex::new(vec![0u8; 4096])));
        let session = driver
            .open_device_session(Direction::Output, memory, SampleFormat::PcmInt16, 48000, 2)
            .expect("open output session");

        let mut buffer = crate::common::AudioBuffer::new(1, 0x10, 1920);
        assert!(session.register_buffer(&mut buffer));
        session.queue_buffer(buffer);
        assert_eq!(session.get_played_sample_count(), 0);
    }

    #[test]
    fn rejects_input_direction() {
        let driver = Sdl3HardwareDeviceDriver::new();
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
