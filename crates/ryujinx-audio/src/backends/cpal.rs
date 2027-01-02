// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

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
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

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
use super::time_stretcher::AdaptiveTimeStretcher;

/// The cpal-backed hardware-device driver (output only).
pub struct CpalHardwareDeviceDriver {
    update_event: Arc<ResetEvent>,
    pause_event: Arc<ResetEvent>,
    /// Shared master volume (`f32::to_bits`) so live driver volume changes reach
    /// every open session lock-free on the real-time audio callback thread.
    volume_bits: Arc<AtomicU32>,
    preferred_device: Option<String>,
    time_stretching: Arc<AtomicBool>,
}

impl CpalHardwareDeviceDriver {
    /// Creates a cpal driver using the default output device and adaptive
    /// WSOLA time-stretching enabled.
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(None, true)
    }

    /// Creates a cpal driver with an optional preferred host output device name
    /// and configurable WSOLA adaptive time-stretching.
    #[must_use]
    pub fn with_options(preferred_device: Option<String>, time_stretching: bool) -> Self {
        Self {
            update_event: Arc::new(ResetEvent::new(false)),
            pause_event: Arc::new(ResetEvent::new(true)),
            volume_bits: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            preferred_device: preferred_device.filter(|s| !s.trim().is_empty()),
            time_stretching: Arc::new(AtomicBool::new(time_stretching)),
        }
    }

    /// Toggles adaptive WSOLA audio time-stretching at runtime.
    pub fn set_time_stretching(&self, enabled: bool) {
        self.time_stretching.store(enabled, Ordering::Relaxed);
    }

    /// Lists available host audio output device names for Settings UI selection.
    #[must_use]
    pub fn list_output_devices() -> Vec<String> {
        let host = cpal::default_host();
        let Ok(devices) = host.output_devices() else {
            return Vec::new();
        };
        let mut names = Vec::new();
        for dev in devices {
            if let Ok(desc) = dev.description() {
                let name = desc.name().to_owned();
                if !name.is_empty() && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        names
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
            pacing: Arc::new(QueuePacing::default()),
            driver_volume_bits: Arc::clone(&self.volume_bits),
            session_volume_bits: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            preferred_device: self.preferred_device.clone(),
            time_stretching: Arc::clone(&self.time_stretching),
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

/// Control flags shared between [`CpalSession`] and its stream owner thread.
#[derive(Default)]
struct StreamControl {
    stop: bool,
    stream_lost: bool,
}

/// How deep the guest keeps its queue.
#[derive(Default)]
struct QueuePacing {
    /// The guest waits for a buffer to be released before it queues another.
    by_release: AtomicBool,
    /// The most buffers that were ever queued at once.
    peak_buffers: AtomicUsize,
    /// Frames such a guest keeps queued: its peak, less the buffer being played.
    depth_frames: AtomicUsize,
}

impl QueuePacing {
    /// Records that `buffers` buffers are queued, the last one `frames` long.
    fn queued(&self, buffers: usize, frames: u64) {
        let peak = self.peak_buffers.fetch_max(buffers, Ordering::Relaxed);
        let frames = usize::try_from(frames).unwrap_or(usize::MAX);
        let depth = peak.max(buffers).saturating_sub(1).saturating_mul(frames);
        self.depth_frames.store(depth, Ordering::Relaxed);
    }

    /// Frames the guest can be relied on to keep queued, or `usize::MAX` when
    /// nothing limits it.
    fn reliable_frames(&self) -> usize {
        if self.by_release.load(Ordering::Relaxed) {
            self.depth_frames.load(Ordering::Relaxed)
        } else {
            usize::MAX
        }
    }
}

/// Shared handles handed to the cpal audio callback and owner thread.
#[derive(Clone)]
struct StreamShared {
    ring_buffer: Arc<DynamicRingBuffer>,
    played_frames: Arc<AtomicU64>,
    pacing: Arc<QueuePacing>,
    driver_volume_bits: Arc<AtomicU32>,
    session_volume_bits: Arc<AtomicU32>,
    time_stretching: Arc<AtomicBool>,
    update_event: Arc<ResetEvent>,
    control: Arc<(Mutex<StreamControl>, Condvar)>,
}

/// Waits before each attempt to replace a lost stream; the last one repeats.
const REOPEN_BACKOFF: [Duration; 4] = [
    Duration::ZERO,
    Duration::from_millis(50),
    Duration::from_millis(250),
    Duration::from_secs(1),
];
/// How long a stream has to run for its loss to start the backoff over, so one
/// that fails as soon as it opens is not reopened in a tight loop.
const STABLE_STREAM: Duration = Duration::from_secs(1);

/// Paces the attempts to get a host output stream back.
#[derive(Default)]
struct ReopenBackoff {
    attempts: usize,
}

impl ReopenBackoff {
    /// Notes that a stream was lost after running for `ran_for`.
    fn stream_lost(&mut self, ran_for: Duration) {
        if ran_for >= STABLE_STREAM {
            self.attempts = 0;
        }
    }

    /// Notes that no stream could be opened; retrying at once would not help.
    fn open_failed(&mut self) {
        self.attempts = self.attempts.max(1);
    }

    /// How long to wait before the next attempt.
    fn next_delay(&mut self) -> Duration {
        let delay = REOPEN_BACKOFF[self.attempts.min(REOPEN_BACKOFF.len() - 1)];
        self.attempts = self.attempts.saturating_add(1);
        delay
    }
}

/// Whether `err` means the stream has to be replaced. ALSA also reports every
/// underrun, which it has already recovered from by then.
const fn is_stream_loss(err: &cpal::StreamError) -> bool {
    !matches!(err, cpal::StreamError::BufferUnderrun)
}

/// The stream's error callback: wakes the owner thread when the stream is gone.
fn handle_stream_error(control: &(Mutex<StreamControl>, Condvar), err: &cpal::StreamError) {
    if !is_stream_loss(err) {
        tracing::debug!("cpal output stream underrun");
        return;
    }
    let (lock, cvar) = control;
    // A dead stream may keep reporting until it is dropped.
    if !std::mem::replace(&mut lock.lock().stream_lost, true) {
        tracing::warn!("cpal output stream error: {err}");
        cvar.notify_all();
    }
}

/// Keeps a stream from `open` running until the session stops, and paces the
/// session in software while there is none so guest audio buffers never stall.
fn run_stream_owner<S>(
    shared: &StreamShared,
    sample_rate: u32,
    frame_bytes: usize,
    mut open: impl FnMut() -> Result<S, String>,
) {
    let (lock, cvar) = &*shared.control;
    let mut backoff = ReopenBackoff::default();
    let mut warned = false;
    while !lock.lock().stop {
        match open() {
            Ok(stream) => {
                warned = false;
                let opened_at = Instant::now();
                let mut state = lock.lock();
                while !state.stop && !state.stream_lost {
                    cvar.wait(&mut state);
                }
                drop(state);
                // Waits for the callback thread, which may need the lock to
                // report another error. Only then is `stream_lost` free to
                // describe the next stream.
                drop(stream);
                lock.lock().stream_lost = false;
                backoff.stream_lost(opened_at.elapsed());
            }
            Err(err) => {
                if !warned {
                    warned = true;
                    tracing::warn!(
                        "cpal: host output unavailable ({err}); pacing in software until device returns"
                    );
                }
                backoff.open_failed();
            }
        }
        pace_in_software(shared, sample_rate, frame_bytes, backoff.next_delay());
    }
}

/// Stands in for the host device for `duration`, or until the session stops:
/// drains the ring buffer at 1x real-time `sample_rate`.
fn pace_in_software(
    shared: &StreamShared,
    sample_rate: u32,
    frame_bytes: usize,
    duration: Duration,
) {
    let (lock, cvar) = &*shared.control;
    let started = Instant::now();
    let mut last_tick = started;
    let mut frac_frames_ns: u128 = 0;
    let mut scratch = Vec::new();
    while started.elapsed() < duration {
        {
            let mut state = lock.lock();
            if !state.stop {
                let _ = cvar.wait_for(&mut state, Duration::from_millis(10));
            }
            if state.stop {
                return;
            }
        }
        let now = Instant::now();
        let elapsed_ns = now.duration_since(last_tick).as_nanos();
        last_tick = now;
        frac_frames_ns =
            frac_frames_ns.saturating_add(elapsed_ns.saturating_mul(u128::from(sample_rate)));
        let frames_due = usize::try_from(frac_frames_ns / 1_000_000_000).unwrap_or(usize::MAX);
        frac_frames_ns %= 1_000_000_000;
        if frames_due > 0 {
            let bytes_due = frames_due.saturating_mul(frame_bytes).min(1 << 20);
            if scratch.len() < bytes_due {
                scratch.resize(bytes_due, 0);
            }
            let read = shared.ring_buffer.read(&mut scratch[..bytes_due]);
            shared
                .played_frames
                .fetch_add((read / frame_bytes) as u64, Ordering::AcqRel);
            shared.update_event.set();
        }
    }
}

/// The owner thread of a running stream and the signal used to stop it.
struct StreamOwner {
    control: Arc<(Mutex<StreamControl>, Condvar)>,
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
    pacing: Arc<QueuePacing>,
    driver_volume_bits: Arc<AtomicU32>,
    session_volume_bits: Arc<AtomicU32>,
    preferred_device: Option<String>,
    time_stretching: Arc<AtomicBool>,
    owner: Mutex<Option<StreamOwner>>,
}

impl CpalSession {
    /// Spawns the owner thread that builds, plays, and (on stop) drops the cpal
    /// stream. Returns immediately so callers holding kernel/IPC locks (e.g.
    /// `AudioRenderer::Start`) never stall waiting on OS audio device bring-up
    /// (WASAPI initialization can take 100+ ms on Windows).
    fn spawn_stream(&self) -> Result<StreamOwner, AudioError> {
        let shared = self.stream_shared();
        let control = Arc::clone(&shared.control);
        let channel_count = self.channel_count;
        let sample_rate = self.sample_rate;
        let preferred_device = self.preferred_device.clone();

        let handle = std::thread::Builder::new()
            .name("ryujinx-audio-cpal".to_owned())
            .spawn(move || {
                let frame_bytes = (channel_count.max(1) as usize) * 4;
                // All cpal objects (host/device/stream -- some not `Send`) live
                // entirely on this thread.
                run_stream_owner(&shared, sample_rate, frame_bytes, || {
                    let stream = build_output_stream(
                        sample_rate,
                        channel_count,
                        preferred_device.as_deref(),
                        shared.clone(),
                    )?;
                    stream.play().map_err(|e| e.to_string())?;
                    Ok(stream)
                });
            })
            .map_err(|e| AudioError::DeviceUnavailable(e.to_string()))?;

        Ok(StreamOwner { control, handle })
    }

    /// The handles a new stream shares with this session.
    fn stream_shared(&self) -> StreamShared {
        StreamShared {
            ring_buffer: Arc::clone(&self.ring_buffer),
            played_frames: Arc::clone(&self.played_frames),
            pacing: Arc::clone(&self.pacing),
            driver_volume_bits: Arc::clone(&self.driver_volume_bits),
            session_volume_bits: Arc::clone(&self.session_volume_bits),
            time_stretching: Arc::clone(&self.time_stretching),
            update_event: Arc::clone(&self.update_event),
            control: Arc::default(),
        }
    }

    fn frame_count(&self, sample_count: usize) -> u64 {
        (sample_count / self.channel_count.max(1) as usize) as u64
    }

    /// Empties the ring buffer, counting its frames as played: a buffer is only
    /// released once its last frame was, and these never will be.
    fn discard_ring(&self) {
        let frame_bytes = (self.channel_count.max(1) as usize) * 4;
        let mut scratch = vec![0; frame_bytes * 1024];
        loop {
            let read = self.ring_buffer.read(&mut scratch);
            if read == 0 {
                break;
            }
            self.played_frames
                .fetch_add((read / frame_bytes) as u64, Ordering::AcqRel);
        }
        self.update_event.set();
    }
}

impl HardwareDeviceSession for CpalSession {
    fn register_buffer(&self, buffer: &mut AudioBuffer) -> bool {
        read_buffer_samples(self.memory_manager.as_ref(), buffer)
    }

    fn unregister_buffer(&self, buffer: &AudioBuffer) {
        self.queued_buffers
            .lock()
            .retain(|&(tag, _)| tag != buffer.buffer_tag);
    }

    fn queue_buffer(&self, buffer: AudioBuffer) {
        self.queue_buffer_reclaim(buffer);
    }

    fn queue_buffer_reclaim(&self, buffer: AudioBuffer) -> Vec<u8> {
        let samples = to_f32_samples(self.sample_format, &buffer.data);
        let frames = self.frame_count(samples.len());
        let end_frame = self.written_frames.fetch_add(frames, Ordering::AcqRel) + frames;
        if frames > 0 {
            let played = self.played_frames.load(Ordering::Acquire);
            let mut queued = self.queued_buffers.lock();
            while let Some(&(_, front_end)) = queued.front() {
                if front_end <= played {
                    queued.pop_front();
                } else {
                    break;
                }
            }
            queued.push_back((buffer.buffer_tag, end_frame));
            self.pacing.queued(queued.len(), frames);
        }
        let mut bytes = Vec::with_capacity(samples.len() * 4);
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        self.ring_buffer.write(&bytes);
        buffer.data
    }

    fn was_buffer_fully_consumed(&self, buffer: &AudioBuffer) -> bool {
        self.pacing.by_release.store(true, Ordering::Relaxed);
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
                Err(err) => tracing::warn!("cpal: failed to start output stream: {err}"),
            }
        }
    }

    fn stop(&self) {
        let owner = self.owner.lock().take();
        if let Some(StreamOwner { control, handle }) = owner {
            {
                let (lock, cvar) = &*control;
                lock.lock().stop = true;
                cvar.notify_all();
            }
            let _ = handle.join();
        }
        self.discard_ring();
    }

    fn prepare_to_close(&self) {
        self.discard_ring();
    }
}

impl Drop for CpalSession {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Mixes one guest frame (`in_ch` channels) into `out` (`out_ch` channels) with
/// volume `gain`. Downmixes 5.1 (`FL, FR, FC, LFE, RL, RR`) cleanly to stereo
/// when the host output device has fewer channels than the guest requested.
fn remix_frame(src: &[f32], dst: &mut [f32], gain: f32) {
    const CENTER_SURROUND_COEFF: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let in_ch = src.len();
    let out_ch = dst.len();
    if in_ch == out_ch {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * gain;
        }
    } else if in_ch == 6 && out_ch == 2 {
        // Standard ITU-R BS.775 5.1 -> stereo downmix (FL, FR, FC, LFE, RL, RR)
        // with LFE (-6 dB * 0.707) and headroom normalization to prevent hard clipping.
        const LFE_COEFF: f32 = 0.5 * CENTER_SURROUND_COEFF;
        const NORM: f32 = 1.0 / (1.0 + 2.0 * CENTER_SURROUND_COEFF + LFE_COEFF);
        let center_lfe = src[2].mul_add(CENTER_SURROUND_COEFF, src[3] * LFE_COEFF);
        let left = src[4].mul_add(CENTER_SURROUND_COEFF, src[0] + center_lfe) * NORM;
        let right = src[5].mul_add(CENTER_SURROUND_COEFF, src[1] + center_lfe) * NORM;
        dst[0] = left.clamp(-1.0, 1.0) * gain;
        dst[1] = right.clamp(-1.0, 1.0) * gain;
    } else if in_ch == 1 {
        let sample = src[0] * gain;
        dst.fill(sample);
    } else if in_ch == 2 && out_ch == 1 {
        dst[0] = f32::midpoint(src[0], src[1]) * gain;
    } else {
        for (i, d) in dst.iter_mut().enumerate() {
            *d = src.get(i).copied().unwrap_or(0.0) * gain;
        }
    }
}

/// The data callback of one stream: drains the ring buffer through a
/// zero-allocation [`AdaptiveTimeStretcher`] and remixes into the host's
/// channel count if needed.
struct StreamRenderer {
    shared: StreamShared,
    guest_channels: usize,
    out_channels: usize,
    stretcher: AdaptiveTimeStretcher,
    scratch_bytes: Vec<u8>,
    scratch_f32: Vec<f32>,
    stretched_out: Vec<f32>,
}

impl StreamRenderer {
    fn new(
        guest_sample_rate: u32,
        host_sample_rate: u32,
        guest_channels: usize,
        out_channels: usize,
        shared: StreamShared,
    ) -> Self {
        // Pre-allocated scratch buffers eliminate heap allocations on the real-time
        // WASAPI/CoreAudio callback thread.
        Self {
            shared,
            guest_channels,
            out_channels,
            stretcher: AdaptiveTimeStretcher::new(
                guest_sample_rate,
                host_sample_rate,
                guest_channels,
            ),
            scratch_bytes: vec![0u8; 4096 * guest_channels * 4],
            scratch_f32: vec![0.0f32; 4096 * guest_channels],
            stretched_out: vec![0.0f32; 4096 * guest_channels],
        }
    }

    /// Fills `out`, one host callback's worth of interleaved frames.
    fn render(&mut self, out: &mut [f32]) {
        let Self {
            shared,
            stretcher,
            scratch_bytes,
            scratch_f32,
            stretched_out,
            ..
        } = self;
        let guest_channels = self.guest_channels;
        let out_channels = self.out_channels;
        let frames_requested = out.len() / out_channels;
        if frames_requested == 0 {
            return;
        }
        let stretch_on = shared.time_stretching.load(Ordering::Relaxed);
        let frame_bytes = guest_channels * 4;

        // Pull all currently queued guest audio from the ring buffer into the
        // stretcher so its latency controller sees the true backlog.
        let avail_bytes = shared.ring_buffer.len();
        if avail_bytes >= frame_bytes {
            let to_read = (avail_bytes / frame_bytes) * frame_bytes;
            if scratch_bytes.len() < to_read {
                scratch_bytes.resize(to_read, 0);
            }
            let read = shared.ring_buffer.read(&mut scratch_bytes[..to_read]);
            let sample_count = (read / frame_bytes) * guest_channels;
            scratch_f32.clear();
            scratch_f32.reserve(sample_count);
            for i in 0..sample_count {
                let off = i * 4;
                scratch_f32.push(f32::from_le_bytes([
                    scratch_bytes[off],
                    scratch_bytes[off + 1],
                    scratch_bytes[off + 2],
                    scratch_bytes[off + 3],
                ]));
            }
            stretcher.push_input(scratch_f32);
        }

        let dropped_frames = stretcher.trim_excess_backlog();
        stretcher.set_queue_depth(shared.pacing.reliable_frames());
        stretcher.update_ratio(
            stretcher.total_buffered_frames(),
            frames_requested,
            stretch_on,
        );

        let guest_out_samples = frames_requested * guest_channels;
        if stretched_out.len() < guest_out_samples {
            stretched_out.resize(guest_out_samples, 0.0);
        }
        let consumed_frames =
            stretcher.process(&mut stretched_out[..guest_out_samples], stretch_on);

        let driver_gain = f32::from_bits(shared.driver_volume_bits.load(Ordering::Relaxed));
        let session_gain = f32::from_bits(shared.session_volume_bits.load(Ordering::Relaxed));
        let gain = (driver_gain * session_gain).clamp(0.0, 2.0);
        if guest_channels == out_channels {
            for (dst, &src) in out
                .iter_mut()
                .zip(stretched_out[..guest_out_samples].iter())
            {
                let s = src * gain;
                *dst = if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
            }
        } else {
            for frame in 0..frames_requested {
                let src = &stretched_out[frame * guest_channels..(frame + 1) * guest_channels];
                let dst = &mut out[frame * out_channels..(frame + 1) * out_channels];
                remix_frame(src, dst, gain);
                for s in dst.iter_mut() {
                    *s = if s.is_finite() {
                        s.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        }

        let total_advanced = (consumed_frames + dropped_frames) as u64;
        if total_advanced > 0 {
            shared
                .played_frames
                .fetch_add(total_advanced, Ordering::AcqRel);
        }
        // Ask the renderer to provide more data.
        shared.update_event.set();
    }
}

impl Drop for StreamRenderer {
    /// Counts the backlog that dies with the stream as played, or the buffers it
    /// came from would never be released.
    fn drop(&mut self) {
        let lost = self.stretcher.buffered_input_frames() as u64;
        if lost > 0 {
            self.shared.played_frames.fetch_add(lost, Ordering::AcqRel);
            self.shared.update_event.set();
        }
    }
}

/// Builds a cpal f32 stream targeting `out_config`, fed by a [`StreamRenderer`].
fn build_stream_with_config(
    device: &cpal::Device,
    out_config: &cpal::StreamConfig,
    guest_sample_rate: u32,
    guest_channels: usize,
    shared: StreamShared,
) -> Result<cpal::Stream, String> {
    let control = Arc::clone(&shared.control);
    let mut renderer = StreamRenderer::new(
        guest_sample_rate,
        out_config.sample_rate,
        guest_channels,
        usize::from(out_config.channels).max(1),
        shared,
    );
    let data_callback = move |out: &mut [f32], _: &cpal::OutputCallbackInfo| renderer.render(out);
    let error_callback = move |err| handle_stream_error(&control, &err);

    device
        .build_output_stream(out_config, data_callback, error_callback, None)
        .map_err(|e| e.to_string())
}

/// Resolves the preferred host output device by name, falling back to the
/// system default output device if unspecified or disconnected.
fn select_output_device(preferred_name: Option<&str>) -> Result<cpal::Device, String> {
    let host = cpal::default_host();
    if let Some(target) = preferred_name.filter(|s| !s.trim().is_empty()) {
        if let Ok(devices) = host.output_devices() {
            for dev in devices {
                if let Ok(desc) = dev.description() {
                    if desc.name().eq_ignore_ascii_case(target) {
                        return Ok(dev);
                    }
                }
            }
        }
    }
    host.default_output_device()
        .ok_or_else(|| "no default output device".to_owned())
}

/// Builds the f32 output stream on the calling (owner) thread, falling back to
/// the host device's default channel count / sample rate if the guest's exact
/// stream format (e.g. 6-channel 5.1 on a stereo laptop) is unsupported.
fn build_output_stream(
    sample_rate: u32,
    channel_count: u32,
    preferred_device: Option<&str>,
    shared: StreamShared,
) -> Result<cpal::Stream, String> {
    let device = select_output_device(preferred_device)?;

    let guest_channels = channel_count.max(1) as usize;
    let requested = cpal::StreamConfig {
        channels: u16::try_from(channel_count).unwrap_or(2),
        sample_rate,
        buffer_size: cpal::BufferSize::Default,
    };

    match build_stream_with_config(
        &device,
        &requested,
        sample_rate,
        guest_channels,
        shared.clone(),
    ) {
        Ok(stream) => Ok(stream),
        Err(primary_err) => {
            let Ok(default_cfg) = device.default_output_config() else {
                return Err(primary_err);
            };
            let fallback = cpal::StreamConfig {
                channels: default_cfg.channels(),
                sample_rate: default_cfg.sample_rate(),
                buffer_size: cpal::BufferSize::Default,
            };
            if fallback.channels == requested.channels
                && fallback.sample_rate == requested.sample_rate
            {
                return Err(primary_err);
            }
            tracing::info!(
                requested_channels = requested.channels,
                requested_rate = requested.sample_rate,
                fallback_channels = fallback.channels,
                fallback_rate = fallback.sample_rate,
                "cpal: falling back to host default output config"
            );
            build_stream_with_config(&device, &fallback, sample_rate, guest_channels, shared)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CpalHardwareDeviceDriver, CpalSession, QueuePacing, ReopenBackoff, StreamRenderer,
        StreamShared, handle_stream_error, run_stream_owner,
    };
    use crate::common::{AudioBuffer, SampleFormat};
    use crate::integration::{
        AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession, ResetEvent,
    };
    use crate::session::{AudioDeviceSession, SignalCounter};
    use parking_lot::Mutex;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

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

    #[test]
    fn remix_six_channel_to_stereo_downmixes_cleanly() {
        let src = [0.25, -0.25, 0.5, 0.1, 0.2, -0.4];
        let mut dst = [0.0f32; 2];
        super::remix_frame(&src, &mut dst, 0.5);
        let c_s = std::f32::consts::FRAC_1_SQRT_2;
        let lfe_c = 0.5 * c_s;
        let norm = 1.0 / (2.0f32.mul_add(c_s, 1.0) + lfe_c);
        let center_lfe = 0.5f32.mul_add(c_s, 0.1 * lfe_c);
        let expected_l = 0.2f32.mul_add(c_s, 0.25 + center_lfe) * norm * 0.5;
        let expected_r = (-0.4f32).mul_add(c_s, -0.25 + center_lfe) * norm * 0.5;
        assert!((dst[0] - expected_l).abs() < 1e-6);
        assert!((dst[1] - expected_r).abs() < 1e-6);
    }

    #[test]
    fn remix_stereo_to_mono_keeps_both_channels() {
        let mut dst = [0.0f32; 1];
        super::remix_frame(&[0.5, 0.25], &mut dst, 1.0);
        assert!((dst[0] - 0.375).abs() < 1e-6);
        // A sound panned hard right used to vanish.
        super::remix_frame(&[0.0, 0.8], &mut dst, 0.5);
        assert!((dst[0] - 0.2).abs() < 1e-6);
    }

    /// A 48 kHz stereo PCM16 session without a stream.
    fn session() -> CpalSession {
        CpalSession {
            memory_manager: Arc::new(VecMemory(Mutex::new(vec![0x10; 8192]))),
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48_000,
            channel_count: 2,
            update_event: Arc::new(ResetEvent::new(false)),
            ring_buffer: Arc::new(super::DynamicRingBuffer::default()),
            played_frames: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            written_frames: std::sync::atomic::AtomicU64::new(0),
            queued_buffers: Mutex::new(std::collections::VecDeque::new()),
            pacing: Arc::new(QueuePacing::default()),
            driver_volume_bits: Arc::new(std::sync::atomic::AtomicU32::new(1.0f32.to_bits())),
            session_volume_bits: Arc::new(std::sync::atomic::AtomicU32::new(1.0f32.to_bits())),
            preferred_device: None,
            time_stretching: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            owner: Mutex::new(None),
        }
    }

    /// Queues `count` buffers of `frames` frames tagged from `first_tag` on.
    fn queue(session: &CpalSession, first_tag: u64, count: u64, frames: u64) -> Vec<AudioBuffer> {
        (first_tag..first_tag + count)
            .map(|tag| {
                let mut buffer = AudioBuffer::new(tag, 0x10, frames * 4);
                assert!(session.register_buffer(&mut buffer));
                session.queue_buffer(buffer.clone());
                buffer
            })
            .collect()
    }

    fn backend_error() -> cpal::StreamError {
        cpal::StreamError::BackendSpecific {
            err: cpal::BackendSpecificError {
                description: "test".to_owned(),
            },
        }
    }

    #[test]
    fn only_a_dead_stream_counts_as_lost() {
        let shared = session().stream_shared();
        for _ in 0..3 {
            handle_stream_error(&shared.control, &cpal::StreamError::BufferUnderrun);
        }
        assert!(!shared.control.0.lock().stream_lost);
        for err in [
            cpal::StreamError::DeviceNotAvailable,
            cpal::StreamError::StreamInvalidated,
            backend_error(),
        ] {
            shared.control.0.lock().stream_lost = false;
            handle_stream_error(&shared.control, &err);
            assert!(shared.control.0.lock().stream_lost, "{err}");
        }
    }

    #[test]
    fn reopening_backs_off_and_starts_over_after_a_stable_stream() {
        let ms = Duration::from_millis;
        let mut backoff = ReopenBackoff::default();
        // A lost stream is replaced at once, then ever more slowly.
        backoff.stream_lost(ms(5_000));
        assert_eq!(backoff.next_delay(), ms(0));
        for expected in [50, 250, 1000, 1000] {
            backoff.open_failed();
            assert_eq!(backoff.next_delay(), ms(expected));
        }
        // One that dies right away does not start a tight loop.
        backoff.stream_lost(ms(20));
        assert_eq!(backoff.next_delay(), ms(1000));
        backoff.stream_lost(ms(1_000));
        assert_eq!(backoff.next_delay(), ms(0));
        // Without a device there is nothing to gain from retrying at once.
        let mut backoff = ReopenBackoff::default();
        backoff.open_failed();
        assert_eq!(backoff.next_delay(), ms(50));
    }

    #[test]
    fn a_lost_stream_is_reopened_at_once_and_an_underrun_is_not() {
        /// Reports one more error while it is dropped, like a callback thread
        /// that is still running.
        struct FakeStream(StreamShared);
        impl Drop for FakeStream {
            fn drop(&mut self) {
                handle_stream_error(&self.0.control, &cpal::StreamError::StreamInvalidated);
            }
        }

        let shared = session().stream_shared();
        let opened = Arc::new(AtomicUsize::new(0));
        let wait_for = |count: usize| {
            let started = Instant::now();
            while opened.load(Ordering::Acquire) < count {
                assert!(
                    started.elapsed() < Duration::from_secs(30),
                    "no stream {count}"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            started.elapsed()
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                run_stream_owner(&shared, 48_000, 8, || {
                    opened.fetch_add(1, Ordering::AcqRel);
                    Ok(FakeStream(shared.clone()))
                });
            });
            wait_for(1);
            for _ in 0..5 {
                handle_stream_error(&shared.control, &cpal::StreamError::BufferUnderrun);
            }
            std::thread::sleep(Duration::from_millis(50));
            assert_eq!(opened.load(Ordering::Acquire), 1);

            handle_stream_error(&shared.control, &cpal::StreamError::DeviceNotAvailable);
            let gap = wait_for(2);
            assert!(gap < Duration::from_millis(900), "reopened after {gap:?}");
            // The error reported during the drop was about the old stream.
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(opened.load(Ordering::Acquire), 2);

            shared.control.0.lock().stop = true;
            shared.control.1.notify_all();
        });
    }

    #[test]
    fn a_session_without_a_device_plays_in_real_time_until_one_returns() {
        let session = session();
        let buffers = queue(&session, 1, 2, 240);
        let shared = session.stream_shared();
        let mut attempts = 0;
        run_stream_owner(&shared, 48_000, 8, || {
            attempts += 1;
            if attempts < 3 {
                return Err("unplugged".to_owned());
            }
            shared.control.0.lock().stop = true;
            Ok(())
        });
        assert_eq!(attempts, 3);
        // 50 + 250 ms of software pacing covers the 10 ms that were queued.
        assert!(buffers.iter().all(|b| session.was_buffer_fully_consumed(b)));
    }

    #[test]
    fn a_dropped_stream_releases_the_buffers_it_had_taken() {
        let session = session();
        let buffers = queue(&session, 1, 4, 1024);
        let mut renderer = StreamRenderer::new(48_000, 48_000, 2, 2, session.stream_shared());
        renderer.render(&mut [0.0; 480 * 2]);
        // The stretcher took everything and played some of the first buffer.
        assert!(session.ring_buffer.is_empty());
        assert!(renderer.stretcher.buffered_input_frames() > 3000);
        assert!(!session.was_buffer_fully_consumed(&buffers[0]));

        session.update_event.reset();
        drop(renderer);
        assert_eq!(session.get_played_sample_count(), 4 * 1024);
        assert!(buffers.iter().all(|b| session.was_buffer_fully_consumed(b)));
        assert!(session.update_event.is_set());

        // The next stream carries on from there.
        let buffers = queue(&session, 5, 1, 480);
        assert!(!session.was_buffer_fully_consumed(&buffers[0]));
        let mut renderer = StreamRenderer::new(48_000, 48_000, 2, 2, session.stream_shared());
        renderer.render(&mut [0.0; 480 * 2]);
        assert!(session.was_buffer_fully_consumed(&buffers[0]));
    }

    #[test]
    fn stopping_releases_queued_buffers() {
        for stop in [CpalSession::stop, CpalSession::prepare_to_close] {
            let session = session();
            let buffers = queue(&session, 1, 4, 1024);
            stop(&session);
            assert_eq!(session.get_played_sample_count(), 4 * 1024);
            assert!(session.ring_buffer.is_empty());
            assert!(buffers.iter().all(|b| session.was_buffer_fully_consumed(b)));
            // Nothing is credited twice.
            stop(&session);
            assert_eq!(session.get_played_sample_count(), 4 * 1024);
        }
    }

    /// A session whose callbacks the test makes, so starting it opens no device.
    struct ManualSession(CpalSession);

    impl HardwareDeviceSession for ManualSession {
        fn register_buffer(&self, buffer: &mut AudioBuffer) -> bool {
            self.0.register_buffer(buffer)
        }
        fn unregister_buffer(&self, buffer: &AudioBuffer) {
            self.0.unregister_buffer(buffer);
        }
        fn queue_buffer(&self, buffer: AudioBuffer) {
            self.0.queue_buffer(buffer);
        }
        fn was_buffer_fully_consumed(&self, buffer: &AudioBuffer) -> bool {
            self.0.was_buffer_fully_consumed(buffer)
        }
        fn set_volume(&self, volume: f32) {
            self.0.set_volume(volume);
        }
        fn get_volume(&self) -> f32 {
            self.0.get_volume()
        }
        fn get_played_sample_count(&self) -> u64 {
            self.0.get_played_sample_count()
        }
        fn start(&self) {}
        fn stop(&self) {
            self.0.stop();
        }
        fn prepare_to_close(&self) {
            self.0.prepare_to_close();
        }
    }

    /// Plays 10 s of `buffers` x `frames`-frame `audout` buffers, each appended
    /// again once it is released, in callbacks of `callback` frames at
    /// `host_rate`. Returns the speed after every callback.
    fn play_audout(buffers: u64, frames: u64, callback: usize, host_rate: u32) -> Vec<f32> {
        let hardware = Arc::new(ManualSession(session()));
        let mut renderer = StreamRenderer::new(48_000, host_rate, 2, 2, hardware.0.stream_shared());
        let mut guest = AudioDeviceSession::new(hardware, Arc::new(SignalCounter::default()));
        for tag in 1..=buffers {
            assert!(guest.append_buffer(AudioBuffer::new(tag, 0x10, frames * 4)));
        }
        guest.start().unwrap();
        let mut out = vec![0.0; callback * 2];
        let callbacks = host_rate as usize * 10 / callback;
        (0..callbacks)
            .map(|_| {
                guest.update();
                while let Some(buffer) = guest.try_pop_released_buffer() {
                    let tag = buffer.buffer_tag;
                    assert!(guest.append_buffer(AudioBuffer::new(tag, 0x10, frames * 4)));
                }
                renderer.render(&mut out);
                renderer.stretcher.current_ratio()
            })
            .collect()
    }

    #[test]
    fn short_audout_buffers_play_at_normal_speed() {
        for (buffers, frames, callback, host_rate) in [
            (4, 240, 480, 48_000),
            (4, 240, 448, 48_000),
            (4, 240, 512, 48_000),
            (4, 240, 441, 44_100),
            (4, 240, 1024, 48_000),
            (2, 480, 480, 48_000),
            (4, 480, 480, 48_000),
            (4, 1024, 480, 48_000),
        ] {
            let speeds = play_audout(buffers, frames, callback, host_rate);
            // Settled for the whole second half, not just at the end.
            for speed in &speeds[speeds.len() / 2..] {
                assert!(
                    (0.98..=1.02).contains(speed),
                    "{buffers} x {frames}, {callback} @ {host_rate}: {speed}"
                );
            }
        }
    }

    #[test]
    fn only_a_guest_waiting_for_releases_has_a_limited_queue() {
        let session = session();
        let buffers = queue(&session, 1, 4, 240);
        assert_eq!(session.pacing.reliable_frames(), usize::MAX);
        session.was_buffer_fully_consumed(&buffers[0]);
        assert_eq!(session.pacing.reliable_frames(), 3 * 240);
        // A queue that ran low still was four buffers deep.
        session.discard_ring();
        queue(&session, 5, 1, 480);
        assert_eq!(session.pacing.reliable_frames(), 3 * 480);
    }

    #[test]
    fn queue_buffer_prunes_already_played_entries() {
        let session = session();
        for tag in 1..=4u64 {
            let mut buf = crate::common::AudioBuffer::new(tag, 0x10, 1920);
            assert!(super::HardwareDeviceSession::register_buffer(
                &session, &mut buf
            ));
            super::HardwareDeviceSession::queue_buffer(&session, buf);
        }
        assert_eq!(session.queued_buffers.lock().len(), 4);
        // Simulate 3 buffers (1440 frames) played by the audio callback.
        session
            .played_frames
            .store(1440, std::sync::atomic::Ordering::Release);
        let mut buf5 = crate::common::AudioBuffer::new(5, 0x10, 1920);
        assert!(super::HardwareDeviceSession::register_buffer(
            &session, &mut buf5
        ));
        super::HardwareDeviceSession::queue_buffer(&session, buf5);
        // Only buffers 4 and 5 remain unplayed.
        assert_eq!(session.queued_buffers.lock().len(), 2);
    }
}
