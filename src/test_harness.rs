// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Automated headless testing harness: scripted HID input injection,
//! multi-frame screenshot scheduling with image telemetry, audio activity
//! metrics, and structured JSON test reports.

#![deny(unsafe_code)]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use parking_lot::Mutex;
use ryujinx_audio::common::{AudioBuffer, SampleFormat};
use ryujinx_audio::integration::{
    AudioError, AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession,
    ResetEvent,
};
use ryujinx_graphics_vulkan::VulkanWindow;
use ryujinx_hle::gpu_executor::GpuExecutorHandle;
use ryujinx_horizon::services::hid::devices::TouchPoint;
use ryujinx_horizon::services::hid::npad_devices::MotionInput;
use ryujinx_horizon::services::hid::service::HidState;
use ryujinx_input::{GamepadButtonInputId, GamepadStateSnapshot, MouseButton, StickInputId};
use serde::Serialize;

use crate::emulator::save_screenshot_png;

/// Detailed DSP quality accumulators collected across all output buffers
/// (runs identically on both CPAL and `--audio-backend dummy` so muted CI/deep
/// playtests verify audio fidelity mathematically).
#[derive(Debug, Default)]
struct AudioQualityStats {
    total_samples: u64,
    non_silent_samples: u64,
    clipped_samples: u64,
    nan_or_inf_samples: u64,
    sum_squares: f64,
    peak_abs: f32,
    max_dc_offset: f32,
    sample_rate: u32,
    channel_count: u32,
    last_queue_at: Option<Instant>,
    max_gap_ms: u64,
    underrun_gaps: u64,
}

/// Atomic counters + DSP quality telemetry collected by [`MetricsAudioDriver`]
/// across all opened audio sessions during a run.
#[derive(Debug, Default)]
pub struct AudioMetrics {
    sessions_opened: AtomicU64,
    buffers_queued: AtomicU64,
    non_silent_buffers: AtomicU64,
    bytes_queued: AtomicU64,
    quality: Mutex<AudioQualityStats>,
}

/// Serializable snapshot of [`AudioMetrics`].
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct AudioMetricsSnapshot {
    /// Number of audio device sessions opened by the guest.
    pub sessions_opened: u64,
    /// Total output buffers queued to the host audio driver.
    pub buffers_queued: u64,
    /// Output buffers containing at least one non-zero sample byte.
    pub non_silent_buffers: u64,
    /// Total PCM bytes queued to the host audio driver.
    pub bytes_queued: u64,
    /// Total individual PCM channel samples analyzed.
    pub total_samples: u64,
    /// Number of samples saturating full scale (`|x| >= 0.9999` or `i16::MIN/MAX`).
    pub clipped_samples: u64,
    /// Number of NaN or infinite float samples (always `0` for healthy DSP).
    pub nan_or_inf_samples: u64,
    /// Peak normalized sample amplitude (`0.0..=1.0+`).
    pub peak_abs: f32,
    /// RMS loudness in dBFS across non-silent buffers (`-120.0` if silent).
    pub rms_db: f32,
    /// Worst per-buffer DC offset normalized `0.0..=1.0` (catches ADPCM drift).
    pub max_dc_offset: f32,
    /// Longest gap between consecutive queued buffers in milliseconds.
    pub max_gap_ms: u64,
    /// Count of inter-buffer gaps exceeding 120 ms while streaming audio.
    pub underrun_gaps: u64,
    /// Last opened output session sample rate (Hz).
    pub sample_rate: u32,
    /// Last opened output session channel count.
    pub channel_count: u32,
}

impl AudioMetrics {
    /// Captures a point-in-time snapshot of all audio counters and DSP quality
    /// metrics.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn snapshot(&self) -> AudioMetricsSnapshot {
        let q = self.quality.lock();
        let rms_db = if q.non_silent_samples > 0 && q.sum_squares > 0.0 {
            let rms = (q.sum_squares / q.non_silent_samples as f64).sqrt();
            (20.0 * rms.max(1e-6).log10()) as f32
        } else {
            -120.0
        };
        AudioMetricsSnapshot {
            sessions_opened: self.sessions_opened.load(Ordering::Relaxed),
            buffers_queued: self.buffers_queued.load(Ordering::Relaxed),
            non_silent_buffers: self.non_silent_buffers.load(Ordering::Relaxed),
            bytes_queued: self.bytes_queued.load(Ordering::Relaxed),
            total_samples: q.total_samples,
            clipped_samples: q.clipped_samples,
            nan_or_inf_samples: q.nan_or_inf_samples,
            peak_abs: q.peak_abs,
            rms_db,
            max_dc_offset: q.max_dc_offset,
            max_gap_ms: q.max_gap_ms,
            underrun_gaps: q.underrun_gaps,
            sample_rate: q.sample_rate,
            channel_count: q.channel_count,
        }
    }

    fn record_output_buffer(&self, fmt: SampleFormat, data: &[u8]) {
        let mut count = 0u64;
        let mut clipped = 0u64;
        let mut nan_inf = 0u64;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        let mut any_nonzero = false;

        match fmt {
            SampleFormat::PcmInt16 => {
                for chunk in data.chunks_exact(2) {
                    let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                    if s != 0 {
                        any_nonzero = true;
                    }
                    if s == i16::MAX || s == i16::MIN {
                        clipped += 1;
                    }
                    let norm = f32::from(s) / 32768.0;
                    let a = norm.abs();
                    if a > peak {
                        peak = a;
                    }
                    let nf = f64::from(norm);
                    sum += nf;
                    sum_sq = nf.mul_add(nf, sum_sq);
                    count += 1;
                }
            }
            SampleFormat::PcmFloat => {
                for chunk in data.chunks_exact(4) {
                    let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !s.is_finite() {
                        nan_inf += 1;
                        count += 1;
                        continue;
                    }
                    if s != 0.0 {
                        any_nonzero = true;
                    }
                    let a = s.abs();
                    if a >= 0.9999 {
                        clipped += 1;
                    }
                    if a > peak {
                        peak = a;
                    }
                    let nf = f64::from(s);
                    sum += nf;
                    sum_sq = nf.mul_add(nf, sum_sq);
                    count += 1;
                }
            }
            SampleFormat::PcmInt32 => {
                for chunk in data.chunks_exact(4) {
                    let s = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if s != 0 {
                        any_nonzero = true;
                    }
                    if s >= i32::MAX - 256 || s <= i32::MIN + 256 {
                        clipped += 1;
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    let norm = (f64::from(s) / 2_147_483_648.0) as f32;
                    let a = norm.abs();
                    if a > peak {
                        peak = a;
                    }
                    let nf = f64::from(norm);
                    sum += nf;
                    sum_sq = nf.mul_add(nf, sum_sq);
                    count += 1;
                }
            }
            _ => {
                any_nonzero = data.iter().any(|&b| b != 0);
            }
        }

        if any_nonzero {
            self.non_silent_buffers.fetch_add(1, Ordering::Relaxed);
        }

        let now = Instant::now();
        let mut q = self.quality.lock();
        if let Some(prev) = q.last_queue_at {
            let gap_ms =
                u64::try_from(now.saturating_duration_since(prev).as_millis()).unwrap_or(u64::MAX);
            if gap_ms > q.max_gap_ms {
                q.max_gap_ms = gap_ms;
            }
            if gap_ms > 120 {
                q.underrun_gaps += 1;
            }
        }
        q.last_queue_at = Some(now);
        q.total_samples = q.total_samples.saturating_add(count);
        q.clipped_samples = q.clipped_samples.saturating_add(clipped);
        q.nan_or_inf_samples = q.nan_or_inf_samples.saturating_add(nan_inf);
        if peak > q.peak_abs {
            q.peak_abs = peak;
        }
        if any_nonzero && count > 0 {
            q.non_silent_samples = q.non_silent_samples.saturating_add(count);
            q.sum_squares += sum_sq;
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let dc = (sum / count as f64).abs() as f32;
            if dc > q.max_dc_offset {
                q.max_dc_offset = dc;
            }
        }
    }
}

/// Transparent wrapper around any [`HardwareDeviceDriver`] that counts queued
/// and non-silent audio buffers without altering audio playback behavior.
pub struct MetricsAudioDriver {
    inner: Arc<dyn HardwareDeviceDriver>,
    metrics: Arc<AudioMetrics>,
}

impl MetricsAudioDriver {
    /// Wraps `inner` and returns the wrapped driver together with its shared
    /// [`AudioMetrics`] handle.
    #[must_use]
    pub fn wrap(
        inner: Arc<dyn HardwareDeviceDriver>,
    ) -> (Arc<dyn HardwareDeviceDriver>, Arc<AudioMetrics>) {
        let metrics = Arc::new(AudioMetrics::default());
        let driver = Arc::new(Self {
            inner,
            metrics: Arc::clone(&metrics),
        });
        (driver, metrics)
    }
}

impl HardwareDeviceDriver for MetricsAudioDriver {
    fn open_device_session(
        &self,
        direction: Direction,
        memory_manager: Arc<dyn AudioMemoryManager>,
        sample_format: SampleFormat,
        sample_rate: u32,
        channel_count: u32,
    ) -> Result<Arc<dyn HardwareDeviceSession>, AudioError> {
        let effective_rate = if sample_rate == 0 {
            48_000
        } else {
            sample_rate
        };
        let effective_ch = if channel_count == 0 { 2 } else { channel_count };
        let session = self.inner.open_device_session(
            direction,
            Arc::clone(&memory_manager),
            sample_format,
            sample_rate,
            channel_count,
        )?;
        self.metrics.sessions_opened.fetch_add(1, Ordering::Relaxed);
        if direction == Direction::Output {
            let mut q = self.metrics.quality.lock();
            q.sample_rate = effective_rate;
            q.channel_count = effective_ch;
        }
        Ok(Arc::new(MetricsAudioSession {
            inner: session,
            memory_manager,
            direction,
            sample_format,
            metrics: Arc::clone(&self.metrics),
        }))
    }

    fn update_required_event(&self) -> Arc<ResetEvent> {
        self.inner.update_required_event()
    }

    fn pause_event(&self) -> Arc<ResetEvent> {
        self.inner.pause_event()
    }

    fn supports_direction(&self, direction: Direction) -> bool {
        self.inner.supports_direction(direction)
    }

    fn supports_sample_rate(&self, sample_rate: u32) -> bool {
        self.inner.supports_sample_rate(sample_rate)
    }

    fn supports_sample_format(&self, sample_format: SampleFormat) -> bool {
        self.inner.supports_sample_format(sample_format)
    }

    fn supports_channel_count(&self, channel_count: u32) -> bool {
        self.inner.supports_channel_count(channel_count)
    }

    fn volume(&self) -> f32 {
        self.inner.volume()
    }

    fn set_volume(&self, volume: f32) {
        self.inner.set_volume(volume);
    }
}

struct MetricsAudioSession {
    inner: Arc<dyn HardwareDeviceSession>,
    memory_manager: Arc<dyn AudioMemoryManager>,
    direction: Direction,
    sample_format: SampleFormat,
    metrics: Arc<AudioMetrics>,
}

impl HardwareDeviceSession for MetricsAudioSession {
    fn register_buffer(&self, buffer: &mut AudioBuffer) -> bool {
        self.inner.register_buffer(buffer)
    }

    fn unregister_buffer(&self, buffer: &AudioBuffer) {
        self.inner.unregister_buffer(buffer);
    }

    fn queue_buffer(&self, buffer: AudioBuffer) {
        if self.direction == Direction::Output {
            self.metrics.buffers_queued.fetch_add(1, Ordering::Relaxed);
            self.metrics
                .bytes_queued
                .fetch_add(buffer.data_size, Ordering::Relaxed);
            if !buffer.data.is_empty() {
                self.metrics
                    .record_output_buffer(self.sample_format, &buffer.data);
            } else if buffer.data_pointer != 0 && buffer.data_size > 0 {
                let len = usize::try_from(buffer.data_size)
                    .unwrap_or(0)
                    .min(4 * 1024 * 1024);
                if len > 0 {
                    let mut tmp = vec![0u8; len];
                    self.memory_manager.read(buffer.data_pointer, &mut tmp);
                    self.metrics.record_output_buffer(self.sample_format, &tmp);
                }
            }
        }
        self.inner.queue_buffer(buffer);
    }

    fn was_buffer_fully_consumed(&self, buffer: &AudioBuffer) -> bool {
        self.inner.was_buffer_fully_consumed(buffer)
    }

    fn set_volume(&self, volume: f32) {
        self.inner.set_volume(volume);
    }

    fn get_volume(&self) -> f32 {
        self.inner.get_volume()
    }

    fn get_played_sample_count(&self) -> u64 {
        self.inner.get_played_sample_count()
    }

    fn start(&self) {
        self.inner.start();
    }

    fn stop(&self) {
        self.inner.stop();
    }

    fn prepare_to_close(&self) {
        self.inner.prepare_to_close();
    }
}

/// One scripted input action applied while its trigger window is active.
#[derive(Debug, Clone)]
pub enum InputAction {
    /// Hold one or more controller buttons.
    Buttons(Vec<GamepadButtonInputId>),
    /// Hold a left or right analog stick position (`-1.0..=1.0`).
    Stick {
        /// Which stick (`Left` or `Right`).
        stick: StickInputId,
        /// Horizontal deflection.
        x: f32,
        /// Vertical deflection.
        y: f32,
    },
    /// Hold a touchscreen contact at `(x, y)` in Switch 1280x720 coordinates.
    Touch {
        /// Screen X coordinate (`0..=1280`).
        x: u32,
        /// Screen Y coordinate (`0..=720`).
        y: u32,
    },
    /// Drive Switch 2 Joy-Con 2 Optical Mouse delta `(dx, dy)` and optional buttons.
    Mouse {
        /// Relative optical X delta per tick.
        dx: f32,
        /// Relative optical Y delta per tick.
        dy: f32,
        /// Left click held (`true` = pressed).
        left: bool,
        /// Right click held (`true` = pressed).
        right: bool,
    },
    /// Drive six-axis accelerometer (`G`) and angular velocity (`rev/s`).
    Motion {
        /// Acceleration `(x, y, z)` in `G` (rest = `(0, 0, -1)`).
        accel: [f32; 3],
        /// Gyroscope angular velocity `(x, y, z)` in `rev/s`.
        gyro: [f32; 3],
    },
}

/// Trigger window for a scripted [`InputAction`].
#[derive(Debug, Clone, Copy)]
pub enum InputTrigger {
    /// Active for presented frames `start..start + duration`.
    FrameWindow {
        /// First active frame (1-indexed).
        start: u64,
        /// Duration in frames.
        duration: u64,
    },
    /// Active for wall-clock milliseconds `start_ms..start_ms + duration_ms`.
    TimeWindow {
        /// Start time in milliseconds since session launch.
        start_ms: u64,
        /// Duration in milliseconds.
        duration_ms: u64,
    },
    /// Repeats every `period` frames starting at `start`, held for `duration`.
    RepeatFrames {
        /// First active frame.
        start: u64,
        /// Repeat period in frames.
        period: u64,
        /// Pulse duration in frames.
        duration: u64,
    },
    /// Repeats every `period_ms` ms starting at `start_ms`, held for `duration_ms`.
    RepeatTimeMs {
        /// Start time in ms.
        start_ms: u64,
        /// Period in ms.
        period_ms: u64,
        /// Pulse duration in ms.
        duration_ms: u64,
    },
}

impl InputTrigger {
    #[must_use]
    const fn is_active(self, frame: u64, elapsed_ms: u64) -> bool {
        match self {
            Self::FrameWindow { start, duration } => {
                frame >= start && frame < start.saturating_add(duration)
            }
            Self::TimeWindow {
                start_ms,
                duration_ms,
            } => elapsed_ms >= start_ms && elapsed_ms < start_ms.saturating_add(duration_ms),
            Self::RepeatFrames {
                start,
                period,
                duration,
            } => {
                if period == 0 || frame < start {
                    return false;
                }
                (frame - start) % period < duration
            }
            Self::RepeatTimeMs {
                start_ms,
                period_ms,
                duration_ms,
            } => {
                if period_ms == 0 || elapsed_ms < start_ms {
                    return false;
                }
                (elapsed_ms - start_ms) % period_ms < duration_ms
            }
        }
    }
}

/// One scheduled scripted input event.
#[derive(Debug, Clone)]
pub struct InputEvent {
    /// Target 0-indexed player controller (`0` = Player 1 / Handheld, `1` = Player 2, ...).
    pub player: u8,
    /// When the action is active.
    pub trigger: InputTrigger,
    /// Action to apply while active.
    pub action: InputAction,
}

/// Parsed automated HID input timeline.
#[derive(Debug, Clone, Default)]
pub struct InputScript {
    /// Ordered list of input events.
    pub events: Vec<InputEvent>,
    /// Minimum number of presented frames required before any scripted event
    /// activates (prevents wall-clock presets from injecting navigation inputs
    /// during cold-JIT startup before the game renders its first UI frames).
    pub min_frame: u64,
}

impl InputScript {
    /// Parses a script specification string, preset (`@preset:<name>`), or
    /// `@<path>` file reference.
    ///
    /// # Errors
    ///
    /// Returns an error if a referenced file cannot be read or an event clause
    /// has invalid syntax.
    pub fn parse_spec(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }
        if let Some(preset) = trimmed.strip_prefix("@preset:") {
            return Self::from_preset(preset.trim());
        }
        let body = if let Some(file_path) = trimmed.strip_prefix('@') {
            std::fs::read_to_string(file_path)
                .with_context(|| format!("read input script file {file_path}"))?
        } else {
            trimmed.to_owned()
        };

        let mut events = Vec::new();
        for raw_line in body.split([';', '\n', '\r']) {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            events.push(parse_event_clause(line)?);
        }
        Ok(Self {
            events,
            min_frame: 0,
        })
    }

    /// Built-in testing presets for universal game progression and gameplay probing.
    fn from_preset(name: &str) -> Result<Self> {
        let script = match name.to_ascii_lowercase().as_str() {
            // Advances past splash logos, language pickers, L+R controller prompts,
            // "Press Any Button" title screens, new-game menus, and then exercises
            // movement sticks + camera + action buttons.
            "auto_advance" => concat!(
                "every:t2500:8000:220:btn:A;",
                "every:t5000:11000:220:btn:Plus;",
                "every:t7500:14000:250:btn:L+R;",
                "t30000+2500:stick:L:0.0,1.0;",
                "t33500+1500:stick:L:1.0,0.0;",
                "t36000+1500:stick:L:-1.0,0.0;",
                "t38500+1500:stick:R:0.7,0.0;",
                "t41000+250:btn:B;",
                "t42500+250:btn:X;",
                "t44000+250:btn:Y;",
                "t46000+2500:stick:L:0.0,1.0"
            ),
            // Periodic title/menu progression without stick overrides.
            "mash_a_plus" => concat!(
                "every:t2200:6000:200:btn:A;",
                "every:t4800:9500:200:btn:Plus;",
                "every:t7000:12500:240:btn:L+R"
            ),
            // Pure gameplay movement & camera probe (assumes already in-game or near start).
            "gameplay_probe" => concat!(
                "every:t4000:4000:200:btn:A;",
                "t8000+2000:stick:L:0.0,1.0;",
                "t11000+2000:stick:L:1.0,0.0;",
                "t14000+2000:stick:L:0.0,-1.0;",
                "t17000+2000:stick:L:-1.0,0.0;",
                "t20000+1500:stick:R:0.8,0.0;",
                "t22000+1500:stick:R:-0.8,0.0;",
                "t24000+250:btn:B;",
                "t25000+250:btn:X;",
                "t26000+250:btn:Y;",
                "t27000+250:btn:ZR"
            ),
            other => anyhow::bail!("unknown input script preset '{other}'"),
        };
        let mut parsed = Self::parse_spec(script)?;
        parsed.min_frame = 15;
        Ok(parsed)
    }

    /// Evaluates active inputs at `(frame, elapsed_ms)` for Player 1.
    /// Returns `(gamepad_snapshot, touches, active_count)`.
    #[cfg(test)]
    #[must_use]
    pub fn evaluate(
        &self,
        frame: u64,
        elapsed_ms: u64,
    ) -> (GamepadStateSnapshot, Vec<TouchPoint>, u64) {
        let (snaps, touches, active) = self.evaluate_players(frame, elapsed_ms);
        (snaps[0].unwrap_or_default(), touches, active)
    }

    /// Evaluates active inputs at `(frame, elapsed_ms)` across all 8 players.
    /// Returns `(per_player_snapshots, touches, active_count)`.
    #[cfg(test)]
    #[must_use]
    pub fn evaluate_players(
        &self,
        frame: u64,
        elapsed_ms: u64,
    ) -> ([Option<GamepadStateSnapshot>; 8], Vec<TouchPoint>, u64) {
        let (snaps, touches, _, _, active) = self.evaluate_full(frame, elapsed_ms);
        (snaps, touches, active)
    }

    /// Evaluates all active control methods at `(frame, elapsed_ms)`:
    /// per-player gamepads (Pro / Joy-Con / Joy-Con 2 C, GL, GR), touch contacts,
    /// Switch 2 Joy-Con 2 Optical Mouse deltas/clicks, and 6-axis IMU motion.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn evaluate_full(
        &self,
        frame: u64,
        elapsed_ms: u64,
    ) -> (
        [Option<GamepadStateSnapshot>; 8],
        Vec<TouchPoint>,
        Option<(f32, f32, bool, bool)>,
        [Option<MotionInput>; 8],
        u64,
    ) {
        if frame < self.min_frame {
            return ([None; 8], Vec::new(), None, [None; 8], 0);
        }
        let mut snaps: [Option<GamepadStateSnapshot>; 8] = [None; 8];
        let mut touches = Vec::new();
        let mut mouse: Option<(f32, f32, bool, bool)> = None;
        let mut motions: [Option<MotionInput>; 8] = [None; 8];
        let mut active = 0u64;

        for ev in &self.events {
            if !ev.trigger.is_active(frame, elapsed_ms) {
                continue;
            }
            active += 1;
            let p_idx = usize::from(ev.player.min(7));
            match &ev.action {
                InputAction::Buttons(btns) => {
                    let snap = snaps[p_idx].get_or_insert_with(GamepadStateSnapshot::default);
                    for &btn in btns {
                        snap.set_pressed(btn, true);
                    }
                }
                InputAction::Stick { stick, x, y } => {
                    let snap = snaps[p_idx].get_or_insert_with(GamepadStateSnapshot::default);
                    snap.set_stick(*stick, *x, *y);
                }
                InputAction::Touch { x, y } => {
                    touches.push(TouchPoint {
                        delta_time: 0,
                        attributes: 1,
                        finger_id: u32::try_from(touches.len()).unwrap_or(0),
                        x: (*x).min(1280),
                        y: (*y).min(720),
                        diameter_x: 16,
                        diameter_y: 16,
                        angle: 0,
                    });
                }
                InputAction::Mouse {
                    dx,
                    dy,
                    left,
                    right,
                } => {
                    let (mdx, mdy, ml, mr) = mouse.unwrap_or((0.0, 0.0, false, false));
                    mouse = Some((mdx + dx, mdy + dy, ml || *left, mr || *right));
                }
                InputAction::Motion { accel, gyro } => {
                    motions[p_idx] = Some(MotionInput {
                        acceleration: *accel,
                        angular_velocity: *gyro,
                        angle: [0.0; 3],
                        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    });
                }
            }
        }
        (snaps, touches, mouse, motions, active)
    }
}

fn parse_event_clause(clause: &str) -> Result<InputEvent> {
    if let Some(rest) = clause.strip_prefix("every:") {
        let mut parts = rest.splitn(4, ':');
        let period_tok = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing period in '{clause}'"))?;
        let start_tok = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing start in '{clause}'"))?;
        let dur_tok = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing duration in '{clause}'"))?;
        let action_tok = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing action in '{clause}'"))?;

        let trigger = if let Some(p) = period_tok.strip_prefix('f') {
            InputTrigger::RepeatFrames {
                period: p.parse::<u64>().context("parse repeat frame period")?,
                start: start_tok
                    .parse::<u64>()
                    .context("parse repeat frame start")?,
                duration: dur_tok
                    .parse::<u64>()
                    .context("parse repeat frame duration")?,
            }
        } else if let Some(p) = period_tok.strip_prefix('t') {
            InputTrigger::RepeatTimeMs {
                period_ms: p.parse::<u64>().context("parse repeat time period")?,
                start_ms: start_tok
                    .parse::<u64>()
                    .context("parse repeat time start")?,
                duration_ms: dur_tok
                    .parse::<u64>()
                    .context("parse repeat time duration")?,
            }
        } else {
            anyhow::bail!("repeat period must start with 'f' or 't' in '{clause}'");
        };
        let (player, action) = parse_player_and_action(action_tok)?;
        return Ok(InputEvent {
            player,
            trigger,
            action,
        });
    }

    let (win_tok, action_tok) = clause
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("expected '<trigger>:<action>' in '{clause}'"))?;

    let trigger = if let Some(rest) = win_tok.strip_prefix('f') {
        let (s, d) = rest
            .split_once('+')
            .ok_or_else(|| anyhow::anyhow!("expected 'f<start>+<dur>' in '{clause}'"))?;
        InputTrigger::FrameWindow {
            start: s.parse::<u64>().context("parse frame start")?,
            duration: d.parse::<u64>().context("parse frame duration")?,
        }
    } else if let Some(rest) = win_tok.strip_prefix('t') {
        let (s, d) = rest
            .split_once('+')
            .ok_or_else(|| anyhow::anyhow!("expected 't<start_ms>+<dur_ms>' in '{clause}'"))?;
        InputTrigger::TimeWindow {
            start_ms: s.parse::<u64>().context("parse time start_ms")?,
            duration_ms: d.parse::<u64>().context("parse time duration_ms")?,
        }
    } else {
        anyhow::bail!("trigger must start with 'f', 't', or 'every:' in '{clause}'");
    };

    let (player, action) = parse_player_and_action(action_tok)?;
    Ok(InputEvent {
        player,
        trigger,
        action,
    })
}

fn parse_player_and_action(tok: &str) -> Result<(u8, InputAction)> {
    if let Some((prefix, rest)) = tok.split_once(':') {
        let lower = prefix.to_ascii_lowercase();
        if let Some(num) = lower.strip_prefix('p') {
            if let Ok(p) = num.parse::<u8>() {
                if (1..=8).contains(&p) {
                    return Ok((p - 1, parse_action(rest)?));
                }
            }
        }
    }
    Ok((0, parse_action(tok)?))
}

fn parse_action(tok: &str) -> Result<InputAction> {
    let (kind, rest) = tok
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("expected '<kind>:<arg>' in action '{tok}'"))?;
    match kind.to_ascii_lowercase().as_str() {
        "btn" | "press" => {
            let mut btns = Vec::new();
            for name in rest.split('+') {
                btns.push(parse_button(name.trim())?);
            }
            if btns.is_empty() {
                anyhow::bail!("empty button list in '{tok}'");
            }
            Ok(InputAction::Buttons(btns))
        }
        "stick" => {
            let (which, coords) = rest
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("expected 'stick:<L|R>:<x>,<y>' in '{tok}'"))?;
            let stick = match which.to_ascii_uppercase().as_str() {
                "L" | "LEFT" => StickInputId::Left,
                "R" | "RIGHT" => StickInputId::Right,
                other => anyhow::bail!("unknown stick '{other}' in '{tok}'"),
            };
            let (xs, ys) = coords
                .split_once(',')
                .ok_or_else(|| anyhow::anyhow!("expected '<x>,<y>' in '{tok}'"))?;
            let x = xs.trim().parse::<f32>().context("parse stick x")?;
            let y = ys.trim().parse::<f32>().context("parse stick y")?;
            Ok(InputAction::Stick {
                stick,
                x: x.clamp(-1.0, 1.0),
                y: y.clamp(-1.0, 1.0),
            })
        }
        "touch" => {
            let (xs, ys) = rest
                .split_once(',')
                .ok_or_else(|| anyhow::anyhow!("expected 'touch:<x>,<y>' in '{tok}'"))?;
            let x = xs.trim().parse::<u32>().context("parse touch x")?;
            let y = ys.trim().parse::<u32>().context("parse touch y")?;
            Ok(InputAction::Touch { x, y })
        }
        "mouse" => {
            let (coords, btns) = rest.split_once(':').map_or((rest, ""), |(c, b)| (c, b));
            let (xs, ys) = coords
                .split_once(',')
                .ok_or_else(|| anyhow::anyhow!("expected 'mouse:<dx>,<dy>[:L|R]' in '{tok}'"))?;
            let dx = xs.trim().parse::<f32>().context("parse mouse dx")?;
            let dy = ys.trim().parse::<f32>().context("parse mouse dy")?;
            let upper = btns.to_ascii_uppercase();
            let left = upper.contains('L');
            let right = upper.contains('R');
            Ok(InputAction::Mouse {
                dx,
                dy,
                left,
                right,
            })
        }
        "motion" | "gyro" => {
            let vals: Vec<f32> = rest
                .split(',')
                .map(|s| s.trim().parse::<f32>().context("parse motion float"))
                .collect::<Result<Vec<_>>>()?;
            if vals.len() != 6 {
                anyhow::bail!("expected 'motion:<ax>,<ay>,<az>,<gx>,<gy>,<gz>' in '{tok}'");
            }
            Ok(InputAction::Motion {
                accel: [vals[0], vals[1], vals[2]],
                gyro: [vals[3], vals[4], vals[5]],
            })
        }
        other => anyhow::bail!("unknown input action '{other}' in '{tok}'"),
    }
}

fn parse_button(name: &str) -> Result<GamepadButtonInputId> {
    match name.to_ascii_uppercase().as_str() {
        "A" => Ok(GamepadButtonInputId::A),
        "B" => Ok(GamepadButtonInputId::B),
        "X" => Ok(GamepadButtonInputId::X),
        "Y" => Ok(GamepadButtonInputId::Y),
        "L" | "LB" | "LEFTSHOULDER" => Ok(GamepadButtonInputId::LeftShoulder),
        "R" | "RB" | "RIGHTSHOULDER" => Ok(GamepadButtonInputId::RightShoulder),
        "ZL" | "LT" | "LEFTTRIGGER" => Ok(GamepadButtonInputId::LeftTrigger),
        "ZR" | "RT" | "RIGHTTRIGGER" => Ok(GamepadButtonInputId::RightTrigger),
        "PLUS" | "START" => Ok(GamepadButtonInputId::Plus),
        "MINUS" | "BACK" | "SELECT" => Ok(GamepadButtonInputId::Minus),
        "UP" | "DPADUP" => Ok(GamepadButtonInputId::DpadUp),
        "DOWN" | "DPADDOWN" => Ok(GamepadButtonInputId::DpadDown),
        "LEFT" | "DPADLEFT" => Ok(GamepadButtonInputId::DpadLeft),
        "RIGHT" | "DPADRIGHT" => Ok(GamepadButtonInputId::DpadRight),
        "LS" | "L3" | "LEFTSTICK" => Ok(GamepadButtonInputId::LeftStick),
        "RS" | "R3" | "RIGHTSTICK" => Ok(GamepadButtonInputId::RightStick),
        "SL" | "SLL" => Ok(GamepadButtonInputId::SingleLeftTrigger0),
        "SR" | "SRL" => Ok(GamepadButtonInputId::SingleRightTrigger0),
        "SLR" => Ok(GamepadButtonInputId::SingleLeftTrigger1),
        "SRR" => Ok(GamepadButtonInputId::SingleRightTrigger1),
        "C" | "GAMECHAT" | "CHAT" => Ok(GamepadButtonInputId::Misc1),
        "GL" | "PADDLE1" => Ok(GamepadButtonInputId::Paddle1),
        "GR" | "PADDLE2" => Ok(GamepadButtonInputId::Paddle2),
        other => anyhow::bail!("unknown gamepad button '{other}'"),
    }
}

/// Configuration for automated multi-frame screenshots and input injection.
#[derive(Debug, Clone, Default)]
pub struct TestHarnessConfig {
    /// Directory where scheduled screenshots are written.
    pub screenshot_dir: Option<PathBuf>,
    /// Specific 1-indexed frame numbers to capture into `screenshot_dir`.
    pub screenshot_frames: Vec<u64>,
    /// Capture a screenshot every `N` presented frames (when `> 0`).
    pub screenshot_interval_frames: Option<u64>,
    /// Capture a screenshot every `N` milliseconds (when `> 0`).
    pub screenshot_interval_ms: Option<u64>,
    /// Optional legacy single screenshot `(target_frame, path)` from `RYUJINX_SCREENSHOT`.
    pub single_screenshot: Option<(u64, PathBuf)>,
    /// Optional scripted input timeline.
    pub input_script: Option<InputScript>,
    /// Optional path to write the final JSON [`TestRunReport`].
    pub report_json: Option<PathBuf>,
    /// Optional start timestamp (ms since launch) for strict in-game stress
    /// telemetry (excludes boot, title screens, menus, and loading).
    pub bench_start_ms: Option<u64>,
    /// Optional 1-indexed start frame for framerate-independent strict in-game
    /// stress telemetry (excludes boot, title screens, menus, and loading).
    pub bench_start_frame: Option<u64>,
    /// Optional CSV path to dump per-frame presentation timestamps (`frame,elapsed_us,dt_ms`).
    pub frametime_csv: Option<PathBuf>,
    /// Starting sequence number for `shot_NN_*.png` files (preserved across
    /// `ExecuteProgram` sub-program relaunches so earlier screenshots are not
    /// overwritten).
    pub shot_seq_start: u64,
}

impl TestHarnessConfig {
    /// Returns whether any monitor work (screenshots or scripted inputs) is active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.screenshot_dir.is_some()
            || self.single_screenshot.is_some()
            || self.bench_start_ms.is_some()
            || self.bench_start_frame.is_some()
            || self
                .input_script
                .as_ref()
                .is_some_and(|s| !s.events.is_empty())
    }
}

/// Image-quality metrics computed for one captured screenshot.
#[derive(Debug, Clone, Serialize)]
pub struct ScreenshotMetrics {
    /// Presented frame number when the screenshot was captured.
    pub frame: u64,
    /// Wall-clock milliseconds since launch.
    pub elapsed_ms: u64,
    /// Saved PNG file path.
    pub path: String,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Mean Rec.709 luminance (`0.0..=255.0`).
    pub mean_luma: f32,
    /// Fraction of sampled pixels with `max(R, G, B) > 8` (`0.0..=1.0`).
    pub non_black_ratio: f32,
    /// Luma standard deviation (`0.0` for a solid uniform color frame).
    pub luma_stddev: f32,
    /// Mean per-pixel RGB L1 delta vs the previous captured screenshot (`0.0..=255.0`).
    pub diff_from_prev: Option<f32>,
}

/// Strict in-game stress performance metrics computed exclusively over
/// `[window_start_ms, window_end_ms]` (excluding boot, title screens, and menus).
#[derive(Debug, Clone, Default, Serialize)]
pub struct InGameBenchStats {
    /// Configured start of the in-game measurement window (ms since launch).
    pub window_start_ms: u64,
    /// Timestamp of the final presented frame inside the window (ms since launch).
    pub window_end_ms: u64,
    /// Number of frames presented inside the in-game stress window.
    pub frames: u64,
    /// Sustained FPS inside the in-game stress window.
    pub steady_fps: f64,
    /// Median (50th percentile) frame time in milliseconds.
    pub p50_ms: f64,
    /// 95th percentile frame time in milliseconds.
    pub p95_ms: f64,
    /// 99th percentile frame time in milliseconds.
    pub p99_ms: f64,
    /// Effective 1% low FPS (`1000.0 / p99_ms`).
    pub low_1pct_fps: f64,
    /// Standard deviation of frame intervals in milliseconds.
    pub jitter_ms: f64,
    /// Peak resident process memory observed during the in-game stress window (MiB).
    pub peak_ram_mb: u64,
}

/// Computes strict in-game frame-pacing statistics from microsecond present
/// timestamps `timestamps_us`, ignoring all frames before `window_start_ms`
/// and/or `window_start_frame` (1-indexed).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn compute_in_game_stats(
    timestamps_us: &[u64],
    window_start_ms: Option<u64>,
    window_start_frame: Option<u64>,
    peak_ram_mb: u64,
) -> Option<InGameBenchStats> {
    let start_us = window_start_ms.map_or(0, |ms| ms.saturating_mul(1000));
    let start_idx = window_start_frame.map_or(0, |f| {
        usize::try_from(f.saturating_sub(1)).unwrap_or(usize::MAX)
    });
    let win: Vec<u64> = timestamps_us
        .iter()
        .enumerate()
        .filter(|&(idx, &t)| idx >= start_idx && t >= start_us)
        .map(|(_, &t)| t)
        .collect();
    if win.len() < 2 {
        return None;
    }
    let first_us = win[0];
    let last_us = *win.last()?;
    let span_s = (last_us.saturating_sub(first_us)) as f64 / 1_000_000.0;
    let frames = u64::try_from(win.len()).unwrap_or(u64::MAX);
    let steady_fps = if span_s > 0.0 {
        ((frames.saturating_sub(1)) as f64) / span_s
    } else {
        0.0
    };

    let mut dts_ms: Vec<f64> = win
        .windows(2)
        .map(|w| w[1].saturating_sub(w[0]) as f64 / 1000.0)
        .collect();
    let count_f = dts_ms.len().max(1) as f64;
    let mean_dt = dts_ms.iter().sum::<f64>() / count_f;
    let var_dt = dts_ms
        .iter()
        .map(|&d| {
            let diff = d - mean_dt;
            diff * diff
        })
        .sum::<f64>()
        / count_f;
    let jitter_ms = var_dt.sqrt();

    dts_ms.sort_by(f64::total_cmp);
    let pct = |p: f64| -> f64 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let idx = (((dts_ms.len().saturating_sub(1)) as f64) * p).round() as usize;
        dts_ms[idx.min(dts_ms.len().saturating_sub(1))]
    };
    let p50_ms = pct(0.50);
    let p95_ms = pct(0.95);
    let p99_ms = pct(0.99);
    let low_1pct_fps = if p99_ms > 0.001 { 1000.0 / p99_ms } else { 0.0 };

    Some(InGameBenchStats {
        window_start_ms: first_us / 1000,
        window_end_ms: last_us / 1000,
        frames,
        steady_fps,
        p50_ms,
        p95_ms,
        p99_ms,
        low_1pct_fps,
        jitter_ms,
        peak_ram_mb,
    })
}

/// Writes per-frame microsecond present timestamps to a CSV file
/// (`frame,elapsed_us,dt_ms`).
///
/// # Errors
///
/// Returns an error if parent directories cannot be created or writing fails.
pub fn write_frametime_csv(path: &Path, timestamps_us: &[u64]) -> Result<()> {
    use std::fmt::Write as _;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create frametime csv dir {}", parent.display()))?;
        }
    }
    let mut out = String::with_capacity(timestamps_us.len().saturating_mul(24).saturating_add(32));
    out.push_str("frame,elapsed_us,dt_ms\n");
    let mut prev_us = 0u64;
    for (idx, &ts_us) in timestamps_us.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let dt_ms = if idx == 0 {
            0.0
        } else {
            ts_us.saturating_sub(prev_us) as f64 / 1000.0
        };
        prev_us = ts_us;
        let _ = writeln!(out, "{},{ts_us},{dt_ms:.3}", idx + 1);
    }
    std::fs::write(path, out).with_context(|| format!("write frametime csv {}", path.display()))?;
    Ok(())
}

/// Output produced by the background harness monitor thread on shutdown.
#[derive(Debug, Clone, Default)]
pub struct HarnessOutcome {
    /// Metrics for all screenshots saved during the run.
    pub screenshots: Vec<ScreenshotMetrics>,
    /// Total ticks where at least one scripted input event was active.
    pub input_active_ticks: u64,
    /// Peak resident memory observed during the benchmark window (MiB).
    pub peak_ram_mb: u64,
}

/// Complete machine-readable JSON report emitted by `--report-json`.
#[derive(Debug, Clone, Serialize)]
pub struct TestRunReport {
    /// Booted title ID (`16`-char lowercase hex).
    pub title_id: String,
    /// Display title name.
    pub title_name: String,
    /// CPU executor stop reason.
    pub exit_reason: String,
    /// Total presented frames.
    pub presented_frames: u64,
    /// Wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
    /// Average presented FPS across the run.
    pub avg_fps: f64,
    /// Strict in-game stress statistics when `--bench-start-ms` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub in_game_stats: Option<InGameBenchStats>,
    /// Audio submission metrics.
    pub audio: AudioMetricsSnapshot,
    /// Captured screenshots and image telemetry.
    pub screenshots: Vec<ScreenshotMetrics>,
    /// Number of 10ms monitor ticks where scripted inputs were active.
    pub input_active_ticks: u64,
}

/// Downsampled RGB thumbnail (`64x36`) used for fast frame-to-frame motion delta.
struct FrameThumb {
    rgb: Vec<u8>,
}

const THUMB_W: usize = 64;
const THUMB_H: usize = 36;

fn analyze_capture(
    shot: &ryujinx_graphics_gal::ScreenCaptureImageInfo,
    prev: Option<&FrameThumb>,
) -> (f32, f32, f32, Option<f32>, FrameThumb) {
    let width = usize::try_from(shot.width.max(0)).unwrap_or(0);
    let height = usize::try_from(shot.height.max(0)).unwrap_or(0);
    if width == 0 || height == 0 || shot.data.len() < width.saturating_mul(height).saturating_mul(4)
    {
        return (0.0, 0.0, 0.0, None, FrameThumb { rgb: Vec::new() });
    }

    let mut thumb = Vec::with_capacity(THUMB_W * THUMB_H * 3);
    let mut sum_luma = 0.0f64;
    let mut sum_luma_sq = 0.0f64;
    let mut non_black = 0u64;
    let mut count = 0u64;

    for ty in 0..THUMB_H {
        let sy = (ty * height) / THUMB_H;
        let src_y = if shot.flip_y { height - 1 - sy } else { sy };
        for tx in 0..THUMB_W {
            let sx = (tx * width) / THUMB_W;
            let src_x = if shot.flip_x { width - 1 - sx } else { sx };
            let off = (src_y * width + src_x) * 4;
            let (red, green, blue) = if shot.is_bgra {
                (shot.data[off + 2], shot.data[off + 1], shot.data[off])
            } else {
                (shot.data[off], shot.data[off + 1], shot.data[off + 2])
            };
            thumb.push(red);
            thumb.push(green);
            thumb.push(blue);
            if red > 8 || green > 8 || blue > 8 {
                non_black += 1;
            }
            let luma = 0.0722f64.mul_add(
                f64::from(blue),
                0.7152f64.mul_add(f64::from(green), 0.2126 * f64::from(red)),
            );
            sum_luma += luma;
            sum_luma_sq = luma.mul_add(luma, sum_luma_sq);
            count += 1;
        }
    }

    let count_f = f64::from(u32::try_from(count.max(1)).unwrap_or(1));
    let mean = sum_luma / count_f;
    let var = mean.mul_add(-mean, sum_luma_sq / count_f).max(0.0);
    let stddev = var.sqrt();
    let non_black_ratio = f64::from(u32::try_from(non_black).unwrap_or(0)) / count_f;

    let diff = prev.and_then(|p| {
        if p.rgb.len() != thumb.len() || thumb.is_empty() {
            return None;
        }
        let total: u64 = p
            .rgb
            .iter()
            .zip(thumb.iter())
            .map(|(&a, &b)| u64::from(a.abs_diff(b)))
            .sum();
        let denom = f64::from(u32::try_from(thumb.len()).unwrap_or(1));
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        Some((total as f64 / denom) as f32)
    });

    #[allow(clippy::cast_possible_truncation)]
    (
        mean as f32,
        non_black_ratio as f32,
        stddev as f32,
        diff,
        FrameThumb { rgb: thumb },
    )
}

/// Spawns the background harness monitor thread driving scripted inputs and
/// scheduled screenshot captures until `done` is signalled.
#[allow(clippy::too_many_lines)]
pub fn spawn_monitor(
    cfg: TestHarnessConfig,
    gpu: Arc<dyn GpuExecutorHandle>,
    vulkan_window: Option<Arc<VulkanWindow>>,
    hid_state: Arc<Mutex<HidState>>,
    done: Arc<AtomicBool>,
    final_shot_req: Arc<AtomicBool>,
) -> Option<std::thread::JoinHandle<HarnessOutcome>> {
    if !cfg.is_active() {
        return None;
    }

    Some(std::thread::spawn(move || {
        let start = Instant::now();
        let mut outcome = HarnessOutcome::default();
        let mut prev_thumb: Option<FrameThumb> = None;

        // Pending screenshot capture path (at most one in flight on VulkanWindow).
        let mut pending_shot: Option<PathBuf> = None;
        let mut single_taken = false;
        let mut captured_exact: HashSet<u64> = HashSet::new();
        let mut next_interval_frame = cfg.screenshot_interval_frames.filter(|&n| n > 0);
        let mut next_interval_ms = cfg.screenshot_interval_ms.filter(|&n| n > 0);
        let mut final_shot_started = false;
        let mut shot_seq = cfg.shot_seq_start;

        let mut script_was_active = false;
        let bench_start_ms = cfg.bench_start_ms.unwrap_or(0);
        let bench_start_frame = cfg.bench_start_frame.unwrap_or(0);
        let mut last_ram_sample_ms = 0u64;

        loop {
            let is_done = done.load(Ordering::Acquire);
            let frame = gpu.presented_frames();
            let elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

            if !is_done
                && elapsed_ms >= bench_start_ms
                && frame >= bench_start_frame
                && elapsed_ms.saturating_sub(last_ram_sample_ms) >= 100
            {
                last_ram_sample_ms = elapsed_ms;
                let rss_mb = ryujinx_common::system_interop::process_resident_memory_mib();
                if rss_mb > outcome.peak_ram_mb {
                    outcome.peak_ram_mb = rss_mb;
                }
            }

            // 1. Apply scripted inputs while running.
            if !is_done {
                if let Some(ref script) = cfg.input_script {
                    let (snaps, touches, mouse, motions, active) =
                        script.evaluate_full(frame, elapsed_ms);
                    if active > 0 {
                        outcome.input_active_ticks += 1;
                        {
                            let mut hid = hid_state.lock();
                            hid.scripted_gamepad = snaps[0];
                            for (i, &snap) in snaps.iter().enumerate() {
                                if i < hid.scripted_gamepads.len() {
                                    hid.scripted_gamepads[i] = snap;
                                }
                            }
                            hid.touches = touches;
                            if let Some((dx, dy, left, right)) = mouse {
                                hid.mouse.position.0 =
                                    (hid.mouse.position.0 + dx).clamp(0.0, 1280.0);
                                hid.mouse.position.1 =
                                    (hid.mouse.position.1 + dy).clamp(0.0, 720.0);
                                hid.mouse.set_pressed(MouseButton::Button1, left);
                                hid.mouse.set_pressed(MouseButton::Button2, right);
                                hid.apply_mouse_optical_delta(dx, dy);
                            }
                            for (i, &m) in motions.iter().enumerate() {
                                if i < hid.motion.len() {
                                    hid.motion[i] = m;
                                }
                            }
                        }
                        script_was_active = true;
                    } else if script_was_active {
                        {
                            let mut hid = hid_state.lock();
                            hid.scripted_gamepad = None;
                            hid.scripted_gamepads.fill(None);
                            hid.touches.clear();
                            hid.mouse.set_pressed(MouseButton::Button1, false);
                            hid.mouse.set_pressed(MouseButton::Button2, false);
                            hid.motion.fill(None);
                        }
                        script_was_active = false;
                    }
                }
            }

            // 2. Poll any in-flight screenshot capture.
            if let (Some(vw), Some(path)) = (vulkan_window.as_ref(), pending_shot.as_ref()) {
                if let Some(shot) = vw.take_screenshot() {
                    let (mean_luma, non_black_ratio, luma_stddev, diff_from_prev, thumb) =
                        analyze_capture(&shot, prev_thumb.as_ref());
                    prev_thumb = Some(thumb);
                    if let Err(err) = save_screenshot_png(&shot, path) {
                        eprintln!("[screenshot] failed to save {}: {err:#}", path.display());
                    } else {
                        let cur_frame = gpu.presented_frames();
                        eprintln!(
                            "[screenshot] saved {}x{} frame #{} luma={mean_luma:.1} nonblack={:.1}% std={luma_stddev:.1} -> {}",
                            shot.width,
                            shot.height,
                            cur_frame,
                            non_black_ratio * 100.0,
                            path.display()
                        );
                        outcome.screenshots.push(ScreenshotMetrics {
                            frame: cur_frame,
                            elapsed_ms,
                            path: path.display().to_string(),
                            width: u32::try_from(shot.width.max(0)).unwrap_or(0),
                            height: u32::try_from(shot.height.max(0)).unwrap_or(0),
                            mean_luma,
                            non_black_ratio,
                            luma_stddev,
                            diff_from_prev,
                        });
                    }
                    pending_shot = None;
                }
            }

            // 3. Schedule next screenshot if none is in flight.
            if pending_shot.is_none() {
                if let Some(ref vw) = vulkan_window {
                    // Legacy single screenshot (`RYUJINX_SCREENSHOT`).
                    if !single_taken {
                        if let Some((target, ref path)) = cfg.single_screenshot {
                            if target <= 1 || frame + 1 >= target {
                                vw.request_screenshot();
                                pending_shot = Some(path.clone());
                                single_taken = true;
                            }
                        }
                    }

                    // Multi-frame screenshot directory captures.
                    if pending_shot.is_none() {
                        if let Some(ref dir) = cfg.screenshot_dir {
                            let mut trigger_label: Option<String> = None;

                            // Exact frame targets.
                            for &target in &cfg.screenshot_frames {
                                if !captured_exact.contains(&target)
                                    && (target <= 1 || frame + 1 >= target)
                                {
                                    captured_exact.insert(target);
                                    trigger_label = Some(format!("f{target:05}"));
                                    break;
                                }
                            }

                            // Frame-interval trigger.
                            if trigger_label.is_none() {
                                if let Some(target_f) = next_interval_frame {
                                    if frame >= target_f {
                                        let step = cfg.screenshot_interval_frames.unwrap_or(1);
                                        next_interval_frame =
                                            Some(frame.saturating_add(step.max(1)));
                                        trigger_label = Some(format!("f{frame:05}"));
                                    }
                                }
                            }

                            // Time-interval trigger (only when at least 1 frame exists).
                            if trigger_label.is_none() && frame > 0 {
                                if let Some(target_ms) = next_interval_ms {
                                    if elapsed_ms >= target_ms {
                                        let step = cfg.screenshot_interval_ms.unwrap_or(1000);
                                        next_interval_ms =
                                            Some(elapsed_ms.saturating_add(step.max(100)));
                                        trigger_label =
                                            Some(format!("t{elapsed_ms:05}ms_f{frame:05}"));
                                    }
                                }
                            }

                            // Final pre-shutdown capture request.
                            if trigger_label.is_none()
                                && !final_shot_started
                                && frame > 0
                                && final_shot_req.load(Ordering::Acquire)
                            {
                                final_shot_started = true;
                                trigger_label = Some(format!("final_f{frame:05}"));
                            }

                            if let Some(label) = trigger_label {
                                shot_seq += 1;
                                let path = dir.join(format!("shot_{shot_seq:02}_{label}.png"));
                                vw.request_screenshot();
                                pending_shot = Some(path);
                            }
                        }
                    }
                }
            }

            if is_done {
                if script_was_active {
                    let mut hid = hid_state.lock();
                    hid.scripted_gamepad = None;
                    hid.touches.clear();
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(8));
        }

        outcome
    }))
}

/// Writes a [`TestRunReport`] as pretty JSON to `path`.
///
/// # Errors
///
/// Returns an error if parent directories cannot be created or writing fails.
pub fn write_report_json(path: &Path, report: &TestRunReport) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create report dir {}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(report).context("serialize test run report")?;
    std::fs::write(path, json).with_context(|| format!("write report {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{InputScript, compute_in_game_stats, parse_button};
    use ryujinx_input::{GamepadButtonInputId, StickInputId};

    #[test]
    fn compute_in_game_stats_excludes_title_screen_frames() {
        // 500 fast 1000-FPS title-screen frames during [100ms, 600ms) followed by
        // 120 steady 60-FPS in-game frames during [10_000ms, 12_000ms).
        let mut ts = Vec::new();
        for i in 0..500u64 {
            ts.push(100_000 + i * 1_000);
        }
        for i in 0..121u64 {
            ts.push(10_000_000 + i * 16_667);
        }
        let stats =
            compute_in_game_stats(&ts, Some(10_000), None, 2048).expect("in-game window stats");
        assert_eq!(stats.frames, 121);
        assert!(
            (stats.steady_fps - 60.0).abs() < 0.2,
            "fps={}",
            stats.steady_fps
        );
        assert!((stats.p99_ms - 16.667).abs() < 0.05, "p99={}", stats.p99_ms);
        assert_eq!(stats.peak_ram_mb, 2048);

        let by_frame =
            compute_in_game_stats(&ts, None, Some(501), 2048).expect("frame-based window stats");
        assert_eq!(by_frame.frames, 121);
        assert!((by_frame.steady_fps - 60.0).abs() < 0.2);
    }

    #[test]
    fn parses_frame_time_and_repeat_input_events() {
        let script = InputScript::parse_spec(
            "f10+5:btn:A+Plus; t1000+500:stick:L:0.5,-1.0; every:f60:120:10:btn:L+R; f20+4:touch:640,360",
        )
        .expect("parse script");
        assert_eq!(script.events.len(), 4);

        let (snap, touches, active) = script.evaluate(12, 0);
        assert_eq!(active, 1);
        assert!(snap.is_pressed(GamepadButtonInputId::A));
        assert!(snap.is_pressed(GamepadButtonInputId::Plus));
        assert_eq!(touches, [] as [super::TouchPoint; 0]);

        let (snap2, _, active2) = script.evaluate(0, 1200);
        assert_eq!(active2, 1);
        assert_eq!(snap2.stick(StickInputId::Left), (0.5, -1.0));

        let (snap3, _, active3) = script.evaluate(185, 0);
        assert_eq!(active3, 1);
        assert!(snap3.is_pressed(GamepadButtonInputId::LeftShoulder));
        assert!(snap3.is_pressed(GamepadButtonInputId::RightShoulder));

        let (_, touches4, active4) = script.evaluate(22, 0);
        assert_eq!(active4, 1);
        assert_eq!(touches4.len(), 1);
        assert_eq!((touches4[0].x, touches4[0].y), (640, 360));
    }

    #[test]
    fn parses_presets_and_buttons() {
        let s = InputScript::parse_spec("@preset:auto_advance").expect("preset");
        assert!(!s.events.is_empty());
        assert_eq!(s.min_frame, 15);
        // Wall-clock preset events must not fire before initial frames render.
        let (_, _, active_early) = s.evaluate(2, 31_000);
        assert_eq!(active_early, 0);
        let (_, _, active_ready) = s.evaluate(15, 31_000);
        assert!(active_ready > 0);
        assert_eq!(
            parse_button("ZL").unwrap(),
            GamepadButtonInputId::LeftTrigger
        );
        assert_eq!(parse_button("start").unwrap(), GamepadButtonInputId::Plus);
        assert_eq!(parse_button("C").unwrap(), GamepadButtonInputId::Misc1);
        assert_eq!(parse_button("GL").unwrap(), GamepadButtonInputId::Paddle1);
        assert_eq!(parse_button("GR").unwrap(), GamepadButtonInputId::Paddle2);

        let s2 = InputScript::parse_spec(
            "f5+3:btn:C+GL+GR; f5+3:mouse:12,-8:L; f5+3:motion:0,0,-1,0.2,0.0,-0.1",
        )
        .expect("switch2 controls");
        let (snaps, _, mouse, motions, active) = s2.evaluate_full(6, 0);
        assert_eq!(active, 3);
        let p1 = snaps[0].expect("p1");
        assert!(p1.is_pressed(GamepadButtonInputId::Misc1));
        assert!(p1.is_pressed(GamepadButtonInputId::Paddle1));
        assert!(p1.is_pressed(GamepadButtonInputId::Paddle2));
        assert_eq!(mouse, Some((12.0, -8.0, true, false)));
        let m = motions[0].expect("motion");
        assert_eq!(m.acceleration, [0.0, 0.0, -1.0]);
        assert_eq!(m.angular_velocity, [0.2, 0.0, -0.1]);
    }
}
