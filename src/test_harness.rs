// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Automated headless testing harness: scripted HID input injection,
//! multi-frame screenshot scheduling with image telemetry, audio activity
//! metrics, and structured JSON test reports.

#![deny(unsafe_code)]

use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::Write as _;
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
use ryujinx_common::utilities::utc_time::{utc_now_compact_stamp, utc_now_rfc3339};
use ryujinx_graphics_vulkan::VulkanWindow;
use ryujinx_hle::gpu_executor::GpuExecutorHandle;
use ryujinx_horizon::services::hid::devices::TouchPoint;
use ryujinx_horizon::services::hid::npad::NpadButton;
use ryujinx_horizon::services::hid::npad_devices::MotionInput;
use ryujinx_horizon::services::hid::service::HidState;
use ryujinx_horizon::services::hid::shared_memory::NpadStyleTag;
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
    /// When `spec` starts with `@` (other than `@preset:`), the file at `<path>`
    /// is read, blank lines and `# ...` comments are stripped, and non-empty
    /// lines are joined with `;` before parsing.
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
            load_input_script_file(Path::new(file_path.trim()))?
        } else {
            strip_script_comments_and_join(trimmed)
        };

        let mut events = Vec::new();
        for clause in body.split(';') {
            let trimmed_clause = clause.trim();
            if trimmed_clause.is_empty() {
                continue;
            }
            events.push(parse_event_clause(trimmed_clause)?);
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

/// Environment variable pointing a spawned game window to an optional live
/// recording control file written by the desktop GUI.
pub const RECORD_CONTROL_ENV: &str = "SWITCHEMU_RECORD_CTL";

/// Returns the default directory for recorded human input replay scripts
/// (`<data_dir>/replays`).
#[must_use]
pub fn replays_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("replays")
}

/// Builds a default human-readable replay filename such as
/// `0100152000022000_20261226_173000_replay.txt`.
#[must_use]
pub fn default_replay_filename(title_id: Option<u64>) -> String {
    let stamp = utc_now_compact_stamp();
    match title_id {
        Some(tid) if tid != 0 => format!("{tid:016x}_{stamp}_replay.txt"),
        _ => format!("input_{stamp}_replay.txt"),
    }
}

/// Live recording control command exchanged between the desktop GUI and a
/// running child game window via [`RECORD_CONTROL_ENV`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordControlCommand {
    /// Start recording Player 1 controller input to the target file path.
    Start(PathBuf),
    /// Stop recording and atomically flush the active replay script to disk.
    Stop,
}

/// Writes a [`RecordControlCommand`] atomically to `ctl_path`.
///
/// # Errors
///
/// Returns an error if the parent directory cannot be created or the control
/// file cannot be written.
pub fn write_record_control_command(ctl_path: &Path, cmd: &RecordControlCommand) -> Result<()> {
    let payload = match cmd {
        RecordControlCommand::Start(path) => format!("START\n{}\n", path.display()),
        RecordControlCommand::Stop => "STOP\n".to_owned(),
    };
    write_string_atomic(ctl_path, &payload)
}

/// Polls and consumes a pending [`RecordControlCommand`] from `ctl_path`, if
/// present.
#[must_use]
pub fn poll_record_control_command(ctl_path: &Path) -> Option<RecordControlCommand> {
    let raw = std::fs::read_to_string(ctl_path).ok()?;
    let _ = std::fs::remove_file(ctl_path);
    let mut lines = raw.lines();
    let verb = lines.next()?.trim();
    if verb.eq_ignore_ascii_case("START") {
        let path_str = lines.next()?.trim();
        if !path_str.is_empty() {
            return Some(RecordControlCommand::Start(PathBuf::from(path_str)));
        }
    } else if verb.eq_ignore_ascii_case("STOP") {
        return Some(RecordControlCommand::Stop);
    }
    None
}

/// Reads an `@<path>` replay script file, strips optional UTF-8 BOM, blank
/// lines, and `# ...` comments, and joins non-empty lines with `;`.
fn load_input_script_file(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read input script file {}", path.display()))?;
    Ok(strip_script_comments_and_join(&raw))
}

/// Strips optional leading UTF-8 BOM, `# ...` comments, and blank lines,
/// joining remaining non-empty lines with `;`.
fn strip_script_comments_and_join(raw: &str) -> String {
    let cleaned = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut joined = String::new();
    for line in cleaned.lines() {
        let code = line.split('#').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        if !joined.is_empty() {
            joined.push(';');
        }
        joined.push_str(code);
    }
    joined
}

/// Mapping between Switch HID [`NpadButton`] flags and their canonical
/// `InputScript` token names accepted by [`parse_button`].
const RECORDABLE_BUTTONS: &[(NpadButton, &str)] = &[
    (NpadButton::A, "A"),
    (NpadButton::B, "B"),
    (NpadButton::X, "X"),
    (NpadButton::Y, "Y"),
    (NpadButton::L, "L"),
    (NpadButton::R, "R"),
    (NpadButton::ZL, "ZL"),
    (NpadButton::ZR, "ZR"),
    (NpadButton::PLUS, "Plus"),
    (NpadButton::MINUS, "Minus"),
    (NpadButton::L_STICK, "LeftStick"),
    (NpadButton::R_STICK, "RightStick"),
    (NpadButton::DPAD_UP, "DPadUp"),
    (NpadButton::DPAD_DOWN, "DPadDown"),
    (NpadButton::DPAD_LEFT, "DPadLeft"),
    (NpadButton::DPAD_RIGHT, "DPadRight"),
    (NpadButton::SL_LEFT, "SL"),
    (NpadButton::SR_LEFT, "SR"),
    (NpadButton::SL_RIGHT, "SLR"),
    (NpadButton::SR_RIGHT, "SRR"),
    (NpadButton::C, "C"),
    (NpadButton::GL, "GL"),
    (NpadButton::GR, "GR"),
];

/// Inner deadzone for analog stick recording (axes `< 0.04` snap to `0.0`).
const RECORDER_STICK_DEADZONE: f32 = 0.04;
/// Minimum per-axis delta required before emitting a new analog stick span.
const RECORDER_STICK_DELTA: f32 = 0.04;
/// Large sudden stick deflection delta that triggers an immediate span split.
const RECORDER_STICK_SNAP_DELTA: f32 = 0.25;
/// Minimum cadence (ms) between smooth analog stick or motion spans (~30 Hz).
const RECORDER_SMOOTH_CADENCE_MS: u64 = 33;
/// Rest gravity vector for an upright idle Switch controller (`G`).
const RECORDER_REST_ACCEL: [f32; 3] = [0.0, 0.0, -1.0];
/// Minimum acceleration delta (`G`) to treat six-axis motion as active/changed.
const RECORDER_MOTION_ACCEL_DELTA: f32 = 0.05;
/// Minimum angular velocity (`rev/s`) to treat gyroscope motion as active/changed.
const RECORDER_MOTION_GYRO_DELTA: f32 = 0.02;

/// Point-in-time snapshot of Player 1's live controller state sampled right
/// after HID input polling.
#[derive(Debug, Clone, Copy, Default)]
pub struct Player1Sample {
    /// Pressed Switch controller buttons (`NpadButton` bitmask).
    pub buttons: NpadButton,
    /// Left analog stick normalized to `[-1.0, 1.0]`.
    pub left_stick: (f32, f32),
    /// Right analog stick normalized to `[-1.0, 1.0]`.
    pub right_stick: (f32, f32),
    /// Optional 6-axis motion sample `(accel_g, gyro_rev_per_sec)`.
    pub motion: Option<([f32; 3], [f32; 3])>,
}

/// Converts a Switch `AnalogStickState` axis (`-32768..=32767`) back to
/// normalized `[-1.0, 1.0]`.
fn unscale_stick_axis(raw: i32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let v = if raw < 0 {
        raw as f32 / 32_768.0
    } else {
        raw as f32 / 32_767.0
    };
    v.clamp(-1.0, 1.0)
}

/// Reads Player 1's live polled state (physical gamepad, keyboard-as-P1,
/// mouse-panning, and 6-axis gyro/DSU motion) from [`HidState`].
#[must_use]
pub fn sample_player1_from_hid(hid: &HidState) -> Player1Sample {
    let slot = if !hid.npads.docked && !hid.shared_memory.npads[8].style_set.is_empty() {
        8
    } else {
        0
    };
    let npad = &hid.shared_memory.npads[slot];
    let common = npad.system_ext.latest();
    let six = if npad.style_set.contains(NpadStyleTag::HANDHELD) {
        npad.handheld_six_axis.latest()
    } else if npad.style_set.contains(NpadStyleTag::JOY_DUAL) {
        npad.joy_dual_six_axis.latest()
    } else if npad.style_set.contains(NpadStyleTag::JOY_LEFT) {
        npad.joy_left_six_axis.latest()
    } else if npad.style_set.contains(NpadStyleTag::JOY_RIGHT) {
        npad.joy_right_six_axis.latest()
    } else {
        npad.full_key_six_axis.latest()
    };
    let motion = if six.sampling_number > 0 {
        Some((six.acceleration, six.angular_velocity))
    } else {
        None
    };
    Player1Sample {
        buttons: common.buttons,
        left_stick: (
            unscale_stick_axis(common.analog_stick_l.x),
            unscale_stick_axis(common.analog_stick_l.y),
        ),
        right_stick: (
            unscale_stick_axis(common.analog_stick_r.x),
            unscale_stick_axis(common.analog_stick_r.y),
        ),
        motion,
    }
}

/// Summary returned when an [`InputScriptRecorder`] finishes and writes its
/// replay file to disk.
#[derive(Debug, Clone)]
pub struct RecordedScriptSummary {
    /// Destination path written atomically to disk.
    pub path: PathBuf,
    /// Total emitted input event spans.
    pub event_count: usize,
    /// Total recorded duration in milliseconds.
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Copy)]
struct ActiveStickSpan {
    start_ms: u64,
    x: f32,
    y: f32,
}

#[derive(Debug, Clone, Copy)]
struct ActiveMotionSpan {
    start_ms: u64,
    accel: [f32; 3],
    gyro: [f32; 3],
}

#[derive(Debug, Clone)]
struct RecordedLine {
    start_ms: u64,
    seq: u64,
    line: String,
}

/// Quantizes one analog stick axis with deadzone snapping and 3-decimal
/// rounding, canonicalizing `-0.0` to `0.0`.
fn quantize_stick_axis(raw: f32) -> f32 {
    if !raw.is_finite() {
        return 0.0;
    }
    let clamped = raw.clamp(-1.0, 1.0);
    if clamped.abs() < RECORDER_STICK_DEADZONE {
        return 0.0;
    }
    let q = (clamped * 1000.0).round() / 1000.0;
    if q == 0.0 { 0.0 } else { q }
}

/// Quantizes a 3-element motion vector to 3 decimal places, replacing
/// non-finite values with `0.0`.
fn quantize_vec3(raw: [f32; 3], max_abs: f32) -> [f32; 3] {
    let quant = |v: f32| -> f32 {
        if !v.is_finite() {
            return 0.0;
        }
        let q = (v.clamp(-max_abs, max_abs) * 1000.0).round() / 1000.0;
        if q == 0.0 { 0.0 } else { q }
    };
    [quant(raw[0]), quant(raw[1]), quant(raw[2])]
}

/// Returns whether a `(accel_g, gyro_rev_per_sec)` sample represents active
/// non-rest controller motion (ignoring both uninitialized zero vectors and
/// the standard `(0, 0, -1)` stationary gravity rest vector).
fn is_motion_active(accel: [f32; 3], gyro: [f32; 3]) -> bool {
    let all_zero = accel.iter().all(|&v| v == 0.0) && gyro.iter().all(|&v| v == 0.0);
    if all_zero {
        return false;
    }
    let accel_moved =
        (0..3).any(|i| (accel[i] - RECORDER_REST_ACCEL[i]).abs() > RECORDER_MOTION_ACCEL_DELTA);
    let gyro_moved = gyro.iter().any(|&v| v.abs() > RECORDER_MOTION_GYRO_DELTA);
    accel_moved || gyro_moved
}

/// Atomically writes `content` to `path` via a sibling `.tmp` file + rename.
fn write_string_atomic(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        }
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);
    {
        let mut file = std::fs::File::create(&tmp_path)
            .with_context(|| format!("create temp file {}", tmp_path.display()))?;
        file.write_all(content.as_bytes())
            .with_context(|| format!("write temp file {}", tmp_path.display()))?;
        file.flush()
            .with_context(|| format!("flush temp file {}", tmp_path.display()))?;
    }
    if let Err(first_err) = std::fs::rename(&tmp_path, path) {
        // Fallback for filesystems where rename refuses to overwrite an
        // existing destination.
        if path.exists() {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp_path, path).with_context(|| {
                format!(
                    "rename {} -> {} (initial error: {first_err})",
                    tmp_path.display(),
                    path.display()
                )
            })?;
        } else {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(first_err)
                .with_context(|| format!("rename {} -> {}", tmp_path.display(), path.display()));
        }
    }
    Ok(())
}

/// Real-time human controller input recorder that converts live Player 1
/// gamepad, keyboard-mapped gamepad, and 6-axis motion samples into a compact,
/// deterministic `InputScript` replay file.
#[derive(Debug)]
pub struct InputScriptRecorder {
    output_path: PathBuf,
    title_id: u64,
    title_name: String,
    recorded_at: String,
    started_at: Instant,
    last_elapsed_ms: u64,
    held_buttons: [Option<u64>; RECORDABLE_BUTTONS.len()],
    left_stick: Option<ActiveStickSpan>,
    right_stick: Option<ActiveStickSpan>,
    active_motion: Option<ActiveMotionSpan>,
    events: Vec<RecordedLine>,
    next_seq: u64,
    finished: bool,
    auto_flush_on_drop: bool,
}

impl InputScriptRecorder {
    /// Creates a new recorder targeting `output_path` for `(title_id, title_name)`.
    #[must_use]
    pub fn new(output_path: PathBuf, title_id: u64, title_name: impl Into<String>) -> Self {
        Self {
            output_path,
            title_id,
            title_name: title_name.into(),
            recorded_at: utc_now_rfc3339(),
            started_at: Instant::now(),
            last_elapsed_ms: 0,
            held_buttons: [None; RECORDABLE_BUTTONS.len()],
            left_stick: None,
            right_stick: None,
            active_motion: None,
            events: Vec::new(),
            next_seq: 0,
            finished: false,
            auto_flush_on_drop: false,
        }
    }

    /// Enables best-effort automatic atomic flush if this recorder is dropped
    /// before [`Self::finish_and_write`] is explicitly called.
    pub const fn set_auto_flush_on_drop(&mut self, enabled: bool) {
        self.auto_flush_on_drop = enabled;
    }

    /// Resets the wall-clock origin `t=0` (used to align `--record-input-script`
    /// timestamps with guest CPU launch just like `--input-script`).
    pub const fn reset_origin(&mut self, origin: Instant) {
        self.started_at = origin;
    }

    /// Returns the destination file path.
    #[cfg(test)]
    #[must_use]
    pub fn output_path(&self) -> &Path {
        &self.output_path
    }

    /// Returns the number of completed event spans recorded so far.
    #[cfg(test)]
    #[must_use]
    pub fn recorded_event_count(&self) -> usize {
        self.events.len()
    }

    /// Returns milliseconds elapsed since this recorder's `t=0` origin.
    #[must_use]
    pub fn elapsed_now_ms(&self) -> u64 {
        let now_ms = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        now_ms.max(self.last_elapsed_ms)
    }

    /// Records one live Player 1 sample at the current wall-clock timestamp.
    pub fn record_sample(&mut self, sample: Player1Sample) {
        let elapsed_ms = self.elapsed_now_ms();
        self.record_sample_at(elapsed_ms, sample);
    }

    /// Records one Player 1 sample at an explicit timestamp `elapsed_ms`
    /// (monotonic non-decreasing).
    pub fn record_sample_at(&mut self, elapsed_ms: u64, sample: Player1Sample) {
        if self.finished {
            return;
        }
        let t = elapsed_ms.max(self.last_elapsed_ms);
        self.last_elapsed_ms = t;

        // 1. Discrete button press/release transitions.
        for (idx, &(flag, name)) in RECORDABLE_BUTTONS.iter().enumerate() {
            let pressed = sample.buttons.contains(flag);
            match (self.held_buttons[idx], pressed) {
                (None, true) => {
                    self.held_buttons[idx] = Some(t);
                }
                (Some(start_ms), false) => {
                    let dur_ms = t.saturating_sub(start_ms).max(1);
                    self.push_event(start_ms, format!("t{start_ms}+{dur_ms}:btn:{name}"));
                    self.held_buttons[idx] = None;
                }
                _ => {}
            }
        }

        // 2. Left and right analog sticks (deadzone + debounce + smooth cadence).
        self.update_stick(true, t, sample.left_stick);
        self.update_stick(false, t, sample.right_stick);

        // 3. Optional 6-axis IMU / gyro motion.
        self.update_motion(t, sample.motion);
    }

    fn update_stick(&mut self, is_left: bool, t: u64, raw: (f32, f32)) {
        let qx = quantize_stick_axis(raw.0);
        let qy = quantize_stick_axis(raw.1);
        let is_zero = qx == 0.0 && qy == 0.0;
        let label = if is_left { "L" } else { "R" };
        let current = if is_left {
            self.left_stick
        } else {
            self.right_stick
        };

        let next = current.map_or_else(
            || {
                (!is_zero).then_some(ActiveStickSpan {
                    start_ms: t,
                    x: qx,
                    y: qy,
                })
            },
            |span| {
                if is_zero {
                    let dur_ms = t.saturating_sub(span.start_ms).max(1);
                    self.push_event(
                        span.start_ms,
                        format!(
                            "t{}+{dur_ms}:stick:{label}:{:.3},{:.3}",
                            span.start_ms, span.x, span.y
                        ),
                    );
                    None
                } else {
                    let dx = (qx - span.x).abs();
                    let dy = (qy - span.y).abs();
                    let age = t.saturating_sub(span.start_ms);
                    let big_snap = t > span.start_ms
                        && (dx > RECORDER_STICK_SNAP_DELTA || dy > RECORDER_STICK_SNAP_DELTA);
                    let smooth_step = age >= RECORDER_SMOOTH_CADENCE_MS
                        && (dx > RECORDER_STICK_DELTA || dy > RECORDER_STICK_DELTA);
                    if big_snap || smooth_step {
                        let dur_ms = age.max(1);
                        self.push_event(
                            span.start_ms,
                            format!(
                                "t{}+{dur_ms}:stick:{label}:{:.3},{:.3}",
                                span.start_ms, span.x, span.y
                            ),
                        );
                        Some(ActiveStickSpan {
                            start_ms: t,
                            x: qx,
                            y: qy,
                        })
                    } else {
                        Some(span)
                    }
                }
            },
        );

        if is_left {
            self.left_stick = next;
        } else {
            self.right_stick = next;
        }
    }

    fn update_motion(&mut self, t: u64, raw_motion: Option<([f32; 3], [f32; 3])>) {
        let active_sample = raw_motion.and_then(|(accel, gyro)| {
            let qa = quantize_vec3(accel, 16.0);
            let qg = quantize_vec3(gyro, 16.0);
            is_motion_active(qa, qg).then_some((qa, qg))
        });

        match (self.active_motion, active_sample) {
            (None, None) => {}
            (None, Some((accel, gyro))) => {
                self.active_motion = Some(ActiveMotionSpan {
                    start_ms: t,
                    accel,
                    gyro,
                });
            }
            (Some(span), None) => {
                let dur_ms = t.saturating_sub(span.start_ms).max(1);
                self.push_motion_span(span, dur_ms);
                self.active_motion = None;
            }
            (Some(span), Some((accel, gyro))) => {
                let age = t.saturating_sub(span.start_ms);
                let accel_changed =
                    (0..3).any(|i| (accel[i] - span.accel[i]).abs() > RECORDER_MOTION_ACCEL_DELTA);
                let gyro_changed =
                    (0..3).any(|i| (gyro[i] - span.gyro[i]).abs() > RECORDER_MOTION_GYRO_DELTA);
                if age >= RECORDER_SMOOTH_CADENCE_MS && (accel_changed || gyro_changed) {
                    let dur_ms = age.max(1);
                    self.push_motion_span(span, dur_ms);
                    self.active_motion = Some(ActiveMotionSpan {
                        start_ms: t,
                        accel,
                        gyro,
                    });
                }
            }
        }
    }

    fn push_motion_span(&mut self, span: ActiveMotionSpan, dur_ms: u64) {
        self.push_event(
            span.start_ms,
            format!(
                "t{}+{dur_ms}:motion:{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
                span.start_ms,
                span.accel[0],
                span.accel[1],
                span.accel[2],
                span.gyro[0],
                span.gyro[1],
                span.gyro[2],
            ),
        );
    }

    fn push_event(&mut self, start_ms: u64, line: String) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.events.push(RecordedLine {
            start_ms,
            seq,
            line,
        });
    }

    /// Flushes all still-held buttons, analog sticks, and active motion spans
    /// at `end_ms` and marks the recorder finished.
    pub fn finish_at(&mut self, end_ms: u64) {
        if self.finished {
            return;
        }
        let end = end_ms.max(self.last_elapsed_ms);
        self.last_elapsed_ms = end;

        for (idx, &(_, name)) in RECORDABLE_BUTTONS.iter().enumerate() {
            if let Some(start_ms) = self.held_buttons[idx].take() {
                let dur_ms = end.saturating_sub(start_ms).max(1);
                self.push_event(start_ms, format!("t{start_ms}+{dur_ms}:btn:{name}"));
            }
        }
        if let Some(span) = self.left_stick.take() {
            let dur_ms = end.saturating_sub(span.start_ms).max(1);
            self.push_event(
                span.start_ms,
                format!(
                    "t{}+{dur_ms}:stick:L:{:.3},{:.3}",
                    span.start_ms, span.x, span.y
                ),
            );
        }
        if let Some(span) = self.right_stick.take() {
            let dur_ms = end.saturating_sub(span.start_ms).max(1);
            self.push_event(
                span.start_ms,
                format!(
                    "t{}+{dur_ms}:stick:R:{:.3},{:.3}",
                    span.start_ms, span.x, span.y
                ),
            );
        }
        if let Some(span) = self.active_motion.take() {
            let dur_ms = end.saturating_sub(span.start_ms).max(1);
            self.push_motion_span(span, dur_ms);
        }

        self.events.sort_by_key(|ev| (ev.start_ms, ev.seq));
        self.finished = true;
    }

    /// Renders the complete replay script (header comments + chronologically
    /// ordered event lines with pure LF line endings).
    #[must_use]
    pub fn render_script(&self) -> String {
        let mut out =
            String::with_capacity(self.events.len().saturating_mul(32).saturating_add(192));
        let clean_title = self.title_name.replace(['\r', '\n'], " ");
        let _ = writeln!(out, "# SwitchEmu Input Replay");
        let _ = writeln!(out, "# title_id={:016x}", self.title_id);
        if !clean_title.trim().is_empty() {
            let _ = writeln!(out, "# title_name={}", clean_title.trim());
        }
        let _ = writeln!(out, "# recorded_at={}", self.recorded_at);
        let _ = writeln!(out, "# duration_ms={}", self.last_elapsed_ms);
        let _ = writeln!(out, "# events={}", self.events.len());
        for ev in &self.events {
            let _ = writeln!(out, "{}", ev.line);
        }
        out
    }

    /// Flushes all active inputs at `end_ms` and atomically writes the replay
    /// script to [`Self::output_path`].
    ///
    /// # Errors
    ///
    /// Returns an error if creating directories or writing/renaming the file fails.
    pub fn finish_and_write_at(&mut self, end_ms: u64) -> Result<RecordedScriptSummary> {
        self.finish_at(end_ms);
        let content = self.render_script();
        write_string_atomic(&self.output_path, &content)?;
        Ok(RecordedScriptSummary {
            path: self.output_path.clone(),
            event_count: self.events.len(),
            duration_ms: self.last_elapsed_ms,
        })
    }

    /// Flushes all active inputs at the current wall-clock time and atomically
    /// writes the replay script to [`Self::output_path`].
    ///
    /// # Errors
    ///
    /// Returns an error if creating directories or writing/renaming the file fails.
    pub fn finish_and_write(&mut self) -> Result<RecordedScriptSummary> {
        let end_ms = self.elapsed_now_ms();
        self.finish_and_write_at(end_ms)
    }
}

impl Drop for InputScriptRecorder {
    fn drop(&mut self) {
        if !self.finished && self.auto_flush_on_drop {
            let _ = self.finish_and_write();
        }
    }
}

/// Lock-light shared handle to an optional live [`InputScriptRecorder`].
///
/// Inactive ticks pay only a single relaxed atomic load (`is_recording()`).
#[derive(Debug, Clone, Default)]
pub struct SharedInputRecorder {
    active: Arc<AtomicBool>,
    inner: Arc<Mutex<Option<InputScriptRecorder>>>,
}

impl SharedInputRecorder {
    /// Creates an inactive shared recorder handle.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` while live input recording is active.
    #[must_use]
    pub fn is_recording(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Starts recording Player 1 input to `output_path`. If a previous
    /// recording was still active, it is flushed cleanly first.
    pub fn start(&self, output_path: PathBuf, title_id: u64, title_name: impl Into<String>) {
        let mut rec = InputScriptRecorder::new(output_path, title_id, title_name);
        rec.set_auto_flush_on_drop(true);
        let prev = self.inner.lock().replace(rec);
        self.active.store(true, Ordering::Release);
        if let Some(mut old_rec) = prev {
            if let Err(err) = old_rec.finish_and_write() {
                tracing::warn!(error = %err, "failed to flush previous input recording");
            }
        }
    }

    /// Aligns the active recorder's `t=0` origin with `origin` (no-op if inactive).
    pub fn reset_origin(&self, origin: Instant) {
        if !self.is_recording() {
            return;
        }
        if let Some(ref mut rec) = *self.inner.lock() {
            rec.reset_origin(origin);
        }
    }

    /// Returns the active destination path, if currently recording.
    #[cfg(test)]
    #[must_use]
    pub fn active_path(&self) -> Option<PathBuf> {
        if !self.is_recording() {
            return None;
        }
        self.inner
            .lock()
            .as_ref()
            .map(|rec| rec.output_path().to_path_buf())
    }

    /// Feeds an already-sampled [`Player1Sample`] to the active recorder.
    /// Performs a single relaxed atomic check when inactive.
    pub fn record_sample(&self, sample: Player1Sample) {
        if !self.is_recording() {
            return;
        }
        if let Some(ref mut rec) = *self.inner.lock() {
            rec.record_sample(sample);
        }
    }

    /// Samples Player 1's live polled state from `hid` and feeds it to the
    /// active recorder. Performs a single relaxed atomic check when inactive.
    #[cfg(test)]
    pub fn record_hid_state(&self, hid: &HidState) {
        if !self.is_recording() {
            return;
        }
        let sample = sample_player1_from_hid(hid);
        self.record_sample(sample);
    }

    /// Stops recording (if active), flushes all held inputs, and writes the
    /// replay file atomically to disk. Safe to call multiple times.
    ///
    /// # Errors
    ///
    /// Returns an error if writing the replay file fails.
    pub fn stop_and_flush(&self) -> Result<Option<RecordedScriptSummary>> {
        self.active.store(false, Ordering::Release);
        let taken = self.inner.lock().take();
        match taken {
            Some(mut rec) => Ok(Some(rec.finish_and_write()?)),
            None => Ok(None),
        }
    }
}

/// Which thread samples live input for the recorder. Exactly one must: the window
/// and the harness monitor each poll on their own schedule, so both together
/// record every change twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputSampler {
    /// The window event loop, right after it polls host input.
    Window,
    /// The harness monitor thread, for headless runs.
    Monitor,
}

impl InputSampler {
    /// The recorder that [`spawn_monitor`] has to feed, if any.
    #[must_use]
    pub fn monitor_recorder(self, recorder: &SharedInputRecorder) -> Option<SharedInputRecorder> {
        (self == Self::Monitor).then(|| recorder.clone())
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
    /// Optional path to record Player 1's live controller inputs into a replay script.
    pub record_input_script: Option<PathBuf>,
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
    /// Returns whether any monitor work (screenshots, scripted inputs, or live
    /// input recording) is active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.screenshot_dir.is_some()
            || self.single_screenshot.is_some()
            || self.bench_start_ms.is_some()
            || self.bench_start_frame.is_some()
            || self.record_input_script.is_some()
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

/// Spawns the background harness monitor thread driving scripted inputs, scheduled
/// screenshot captures, and live input sampling for `input_recorder` (`None` if the
/// window samples input itself) until `done` is signalled.
#[allow(clippy::too_many_lines)]
pub fn spawn_monitor(
    cfg: TestHarnessConfig,
    gpu: Arc<dyn GpuExecutorHandle>,
    vulkan_window: Option<Arc<VulkanWindow>>,
    hid_state: Arc<Mutex<HidState>>,
    input_recorder: Option<SharedInputRecorder>,
    done: Arc<AtomicBool>,
    final_shot_req: Arc<AtomicBool>,
) -> Option<std::thread::JoinHandle<HarnessOutcome>> {
    let is_recording = input_recorder
        .as_ref()
        .is_some_and(SharedInputRecorder::is_recording);
    if !cfg.is_active() && !is_recording {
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

            // 1. Apply scripted inputs (or sample live human inputs for recording) while running.
            if !is_done {
                if let Some(recorder) = input_recorder.as_ref().filter(|r| r.is_recording()) {
                    let sample = sample_player1_from_hid(&hid_state.lock());
                    recorder.record_sample(sample);
                }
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
    use super::{
        InputSampler, InputScript, InputScriptRecorder, Player1Sample, RecordControlCommand,
        SharedInputRecorder, TestHarnessConfig, compute_in_game_stats, parse_button,
        poll_record_control_command, spawn_monitor, write_record_control_command,
    };
    use ryujinx_horizon::services::hid::npad::NpadButton;
    use ryujinx_horizon::services::hid::npad_devices::{MotionInput, controller_type};
    use ryujinx_horizon::services::hid::service::HidState;
    use ryujinx_input::{GamepadButtonInputId, Key, StickInputId};

    /// Windowed sessions sample input in the window's event loop, so the monitor thread
    /// must leave the recorder alone there, but is the only one to feed it headless.
    #[test]
    fn monitor_samples_input_only_for_headless_sessions() {
        use parking_lot::Mutex;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        let dir =
            std::env::temp_dir().join(format!("switchemu_input_sampler_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let space = ryujinx_cpu::HostMappedAddressSpace::new(8);
        let (gpu, _) = ryujinx_hle::gpu_executor::start_with_backend("null", space.memory_view());

        for (sampler, expected_events) in [(InputSampler::Window, 0), (InputSampler::Monitor, 1)] {
            let mut hid = HidState::new();
            hid.npads.active = true;
            hid.npads.configure(0, controller_type::PRO_CONTROLLER);
            hid.keyboard_as_player1 = true;
            hid.keyboard.set_pressed(Key::Z, true);
            hid.tick_input();

            let out_path = dir.join(format!("{sampler:?}.txt"));
            let recorder = SharedInputRecorder::new();
            recorder.start(out_path.clone(), 0, "Test");
            // What `--record-input-script` sets, which keeps the monitor running either way.
            let cfg = TestHarnessConfig {
                record_input_script: Some(out_path),
                ..TestHarnessConfig::default()
            };
            let hid = Arc::new(Mutex::new(hid));
            let done = Arc::new(AtomicBool::new(false));
            let monitor = spawn_monitor(
                cfg,
                Arc::clone(&gpu),
                None,
                Arc::clone(&hid),
                sampler.monitor_recorder(&recorder),
                Arc::clone(&done),
                Arc::new(AtomicBool::new(false)),
            )
            .expect("the harness is active");

            // Wait for the held button to show up, or long enough that it would have.
            let has_event = || {
                recorder
                    .inner
                    .lock()
                    .as_ref()
                    .is_some_and(|rec| rec.held_buttons.iter().any(Option::is_some))
            };
            let deadline = Instant::now()
                + match sampler {
                    InputSampler::Window => Duration::from_millis(200),
                    InputSampler::Monitor => Duration::from_secs(10),
                };
            while !has_event() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            done.store(true, Ordering::Release);
            monitor.join().expect("monitor thread");

            let summary = recorder
                .stop_and_flush()
                .expect("write replay")
                .expect("was recording");
            assert_eq!(summary.event_count, expected_events, "{sampler:?}");
        }
        gpu.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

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

    #[test]
    fn recorder_buttons_sticks_motion_finish_and_at_file_round_trip() {
        let dir = std::env::temp_dir().join(format!(
            "switchemu_recorder_roundtrip_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let out_path = dir.join("s2_starfox_replay.txt");

        let mut rec =
            InputScriptRecorder::new(out_path.clone(), 0x0400_1510_0B51_4001, "Star Fox Switch 2");

        // Idle sample with sub-deadzone stick jitter & stationary rest gravity
        // must produce zero events.
        rec.record_sample_at(
            100,
            Player1Sample {
                buttons: NpadButton::empty(),
                left_stick: (0.02, -0.03),
                right_stick: (-0.01, 0.039),
                motion: Some(([0.0, 0.0, -1.0], [0.0, 0.0, 0.0])),
            },
        );
        assert_eq!(rec.recorded_event_count(), 0);

        // Press A at t=500, start left-stick steer (0.50, 0.80), and active gyro tilt.
        rec.record_sample_at(
            500,
            Player1Sample {
                buttons: NpadButton::A,
                left_stick: (0.50, 0.80),
                right_stick: (0.0, 0.0),
                motion: Some(([0.25, -0.10, -0.95], [0.15, 0.0, -0.08])),
            },
        );
        // Simultaneous ZR + DPadRight while A is still held; tiny stick jitter
        // within <= 0.04 debounce must NOT split the stick span.
        rec.record_sample_at(
            560,
            Player1Sample {
                buttons: NpadButton::A | NpadButton::ZR | NpadButton::DPAD_RIGHT,
                left_stick: (0.52, 0.78),
                right_stick: (-0.75, 0.0),
                motion: Some(([0.26, -0.10, -0.95], [0.15, 0.0, -0.08])),
            },
        );
        // Release A at t=750, keep ZR + DPadRight held, sweep left stick to (0.90, 0.40)
        // (> 33ms cadence + > 0.04 delta -> emits first stick span and starts second),
        // return motion to stationary rest.
        rec.record_sample_at(
            750,
            Player1Sample {
                buttons: NpadButton::ZR | NpadButton::DPAD_RIGHT,
                left_stick: (0.90, 0.40),
                right_stick: (-0.75, 0.0),
                motion: Some(([0.0, 0.0, -1.0], [0.0, 0.0, 0.0])),
            },
        );
        // Release left stick back to deadzone at t=900; leave ZR, DPadRight, and
        // right stick still held until finish at t=1100 to verify exit flushing!
        rec.record_sample_at(
            900,
            Player1Sample {
                buttons: NpadButton::ZR | NpadButton::DPAD_RIGHT | NpadButton::C,
                left_stick: (0.01, -0.02),
                right_stick: (-0.75, 0.0),
                motion: Some(([0.0, 0.0, -1.0], [0.0, 0.0, 0.0])),
            },
        );

        let summary = rec.finish_and_write_at(1100).expect("write replay file");
        assert_eq!(summary.path, out_path);
        assert_eq!(summary.duration_ms, 1100);
        assert!(summary.event_count >= 7, "events={}", summary.event_count);

        let text = std::fs::read_to_string(&out_path).expect("read written replay");
        assert!(text.contains("# SwitchEmu Input Replay\n"));
        assert!(text.contains("# title_id=040015100b514001\n"));
        assert!(text.contains("# recorded_at="));
        assert!(text.contains("t500+250:btn:A\n"));
        assert!(text.contains("t560+540:btn:ZR\n"));
        assert!(text.contains("t560+540:btn:DPadRight\n"));
        assert!(text.contains("t900+200:btn:C\n"));
        assert!(text.contains("t500+250:stick:L:0.500,0.800\n"));
        assert!(text.contains("t750+150:stick:L:0.900,0.400\n"));
        assert!(text.contains("t560+540:stick:R:-0.750,0.000\n"));
        assert!(text.contains("t500+250:motion:0.250,-0.100,-0.950,0.150,0.000,-0.080\n"));

        // Round-trip via `@<path>` through `InputScript::parse_spec`!
        let parsed = InputScript::parse_spec(&format!("@{}", out_path.display()))
            .expect("parse @<path> replay");
        assert_eq!(parsed.events.len(), summary.event_count);

        // Sample t=200: nothing active.
        let (snaps_idle, _, _, motions_idle, active_idle) = parsed.evaluate_full(1, 200);
        assert_eq!(active_idle, 0);
        assert!(snaps_idle[0].is_none());
        assert!(motions_idle[0].is_none());

        // Sample t=600: A + ZR + DPadRight held, L=(0.5, 0.8), R=(-0.75, 0.0), motion active.
        let (snaps_mid, _, _, motions_mid, active_mid) = parsed.evaluate_full(1, 600);
        assert!(active_mid >= 5);
        let p1 = snaps_mid[0].expect("p1 at t=600");
        assert!(p1.is_pressed(GamepadButtonInputId::A));
        assert!(p1.is_pressed(GamepadButtonInputId::RightTrigger));
        assert!(p1.is_pressed(GamepadButtonInputId::DpadRight));
        assert!(!p1.is_pressed(GamepadButtonInputId::Misc1));
        assert_eq!(p1.stick(StickInputId::Left), (0.5, 0.8));
        assert_eq!(p1.stick(StickInputId::Right), (-0.75, 0.0));
        let m = motions_mid[0].expect("motion at t=600");
        assert_eq!(m.acceleration, [0.25, -0.1, -0.95]);
        assert_eq!(m.angular_velocity, [0.15, 0.0, -0.08]);

        // Sample t=800: A released, ZR + DPadRight still held, L swept to (0.9, 0.4), motion off.
        let (snaps_sweep, _, _, motions_sweep, _) = parsed.evaluate_full(1, 800);
        let p1_sweep = snaps_sweep[0].expect("p1 at t=800");
        assert!(!p1_sweep.is_pressed(GamepadButtonInputId::A));
        assert!(p1_sweep.is_pressed(GamepadButtonInputId::RightTrigger));
        assert!(p1_sweep.is_pressed(GamepadButtonInputId::DpadRight));
        assert_eq!(p1_sweep.stick(StickInputId::Left), (0.9, 0.4));
        assert_eq!(p1_sweep.stick(StickInputId::Right), (-0.75, 0.0));
        assert!(motions_sweep[0].is_none());

        // Sample t=950: left stick neutral, C + ZR + DPadRight + R stick flushed at finish.
        let (snaps_end, _, _, _, _) = parsed.evaluate_full(1, 950);
        let p1_end = snaps_end[0].expect("p1 at t=950");
        assert!(p1_end.is_pressed(GamepadButtonInputId::Misc1));
        assert!(p1_end.is_pressed(GamepadButtonInputId::RightTrigger));
        assert_eq!(p1_end.stick(StickInputId::Left), (0.0, 0.0));
        assert_eq!(p1_end.stick(StickInputId::Right), (-0.75, 0.0));

        // Sample t=1200: past end of recording, everything released.
        let (_, _, _, _, active_after) = parsed.evaluate_full(1, 1200);
        assert_eq!(active_after, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_at_file_ignores_blank_lines_bom_and_semicolons_in_comments() {
        let dir =
            std::env::temp_dir().join(format!("switchemu_at_file_comments_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script_path = dir.join("commented.txt");
        let content = "\u{feff}# SwitchEmu Input Replay; header with semicolon; ignored\n\
                       \n\
                       # title_id=0100152000022000\n\
                       t100+200:btn:A # inline comment; ignored too\n\
                       \r\n\
                       t400+300:stick:L:0.000,1.000\n";
        std::fs::write(&script_path, content).unwrap();

        let parsed = InputScript::parse_spec(&format!("@{}", script_path.display()))
            .expect("parse commented file");
        assert_eq!(parsed.events.len(), 2);
        let (snap1, _, act1) = parsed.evaluate(1, 150);
        assert_eq!(act1, 1);
        assert!(snap1.is_pressed(GamepadButtonInputId::A));
        let (snap2, _, act2) = parsed.evaluate(1, 500);
        assert_eq!(act2, 1);
        assert_eq!(snap2.stick(StickInputId::Left), (0.0, 1.0));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_recorder_captures_live_hid_state_and_control_commands() {
        let dir =
            std::env::temp_dir().join(format!("switchemu_shared_recorder_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out_path = dir.join("live_hid.txt");
        let ctl_path = dir.join("ctl.txt");

        let start_cmd = RecordControlCommand::Start(out_path.clone());
        write_record_control_command(&ctl_path, &start_cmd).expect("write start ctl");
        assert_eq!(poll_record_control_command(&ctl_path), Some(start_cmd));
        assert_eq!(poll_record_control_command(&ctl_path), None);

        write_record_control_command(&ctl_path, &RecordControlCommand::Stop)
            .expect("write stop ctl");
        assert_eq!(
            poll_record_control_command(&ctl_path),
            Some(RecordControlCommand::Stop)
        );

        let mut hid = HidState::new();
        hid.npads.active = true;
        hid.npads.configure(0, controller_type::PRO_CONTROLLER);
        hid.keyboard_as_player1 = true;

        let recorder = SharedInputRecorder::new();
        assert!(!recorder.is_recording());
        recorder.start(out_path.clone(), 0x0100_1520_0002_2000, "Mario Odyssey");
        assert!(recorder.is_recording());
        assert_eq!(recorder.active_path().as_deref(), Some(out_path.as_path()));

        // Press default keymap A (`Z`) + LeftStickUp (`W`) and inject live gyro motion.
        hid.keyboard.set_pressed(Key::Z, true);
        hid.keyboard.set_pressed(Key::W, true);
        hid.motion[0] = Some(MotionInput {
            acceleration: [0.3, 0.0, -0.95],
            angular_velocity: [0.0, 0.25, 0.0],
            ..MotionInput::default()
        });
        hid.tick_input();
        recorder.record_hid_state(&hid);

        let summary = recorder
            .stop_and_flush()
            .expect("flush shared recorder")
            .expect("summary present");
        assert!(!recorder.is_recording());
        assert_eq!(summary.path, out_path);
        assert_eq!(summary.event_count, 3); // A, LeftStick, Motion

        // Calling stop_and_flush a second time is a safe no-op.
        assert!(recorder.stop_and_flush().expect("second flush").is_none());

        let replayed = InputScript::parse_spec(&format!("@{}", out_path.display()))
            .expect("round-trip live hid replay");
        let (snaps, _, _, motions, active) = replayed.evaluate_full(1, 0);
        assert_eq!(active, 3);
        let p1 = snaps[0].expect("p1");
        assert!(p1.is_pressed(GamepadButtonInputId::A));
        assert_eq!(p1.stick(StickInputId::Left), (0.0, 1.0));
        let m = motions[0].expect("motion");
        assert_eq!(m.acceleration, [0.3, 0.0, -0.95]);
        assert_eq!(m.angular_velocity, [0.0, 0.25, 0.0]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recorder_debounces_smooth_stick_sweep_and_captures_fast_reversal() {
        let dir =
            std::env::temp_dir().join(format!("switchemu_stick_cadence_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out_path = dir.join("stick_sweep.txt");

        let mut rec = InputScriptRecorder::new(out_path.clone(), 0x0100_0000_0000_0001, "Sweep");
        // Rapid 8ms smooth ramp: 0.10 -> 0.16 -> 0.22 -> 0.28 -> 0.34 at t=100..133.
        // Sub-33ms small steps must NOT emit spans until age >= 33ms.
        rec.record_sample_at(
            100,
            Player1Sample {
                left_stick: (0.10, 0.0),
                ..Player1Sample::default()
            },
        );
        rec.record_sample_at(
            108,
            Player1Sample {
                left_stick: (0.16, 0.0),
                ..Player1Sample::default()
            },
        );
        rec.record_sample_at(
            116,
            Player1Sample {
                left_stick: (0.22, 0.0),
                ..Player1Sample::default()
            },
        );
        rec.record_sample_at(
            124,
            Player1Sample {
                left_stick: (0.28, 0.0),
                ..Player1Sample::default()
            },
        );
        assert_eq!(rec.recorded_event_count(), 0);

        // At t=133 (age=33ms, dx=0.24 > 0.04) first span closes and 0.34 begins.
        rec.record_sample_at(
            133,
            Player1Sample {
                left_stick: (0.34, 0.0),
                ..Player1Sample::default()
            },
        );
        assert_eq!(rec.recorded_event_count(), 1);

        // Fast snap reversal to -0.90 at t=149 (dx=1.24 > 0.25) closes immediately!
        rec.record_sample_at(
            149,
            Player1Sample {
                left_stick: (-0.90, 0.0),
                ..Player1Sample::default()
            },
        );
        assert_eq!(rec.recorded_event_count(), 2);

        let summary = rec.finish_and_write_at(200).expect("write sweep");
        assert_eq!(summary.event_count, 3);
        let parsed = InputScript::parse_spec(&format!("@{}", out_path.display()))
            .expect("parse sweep replay");
        assert_eq!(
            parsed.evaluate(1, 120).0.stick(StickInputId::Left),
            (0.1, 0.0)
        );
        assert_eq!(
            parsed.evaluate(1, 140).0.stick(StickInputId::Left),
            (0.34, 0.0)
        );
        assert_eq!(
            parsed.evaluate(1, 175).0.stick(StickInputId::Left),
            (-0.9, 0.0)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
