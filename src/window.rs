// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Native `winit` presentation window and live host input bridge.
//!
//! Attaches a live `VkSurfaceKHR` to [`VulkanWindow`] via `raw-window-handle`,
//! forwards host keyboard, mouse, and touch events to [`HidState`] at 60 Hz or
//! the title's higher refresh rate,
//! and handles resize, `F11` fullscreen toggle, and `F8` PNG screenshots.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use parking_lot::Mutex;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use ryujinx_audio::integration::HardwareDeviceDriver;
use ryujinx_graphics_gal::{ScreenCaptureImageInfo, Window as GalWindow};
use ryujinx_graphics_vulkan::{LoadingSplashConfig, VulkanWindow};
use ryujinx_hle::exec::ExitReason;
use ryujinx_horizon::services::am::{OperationMode, SharedApplet};
use ryujinx_horizon::services::amiibo::{AmiiboTag, SharedAmiiboBridge};
use ryujinx_horizon::services::display::{CompositorControl, SharedDisplay};
use ryujinx_horizon::services::hid::devices::TouchPoint;
use ryujinx_horizon::services::hid::service::HidState;
use ryujinx_input::{Key, MouseButton};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton as WinitMouseButton, MouseScrollDelta,
    TouchPhase, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Icon, Window, WindowAttributes, WindowId};

/// Embedded `SwitchEmu` retro "SE" emblem PNG (256x256) used as the live gameplay
/// window and OS taskbar icon.
const BRAND_LOGO_PNG: &[u8] = include_bytes!("../assets/branding/logo-icon.png");

/// Decode the embedded `SwitchEmu` emblem into a `winit` OS window/taskbar icon.
fn load_winit_window_icon() -> Option<Icon> {
    let img = image::load_from_memory(BRAND_LOGO_PNG).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    Icon::from_rgba(img.into_raw(), w, h).ok()
}

/// Maximum compressed size accepted for untrusted game cover art (4 MiB).
const MAX_SPLASH_ARTWORK_INPUT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum decoded dimension accepted for untrusted game cover art (2048 px).
const MAX_SPLASH_ARTWORK_DIMENSION: u32 = 2048;
/// Maximum memory allocation allowed while decoding untrusted cover art (16 MiB).
const MAX_SPLASH_ARTWORK_DECODE_ALLOC_BYTES: u64 = 16 * 1024 * 1024;

/// Decodes `bytes` (JPEG/PNG) into an RGBA8 `(width, height, pixels)` tuple
/// resized to `target_dim x target_dim` for crisp boot loading splash artwork.
///
/// Enforces strict input-size, dimension, and decoder-allocation limits before
/// decoding so malformed or decompression-bomb `icon_*.dat` payloads from
/// untrusted ROMs cannot exhaust host memory.
fn decode_splash_artwork(bytes: &[u8], target_dim: u32) -> Option<(u32, u32, Vec<u8>)> {
    if bytes.is_empty() || bytes.len() > MAX_SPLASH_ARTWORK_INPUT_BYTES || target_dim == 0 {
        return None;
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SPLASH_ARTWORK_DIMENSION);
    limits.max_image_height = Some(MAX_SPLASH_ARTWORK_DIMENSION);
    limits.max_alloc = Some(MAX_SPLASH_ARTWORK_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    let img = reader.decode().ok()?;
    let resized = img
        .resize_exact(
            target_dim,
            target_dim,
            image::imageops::FilterType::Triangle,
        )
        .to_rgba8();
    let (w, h) = resized.dimensions();
    Some((w, h, resized.into_raw()))
}

use crate::config::EmulatorConfig;
use crate::emulator::{LaunchOptions, PreparedSession, RunReport, SESSION_STOP_TIMEOUT};
use crate::test_harness::{
    InputSampler, RECORD_CONTROL_ENV, RecordControlCommand, SharedInputRecorder,
    default_replay_filename, poll_record_control_command, replays_dir, sample_player1_from_hid,
};

/// Switch touchscreen logical width (720p handheld coordinate space).
const TOUCH_SCREEN_W: f64 = 1280.0;
/// Switch touchscreen logical height.
const TOUCH_SCREEN_H: f64 = 720.0;
/// Switch 2 Joy-Con 2 Optical Mouse (`Nmouse`) logical width (1080p HID coordinate space).
const SWITCH2_MOUSE_W: f64 = 1920.0;
/// Switch 2 Joy-Con 2 Optical Mouse (`Nmouse`) logical height.
const SWITCH2_MOUSE_H: f64 = 1080.0;

/// Longest interval between window polls, for titles running at up to 60 Hz.
const MAX_INPUT_POLL_INTERVAL: Duration = Duration::from_millis(16);

/// How often to do the per-poll work of the window: once per display refresh above
/// 60 Hz.
fn input_poll_interval(control: &CompositorControl) -> Duration {
    let (_, refresh_ns) = control.effective_pacing();
    Duration::from_nanos(refresh_ns).min(MAX_INPUT_POLL_INTERVAL)
}

/// Returns the poll time to record if an input poll is due at `now`. Late wake-ups
/// do not shift the schedule, but polls missed altogether are not made up for.
fn due_input_poll(last: Instant, now: Instant, interval: Duration) -> Option<Instant> {
    let scheduled = last + interval;
    if now < scheduled {
        None
    } else if now < scheduled + interval {
        Some(scheduled)
    } else {
        Some(now)
    }
}

/// How often to check whether a session that was told to stop has exited.
const SESSION_STOP_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// What follows once the emulation thread of a stopped session has exited.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AfterStop {
    /// Leave the event loop.
    Exit,
    /// Start the given sub-program of the title in the same window.
    Restart(u8),
}

/// What to do now about a session that was told to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopStep {
    /// Its thread is still saving caches and shutting down.
    Wait,
    /// Go ahead with what was asked for.
    Proceed(AfterStop),
    /// It did not exit in time, and nothing may be started next to it.
    GiveUp,
}

/// A session that was told to stop.
#[derive(Debug, Clone, Copy)]
struct StoppingSession {
    then: AfterStop,
    deadline: Instant,
}

impl StoppingSession {
    /// Decides what to do at `now`, given whether the emulation thread has exited.
    /// A restart never overlaps the old session: both would write the same saves
    /// and caches. Leaving does not need to wait for a session that hangs.
    fn next_step(&self, exited: bool, now: Instant) -> StopStep {
        if exited {
            StopStep::Proceed(self.then)
        } else if now < self.deadline {
            StopStep::Wait
        } else if self.then == AfterStop::Exit {
            StopStep::Proceed(AfterStop::Exit)
        } else {
            StopStep::GiveUp
        }
    }
}

/// Takes the result of the thread in `slot` if it has finished. Returns whether no
/// thread is running anymore, with its result if it was this call that took it.
fn reap_finished<T>(slot: &mut Option<JoinHandle<T>>) -> (bool, Option<std::thread::Result<T>>) {
    if slot.as_ref().is_some_and(|thread| !thread.is_finished()) {
        return (false, None);
    }
    (true, slot.take().map(JoinHandle::join))
}

/// Describes why the guest went down by itself, or `None` for a normal exit.
fn guest_failure(report: &RunReport) -> Option<anyhow::Error> {
    match report.exit_reason {
        ExitReason::Break(_) | ExitReason::SvcError(..) | ExitReason::TranslateError(..) => {
            Some(anyhow::anyhow!(
                "{} ({:016x}) stopped unexpectedly: {:?}",
                report.title_name,
                report.title_id,
                report.exit_reason
            ))
        }
        ExitReason::ProcessExited(_) | ExitReason::Returned | ExitReason::BudgetExhausted => None,
    }
}

/// The output volume for the volume setting and the mute and pause toggles.
const fn effective_volume(volume: f32, muted: bool, paused: bool) -> f32 {
    if muted || paused { 0.0 } else { volume }
}

/// Puts `hid` into the mouse mode the window is in.
#[allow(clippy::cast_possible_truncation)]
fn apply_mouse_mode(hid: &mut HidState, mouse_panning: bool, joycon2_mouse_mode: bool) {
    hid.mouse_panning_enabled = mouse_panning;
    if !mouse_panning {
        hid.reset_mouse_panning();
    }
    if joycon2_mouse_mode {
        hid.mouse.position = (
            (SWITCH2_MOUSE_W * 0.5) as f32,
            (SWITCH2_MOUSE_H * 0.5) as f32,
        );
    }
}

/// Feeds the input the guest last saw to a running recording.
///
/// The window only updates the host side of [`HidState`]. Publishing it is up to the
/// 200 Hz service tick of the session: every sample stands for 5 ms of motion, so
/// publishing more of them from here would turn motion controls too far.
fn record_input(recorder: &SharedInputRecorder, hid: &Mutex<HidState>) {
    if recorder.is_recording() {
        let sample = sample_player1_from_hid(&hid.lock());
        recorder.record_sample(sample);
    }
}

/// Launches `opts` in a live native OS window and blocks until the window is
/// closed or the guest exits.
///
/// # Errors
///
/// Returns an error if session preparation or window event-loop creation fails, or
/// if the session crashed or could not be restarted.
pub fn run_windowed(
    opts: &LaunchOptions,
    config: &EmulatorConfig,
    data_dir: &std::path::Path,
) -> Result<Option<RunReport>> {
    let session = PreparedSession::prepare(opts, config, data_dir)?;
    let event_loop = EventLoop::new().context("create winit event loop")?;
    let mut runner = WindowRunner::new(
        session,
        opts.clone(),
        config.clone(),
        data_dir.to_path_buf(),
        opts.fullscreen,
        EmulatorConfig::screenshots_dir(data_dir),
    );
    event_loop
        .run_app(&mut runner)
        .context("run winit event loop")?;
    runner
        .failure
        .take()
        .map_or_else(|| Ok(runner.final_report.take()), Err)
}

#[allow(clippy::struct_excessive_bools)]
struct WindowRunner {
    title_id: u64,
    title_name: String,
    display_version: String,
    is_switch2: bool,
    icon_jpeg: Option<Vec<u8>>,
    backend_name: String,
    docked: bool,
    res_scale: f32,
    volume: f32,
    muted: bool,
    paused: bool,
    mouse_panning: bool,
    joycon2_mouse_mode: bool,
    ctrl_held: bool,
    shift_held: bool,
    start_fullscreen: bool,
    screenshots_dir: PathBuf,
    compositor_control: Arc<CompositorControl>,
    pause: Arc<AtomicBool>,
    hid_state: Arc<Mutex<HidState>>,
    input_recorder: SharedInputRecorder,
    record_control_file: Option<PathBuf>,
    displays: SharedDisplay,
    amiibo: SharedAmiiboBridge,
    default_amiibo: AmiiboTag,
    applet: SharedApplet,
    audio_driver: Arc<dyn HardwareDeviceDriver>,
    cheats: Option<Arc<ryujinx_hle::cheats::CheatEngineHandle>>,
    gpu: Arc<dyn ryujinx_hle::gpu_executor::GpuExecutorHandle>,
    vulkan_window: Option<Arc<VulkanWindow>>,
    stop: Arc<AtomicBool>,
    user_channel: ryujinx_horizon::services::am::SharedUserChannelPersistence,
    launch_opts: LaunchOptions,
    emulator_config: EmulatorConfig,
    data_dir: PathBuf,
    pending_session: Option<PreparedSession>,
    emu_thread: Option<JoinHandle<RunReport>>,
    /// Set from when the session is told to stop until its thread has exited.
    stopping: Option<StoppingSession>,
    window: Option<Window>,
    cursor_pos: (f64, f64),
    left_mouse_down: bool,
    last_tick: Instant,
    last_fps_update: Instant,
    last_frame_count: u64,
    last_fps: f64,
    final_report: Option<RunReport>,
    /// Why the window had to be closed, unless the user or the guest wanted it.
    failure: Option<anyhow::Error>,
}

impl WindowRunner {
    fn new(
        session: PreparedSession,
        launch_opts: LaunchOptions,
        emulator_config: EmulatorConfig,
        data_dir: PathBuf,
        start_fullscreen: bool,
        screenshots_dir: PathBuf,
    ) -> Self {
        let now = Instant::now();
        let joycon2_mouse_mode = emulator_config.joycon2_mouse_mode;
        let record_control_file = std::env::var_os(RECORD_CONTROL_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self {
            title_id: session.title_id,
            title_name: session.title_name.clone(),
            display_version: session.display_version.clone(),
            is_switch2: session.is_switch2,
            icon_jpeg: session.icon_jpeg.clone(),
            backend_name: session.backend_name.clone(),
            docked: session.docked,
            res_scale: session.res_scale,
            volume: session.audio_volume,
            muted: session.audio_volume <= 0.0,
            paused: false,
            mouse_panning: false,
            joycon2_mouse_mode,
            ctrl_held: false,
            shift_held: false,
            start_fullscreen,
            screenshots_dir,
            compositor_control: Arc::clone(&session.compositor_control),
            pause: Arc::clone(&session.pause),
            hid_state: Arc::clone(&session.hid_state),
            input_recorder: session.input_recorder.clone(),
            record_control_file,
            displays: Arc::clone(&session.displays),
            amiibo: Arc::clone(&session.amiibo),
            default_amiibo: session.default_amiibo.clone(),
            applet: Arc::clone(&session.applet),
            audio_driver: Arc::clone(&session.audio_driver),
            cheats: session.cheats.clone(),
            gpu: Arc::clone(&session.gpu),
            vulkan_window: session.vulkan_window.clone(),
            stop: Arc::clone(&session.stop),
            user_channel: Arc::clone(&session.user_channel),
            launch_opts,
            emulator_config,
            data_dir,
            pending_session: Some(session),
            emu_thread: None,
            stopping: None,
            window: None,
            cursor_pos: (0.0, 0.0),
            left_mouse_down: false,
            last_tick: now,
            last_fps_update: now,
            last_frame_count: 0,
            last_fps: 0.0,
            final_report: None,
            failure: None,
        }
    }

    fn build_loading_splash_config(&self) -> LoadingSplashConfig {
        let game_icon_rgba = self
            .icon_jpeg
            .as_deref()
            .and_then(|bytes| decode_splash_artwork(bytes, 184));
        let brand_logo_rgba = decode_splash_artwork(BRAND_LOGO_PNG, 34);
        LoadingSplashConfig {
            title_name: self.title_name.clone(),
            display_version: self.display_version.clone(),
            title_id: self.title_id,
            is_switch2: self.is_switch2,
            backend_label: self.backend_name.to_ascii_uppercase(),
            game_icon_rgba,
            brand_logo_rgba,
        }
    }

    fn sync_hud_metadata(&self) {
        if let Some(ref vw) = self.vulkan_window {
            let mode = self.compositor_control.vsync_mode();
            let custom_hz = self.compositor_control.custom_vsync_hz();
            let turbo = self.compositor_control.turbo_enabled();
            let turbo_mult = self.compositor_control.turbo_multiplier();
            let vsync_label = match mode {
                ryujinx_common::configuration::VSyncMode::Switch => "Switch".to_owned(),
                ryujinx_common::configuration::VSyncMode::Unbounded => "Unbound".to_owned(),
                ryujinx_common::configuration::VSyncMode::Custom => format!("{custom_hz}Hz"),
            };
            vw.update_hud_metadata(|m| {
                m.res_scale = self.res_scale;
                m.docked = self.docked;
                m.vsync_label = vsync_label;
                m.turbo = turbo;
                m.turbo_multiplier = turbo_mult;
                m.paused = self.paused;
            });
        }
    }

    /// Pick up the scale dynamic tuning currently renders at.
    fn refresh_res_scale(&mut self) {
        let live = self.gpu.effective_res_scale();
        if (live - self.res_scale).abs() > f32::EPSILON {
            self.res_scale = live;
            self.sync_hud_metadata();
        }
    }

    fn cycle_vsync(&self) {
        let next = self.compositor_control.cycle_vsync_mode();
        if let Some(ref vw) = self.vulkan_window {
            let custom_hz = self.compositor_control.custom_vsync_hz();
            let gal_mode = match next {
                ryujinx_common::configuration::VSyncMode::Switch => {
                    ryujinx_graphics_gal::VSyncMode::Switch
                }
                ryujinx_common::configuration::VSyncMode::Custom if custom_hz <= 60 => {
                    ryujinx_graphics_gal::VSyncMode::Switch
                }
                ryujinx_common::configuration::VSyncMode::Custom
                | ryujinx_common::configuration::VSyncMode::Unbounded => {
                    ryujinx_graphics_gal::VSyncMode::Unbounded
                }
            };
            vw.change_vsync_mode(gal_mode);
        }
        self.sync_hud_metadata();
        self.refresh_title(self.gpu.presented_frames());
    }

    fn reload_cheats(&self) {
        if let Some(ref cheats) = self.cheats {
            let count = cheats.reload_from_disk();
            tracing::info!(cheats = count, "hot-reloaded Atmosphère cheats (F2)");
        } else {
            tracing::info!("no active cheat engine for this title (F2)");
        }
    }

    fn toggle_hud(&self) {
        if let Some(ref vw) = self.vulkan_window {
            let visible = vw.toggle_hud();
            tracing::info!(visible, "toggled performance HUD overlay (F3)");
        }
        self.sync_hud_metadata();
        self.refresh_title(self.gpu.presented_frames());
    }

    fn toggle_turbo(&self) {
        let turbo = self.compositor_control.toggle_turbo();
        tracing::info!(turbo, "toggled Turbo Mode (F4)");
        self.sync_hud_metadata();
        self.refresh_title(self.gpu.presented_frames());
    }

    fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        self.pause.store(self.paused, Ordering::Release);
        self.compositor_control.set_paused(self.paused);
        self.apply_volume();
        tracing::info!(paused = self.paused, "toggled Pause/Resume (F5)");
        self.sync_hud_metadata();
        self.refresh_title(self.gpu.presented_frames());
    }

    fn toggle_amiibo(&self) {
        let scanned = self.amiibo.lock().toggle_tag(self.default_amiibo.clone());
        tracing::info!(
            scanned,
            amiibo = %self.default_amiibo.nickname,
            "toggled virtual Amiibo NFC tag (F6)"
        );
        self.refresh_title(self.gpu.presented_frames());
    }

    fn set_mouse_panning(&mut self, enabled: bool) {
        if enabled && self.joycon2_mouse_mode {
            self.set_joycon2_mouse_mode(false);
        }
        self.mouse_panning = enabled;
        apply_mouse_mode(&mut self.hid_state.lock(), enabled, false);
        if let Some(ref win) = self.window {
            if enabled {
                let grabbed = win
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
                if let Err(err) = grabbed {
                    tracing::debug!(error = %err, "cursor grab unavailable; mouse panning still active");
                }
                win.set_cursor_visible(false);
            } else {
                let _ = win.set_cursor_grab(CursorGrabMode::None);
                win.set_cursor_visible(true);
            }
        }
        tracing::info!(enabled, "toggled Mouse-to-Stick Panning (F7)");
        self.refresh_title(self.gpu.presented_frames());
    }

    fn set_joycon2_mouse_mode(&mut self, enabled: bool) {
        if enabled && self.mouse_panning {
            self.set_mouse_panning(false);
        }
        self.joycon2_mouse_mode = enabled;
        apply_mouse_mode(&mut self.hid_state.lock(), self.mouse_panning, enabled);
        if let Some(ref win) = self.window {
            if enabled {
                let grabbed = win
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
                if let Err(err) = grabbed {
                    tracing::debug!(
                        error = %err,
                        "cursor grab unavailable; Switch 2 Joy-Con 2 mouse scaling still active"
                    );
                }
                win.set_cursor_visible(false);
            } else {
                let _ = win.set_cursor_grab(CursorGrabMode::None);
                win.set_cursor_visible(true);
            }
        }
        tracing::info!(
            enabled,
            "toggled Switch 2 Joy-Con 2 Optical Mouse Mode (F12)"
        );
        self.refresh_title(self.gpu.presented_frames());
    }

    /// Starts sub-program `program_index` in place of the previous session, whose
    /// thread must have exited.
    fn start_next_session(&mut self, program_index: u8) -> Result<()> {
        let keep_hud = self
            .vulkan_window
            .as_ref()
            .is_some_and(|vw| vw.hud_enabled());
        let session = PreparedSession::prepare_with_program_index(
            &self.launch_opts,
            &self.emulator_config,
            &self.data_dir,
            program_index,
            Arc::clone(&self.user_channel),
        )
        .with_context(|| format!("prepare restarted session (program {program_index})"))?;
        self.title_id = session.title_id;
        self.title_name.clone_from(&session.title_name);
        self.display_version.clone_from(&session.display_version);
        self.is_switch2 = session.is_switch2;
        self.icon_jpeg.clone_from(&session.icon_jpeg);
        self.backend_name.clone_from(&session.backend_name);
        self.docked = session.docked;
        self.res_scale = session.res_scale;
        self.compositor_control = Arc::clone(&session.compositor_control);
        self.pause = Arc::clone(&session.pause);
        self.hid_state = Arc::clone(&session.hid_state);
        self.input_recorder = session.input_recorder.clone();
        self.displays = Arc::clone(&session.displays);
        self.amiibo = Arc::clone(&session.amiibo);
        self.default_amiibo = session.default_amiibo.clone();
        self.applet = Arc::clone(&session.applet);
        self.audio_driver = Arc::clone(&session.audio_driver);
        self.apply_volume();
        apply_mouse_mode(
            &mut self.hid_state.lock(),
            self.mouse_panning,
            self.joycon2_mouse_mode,
        );
        self.cheats.clone_from(&session.cheats);
        self.gpu = Arc::clone(&session.gpu);
        self.vulkan_window.clone_from(&session.vulkan_window);
        self.stop = Arc::clone(&session.stop);
        self.last_frame_count = 0;
        // Key releases were not looked at while the old session stopped.
        self.ctrl_held = false;
        self.shift_held = false;
        self.left_mouse_down = false;
        if let Some(ref vw) = self.vulkan_window {
            if keep_hud {
                vw.set_hud_enabled(true);
            }
        }
        if let (Some(win), Some(vw)) = (&self.window, &self.vulkan_window) {
            let size = win.inner_size();
            if let (Ok(dh), Ok(wh)) = (win.display_handle(), win.window_handle()) {
                #[allow(unsafe_code)]
                // SAFETY: `win` outlives the surface detached in `signal_stop`.
                let res = unsafe {
                    vw.attach_surface(
                        dh.as_raw(),
                        wh.as_raw(),
                        size.width.max(1),
                        size.height.max(1),
                    )
                };
                if let Err(err) = res {
                    tracing::warn!(error = %err, "failed to re-attach Vulkan surface on restart");
                } else {
                    vw.configure_loading_splash(self.build_loading_splash_config());
                    vw.present_loading_splash_if_active();
                }
            }
        }
        self.sync_hud_metadata();
        self.refresh_title(0);
        self.emu_thread = Some(session.spawn(InputSampler::Window)?);
        Ok(())
    }

    fn toggle_docked(&mut self) {
        self.docked = !self.docked;
        let mode = if self.docked {
            OperationMode::Console
        } else {
            OperationMode::Handheld
        };
        if let Ok(mut app) = self.applet.lock() {
            app.set_operation_mode(mode);
        }
        self.displays.lock().set_docked(self.docked);
        self.hid_state.lock().set_docked(self.docked);
        self.sync_hud_metadata();
        self.refresh_title(self.gpu.presented_frames());
    }

    fn flush_input_recording(&self) {
        match self.input_recorder.stop_and_flush() {
            Ok(Some(summary)) => {
                tracing::info!(
                    path = %summary.path.display(),
                    events = summary.event_count,
                    duration_ms = summary.duration_ms,
                    "saved recorded input replay script"
                );
            }
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(error = %err, "failed to save recorded input replay script");
            }
        }
    }

    fn toggle_input_recording(&self) {
        if self.input_recorder.is_recording() {
            self.flush_input_recording();
        } else {
            let out_path =
                replays_dir(&self.data_dir).join(default_replay_filename(Some(self.title_id)));
            self.input_recorder
                .start(out_path.clone(), self.title_id, self.title_name.clone());
            tracing::info!(
                path = %out_path.display(),
                "started live controller input recording (Ctrl+Shift+R)"
            );
        }
        self.refresh_title(self.gpu.presented_frames());
    }

    fn poll_record_control(&self) {
        let Some(ref ctl) = self.record_control_file else {
            return;
        };
        let Some(cmd) = poll_record_control_command(ctl) else {
            return;
        };
        match cmd {
            RecordControlCommand::Start(path) => {
                self.input_recorder
                    .start(path.clone(), self.title_id, self.title_name.clone());
                tracing::info!(
                    path = %path.display(),
                    "started live controller input recording from desktop UI"
                );
            }
            RecordControlCommand::Stop => {
                self.flush_input_recording();
            }
        }
    }

    fn toggle_mute(&mut self) {
        self.muted = !self.muted;
        self.apply_volume();
        self.refresh_title(self.gpu.presented_frames());
    }

    fn apply_volume(&self) {
        self.audio_driver
            .set_volume(effective_volume(self.volume, self.muted, self.paused));
    }

    fn refresh_title(&self, frames: u64) {
        if let Some(ref win) = self.window {
            if let Some(ref vw) = self.vulkan_window {
                if vw.loading_splash_active() {
                    let (compiled, compiling, _) = vw.pipeline_stats();
                    let status = if compiling > 0 {
                        format!(
                            "Loading (compiling shaders: {compiled} ready, +{compiling} active)..."
                        )
                    } else if compiled > 0 {
                        format!("Loading ({compiled} shaders ready)...")
                    } else {
                        "Loading game & caches...".to_owned()
                    };
                    win.set_title(&format!(
                        "SwitchEmu - {} | {status} | {} [F11:Full]",
                        self.title_name, self.backend_name
                    ));
                    return;
                }
            }
            let ms = if self.last_fps > 0.1 {
                1000.0 / self.last_fps
            } else {
                0.0
            };
            let mode = if self.docked { "Docked" } else { "Handheld" };
            let vol = if self.muted {
                "Muted".to_owned()
            } else {
                format!("{:.0}%", self.volume * 100.0)
            };
            let vsync = match self.compositor_control.vsync_mode() {
                ryujinx_common::configuration::VSyncMode::Switch => "VSync:Switch".to_owned(),
                ryujinx_common::configuration::VSyncMode::Unbounded => "VSync:Off".to_owned(),
                ryujinx_common::configuration::VSyncMode::Custom => {
                    format!("VSync:{}Hz", self.compositor_control.custom_vsync_hz())
                }
            };
            let state_tag = if self.paused {
                " [PAUSED]"
            } else if self.compositor_control.turbo_enabled() {
                " [TURBO]"
            } else {
                ""
            };
            let pan_tag = if self.mouse_panning {
                " [PAN]"
            } else if self.joycon2_mouse_mode {
                " [JC2-MOUSE]"
            } else {
                ""
            };
            let rec_tag = if self.input_recorder.is_recording() {
                " [REC]"
            } else {
                ""
            };
            let compile_tag = if self
                .vulkan_window
                .as_ref()
                .is_some_and(|vw| vw.compile_stall_overlay_active())
            {
                " [Compiling shaders...]"
            } else {
                ""
            };
            win.set_title(&format!(
                "SwitchEmu - {}{state_tag}{pan_tag}{rec_tag}{compile_tag} | {:.1} FPS ({:.1} ms) | {} {:.2}x | {} | {vsync} | Vol {vol} | {frames}f [F1:VSync F3:HUD F4:Turbo F5:Pause F7:Pan F8:Shot F9:Dock F10:Mute F11:Full F12:JC2Mouse Ctrl+R:Reset Ctrl+Shift+R:Rec]",
                self.title_name, self.last_fps, ms, self.backend_name, self.res_scale, mode
            ));
        }
    }

    /// Tells the session to stop, and takes the surface of the window away from it.
    /// Does not wait for it, and does nothing if it was already told.
    fn signal_stop(&mut self) {
        self.flush_input_recording();
        if let Some(ref ctl) = self.record_control_file {
            let _ = std::fs::remove_file(ctl);
        }
        self.stop.store(true, Ordering::Release);
        // A paused session has to run again to get to its end.
        self.paused = false;
        self.pause.store(false, Ordering::Release);
        self.compositor_control.set_paused(false);
        self.cheats = None;
        if let Some(ref vw) = self.vulkan_window {
            vw.detach_surface();
        }
    }

    /// Tells the session to stop. [`poll_stopping_session`](Self::poll_stopping_session)
    /// does what comes `then`, so that the window keeps responding in the meantime.
    fn stop_session(&mut self, then: AfterStop) {
        // Closing the window while it restarts does not prolong the wait.
        let deadline = self.stopping.map_or_else(
            || Instant::now() + SESSION_STOP_TIMEOUT,
            |stopping| stopping.deadline,
        );
        self.stopping = Some(StoppingSession { then, deadline });
        if let Some(ref win) = self.window {
            match then {
                // Saving the caches can take a while. Nobody needs to watch that.
                AfterStop::Exit => win.set_visible(false),
                AfterStop::Restart(_) => {
                    win.set_title(&format!("SwitchEmu - {} | Restarting...", self.title_name));
                }
            }
        }
        self.signal_stop();
        if then == AfterStop::Exit {
            self.window = None;
        }
    }

    /// Takes the report of the emulation thread if it has exited. Returns whether no
    /// session is running anymore.
    fn reap_emulation_thread(&mut self) -> bool {
        let (exited, result) = reap_finished(&mut self.emu_thread);
        match result {
            Some(Ok(report)) => self.final_report = Some(report),
            Some(Err(_)) => {
                self.final_report = None;
                self.failure = Some(anyhow::anyhow!("the emulation thread panicked"));
            }
            None => {}
        }
        exited
    }

    /// Goes on with what was to follow the stopped session, once it has exited.
    fn poll_stopping_session(&mut self, event_loop: &ActiveEventLoop) {
        let Some(stopping) = self.stopping else {
            return;
        };
        let exited = self.reap_emulation_thread();
        let now = Instant::now();
        match stopping.next_step(exited, now) {
            StopStep::Wait => {
                event_loop
                    .set_control_flow(ControlFlow::WaitUntil(now + SESSION_STOP_POLL_INTERVAL));
            }
            StopStep::Proceed(AfterStop::Exit) => {
                if !exited {
                    tracing::warn!("the session did not stop in time; its caches may be lost");
                }
                event_loop.exit();
            }
            StopStep::Proceed(AfterStop::Restart(program_index)) => {
                self.stopping = None;
                self.failure = None;
                if let Err(err) = self.start_next_session(program_index) {
                    self.fail(event_loop, err);
                }
            }
            StopStep::GiveUp => self.fail(
                event_loop,
                anyhow::anyhow!("cannot restart: the previous session did not stop"),
            ),
        }
    }

    /// Leaves the event loop because of `err`.
    fn fail(&mut self, event_loop: &ActiveEventLoop, err: anyhow::Error) {
        self.failure = Some(err);
        event_loop.exit();
    }

    fn update_mouse_touch(&self, is_start: bool) {
        const MOUSE_FINGER_ID: u32 = 15;
        if self.docked {
            return;
        }
        let Some(ref win) = self.window else {
            return;
        };
        let size = win.inner_size();
        let w = f64::from(size.width.max(1));
        let h = f64::from(size.height.max(1));
        let (tx, ty) = scale_to_touchscreen(self.cursor_pos.0, self.cursor_pos.1, w, h);
        let mut hid = self.hid_state.lock();
        hid.touches.retain(|t| t.finger_id != MOUSE_FINGER_ID);
        if self.left_mouse_down {
            hid.touches.push(TouchPoint {
                delta_time: 0,
                attributes: u32::from(is_start),
                finger_id: MOUSE_FINGER_ID,
                x: tx,
                y: ty,
                diameter_x: 20,
                diameter_y: 20,
                angle: 0,
            });
        } else {
            // Emit one clean `End` (bit 1) sample so games detect touch release.
            hid.touches.push(TouchPoint {
                delta_time: 0,
                attributes: 2,
                finger_id: MOUSE_FINGER_ID,
                x: tx,
                y: ty,
                diameter_x: 20,
                diameter_y: 20,
                angle: 0,
            });
        }
    }

    fn save_pending_screenshot(&self) {
        let Some(ref vw) = self.vulkan_window else {
            return;
        };
        let Some(cap) = vw.take_screenshot() else {
            return;
        };
        if let Err(err) = write_screenshot_png(&self.screenshots_dir, self.title_id, &cap) {
            tracing::warn!(error = %err, "failed to save PNG screenshot");
        }
    }
}

impl Drop for WindowRunner {
    fn drop(&mut self) {
        // Detach Vulkan surface BEFORE `self.window` is dropped so the native
        // window handle outlives the VkSurfaceKHR.
        self.signal_stop();
        self.window = None;
        // Only still running if the event loop ended without stopping it, or if it
        // has used up its time.
        let deadline = self.stopping.map_or_else(
            || Instant::now() + SESSION_STOP_TIMEOUT,
            |stopping| stopping.deadline,
        );
        while !self.reap_emulation_thread() && Instant::now() < deadline {
            std::thread::sleep(SESSION_STOP_POLL_INTERVAL);
        }
    }
}

impl ApplicationHandler for WindowRunner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() || self.stopping.is_some() {
            return;
        }
        let mut attrs = WindowAttributes::default()
            .with_title(format!("SwitchEmu - {}", self.title_name))
            .with_inner_size(LogicalSize::new(1280.0, 720.0))
            .with_window_icon(load_winit_window_icon());
        #[cfg(target_os = "linux")]
        {
            use winit::platform::wayland::WindowAttributesExtWayland;
            use winit::platform::x11::WindowAttributesExtX11;
            attrs = WindowAttributesExtWayland::with_name(attrs, "SwitchEmu", "SwitchEmu");
            attrs = WindowAttributesExtX11::with_name(attrs, "SwitchEmu", "SwitchEmu");
        }
        if self.start_fullscreen {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }

        let window = match event_loop.create_window(attrs) {
            Ok(w) => w,
            Err(err) => {
                self.fail(
                    event_loop,
                    anyhow::Error::new(err).context("create presentation window"),
                );
                return;
            }
        };

        if let Some(ref vw) = self.vulkan_window {
            let size = window.inner_size();
            if let (Ok(dh), Ok(wh)) = (window.display_handle(), window.window_handle()) {
                #[allow(unsafe_code)]
                // SAFETY: `window` is stored on `self` and `signal_stop()` always
                // detaches the surface in `stop_session` and `Drop` before `window`
                // is dropped, so the native handles remain valid for the surface's
                // entire lifetime.
                let res = unsafe {
                    vw.attach_surface(
                        dh.as_raw(),
                        wh.as_raw(),
                        size.width.max(1),
                        size.height.max(1),
                    )
                };
                if let Err(err) = res {
                    tracing::warn!(error = %err, "could not attach native Vulkan surface; staying headless");
                } else {
                    vw.configure_loading_splash(self.build_loading_splash_config());
                    vw.present_loading_splash_if_active();
                }
            }
        }

        self.window = Some(window);
        if self.joycon2_mouse_mode {
            self.set_joycon2_mouse_mode(true);
        }

        if let Some(session) = self.pending_session.take() {
            match session.spawn(InputSampler::Window) {
                Ok(handle) => self.emu_thread = Some(handle),
                Err(err) => self.fail(event_loop, err),
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        // A session that is stopping takes no more input.
        if self.stopping.is_some()
            && !matches!(event, WindowEvent::CloseRequested | WindowEvent::Focused(_))
        {
            return;
        }
        match event {
            WindowEvent::CloseRequested => {
                self.stop_session(AfterStop::Exit);
                self.poll_stopping_session(event_loop);
            }
            WindowEvent::Resized(size) => {
                if let Some(ref vw) = self.vulkan_window {
                    if let (Ok(w), Ok(h)) = (i32::try_from(size.width), i32::try_from(size.height))
                    {
                        if w > 0 && h > 0 {
                            vw.set_size(w, h);
                        }
                    }
                }
            }
            WindowEvent::KeyboardInput { event: key_ev, .. } => {
                let pressed = key_ev.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = key_ev.physical_key {
                    if matches!(code, KeyCode::ControlLeft | KeyCode::ControlRight) {
                        self.ctrl_held = pressed;
                    }
                    if matches!(code, KeyCode::ShiftLeft | KeyCode::ShiftRight) {
                        self.shift_held = pressed;
                    }
                    if matches!(
                        code,
                        KeyCode::F1
                            | KeyCode::F2
                            | KeyCode::F3
                            | KeyCode::F4
                            | KeyCode::F5
                            | KeyCode::F6
                            | KeyCode::F7
                            | KeyCode::F8
                            | KeyCode::F9
                            | KeyCode::F10
                            | KeyCode::F11
                            | KeyCode::F12
                    ) {
                        if pressed && !key_ev.repeat {
                            match code {
                                KeyCode::F1 => self.cycle_vsync(),
                                KeyCode::F2 => self.reload_cheats(),
                                KeyCode::F3 => self.toggle_hud(),
                                KeyCode::F4 => self.toggle_turbo(),
                                KeyCode::F5 => self.toggle_pause(),
                                KeyCode::F6 => self.toggle_amiibo(),
                                KeyCode::F7 => self.set_mouse_panning(!self.mouse_panning),
                                KeyCode::F8 => {
                                    if let Some(ref vw) = self.vulkan_window {
                                        vw.request_screenshot();
                                    }
                                }
                                KeyCode::F9 => self.toggle_docked(),
                                KeyCode::F10 => self.toggle_mute(),
                                KeyCode::F11 => {
                                    if let Some(ref win) = self.window {
                                        let next = if win.fullscreen().is_some() {
                                            None
                                        } else {
                                            Some(Fullscreen::Borderless(None))
                                        };
                                        win.set_fullscreen(next);
                                    }
                                }
                                KeyCode::F12 => {
                                    self.set_joycon2_mouse_mode(!self.joycon2_mouse_mode);
                                }
                                _ => {}
                            }
                        }
                        // Do not leak emulator F1..F12 hotkeys to the guest USB keyboard.
                        return;
                    }
                    if pressed && !key_ev.repeat {
                        match code {
                            KeyCode::KeyR if self.ctrl_held && self.shift_held => {
                                self.toggle_input_recording();
                                return;
                            }
                            KeyCode::KeyR if self.ctrl_held => {
                                tracing::info!("Ctrl+R instant restart requested");
                                self.stop_session(AfterStop::Restart(0));
                                return;
                            }
                            KeyCode::Escape => {
                                if self.mouse_panning {
                                    self.set_mouse_panning(false);
                                }
                                if self.joycon2_mouse_mode {
                                    self.set_joycon2_mouse_mode(false);
                                }
                                if let Some(ref win) = self.window {
                                    if win.fullscreen().is_some() {
                                        win.set_fullscreen(None);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(key) = map_keycode(code) {
                        self.hid_state.lock().keyboard.set_pressed(key, pressed);
                    }
                }
            }
            WindowEvent::Focused(false) => {
                if self.mouse_panning {
                    self.set_mouse_panning(false);
                }
                if self.joycon2_mouse_mode {
                    self.set_joycon2_mouse_mode(false);
                }
                self.ctrl_held = false;
                self.shift_held = false;
                self.left_mouse_down = false;
                let mut hid = self.hid_state.lock();
                hid.keyboard = ryujinx_input::KeyboardStateSnapshot::default();
                let pos = hid.mouse.position;
                hid.mouse = ryujinx_input::MouseStateSnapshot::default();
                hid.mouse.position = pos;
                hid.touches.clear();
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x, position.y);
                let (mx, my) = self.window.as_ref().map_or_else(
                    || {
                        #[allow(clippy::cast_possible_truncation)]
                        (position.x as f32, position.y as f32)
                    },
                    |win| {
                        let size = win.inner_size();
                        let w = f64::from(size.width.max(1));
                        let h = f64::from(size.height.max(1));
                        if self.joycon2_mouse_mode || self.title_id >= 0x0400_0000_0000_0000 {
                            scale_to_switch2_mouse(position.x, position.y, w, h)
                        } else {
                            let (tx, ty) = scale_to_touchscreen(position.x, position.y, w, h);
                            #[allow(clippy::cast_precision_loss)]
                            (tx as f32, ty as f32)
                        }
                    },
                );
                if !self.joycon2_mouse_mode {
                    self.hid_state.lock().mouse.position = (mx, my);
                }
                if self.left_mouse_down && !self.mouse_panning && !self.joycon2_mouse_mode {
                    self.update_mouse_touch(false);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                let mapped = match button {
                    WinitMouseButton::Left => {
                        let was_down = self.left_mouse_down;
                        self.left_mouse_down = pressed;
                        if !self.mouse_panning && !self.joycon2_mouse_mode && pressed != was_down {
                            self.update_mouse_touch(pressed);
                        }
                        Some(MouseButton::Button1)
                    }
                    WinitMouseButton::Right => Some(MouseButton::Button2),
                    WinitMouseButton::Middle => Some(MouseButton::Button3),
                    WinitMouseButton::Back => Some(MouseButton::Button4),
                    WinitMouseButton::Forward => Some(MouseButton::Button5),
                    WinitMouseButton::Other(_) => None,
                };
                if let Some(btn) = mapped {
                    self.hid_state.lock().mouse.set_pressed(btn, pressed);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (dx, dy) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x, y),
                    #[allow(clippy::cast_possible_truncation)]
                    MouseScrollDelta::PixelDelta(pos) => (pos.x as f32 / 32.0, pos.y as f32 / 32.0),
                };
                self.hid_state.lock().apply_mouse_wheel_delta(dx, dy);
            }
            WindowEvent::Touch(touch) => {
                if let Some(ref win) = self.window {
                    let size = win.inner_size();
                    let w = f64::from(size.width.max(1));
                    let h = f64::from(size.height.max(1));
                    let (tx, ty) = scale_to_touchscreen(touch.location.x, touch.location.y, w, h);
                    let fid = u32::try_from(touch.id % 15).unwrap_or(0);
                    let mut hid = self.hid_state.lock();
                    hid.touches.retain(|t| t.finger_id != fid);
                    let attr = match touch.phase {
                        TouchPhase::Started => 1,
                        TouchPhase::Moved => 0,
                        TouchPhase::Ended | TouchPhase::Cancelled => 2,
                    };
                    hid.touches.push(TouchPoint {
                        delta_time: 0,
                        attributes: attr,
                        finger_id: fid,
                        x: tx,
                        y: ty,
                        diameter_x: 24,
                        diameter_y: 24,
                        angle: 0,
                    });
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if self.mouse_panning {
            if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
                #[allow(clippy::cast_possible_truncation)]
                self.hid_state
                    .lock()
                    .apply_mouse_panning_delta(dx as f32, dy as f32);
            }
        } else if self.joycon2_mouse_mode {
            if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
                let mut hid = self.hid_state.lock();
                hid.mouse.position = apply_joycon2_optical_delta(hid.mouse.position, dx, dy);
                #[allow(clippy::cast_possible_truncation)]
                hid.apply_mouse_optical_delta(dx as f32, dy as f32);
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.stopping.is_some() {
            self.poll_stopping_session(event_loop);
            return;
        }
        let now = Instant::now();
        let poll_interval = input_poll_interval(&self.compositor_control);
        if let Some(polled_at) = due_input_poll(self.last_tick, now, poll_interval) {
            self.last_tick = polled_at;
            if let Some(ref vw) = self.vulkan_window {
                if !vw.present_loading_splash_if_active() {
                    vw.present_compile_stall_overlay_if_needed();
                }
            }
            record_input(&self.input_recorder, &self.hid_state);
            self.save_pending_screenshot();
        }

        if now.duration_since(self.last_fps_update) >= Duration::from_millis(250) {
            self.poll_record_control();
            let elapsed = now.duration_since(self.last_fps_update).as_secs_f64();
            let frames = self.gpu.presented_frames();
            let delta = frames.saturating_sub(self.last_frame_count);
            #[allow(clippy::cast_precision_loss)]
            let fps = if elapsed > 0.0 {
                delta as f64 / elapsed
            } else {
                0.0
            };
            self.last_fps_update = now;
            self.last_frame_count = frames;
            self.last_fps = fps;
            self.refresh_res_scale();
            self.refresh_title(frames);
        }

        if self
            .emu_thread
            .as_ref()
            .is_some_and(JoinHandle::is_finished)
        {
            self.reap_emulation_thread();
            let next_program = self
                .user_channel
                .lock()
                .ok()
                .and_then(|mut uc| uc.take_pending_restart());
            if let Some(next_idx) = next_program {
                let program_index = u8::try_from(next_idx).unwrap_or(0);
                tracing::info!(
                    program_index,
                    "ExecuteProgram requested in-window relaunch into sub-program"
                );
                self.stop_session(AfterStop::Restart(program_index));
            } else {
                if let Some(err) = self.final_report.as_ref().and_then(guest_failure) {
                    self.failure = Some(err);
                }
                self.stop_session(AfterStop::Exit);
            }
            self.poll_stopping_session(event_loop);
            return;
        }

        event_loop.set_control_flow(ControlFlow::WaitUntil(self.last_tick + poll_interval));
    }
}

/// Maps a window pixel coordinate `(x, y)` inside `width x height` into the
/// normalized `[0.0, 1.0]` coordinates of the active 16:9 letterboxed/pillarboxed
/// Switch viewport.
fn viewport_normalized_16_9(x: f64, y: f64, width: f64, height: f64) -> (f64, f64) {
    let w = width.max(1.0);
    let h = height.max(1.0);
    let target_aspect = 16.0 / 9.0;
    let win_aspect = w / h;
    let (vx, vy, vw, vh) = if win_aspect > target_aspect + 1e-3 {
        let vw = h * target_aspect;
        ((w - vw) * 0.5, 0.0, vw, h)
    } else if win_aspect < target_aspect - 1e-3 {
        let vh = w / target_aspect;
        (0.0, (h - vh) * 0.5, w, vh)
    } else {
        (0.0, 0.0, w, h)
    };
    (
        ((x - vx) / vw.max(1.0)).clamp(0.0, 1.0),
        ((y - vy) / vh.max(1.0)).clamp(0.0, 1.0),
    )
}

/// Scales a window pixel coordinate `(x, y)` inside `width x height` into the
/// Switch touchscreen coordinate range `(0..=1279, 0..=719)`, accounting for
/// 16:9 letterboxing/pillarboxing on non-16:9 windows.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn scale_to_touchscreen(x: f64, y: f64, width: f64, height: f64) -> (u32, u32) {
    let (nx, ny) = viewport_normalized_16_9(x, y, width, height);
    let tx = (nx * (TOUCH_SCREEN_W - 1.0)).round() as u32;
    let ty = (ny * (TOUCH_SCREEN_H - 1.0)).round() as u32;
    (tx, ty)
}

/// Scales a window pixel coordinate `(x, y)` inside `width x height` into the
/// Switch 2 `Nmouse` (`1920x1080`) HID pointer space `(0..=1919, 0..=1079)`.
#[allow(clippy::cast_possible_truncation)]
fn scale_to_switch2_mouse(x: f64, y: f64, width: f64, height: f64) -> (f32, f32) {
    let (nx, ny) = viewport_normalized_16_9(x, y, width, height);
    (
        (nx * (SWITCH2_MOUSE_W - 1.0)) as f32,
        (ny * (SWITCH2_MOUSE_H - 1.0)) as f32,
    )
}

/// Integrates raw relative optical-sensor motion `(dx, dy)` into Switch 2
/// Joy-Con 2 Optical Mouse coordinates clamped within `[0..1919, 0..1079]`.
#[allow(clippy::cast_possible_truncation)]
fn apply_joycon2_optical_delta(pos: (f32, f32), dx: f64, dy: f64) -> (f32, f32) {
    let rx = if dx.is_finite() { dx as f32 } else { 0.0 };
    let ry = if dy.is_finite() { dy as f32 } else { 0.0 };
    (
        (pos.0 + rx).clamp(0.0, (SWITCH2_MOUSE_W - 1.0) as f32),
        (pos.1 + ry).clamp(0.0, (SWITCH2_MOUSE_H - 1.0) as f32),
    )
}

/// Encodes a captured framebuffer (`RGBA8` or `BGRA8`) as a PNG file inside
/// `screenshots_dir`.
fn write_screenshot_png(
    screenshots_dir: &std::path::Path,
    title_id: u64,
    cap: &ScreenCaptureImageInfo,
) -> Result<PathBuf> {
    let width = u32::try_from(cap.width).context("invalid screenshot width")?;
    let height = u32::try_from(cap.height).context("invalid screenshot height")?;
    anyhow::ensure!(width > 0 && height > 0, "empty screenshot dimensions");

    let mut rgba = cap.data.clone();
    for px in rgba.chunks_exact_mut(4) {
        if cap.is_bgra {
            px.swap(0, 2);
        }
        px[3] = 255;
    }
    if cap.flip_y {
        let stride = (width as usize) * 4;
        let mut flipped = vec![0u8; rgba.len()];
        for row in 0..(height as usize) {
            let src_row = (height as usize - 1) - row;
            flipped[row * stride..(row + 1) * stride]
                .copy_from_slice(&rgba[src_row * stride..(src_row + 1) * stride]);
        }
        rgba = flipped;
    }

    std::fs::create_dir_all(screenshots_dir)?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let out_path = screenshots_dir.join(format!("switchemu_{title_id:016x}_{ts}.png"));
    image::save_buffer(&out_path, &rgba, width, height, image::ColorType::Rgba8)
        .with_context(|| format!("encode PNG {}", out_path.display()))?;
    tracing::info!(path = %out_path.display(), width, height, "saved screenshot");
    Ok(out_path)
}

/// Maps a physical `winit` [`KeyCode`] to [`ryujinx_input::Key`].
const fn map_keycode(code: KeyCode) -> Option<Key> {
    Some(match code {
        KeyCode::KeyA => Key::A,
        KeyCode::KeyB => Key::B,
        KeyCode::KeyC => Key::C,
        KeyCode::KeyD => Key::D,
        KeyCode::KeyE => Key::E,
        KeyCode::KeyF => Key::F,
        KeyCode::KeyG => Key::G,
        KeyCode::KeyH => Key::H,
        KeyCode::KeyI => Key::I,
        KeyCode::KeyJ => Key::J,
        KeyCode::KeyK => Key::K,
        KeyCode::KeyL => Key::L,
        KeyCode::KeyM => Key::M,
        KeyCode::KeyN => Key::N,
        KeyCode::KeyO => Key::O,
        KeyCode::KeyP => Key::P,
        KeyCode::KeyQ => Key::Q,
        KeyCode::KeyR => Key::R,
        KeyCode::KeyS => Key::S,
        KeyCode::KeyT => Key::T,
        KeyCode::KeyU => Key::U,
        KeyCode::KeyV => Key::V,
        KeyCode::KeyW => Key::W,
        KeyCode::KeyX => Key::X,
        KeyCode::KeyY => Key::Y,
        KeyCode::KeyZ => Key::Z,
        KeyCode::Digit0 => Key::Number0,
        KeyCode::Digit1 => Key::Number1,
        KeyCode::Digit2 => Key::Number2,
        KeyCode::Digit3 => Key::Number3,
        KeyCode::Digit4 => Key::Number4,
        KeyCode::Digit5 => Key::Number5,
        KeyCode::Digit6 => Key::Number6,
        KeyCode::Digit7 => Key::Number7,
        KeyCode::Digit8 => Key::Number8,
        KeyCode::Digit9 => Key::Number9,
        KeyCode::ArrowUp => Key::Up,
        KeyCode::ArrowDown => Key::Down,
        KeyCode::ArrowLeft => Key::Left,
        KeyCode::ArrowRight => Key::Right,
        KeyCode::Enter => Key::Enter,
        KeyCode::Escape => Key::Escape,
        KeyCode::Space => Key::Space,
        KeyCode::Tab => Key::Tab,
        KeyCode::Backspace => Key::BackSpace,
        KeyCode::ShiftLeft => Key::ShiftLeft,
        KeyCode::ShiftRight => Key::ShiftRight,
        KeyCode::ControlLeft => Key::ControlLeft,
        KeyCode::ControlRight => Key::ControlRight,
        KeyCode::AltLeft => Key::AltLeft,
        KeyCode::AltRight => Key::AltRight,
        KeyCode::F1 => Key::F1,
        KeyCode::F2 => Key::F2,
        KeyCode::F3 => Key::F3,
        KeyCode::F4 => Key::F4,
        KeyCode::F5 => Key::F5,
        KeyCode::F6 => Key::F6,
        KeyCode::F7 => Key::F7,
        KeyCode::F8 => Key::F8,
        KeyCode::F9 => Key::F9,
        KeyCode::F10 => Key::F10,
        KeyCode::F11 => Key::F11,
        KeyCode::F12 => Key::F12,
        KeyCode::Backquote => Key::Grave,
        KeyCode::Minus => Key::Minus,
        KeyCode::Equal => Key::Plus,
        KeyCode::BracketLeft => Key::BracketLeft,
        KeyCode::BracketRight => Key::BracketRight,
        KeyCode::Backslash => Key::BackSlash,
        KeyCode::Semicolon => Key::Semicolon,
        KeyCode::Quote => Key::Quote,
        KeyCode::Comma => Key::Comma,
        KeyCode::Period => Key::Period,
        KeyCode::Slash => Key::Slash,
        KeyCode::Insert => Key::Insert,
        KeyCode::Delete => Key::Delete,
        KeyCode::Home => Key::Home,
        KeyCode::End => Key::End,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::CapsLock => Key::CapsLock,
        KeyCode::NumLock => Key::NumLock,
        KeyCode::ScrollLock => Key::ScrollLock,
        KeyCode::PrintScreen => Key::PrintScreen,
        KeyCode::Pause => Key::Pause,
        KeyCode::SuperLeft => Key::WinLeft,
        KeyCode::SuperRight => Key::WinRight,
        KeyCode::ContextMenu => Key::Menu,
        KeyCode::Numpad0 => Key::Keypad0,
        KeyCode::Numpad1 => Key::Keypad1,
        KeyCode::Numpad2 => Key::Keypad2,
        KeyCode::Numpad3 => Key::Keypad3,
        KeyCode::Numpad4 => Key::Keypad4,
        KeyCode::Numpad5 => Key::Keypad5,
        KeyCode::Numpad6 => Key::Keypad6,
        KeyCode::Numpad7 => Key::Keypad7,
        KeyCode::Numpad8 => Key::Keypad8,
        KeyCode::Numpad9 => Key::Keypad9,
        KeyCode::NumpadDivide => Key::KeypadDivide,
        KeyCode::NumpadMultiply => Key::KeypadMultiply,
        KeyCode::NumpadSubtract => Key::KeypadSubtract,
        KeyCode::NumpadAdd => Key::KeypadAdd,
        KeyCode::NumpadDecimal => Key::KeypadDecimal,
        KeyCode::NumpadEnter => Key::KeypadEnter,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        AfterStop, MAX_INPUT_POLL_INTERVAL, StopStep, StoppingSession, apply_joycon2_optical_delta,
        apply_mouse_mode, due_input_poll, effective_volume, guest_failure, input_poll_interval,
        reap_finished, record_input, scale_to_switch2_mouse, scale_to_touchscreen,
        write_screenshot_png,
    };
    use crate::emulator::{RunReport, SESSION_STOP_TIMEOUT};
    use crate::test_harness::SharedInputRecorder;
    use parking_lot::Mutex;
    use ryujinx_common::configuration::VSyncMode;
    use ryujinx_graphics_gal::ScreenCaptureImageInfo;
    use ryujinx_hle::exec::ExitReason;
    use ryujinx_horizon::services::display::CompositorControl;
    use ryujinx_horizon::services::hid::npad_devices::{MotionInput, controller_type};
    use ryujinx_horizon::services::hid::service::HidState;
    use ryujinx_input::Key;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    #[test]
    fn a_restart_waits_for_the_old_session_and_never_overlaps_it() {
        let start = Instant::now();
        let at = |secs| start + Duration::from_secs(secs);
        let restart = StoppingSession {
            then: AfterStop::Restart(2),
            deadline: start + SESSION_STOP_TIMEOUT,
        };
        // Saving the caches may well take longer than the 2 s it used to get.
        assert_eq!(restart.next_step(false, at(0)), StopStep::Wait);
        assert_eq!(restart.next_step(false, at(14)), StopStep::Wait);
        let proceed = StopStep::Proceed(AfterStop::Restart(2));
        assert_eq!(restart.next_step(true, at(0)), proceed);
        assert_eq!(restart.next_step(true, at(14)), proceed);
        // Not even a session that hangs is run over.
        assert_eq!(restart.next_step(false, at(15)), StopStep::GiveUp);
        assert_eq!(restart.next_step(true, at(15)), proceed);

        let close = StoppingSession {
            then: AfterStop::Exit,
            ..restart
        };
        let exit = StopStep::Proceed(AfterStop::Exit);
        assert_eq!(close.next_step(false, at(14)), StopStep::Wait);
        assert_eq!(close.next_step(true, at(1)), exit);
        // Closing does not hang along with it.
        assert_eq!(close.next_step(false, at(15)), exit);
    }

    #[test]
    fn a_running_thread_is_kept_until_it_has_exited() {
        let (finish, finished) = mpsc::channel::<()>();
        let mut slot = Some(std::thread::spawn(move || {
            let _ = finished.recv();
            7
        }));
        let (exited, result) = reap_finished(&mut slot);
        assert!(!exited && result.is_none());
        assert!(slot.is_some());

        drop(finish);
        while !slot
            .as_ref()
            .is_some_and(std::thread::JoinHandle::is_finished)
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        let (exited, result) = reap_finished(&mut slot);
        assert!(exited && slot.is_none());
        assert_eq!(result.expect("result").expect("no panic"), 7);

        // Without a thread there is nothing to wait for.
        let (exited, result) = reap_finished(&mut slot);
        assert!(exited && result.is_none());
    }

    #[test]
    fn only_guest_crashes_count_as_failures() {
        let report = |exit_reason| RunReport {
            title_id: 0x0100_1520_0002_2000,
            title_name: "Test".to_owned(),
            exit_reason,
            presented_frames: 0,
            elapsed_ms: 0,
            audio: crate::test_harness::AudioMetricsSnapshot::default(),
            harness: crate::test_harness::HarnessOutcome::default(),
            frame_timestamps_us: Vec::new(),
        };
        for normal in [
            ExitReason::ProcessExited(0),
            ExitReason::Returned,
            ExitReason::BudgetExhausted,
        ] {
            assert!(guest_failure(&report(normal)).is_none());
        }
        let err = guest_failure(&report(ExitReason::Break(3))).expect("crash");
        assert_eq!(
            err.to_string(),
            "Test (0100152000022000) stopped unexpectedly: Break(3)"
        );
        assert!(guest_failure(&report(ExitReason::SvcError(1, String::new()))).is_some());
        assert!(guest_failure(&report(ExitReason::TranslateError(0, String::new()))).is_some());
    }

    #[test]
    fn mute_and_mouse_modes_carry_over_to_a_new_session() {
        let volumes = [(false, false), (true, false), (false, true), (true, true)]
            .map(|(muted, paused)| effective_volume(0.5, muted, paused).to_bits());
        assert_eq!(volumes, [0.5f32, 0.0, 0.0, 0.0].map(f32::to_bits));

        let mut hid = HidState::new();
        apply_mouse_mode(&mut hid, true, false);
        assert!(hid.mouse_panning_enabled);
        assert_eq!(hid.mouse.position, (0.0, 0.0));
        apply_mouse_mode(&mut hid, false, true);
        assert!(!hid.mouse_panning_enabled);
        assert_eq!(hid.mouse.position, (960.0, 540.0));
    }

    #[test]
    fn recording_input_publishes_no_hid_samples() {
        let mut hid = HidState::new();
        hid.npads.active = true;
        hid.npads.configure(0, controller_type::PRO_CONTROLLER);
        hid.keyboard_as_player1 = true;
        hid.motion[0] = Some(MotionInput {
            angular_velocity: [0.0, 0.25, 0.0],
            ..MotionInput::default()
        });
        hid.keyboard.set_pressed(Key::Z, true);
        hid.tick_input();
        let samples = |hid: &HidState| {
            let npad = &hid.shared_memory.npads[0];
            (
                npad.full_key_six_axis.latest().sampling_number,
                npad.system_ext.latest().sampling_number,
            )
        };
        let before = samples(&hid);

        let dir = std::env::temp_dir().join(format!("switchemu_window_rec_{}", std::process::id()));
        let recorder = SharedInputRecorder::new();
        let hid = Mutex::new(hid);
        record_input(&recorder, &hid);
        recorder.start(dir.join("replay.txt"), 0, "Test");
        for _ in 0..3 {
            record_input(&recorder, &hid);
        }
        assert_eq!(samples(&hid.lock()), before);
        let summary = recorder.stop_and_flush().expect("flush").expect("summary");
        assert_eq!(summary.event_count, 2, "the held button and the motion");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn input_is_polled_once_per_refresh_above_60_hz() {
        let interval = |mode, native_hz, custom_hz| {
            input_poll_interval(&CompositorControl::with_native_refresh_hz(
                mode, native_hz, custom_hz, 2.0,
            ))
        };
        assert_eq!(
            interval(VSyncMode::Switch, 60, 240),
            MAX_INPUT_POLL_INTERVAL
        );
        assert_eq!(
            interval(VSyncMode::Custom, 120, 30),
            MAX_INPUT_POLL_INTERVAL
        );
        for (mode, native_hz, custom_hz, refresh_hz) in [
            (VSyncMode::Switch, 120, 60, 120),
            (VSyncMode::Unbounded, 120, 60, 120),
            (VSyncMode::Custom, 60, 144, 144),
            (VSyncMode::Custom, 60, 240, 240),
        ] {
            assert_eq!(
                interval(mode, native_hz, custom_hz),
                Duration::from_nanos(1_000_000_000 / refresh_hz)
            );
        }

        let control = CompositorControl::with_native_refresh_hz(VSyncMode::Switch, 60, 60, 2.0);
        control.toggle_turbo();
        assert!(input_poll_interval(&control) < Duration::from_millis(9));
    }

    #[test]
    fn late_wakeups_do_not_lower_the_input_poll_rate() {
        let interval = Duration::from_millis(8);
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert_eq!(due_input_poll(start, at(7), interval), None);
        assert_eq!(due_input_poll(start, at(8), interval), Some(at(8)));
        assert_eq!(due_input_poll(start, at(15), interval), Some(at(8)));
        // Do not catch up after a stall.
        assert_eq!(due_input_poll(start, at(16), interval), Some(at(16)));
        assert_eq!(due_input_poll(start, at(500), interval), Some(at(500)));

        // Waking up 3 ms late every time still polls 125 times a second.
        let mut last = start;
        let mut polls = 0;
        let mut now = start;
        while now < at(1000) {
            now = last + interval + Duration::from_millis(3);
            last = due_input_poll(last, now, interval).expect("due");
            polls += 1;
        }
        assert!((124..=126).contains(&polls), "{polls} polls");
    }

    #[test]
    fn switch2_joycon2_mouse_scaling_and_optical_delta_clamp_to_1080p() {
        let (x, y) = scale_to_switch2_mouse(640.0, 360.0, 1280.0, 720.0);
        assert!((x - 959.5).abs() < 1.0);
        assert!((y - 539.5).abs() < 1.0);
        assert_eq!(
            scale_to_switch2_mouse(1280.0, 720.0, 1280.0, 720.0),
            (1919.0, 1079.0)
        );

        let moved = apply_joycon2_optical_delta((960.0, 540.0), 40.0, -25.0);
        assert_eq!(moved, (1000.0, 515.0));
        let clamped = apply_joycon2_optical_delta((1910.0, 5.0), 500.0, -50.0);
        assert_eq!(clamped, (1919.0, 0.0));
    }

    #[test]
    fn touchscreen_coordinate_scaling_clamps_to_720p() {
        assert_eq!(scale_to_touchscreen(0.0, 0.0, 1920.0, 1080.0), (0, 0));
        assert_eq!(
            scale_to_touchscreen(960.0, 540.0, 1920.0, 1080.0),
            (640, 360)
        );
        assert_eq!(
            scale_to_touchscreen(1920.0, 1080.0, 1920.0, 1080.0),
            (1279, 719)
        );
    }

    #[test]
    fn writes_bgra_screenshot_as_valid_png() {
        let dir = std::env::temp_dir().join(format!("switchemu_shot_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cap = ScreenCaptureImageInfo {
            width: 4,
            height: 4,
            is_bgra: true,
            // Solid red in BGRA = [0, 0, 255, 255]
            data: [0, 0, 255, 255].repeat(16),
            flip_x: false,
            flip_y: false,
        };
        let path = write_screenshot_png(&dir, 0x0100_1520_0002_2000, &cap).expect("write png");
        let decoded = image::open(&path).expect("decode png").to_rgba8();
        assert_eq!(decoded.dimensions(), (4, 4));
        assert_eq!(decoded.get_pixel(0, 0).0, [255, 0, 0, 255]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn decode_splash_artwork_bounds_dimensions_and_rejects_bombs() {
        fn ieee_crc32(data: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }

        // Valid embedded icon decodes and resizes cleanly.
        let (w, h, rgba) =
            super::decode_splash_artwork(super::BRAND_LOGO_PNG, 64).expect("valid icon decodes");
        assert_eq!((w, h), (64, 64));
        assert_eq!(rgba.len(), 64 * 64 * 4);

        // Input payload exceeding MAX_SPLASH_ARTWORK_INPUT_BYTES is rejected immediately.
        let oversized = vec![0u8; super::MAX_SPLASH_ARTWORK_INPUT_BYTES + 1];
        assert!(super::decode_splash_artwork(&oversized, 64).is_none());

        // Minimal PNG header advertising a 10000x10000 decompression bomb must
        // fail the pre-decode dimension/allocation limit check cleanly.
        let mut bomb = Vec::new();
        bomb.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&10_000u32.to_be_bytes());
        ihdr.extend_from_slice(&10_000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        bomb.extend_from_slice(&13u32.to_be_bytes());
        bomb.extend_from_slice(b"IHDR");
        bomb.extend_from_slice(&ihdr);
        let crc = ieee_crc32(&bomb[12..]);
        bomb.extend_from_slice(&crc.to_be_bytes());
        assert!(
            super::decode_splash_artwork(&bomb, 64).is_none(),
            "oversized PNG dimensions must be rejected before decoding"
        );
    }
}
