//! Native `winit` presentation window and live host input bridge.
//!
//! Attaches a live `VkSurfaceKHR` to [`VulkanWindow`] via `raw-window-handle`,
//! forwards host keyboard, mouse, and touch events to [`HidState`] at 60 Hz,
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
use ryujinx_graphics_vulkan::VulkanWindow;
use ryujinx_horizon::services::am::{OperationMode, SharedApplet};
use ryujinx_horizon::services::display::SharedDisplay;
use ryujinx_horizon::services::hid::devices::TouchPoint;
use ryujinx_horizon::services::hid::service::HidState;
use ryujinx_input::{Key, MouseButton};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    ElementState, MouseButton as WinitMouseButton, MouseScrollDelta, TouchPhase, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowAttributes, WindowId};

use crate::config::EmulatorConfig;
use crate::emulator::{LaunchOptions, PreparedSession, RunReport};

/// Switch touchscreen logical width (720p handheld coordinate space).
const TOUCH_SCREEN_W: f64 = 1280.0;
/// Switch touchscreen logical height.
const TOUCH_SCREEN_H: f64 = 720.0;

/// Launches `opts` in a live native OS window and blocks until the window is
/// closed or the guest exits.
///
/// # Errors
///
/// Returns an error if session preparation or window event-loop creation fails.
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
    Ok(runner.final_report.take())
}

#[allow(clippy::struct_excessive_bools)]
struct WindowRunner {
    title_id: u64,
    title_name: String,
    backend_name: String,
    docked: bool,
    volume: f32,
    muted: bool,
    start_fullscreen: bool,
    screenshots_dir: PathBuf,
    hid_state: Arc<Mutex<HidState>>,
    displays: SharedDisplay,
    applet: SharedApplet,
    audio_driver: Arc<dyn HardwareDeviceDriver>,
    gpu: Arc<dyn ryujinx_hle::gpu_executor::GpuExecutorHandle>,
    vulkan_window: Option<Arc<VulkanWindow>>,
    stop: Arc<AtomicBool>,
    user_channel: ryujinx_horizon::services::am::SharedUserChannelPersistence,
    launch_opts: LaunchOptions,
    emulator_config: EmulatorConfig,
    data_dir: PathBuf,
    pending_session: Option<PreparedSession>,
    emu_thread: Option<JoinHandle<RunReport>>,
    window: Option<Window>,
    cursor_pos: (f64, f64),
    left_mouse_down: bool,
    last_tick: Instant,
    last_fps_update: Instant,
    last_frame_count: u64,
    last_fps: f64,
    final_report: Option<RunReport>,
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
        Self {
            title_id: session.title_id,
            title_name: session.title_name.clone(),
            backend_name: session.backend_name.clone(),
            docked: session.docked,
            volume: session.audio_volume,
            muted: session.audio_volume <= 0.0,
            start_fullscreen,
            screenshots_dir,
            hid_state: Arc::clone(&session.hid_state),
            displays: Arc::clone(&session.displays),
            applet: Arc::clone(&session.applet),
            audio_driver: Arc::clone(&session.audio_driver),
            gpu: Arc::clone(&session.gpu),
            vulkan_window: session.vulkan_window.clone(),
            stop: Arc::clone(&session.stop),
            user_channel: Arc::clone(&session.user_channel),
            launch_opts,
            emulator_config,
            data_dir,
            pending_session: Some(session),
            emu_thread: None,
            window: None,
            cursor_pos: (0.0, 0.0),
            left_mouse_down: false,
            last_tick: now,
            last_fps_update: now,
            last_frame_count: 0,
            last_fps: 0.0,
            final_report: None,
        }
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
        self.hid_state.lock().npads.docked = self.docked;
        self.refresh_title(self.gpu.presented_frames());
    }

    fn toggle_mute(&mut self) {
        self.muted = !self.muted;
        let effective = if self.muted { 0.0 } else { self.volume };
        self.audio_driver.set_volume(effective);
        self.refresh_title(self.gpu.presented_frames());
    }

    fn refresh_title(&self, frames: u64) {
        if let Some(ref win) = self.window {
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
            win.set_title(&format!(
                "Ryujinx (Rust) - {} | {:.1} FPS ({:.1} ms) | {} | {} | Vol {} | {}f [F8:Shot F9:Dock F10:Mute F11:Full]",
                self.title_name, self.last_fps, ms, self.backend_name, mode, vol, frames
            ));
        }
    }

    fn shutdown_surface(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(ref vw) = self.vulkan_window {
            vw.detach_surface();
        }
        self.gpu.stop();
        if let Some(handle) = self.emu_thread.take() {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !handle.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if handle.is_finished() {
                if let Ok(report) = handle.join() {
                    self.final_report = Some(report);
                }
            }
        }
    }

    fn update_mouse_touch(&self) {
        let Some(ref win) = self.window else {
            return;
        };
        let size = win.inner_size();
        let w = f64::from(size.width.max(1));
        let h = f64::from(size.height.max(1));
        let (tx, ty) = scale_to_touchscreen(self.cursor_pos.0, self.cursor_pos.1, w, h);
        let mut hid = self.hid_state.lock();
        if self.left_mouse_down {
            hid.touches = vec![TouchPoint {
                delta_time: 0,
                attributes: 0,
                finger_id: 0,
                x: tx,
                y: ty,
                diameter_x: 20,
                diameter_y: 20,
                angle: 0,
            }];
        } else {
            hid.touches.clear();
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
        self.shutdown_surface();
        self.window = None;
    }
}

impl ApplicationHandler for WindowRunner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let mut attrs = WindowAttributes::default()
            .with_title(format!("Ryujinx - {}", self.title_name))
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        if self.start_fullscreen {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }

        let window = match event_loop.create_window(attrs) {
            Ok(w) => w,
            Err(err) => {
                tracing::error!(error = %err, "failed to create presentation window");
                event_loop.exit();
                return;
            }
        };

        if let Some(ref vw) = self.vulkan_window {
            let size = window.inner_size();
            if let (Ok(dh), Ok(wh)) = (window.display_handle(), window.window_handle()) {
                #[allow(unsafe_code)]
                // SAFETY: `window` is stored on `self` and `detach_surface()` is
                // always invoked in `CloseRequested` and `Drop` before `window`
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
                }
            }
        }

        self.window = Some(window);

        if let Some(session) = self.pending_session.take() {
            match session.spawn() {
                Ok(handle) => self.emu_thread = Some(handle),
                Err(err) => {
                    tracing::error!(error = %err, "failed to spawn emulation thread");
                    event_loop.exit();
                }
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
        match event {
            WindowEvent::CloseRequested => {
                self.shutdown_surface();
                self.window = None;
                event_loop.exit();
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
                    if pressed && !key_ev.repeat {
                        match code {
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
                            KeyCode::F8 => {
                                if let Some(ref vw) = self.vulkan_window {
                                    vw.request_screenshot();
                                }
                            }
                            KeyCode::F9 => {
                                self.toggle_docked();
                            }
                            KeyCode::F10 => {
                                self.toggle_mute();
                            }
                            KeyCode::Escape => {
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
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x, position.y);
                #[allow(clippy::cast_possible_truncation)]
                {
                    self.hid_state.lock().mouse.position = (position.x as f32, position.y as f32);
                }
                if self.left_mouse_down {
                    self.update_mouse_touch();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                let mapped = match button {
                    WinitMouseButton::Left => {
                        self.left_mouse_down = pressed;
                        self.update_mouse_touch();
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
                let mut hid = self.hid_state.lock();
                hid.mouse.scroll.0 += dx;
                hid.mouse.scroll.1 += dy;
            }
            WindowEvent::Touch(touch) => {
                if let Some(ref win) = self.window {
                    let size = win.inner_size();
                    let w = f64::from(size.width.max(1));
                    let h = f64::from(size.height.max(1));
                    let (tx, ty) = scale_to_touchscreen(touch.location.x, touch.location.y, w, h);
                    let fid = u32::try_from(touch.id & 0xF).unwrap_or(0);
                    let mut hid = self.hid_state.lock();
                    hid.touches.retain(|t| t.finger_id != fid);
                    if matches!(touch.phase, TouchPhase::Started | TouchPhase::Moved) {
                        hid.touches.push(TouchPoint {
                            delta_time: 0,
                            attributes: u32::from(touch.phase == TouchPhase::Started),
                            finger_id: fid,
                            x: tx,
                            y: ty,
                            diameter_x: 24,
                            diameter_y: 24,
                            angle: 0,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        if now.duration_since(self.last_tick) >= Duration::from_millis(16) {
            self.last_tick = now;
            self.hid_state.lock().tick_input();
            self.save_pending_screenshot();
        }

        if now.duration_since(self.last_fps_update) >= Duration::from_millis(250) {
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
            self.refresh_title(frames);
        }

        if self
            .emu_thread
            .as_ref()
            .is_some_and(JoinHandle::is_finished)
        {
            let next_program = self
                .user_channel
                .lock()
                .ok()
                .and_then(|mut uc| uc.take_pending_restart());
            if let Some(next_idx) = next_program {
                self.shutdown_surface();
                let program_index = u8::try_from(next_idx).unwrap_or(0);
                tracing::info!(
                    program_index,
                    "ExecuteProgram requested in-window relaunch into sub-program"
                );
                match PreparedSession::prepare_with_program_index(
                    &self.launch_opts,
                    &self.emulator_config,
                    &self.data_dir,
                    program_index,
                    Arc::clone(&self.user_channel),
                ) {
                    Ok(session) => {
                        self.title_id = session.title_id;
                        self.title_name = session.title_name.clone();
                        self.backend_name = session.backend_name.clone();
                        self.hid_state = Arc::clone(&session.hid_state);
                        self.displays = Arc::clone(&session.displays);
                        self.applet = Arc::clone(&session.applet);
                        self.audio_driver = Arc::clone(&session.audio_driver);
                        self.gpu = Arc::clone(&session.gpu);
                        self.vulkan_window = session.vulkan_window.clone();
                        self.stop = Arc::clone(&session.stop);
                        self.last_frame_count = 0;
                        if let (Some(win), Some(vw)) = (&self.window, &self.vulkan_window) {
                            let size = win.inner_size();
                            if let (Ok(dh), Ok(wh)) = (win.display_handle(), win.window_handle()) {
                                #[allow(unsafe_code)]
                                // SAFETY: `win` outlives the surface detached in `shutdown_surface`.
                                let res = unsafe {
                                    vw.attach_surface(
                                        dh.as_raw(),
                                        wh.as_raw(),
                                        size.width.max(1),
                                        size.height.max(1),
                                    )
                                };
                                if let Err(err) = res {
                                    tracing::warn!(error = %err, "failed to re-attach Vulkan surface after ExecuteProgram");
                                }
                            }
                        }
                        self.refresh_title(0);
                        match session.spawn() {
                            Ok(handle) => {
                                self.emu_thread = Some(handle);
                                return;
                            }
                            Err(err) => {
                                tracing::error!(error = %err, "failed to spawn relaunched sub-program");
                            }
                        }
                    }
                    Err(err) => {
                        tracing::error!(error = %err, program_index, "failed to prepare relaunched sub-program");
                    }
                }
            }
            self.shutdown_surface();
            self.window = None;
            event_loop.exit();
            return;
        }

        event_loop.set_control_flow(ControlFlow::WaitUntil(now + Duration::from_millis(16)));
    }
}

/// Scales a window pixel coordinate `(x, y)` inside `width x height` into the
/// Switch touchscreen coordinate range `(0..=1279, 0..=719)`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn scale_to_touchscreen(x: f64, y: f64, width: f64, height: f64) -> (u32, u32) {
    let nx = (x / width.max(1.0)).clamp(0.0, 1.0);
    let ny = (y / height.max(1.0)).clamp(0.0, 1.0);
    let tx = (nx * (TOUCH_SCREEN_W - 1.0)).round() as u32;
    let ty = (ny * (TOUCH_SCREEN_H - 1.0)).round() as u32;
    (tx, ty)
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
    let out_path = screenshots_dir.join(format!("ryujinx_{title_id:016x}_{ts}.png"));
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
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{scale_to_touchscreen, write_screenshot_png};
    use ryujinx_graphics_gal::ScreenCaptureImageInfo;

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
        let dir = std::env::temp_dir().join(format!("ryujinx_shot_test_{}", std::process::id()));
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
}
