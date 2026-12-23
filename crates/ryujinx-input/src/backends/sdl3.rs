// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The SDL3-backed gamepad driver. Port of the role of C# `Ryujinx.Input.SDL3`.
//!
//! Mirrors the [gilrs backend](super::gilrs): SDL's gamepad subsystem lives on a
//! dedicated owner thread (it is not `Send`); the thread pumps gamepad state with
//! `update()`, maps each open gamepad to a [`GamepadStateSnapshot`], and
//! publishes the snapshots into shared state the [`GamepadDriver`] reads.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use parking_lot::Mutex;

use crate::button::{GamepadButtonInputId, MotionInputId, StickInputId};
use crate::driver::{Gamepad, GamepadDriver, GamepadFeaturesFlag};
use crate::snapshot::GamepadStateSnapshot;

/// How often the owner thread polls SDL (~250 Hz).
const POLL_INTERVAL: Duration = Duration::from_millis(4);
/// Full-scale magnitude of an SDL stick/trigger axis.
const AXIS_SCALE: f32 = 32767.0;
/// Trigger-axis value past which `ZL`/`ZR` register as pressed (half travel).
const TRIGGER_THRESHOLD: i16 = 16384;

/// Standard gravity (m/s^2) used to normalize SDL3 accelerometer readings to `g`.
const STANDARD_GRAVITY: f32 = 9.80665;
/// Radian-to-degree conversion factor for SDL3 gyroscope readings -> Switch HID deg/s.
const RAD_TO_DEG: f32 = 180.0 / std::f32::consts::PI;

/// Maximum plausible accelerometer magnitude in `g` (Switch IMU ±16 g full-scale).
const MAX_ACCEL_G: f32 = 16.0;
/// Maximum plausible gyroscope angular rate in `deg/s` (Switch IMU ±2000 deg/s).
const MAX_GYRO_DEG_PER_SEC: f32 = 2000.0;

/// Sanitizes a raw 3-axis SDL3 IMU reading by rejecting `NaN`/`Inf` values,
/// multiplying by `scale`, and clamping each axis to `[-max_abs, max_abs]`.
/// Prevents broken/hot-unplugged controller IMU packets from injecting `NaN`
/// into guest camera or physics math.
fn sanitize_sensor_vec(raw: [f32; 3], scale: f32, max_abs: f32) -> [f32; 3] {
    [
        if raw[0].is_finite() {
            (raw[0] * scale).clamp(-max_abs, max_abs)
        } else {
            0.0
        },
        if raw[1].is_finite() {
            (raw[1] * scale).clamp(-max_abs, max_abs)
        } else {
            0.0
        },
        if raw[2].is_finite() {
            (raw[2] * scale).clamp(-max_abs, max_abs)
        } else {
            0.0
        },
    ]
}

/// Rumble command posted from [`Sdl3Gamepad::rumble`] to the SDL3 owner thread.
struct RumbleCommand {
    id: String,
    low: u16,
    high: u16,
    duration_ms: u32,
}

/// A connected gamepad's cached state, published by the owner thread.
#[derive(Debug, Clone)]
struct CachedGamepad {
    id: String,
    name: String,
    features: GamepadFeaturesFlag,
    snapshot: GamepadStateSnapshot,
    accel: [f32; 3],
    gyro: [f32; 3],
}

/// The shared state the owner thread publishes and the driver/gamepads read.
#[derive(Debug, Default)]
struct SharedState {
    gamepads: Vec<CachedGamepad>,
}

/// An SDL3-backed [`GamepadDriver`].
pub struct Sdl3GamepadDriver {
    state: Arc<Mutex<SharedState>>,
    rumble_tx: std::sync::mpsc::Sender<RumbleCommand>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Sdl3GamepadDriver {
    /// Spawns the SDL polling thread.
    ///
    /// # Errors
    ///
    /// Returns the SDL initialisation error message if the gamepad subsystem
    /// cannot be created.
    pub fn new() -> Result<Self, String> {
        let state = Arc::new(Mutex::new(SharedState::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (result_tx, result_rx) = std::sync::mpsc::channel::<Result<(), String>>();
        let (rumble_tx, rumble_rx) = std::sync::mpsc::channel::<RumbleCommand>();

        let thread_state = Arc::clone(&state);
        let thread_stop = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("ryujinx-input-sdl3".to_owned())
            .spawn(move || run_owner_thread(&thread_state, &thread_stop, &result_tx, &rumble_rx))
            .map_err(|e| e.to_string())?;

        match result_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                state,
                rumble_tx,
                stop,
                thread: Some(thread),
            }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(_) => Err("sdl3 owner thread exited".to_owned()),
        }
    }
}

impl Drop for Sdl3GamepadDriver {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl GamepadDriver for Sdl3GamepadDriver {
    fn driver_name(&self) -> &'static str {
        "SDL3"
    }

    fn gamepad_ids(&self) -> Vec<String> {
        self.state
            .lock()
            .gamepads
            .iter()
            .map(|g| g.id.clone())
            .collect()
    }

    fn gamepad(&self, id: &str) -> Option<Arc<dyn Gamepad>> {
        self.state
            .lock()
            .gamepads
            .iter()
            .find(|g| g.id == id)
            .map(|g| -> Arc<dyn Gamepad> {
                Arc::new(Sdl3Gamepad {
                    id: g.id.clone(),
                    name: g.name.clone(),
                    state: Arc::clone(&self.state),
                    rumble_tx: self.rumble_tx.clone(),
                })
            })
    }
}

/// A handle to one SDL gamepad: reads its cached snapshot from the shared state.
struct Sdl3Gamepad {
    id: String,
    name: String,
    state: Arc<Mutex<SharedState>>,
    rumble_tx: std::sync::mpsc::Sender<RumbleCommand>,
}

impl Sdl3Gamepad {
    fn with_cached<T>(&self, default: T, read: impl FnOnce(&CachedGamepad) -> T) -> T {
        self.state
            .lock()
            .gamepads
            .iter()
            .find(|g| g.id == self.id)
            .map_or(default, read)
    }
}

impl Gamepad for Sdl3Gamepad {
    fn id(&self) -> &str {
        &self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn is_connected(&self) -> bool {
        self.with_cached(false, |_| true)
    }

    fn features(&self) -> GamepadFeaturesFlag {
        self.with_cached(GamepadFeaturesFlag::empty(), |g| g.features)
    }

    fn is_pressed(&self, button: GamepadButtonInputId) -> bool {
        self.with_cached(false, |g| g.snapshot.is_pressed(button))
    }

    fn stick(&self, stick: StickInputId) -> (f32, f32) {
        self.with_cached((0.0, 0.0), |g| g.snapshot.stick(stick))
    }

    fn motion(&self, source: MotionInputId) -> [f32; 3] {
        self.with_cached([0.0; 3], |g| match source {
            MotionInputId::Accelerometer => g.accel,
            MotionInputId::Gyroscope => g.gyro,
            MotionInputId::Invalid
            | MotionInputId::SecondAccelerometer
            | MotionInputId::SecondGyroscope => [0.0; 3],
        })
    }

    fn set_trigger_threshold(&self, _threshold: f32) {}

    fn set_led(&self, _packed_rgb: u32) {}

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn rumble(&self, low_frequency: f32, high_frequency: f32, duration_ms: u32) {
        let low = (low_frequency.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
        let high = (high_frequency.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
        let _ = self.rumble_tx.send(RumbleCommand {
            id: self.id.clone(),
            low,
            high,
            duration_ms,
        });
    }
}

/// The owner thread: inits SDL's gamepad subsystem, signals success/failure, and
/// polls open gamepads into the shared state until stopped.
fn run_owner_thread(
    state: &Arc<Mutex<SharedState>>,
    stop: &Arc<AtomicBool>,
    result_tx: &std::sync::mpsc::Sender<Result<(), String>>,
    rumble_rx: &std::sync::mpsc::Receiver<RumbleCommand>,
) {
    use sdl3::sensor::SensorType;

    let subsystem = match sdl3::init().and_then(|sdl| sdl.gamepad()) {
        Ok(subsystem) => {
            let _ = result_tx.send(Ok(()));
            subsystem
        }
        Err(err) => {
            let _ = result_tx.send(Err(err.to_string()));
            return;
        }
    };

    let mut open: Vec<(sdl3::joystick::JoystickId, sdl3::gamepad::Gamepad)> = Vec::new();
    while !stop.load(Ordering::Acquire) {
        // Isolate SDL3 hot-plug / disconnect glitches so a flaky Bluetooth or
        // USB controller disconnect can never unwind and kill the input thread.
        let poll_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            subsystem.update();
            let ids = subsystem.gamepads().unwrap_or_default();
            open.retain(|(id, pad)| ids.contains(id) && pad.connected());
            for id in &ids {
                if !open.iter().any(|(open_id, _)| open_id == id) {
                    if let Ok(gamepad) = subsystem.open(*id) {
                        // Enable hardware 6-axis IMU sensors (DualSense, DS4, Switch Pro, Joy-Con).
                        let _ = gamepad.sensor_set_enabled(SensorType::Accelerometer, true);
                        let _ = gamepad.sensor_set_enabled(SensorType::Gyroscope, true);
                        open.push((*id, gamepad));
                    }
                }
            }

            // Dispatch any queued host rumble updates on the SDL owner thread.
            while let Ok(cmd) = rumble_rx.try_recv() {
                if let Some((_, pad)) = open
                    .iter_mut()
                    .find(|(id, pad)| pad.connected() && format!("{}", id.0) == cmd.id)
                {
                    let _ = pad.set_rumble(cmd.low, cmd.high, cmd.duration_ms);
                }
            }

            let cached = open
                .iter()
                .filter(|(_, gamepad)| gamepad.connected())
                .map(|(id, gamepad)| {
                    let mut features = GamepadFeaturesFlag::RUMBLE;
                    let mut accel = [0.0f32; 3];
                    let mut gyro = [0.0f32; 3];
                    if gamepad.sensor_enabled(SensorType::Accelerometer)
                        && gamepad
                            .sensor_get_data(SensorType::Accelerometer, &mut accel)
                            .is_ok()
                    {
                        features |= GamepadFeaturesFlag::MOTION;
                        accel = remap_sdl3_accel_to_switch(sanitize_sensor_vec(
                            accel,
                            1.0 / STANDARD_GRAVITY,
                            MAX_ACCEL_G,
                        ));
                    }
                    if gamepad.sensor_enabled(SensorType::Gyroscope)
                        && gamepad
                            .sensor_get_data(SensorType::Gyroscope, &mut gyro)
                            .is_ok()
                    {
                        features |= GamepadFeaturesFlag::MOTION;
                        gyro = remap_sdl3_gyro_to_switch(sanitize_sensor_vec(
                            gyro,
                            RAD_TO_DEG,
                            MAX_GYRO_DEG_PER_SEC,
                        ));
                    }
                    CachedGamepad {
                        id: format!("{}", id.0),
                        name: gamepad.name().unwrap_or_default(),
                        features,
                        snapshot: snapshot_of(gamepad),
                        accel,
                        gyro,
                    }
                })
                .collect();
            state.lock().gamepads = cached;
        }));
        if poll_res.is_err() {
            tracing::warn!(
                "recovered from unexpected SDL3 gamepad poll panic; resetting open handles"
            );
            open.clear();
            state.lock().gamepads.clear();
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

/// Remaps SDL3 Android-frame accelerometer `(X=right, Y=up, Z=toward-user)` in `g`
/// (rest gravity `[0, +1, 0]`) to Switch Pro Controller HID coordinates
/// `(X=right, Y=forward, Z=up)` where rest gravity is `[0, 0, -1]`.
#[must_use]
pub const fn remap_sdl3_accel_to_switch(sdl_g: [f32; 3]) -> [f32; 3] {
    [sdl_g[0], -sdl_g[2], -sdl_g[1]]
}

/// Remaps SDL3 Android-frame gyroscope `(pitch=X, yaw=Y, roll=Z)` in `deg/s`
/// to Switch Pro Controller HID coordinates `(pitch=X, roll=Y, yaw=Z)`.
#[must_use]
pub const fn remap_sdl3_gyro_to_switch(sdl_deg_s: [f32; 3]) -> [f32; 3] {
    [sdl_deg_s[0], -sdl_deg_s[2], sdl_deg_s[1]]
}

/// Scales an SDL stick axis (`i16`) to `-1.0..=1.0`.
fn scale_axis(value: i16) -> f32 {
    (f32::from(value) / AXIS_SCALE).clamp(-1.0, 1.0)
}

/// Maps an SDL gamepad's current state to a [`GamepadStateSnapshot`].
fn snapshot_of(gamepad: &sdl3::gamepad::Gamepad) -> GamepadStateSnapshot {
    use GamepadButtonInputId as G;
    use sdl3::gamepad::{Axis, Button};

    let mut snapshot = GamepadStateSnapshot::default();
    let buttons = [
        (G::A, Button::East), // Nintendo layout
        (G::B, Button::South),
        (G::X, Button::North),
        (G::Y, Button::West),
        (G::LeftStick, Button::LeftStick),
        (G::RightStick, Button::RightStick),
        (G::LeftShoulder, Button::LeftShoulder),
        (G::RightShoulder, Button::RightShoulder),
        (G::DpadUp, Button::DPadUp),
        (G::DpadDown, Button::DPadDown),
        (G::DpadLeft, Button::DPadLeft),
        (G::DpadRight, Button::DPadRight),
        (G::Minus, Button::Back),
        (G::Plus, Button::Start),
        (G::Guide, Button::Guide),
        (G::Misc1, Button::Misc1),
        (G::Paddle1, Button::RightPaddle1),
        (G::Paddle2, Button::LeftPaddle1),
        (G::Paddle3, Button::RightPaddle2),
        (G::Paddle4, Button::LeftPaddle2),
        (G::Touchpad, Button::Touchpad),
    ];
    for (ours, theirs) in buttons {
        snapshot.set_pressed(ours, gamepad.button(theirs));
    }
    // ZL/ZR are analog triggers; treat them as pressed past half travel.
    snapshot.set_pressed(
        G::LeftTrigger,
        gamepad.axis(Axis::TriggerLeft) > TRIGGER_THRESHOLD,
    );
    snapshot.set_pressed(
        G::RightTrigger,
        gamepad.axis(Axis::TriggerRight) > TRIGGER_THRESHOLD,
    );

    // SDL's Y axis is positive-down; the snapshot convention is positive-up.
    snapshot.set_stick(
        StickInputId::Left,
        scale_axis(gamepad.axis(Axis::LeftX)),
        -scale_axis(gamepad.axis(Axis::LeftY)),
    );
    snapshot.set_stick(
        StickInputId::Right,
        scale_axis(gamepad.axis(Axis::RightX)),
        -scale_axis(gamepad.axis(Axis::RightY)),
    );
    snapshot
}

#[cfg(test)]
mod tests {
    use super::{MAX_ACCEL_G, STANDARD_GRAVITY, sanitize_sensor_vec, scale_axis};

    #[test]
    fn axis_scaling_is_normalized() {
        assert!((scale_axis(32767) - 1.0).abs() < 1e-4);
        assert!((scale_axis(-32767) + 1.0).abs() < 1e-4);
        assert!(scale_axis(0).abs() < 1e-6);
    }

    #[test]
    fn sanitize_sensor_vec_filters_nan_inf_and_clamps() {
        let out = sanitize_sensor_vec(
            [f32::NAN, f32::INFINITY, -STANDARD_GRAVITY * 40.0],
            1.0 / STANDARD_GRAVITY,
            MAX_ACCEL_G,
        );
        assert!(out[0].abs() < 1e-6);
        assert!(out[1].abs() < 1e-6);
        assert!((out[2] + MAX_ACCEL_G).abs() < 1e-4);
    }
}
