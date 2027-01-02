// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `hid` service: `IHidServer` and its `IAppletResource` sub-object. Port of
//! C# `Ryujinx.HLE.HOS.Services.Hid.IHidServer`.
//!
//! `CreateAppletResource` hands the guest an `IAppletResource`, whose
//! `GetSharedMemoryHandle` returns the handle of the npad shared memory the guest
//! maps and reads input from. The npad-style / joy-hold configuration commands
//! fold into the shared [`HidState`]. The emulator writes input into
//! `HidState::shared_memory` each frame.
//!
//! Accommodation (matching `audren`/`audout`): the shared-memory handle is a
//! value the guest receives, but mapping it to the real `0x40000` block in a
//! running process needs the kernel shared-memory <-> service bridge (the P14
//! stack-integration work); the IPC surface + state are fully handled.

use std::sync::Arc;

use parking_lot::Mutex;

use super::devices::TouchPoint;
use super::mapping::{GamepadInput, map_snapshot};
use super::npad::{JOY_ASSIGNMENT_DUAL, JOY_ASSIGNMENT_SINGLE};
use super::npad_devices::{MAX_CONTROLLERS, MotionInput, NpadDevices, npad_id_to_index};
use super::shared_memory::HidSharedMemory;
use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::memory::{MemorySource, PublishCursor, ServiceMemory};
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};
use ryujinx_input::{
    GamepadButtonInputId, GamepadDriver, GamepadStateSnapshot, Key, KeyboardStateSnapshot,
    MotionInputId, MouseStateSnapshot, StickInputId,
};

/// C# `Hid.SharedMemEntryCount`: the number of priming update passes
/// `ActivateNpad` runs to pre-fill the sample rings.
const SHARED_MEM_ENTRY_COUNT: usize = 17;

/// The HID shared memory is the live npad/input block the guest maps and reads;
/// its bytes are the serialized [`HidSharedMemory`].
impl MemorySource for Mutex<HidState> {
    fn read(&self) -> Vec<u8> {
        self.lock().shared_memory.serialize()
    }

    fn copy_into(&self, dst: &mut [u8]) {
        self.lock().shared_memory.serialize_into(dst);
    }

    fn publish_into(&self, dst: &mut [u8], cursor: &mut PublishCursor) {
        self.lock().shared_memory.publish_into(dst, cursor);
    }
}

/// The six-axis (motion) sensor configuration a guest sets through `IHidServer`
/// (fusion / accelerometer / gyroscope parameters). The emulator drives motion
/// input directly, so these are write-then-read-back values with no sensor effect.
#[derive(Debug)]
struct SixAxisState {
    /// C# `_sixAxisSensorFusionEnabled`: set by (69), read by (68).
    fusion_enabled: bool,
    /// C# `_sensorFusionParams.RevisePower`: set by (70), read by (71), zeroed by (72).
    /// Held as `f32` because C# reads it with `ReadInt32()` into a `float` field
    /// (see [`int_param_to_f32`]).
    fusion_revise_power: f32,
    /// C# `_sensorFusionParams.ReviseRange`: set by (70), read by (71), zeroed by (72).
    fusion_revise_range: f32,
    /// C# `_accelerometerParams.X` (a `float`): set by (73), read by (74), zeroed by (75).
    accelerometer_x: f32,
    /// C# `_accelerometerParams.Y`: set by (73), read by (74), zeroed by (75).
    accelerometer_y: f32,
    /// C# `_accelerometerPlayMode` (uint): set by (76), read by (77), reset by (78).
    accelerometer_play_mode: u32,
    /// C# `_gyroscopeZeroDriftMode` (Loose=0, Standard=1, Tight=2), ctor-defaulted to
    /// `Standard`. Set by (79), read by (80), reset to `Standard` by (81).
    gyroscope_zero_drift_mode: i32,
    /// C# `_isSixAxisSensorUnalteredPassthroughEnabled`: set by (84), read by (85).
    unaltered_passthrough_enabled: bool,
    /// Optional stored `SixAxisSensorCalibrationParameter` (`0x744` bytes) from cmd 86.
    calibration_parameter: Option<Vec<u8>>,
}

impl Default for SixAxisState {
    fn default() -> Self {
        Self {
            fusion_enabled: false,
            fusion_revise_power: 0.0,
            fusion_revise_range: 0.0,
            accelerometer_x: 0.0,
            accelerometer_y: 0.0,
            accelerometer_play_mode: 0,
            gyroscope_zero_drift_mode: 1, // Standard
            unaltered_passthrough_enabled: false,
            calibration_parameter: None,
        }
    }
}

/// Byte size of Horizon `nn::hid::SixAxisSensorCalibrationParameter` (cmds 86/87).
const SIX_AXIS_CALIBRATION_PARAM_SIZE: usize = 0x744;

/// Builds a realistic `0xC8`-byte `SixAxisSensorIcInformation` payload modeling
/// the Nintendo Switch `STMicroelectronics` LSM6DS3H 6-axis IMU (±2000 dps gyro,
/// ±8 G accelerometer).
///
/// The structure consists of two symmetric `0x64`-byte (25 `f32`) blocks:
/// - `+0x00..+0x64`: gyroscope (`angular_rate = 2000.0` dps, noise density,
///   zero-rate offset bounds, sensitivity, and sensitivity tolerance bounds)
/// - `+0x64..+0xC8`: accelerometer (`acceleration_range = 8.0` G, noise
///   density, zero-G offset bounds, sensitivity, and sensitivity tolerance)
///
/// Switch / Switch 2 titles such as *Nintendo Switch Sports Resort* validate
/// `angular_rate > 0.0` and `acceleration_range / 100.0 > 0.0` during IMU
/// fusion filter setup and abort via `nn::diag::Abort` if all zeros are
/// returned.
fn default_six_axis_ic_information() -> Vec<u8> {
    let mut floats = [0.0f32; 50];
    // Gyroscope half (+0x00..+0x64): LSM6DS3H ±2000 dps.
    floats[0] = 2000.0; // +0x00: angular_rate (dps)
    floats[1..4].fill(0.007); // +0x04..+0x10: rate noise density (dps/sqrt(Hz))
    floats[4..13].fill(0.05); // +0x10..+0x34: zero-rate offset / drift bounds
    floats[13..16].fill(0.07); // +0x34..+0x40: sensitivity (dps/LSB)
    floats[16..25].fill(0.03); // +0x40..+0x64: sensitivity tolerance bounds
    // Accelerometer half (+0x64..+0xC8): LSM6DS3H ±8 G.
    floats[25] = 8.0; // +0x64: acceleration_range (G)
    floats[26..29].fill(0.00018); // +0x68..+0x74: accel noise density (G/sqrt(Hz))
    floats[29..38].fill(0.04); // +0x74..+0x98: zero-G offset / drift bounds
    floats[38..41].fill(0.000_244); // +0x98..+0xA4: sensitivity (G/LSB)
    floats[41..50].fill(0.03); // +0xA4..+0xC8: sensitivity tolerance bounds

    let mut out = Vec::with_capacity(floats.len() * 4);
    for value in floats {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Switch HD-rumble vibration parameters (`VibrationValue`, 16 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VibrationValue {
    /// Low-band amplitude (`0.0..=1.0`).
    pub amplitude_low: f32,
    /// Low-band frequency in Hz (default 160.0).
    pub frequency_low: f32,
    /// High-band amplitude (`0.0..=1.0`).
    pub amplitude_high: f32,
    /// High-band frequency in Hz (default 320.0).
    pub frequency_high: f32,
}

impl Default for VibrationValue {
    fn default() -> Self {
        Self {
            amplitude_low: 0.0,
            frequency_low: 160.0,
            amplitude_high: 0.0,
            frequency_high: 320.0,
        }
    }
}

impl VibrationValue {
    /// Parse a 16-byte little-endian `VibrationValue`.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 16 {
            return None;
        }
        Some(Self {
            amplitude_low: f32::from_le_bytes(bytes[0..4].try_into().ok()?),
            frequency_low: f32::from_le_bytes(bytes[4..8].try_into().ok()?),
            amplitude_high: f32::from_le_bytes(bytes[8..12].try_into().ok()?),
            frequency_high: f32::from_le_bytes(bytes[12..16].try_into().ok()?),
        })
    }

    /// Serialize to 16 little-endian bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.amplitude_low.to_le_bytes());
        out[4..8].copy_from_slice(&self.frequency_low.to_le_bytes());
        out[8..12].copy_from_slice(&self.amplitude_high.to_le_bytes());
        out[12..16].copy_from_slice(&self.frequency_high.to_le_bytes());
        out
    }
}

/// Configurable host-keyboard-to-Pro-Controller mapping used when
/// [`HidState::keyboard_as_player1`] is enabled.
#[derive(Debug, Clone)]
pub struct KeyboardProKeymap {
    /// Pro Controller `A` button.
    pub a: Key,
    /// Pro Controller `B` button.
    pub b: Key,
    /// Pro Controller `X` button.
    pub x: Key,
    /// Pro Controller `Y` button.
    pub y: Key,
    /// D-Pad Up.
    pub dpad_up: Key,
    /// D-Pad Down.
    pub dpad_down: Key,
    /// D-Pad Left.
    pub dpad_left: Key,
    /// D-Pad Right.
    pub dpad_right: Key,
    /// Left Shoulder (`L`).
    pub l: Key,
    /// Right Shoulder (`R`).
    pub r: Key,
    /// Left Trigger (`ZL`).
    pub zl: Key,
    /// Right Trigger (`ZR`).
    pub zr: Key,
    /// `Plus` (`+`) button.
    pub plus: Key,
    /// `Minus` (`-`) button.
    pub minus: Key,
    /// Left Stick click (`L3`).
    pub left_stick_btn: Key,
    /// Right Stick click (`R3`).
    pub right_stick_btn: Key,
    /// Left Stick Up (`+Y`).
    pub left_stick_up: Key,
    /// Left Stick Down (`-Y`).
    pub left_stick_down: Key,
    /// Left Stick Left (`-X`).
    pub left_stick_left: Key,
    /// Left Stick Right (`+X`).
    pub left_stick_right: Key,
    /// Right Stick Up (`+Y`).
    pub right_stick_up: Key,
    /// Right Stick Down (`-Y`).
    pub right_stick_down: Key,
    /// Right Stick Left (`-X`).
    pub right_stick_left: Key,
    /// Right Stick Right (`+X`).
    pub right_stick_right: Key,
}

impl Default for KeyboardProKeymap {
    fn default() -> Self {
        Self {
            a: Key::Z,
            b: Key::X,
            x: Key::C,
            y: Key::V,
            dpad_up: Key::Up,
            dpad_down: Key::Down,
            dpad_left: Key::Left,
            dpad_right: Key::Right,
            l: Key::Q,
            r: Key::E,
            zl: Key::U,
            zr: Key::O,
            plus: Key::Enter,
            minus: Key::Tab,
            left_stick_btn: Key::ShiftLeft,
            right_stick_btn: Key::ShiftRight,
            left_stick_up: Key::W,
            left_stick_down: Key::S,
            left_stick_left: Key::A,
            left_stick_right: Key::D,
            right_stick_up: Key::I,
            right_stick_down: Key::K,
            right_stick_left: Key::J,
            right_stick_right: Key::L,
        }
    }
}

impl KeyboardProKeymap {
    /// Parses a human-readable key name (e.g. `"Z"`, `"Enter"`, `"Up"`, `"Space"`,
    /// `"1"`, `"ShiftLeft"`) into a [`Key`].
    #[must_use]
    pub fn parse_key_name(name: &str) -> Option<Key> {
        let s = name.trim();
        if s.len() == 1 {
            let ch = s.as_bytes()[0].to_ascii_uppercase();
            return match ch {
                b'A' => Some(Key::A),
                b'B' => Some(Key::B),
                b'C' => Some(Key::C),
                b'D' => Some(Key::D),
                b'E' => Some(Key::E),
                b'F' => Some(Key::F),
                b'G' => Some(Key::G),
                b'H' => Some(Key::H),
                b'I' => Some(Key::I),
                b'J' => Some(Key::J),
                b'K' => Some(Key::K),
                b'L' => Some(Key::L),
                b'M' => Some(Key::M),
                b'N' => Some(Key::N),
                b'O' => Some(Key::O),
                b'P' => Some(Key::P),
                b'Q' => Some(Key::Q),
                b'R' => Some(Key::R),
                b'S' => Some(Key::S),
                b'T' => Some(Key::T),
                b'U' => Some(Key::U),
                b'V' => Some(Key::V),
                b'W' => Some(Key::W),
                b'X' => Some(Key::X),
                b'Y' => Some(Key::Y),
                b'Z' => Some(Key::Z),
                b'0' => Some(Key::Number0),
                b'1' => Some(Key::Number1),
                b'2' => Some(Key::Number2),
                b'3' => Some(Key::Number3),
                b'4' => Some(Key::Number4),
                b'5' => Some(Key::Number5),
                b'6' => Some(Key::Number6),
                b'7' => Some(Key::Number7),
                b'8' => Some(Key::Number8),
                b'9' => Some(Key::Number9),
                _ => None,
            };
        }
        match s.to_ascii_lowercase().as_str() {
            "up" | "arrowup" => Some(Key::Up),
            "down" | "arrowdown" => Some(Key::Down),
            "left" | "arrowleft" => Some(Key::Left),
            "right" | "arrowright" => Some(Key::Right),
            "enter" | "return" => Some(Key::Enter),
            "space" | "spacebar" => Some(Key::Space),
            "tab" => Some(Key::Tab),
            "backspace" | "back" => Some(Key::BackSpace),
            "escape" | "esc" => Some(Key::Escape),
            "shiftleft" | "lshift" | "shift" => Some(Key::ShiftLeft),
            "shiftright" | "rshift" => Some(Key::ShiftRight),
            "controlleft" | "lctrl" | "ctrl" => Some(Key::ControlLeft),
            "controlright" | "rctrl" => Some(Key::ControlRight),
            "altleft" | "lalt" | "alt" => Some(Key::AltLeft),
            "altright" | "ralt" => Some(Key::AltRight),
            "comma" | "," => Some(Key::Comma),
            "period" | "." => Some(Key::Period),
            "slash" | "/" => Some(Key::Slash),
            "semicolon" | ";" => Some(Key::Semicolon),
            "minus" | "-" => Some(Key::Minus),
            "plus" | "equal" | "=" => Some(Key::Plus),
            _ => None,
        }
    }

    /// Applies one `(button_name, key_name)` override from `Config.json`.
    pub fn apply_binding(&mut self, button_name: &str, key_name: &str) -> bool {
        let Some(key) = Self::parse_key_name(key_name) else {
            return false;
        };
        match button_name {
            "A" => self.a = key,
            "B" => self.b = key,
            "X" => self.x = key,
            "Y" => self.y = key,
            "DpadUp" => self.dpad_up = key,
            "DpadDown" => self.dpad_down = key,
            "DpadLeft" => self.dpad_left = key,
            "DpadRight" => self.dpad_right = key,
            "L" => self.l = key,
            "R" => self.r = key,
            "ZL" => self.zl = key,
            "ZR" => self.zr = key,
            "Plus" => self.plus = key,
            "Minus" => self.minus = key,
            "LeftStick" | "L3" => self.left_stick_btn = key,
            "RightStick" | "R3" => self.right_stick_btn = key,
            "LeftStickUp" => self.left_stick_up = key,
            "LeftStickDown" => self.left_stick_down = key,
            "LeftStickLeft" => self.left_stick_left = key,
            "LeftStickRight" => self.left_stick_right = key,
            "RightStickUp" => self.right_stick_up = key,
            "RightStickDown" => self.right_stick_down = key,
            "RightStickLeft" => self.right_stick_left = key,
            "RightStickRight" => self.right_stick_right = key,
            _ => return false,
        }
        true
    }
}

/// Maps the live host keyboard snapshot onto a Pro-Controller-shaped
/// [`GamepadStateSnapshot`] using `keymap`.
fn keyboard_to_gamepad_snapshot(
    kb: &KeyboardStateSnapshot,
    keymap: &KeyboardProKeymap,
) -> GamepadStateSnapshot {
    let mut snap = GamepadStateSnapshot::default();
    let pairs = [
        (GamepadButtonInputId::A, keymap.a),
        (GamepadButtonInputId::B, keymap.b),
        (GamepadButtonInputId::X, keymap.x),
        (GamepadButtonInputId::Y, keymap.y),
        (GamepadButtonInputId::DpadUp, keymap.dpad_up),
        (GamepadButtonInputId::DpadDown, keymap.dpad_down),
        (GamepadButtonInputId::DpadLeft, keymap.dpad_left),
        (GamepadButtonInputId::DpadRight, keymap.dpad_right),
        (GamepadButtonInputId::LeftShoulder, keymap.l),
        (GamepadButtonInputId::RightShoulder, keymap.r),
        (GamepadButtonInputId::LeftTrigger, keymap.zl),
        (GamepadButtonInputId::RightTrigger, keymap.zr),
        (GamepadButtonInputId::Plus, keymap.plus),
        (GamepadButtonInputId::Minus, keymap.minus),
        (GamepadButtonInputId::LeftStick, keymap.left_stick_btn),
        (GamepadButtonInputId::RightStick, keymap.right_stick_btn),
    ];
    for (btn, key) in pairs {
        if kb.is_pressed(key) {
            snap.set_pressed(btn, true);
        }
    }
    let lx = f32::from(
        i8::from(kb.is_pressed(keymap.left_stick_right))
            - i8::from(kb.is_pressed(keymap.left_stick_left)),
    );
    let ly = f32::from(
        i8::from(kb.is_pressed(keymap.left_stick_up))
            - i8::from(kb.is_pressed(keymap.left_stick_down)),
    );
    let rx = f32::from(
        i8::from(kb.is_pressed(keymap.right_stick_right))
            - i8::from(kb.is_pressed(keymap.right_stick_left)),
    );
    let ry = f32::from(
        i8::from(kb.is_pressed(keymap.right_stick_up))
            - i8::from(kb.is_pressed(keymap.right_stick_down)),
    );
    snap.set_stick(StickInputId::Left, lx, ly);
    snap.set_stick(StickInputId::Right, rx, ry);
    snap
}

/// Merge a live [`Gamepad`](ryujinx_input::Gamepad) into a [`GamepadStateSnapshot`].
fn read_live_gamepad(pad: &dyn ryujinx_input::Gamepad) -> GamepadStateSnapshot {
    let mut snap = GamepadStateSnapshot::default();
    for &btn in &GamepadButtonInputId::ALL {
        if pad.is_pressed(btn) {
            snap.set_pressed(btn, true);
        }
    }
    let (lx, ly) = pad.stick(StickInputId::Left);
    let (rx, ry) = pad.stick(StickInputId::Right);
    snap.set_stick(StickInputId::Left, lx, ly);
    snap.set_stick(StickInputId::Right, rx, ry);
    snap
}

/// Converts an internal npad slot index (`0..=8`) back to its wire `NpadIdType`.
const fn index_to_npad_id(index: usize) -> u32 {
    match index {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 5,
        6 => 6,
        7 => 7,
        8 => 32,
        _ => 16,
    }
}

/// Per-controller `SixAxis` orientation integrator converting host/DSU gyro (`deg/s`)
/// and accelerometer (`G`) samples into Switch HID units (`rev/s`, integrated
/// `angle` in revolutions, and orthonormal 3×3 `direction` matrix).
#[derive(Debug, Clone, Copy)]
struct SixAxisIntegrator {
    angle: [f32; 3],
    /// Unit quaternion `(w, x, y, z)` representing controller orientation.
    quat: [f32; 4],
    last_tick: Option<std::time::Instant>,
}

impl Default for SixAxisIntegrator {
    fn default() -> Self {
        Self {
            angle: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            last_tick: None,
        }
    }
}

impl SixAxisIntegrator {
    fn integrate(
        &mut self,
        accel: [f32; 3],
        gyro_deg_per_sec: [f32; 3],
        sensitivity: f32,
    ) -> MotionInput {
        let now = std::time::Instant::now();
        let dt = self.last_tick.map_or(1.0 / 60.0, |prev| {
            now.saturating_duration_since(prev)
                .as_secs_f32()
                .clamp(0.001, 0.1)
        });
        self.last_tick = Some(now);

        // Switch HID `SixAxisSensorState.angular_velocity` is in revolutions/sec (`deg/s / 360.0`).
        let scale = sensitivity / 360.0;
        let angular_velocity = [
            gyro_deg_per_sec[0] * scale,
            gyro_deg_per_sec[1] * scale,
            gyro_deg_per_sec[2] * scale,
        ];
        for i in 0..3 {
            self.angle[i] = angular_velocity[i].mul_add(dt, self.angle[i]);
        }

        // Convert rev/s -> rad/s and integrate orientation quaternion with optional
        // complementary accelerometer gravity correction toward Switch rest `(0, 0, -1)`.
        let mut omega = [
            angular_velocity[0] * std::f32::consts::TAU,
            angular_velocity[1] * std::f32::consts::TAU,
            angular_velocity[2] * std::f32::consts::TAU,
        ];
        let accel_norm = accel[0]
            .mul_add(accel[0], accel[1].mul_add(accel[1], accel[2] * accel[2]))
            .sqrt();
        if (0.5..=1.5).contains(&accel_norm) {
            let ax = accel[0] / accel_norm;
            let ay = accel[1] / accel_norm;
            let az = accel[2] / accel_norm;
            let [qw, qx, qy, qz] = self.quat;
            // Rotate world rest gravity `(0, 0, -1)` into sensor frame via q^-1.
            let gx = -2.0 * qx.mul_add(qz, -(qw * qy));
            let gy = -2.0 * qy.mul_add(qz, qw * qx);
            let gz = 2.0f32.mul_add(qx.mul_add(qx, qy * qy), -1.0);
            // Cross product `measured x expected` corrects pitch/roll gyro drift.
            let kp = 0.05;
            omega[0] = ay.mul_add(gz, -(az * gy)).mul_add(kp, omega[0]);
            omega[1] = az.mul_add(gx, -(ax * gz)).mul_add(kp, omega[1]);
            omega[2] = ax.mul_add(gy, -(ay * gx)).mul_add(kp, omega[2]);
        }

        let [qw, qx, qy, qz] = self.quat;
        let half_dt = 0.5 * dt;
        let dw = qz.mul_add(-omega[2], qy.mul_add(-omega[1], -qx * omega[0])) * half_dt;
        let dx = qz.mul_add(-omega[1], qy.mul_add(omega[2], qw * omega[0])) * half_dt;
        let dy = qz.mul_add(omega[0], qx.mul_add(-omega[2], qw * omega[1])) * half_dt;
        let dz = qy.mul_add(-omega[0], qx.mul_add(omega[1], qw * omega[2])) * half_dt;
        let nw = qw + dw;
        let nx = qx + dx;
        let ny = qy + dy;
        let nz = qz + dz;
        let qnorm = nw
            .mul_add(nw, nx.mul_add(nx, ny.mul_add(ny, nz * nz)))
            .sqrt();
        if qnorm > 1e-6 && qnorm.is_finite() {
            self.quat = [nw / qnorm, nx / qnorm, ny / qnorm, nz / qnorm];
        } else {
            self.quat = [1.0, 0.0, 0.0, 0.0];
        }

        let [w, x, y, z] = self.quat;
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;
        let direction = [
            2.0f32.mul_add(-(yy + zz), 1.0),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            2.0f32.mul_add(-(xx + zz), 1.0),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            2.0f32.mul_add(-(xx + yy), 1.0),
        ];

        MotionInput {
            acceleration: accel,
            angular_velocity,
            angle: self.angle,
            direction,
        }
    }
}

/// Boolean IPC configuration flags owned by `IHidServer`.
#[derive(Debug, Clone, Copy)]
struct HidFlags {
    /// C# `_unintendedHomeButtonInputProtectionEnabled`.
    unintended_home_button_protection: bool,
    /// C# `_vibrationPermitted` (initialized to `true` in C#).
    vibration_permitted: bool,
    /// C# `_isUsbFullKeyControllerEnabled`.
    usb_full_key_controller_enabled: bool,
}

impl Default for HidFlags {
    fn default() -> Self {
        Self {
            unintended_home_button_protection: false,
            vibration_permitted: true,
            usb_full_key_controller_enabled: false,
        }
    }
}

/// The shared HID state: the npad configuration plus the shared-memory block the
/// guest reads. The emulator updates `shared_memory`; the service reads/writes
/// the configuration.
pub struct HidState {
    /// The npad shared memory the guest maps and reads input from.
    pub shared_memory: HidSharedMemory,
    /// The controller connection model (C# `NpadDevices`): configured types,
    /// the game's support masks, and the per-player style-set events.
    pub npads: NpadDevices,
    /// Optional host gamepad driver (`GilrsGamepadDriver`, SDL3, or mock).
    pub gamepad_driver: Option<Arc<dyn GamepadDriver>>,
    /// Optional Cemuhook / DSU UDP motion client feeding 6-axis gyro/accel.
    pub dsu_client: Option<Arc<ryujinx_input::DsuMotionClient>>,
    /// Remote DSU controller slot index (`0..=3`) mapped to Player 1 / Handheld.
    pub dsu_slot: u8,
    /// Analog stick radial inner deadzone (`0.0..=0.5`, default `0.15`).
    pub stick_deadzone: f32,
    /// Gyroscope angular velocity multiplier (`0.1..=4.0`, default `1.0`).
    pub gyro_sensitivity: f32,
    /// Host controller rumble strength multiplier (`0.0..=1.0`, default `1.0`).
    pub rumble_strength: f32,
    /// Whether cursor-captured Mouse-to-Stick Panning (`F7`) is active, mapping
    /// raw mouse movement onto Player 1's right analog stick for camera control.
    pub mouse_panning_enabled: bool,
    /// Sensitivity multiplier for Mouse-to-Stick Panning (`0.1..=4.0`, default `1.0`).
    pub mouse_panning_sensitivity: f32,
    /// Smoothed right-stick deflection synthesized from relative mouse motion.
    mouse_panning_stick: (f32, f32),
    /// Optional scripted gamepad state injected by automated test harnesses
    /// (merged into Player 1 / Handheld alongside keyboard/host gamepad input).
    pub scripted_gamepad: Option<GamepadStateSnapshot>,
    /// Optional per-player scripted gamepad states (`0..MAX_CONTROLLERS`) for
    /// multi-player automated test scripts (e.g. Player 2 `p2:btn:A`).
    pub scripted_gamepads: [Option<GamepadStateSnapshot>; MAX_CONTROLLERS],
    /// Live host keyboard state (written by windowing frontend / tests).
    pub keyboard: KeyboardStateSnapshot,
    /// Live host mouse state (written by windowing frontend / tests).
    pub mouse: MouseStateSnapshot,
    /// Live active touch-screen contacts (written by windowing frontend / tests).
    pub touches: Vec<TouchPoint>,
    /// Optional per-player live six-axis motion overrides.
    pub motion: [Option<MotionInput>; MAX_CONTROLLERS],
    /// Most recent effective six-axis motion published per player (manual, DSU, or host IMU).
    last_motion: [Option<MotionInput>; MAX_CONTROLLERS],
    /// Per-player `SixAxis` orientation & angle integrators for live host/DSU motion.
    motion_integrators: [SixAxisIntegrator; MAX_CONTROLLERS],
    /// Pending Switch 2 Joy-Con 2 Optical Mouse raw relative `(dx, dy)` delta.
    pending_mouse_delta: (f32, f32),
    /// Timestamp of the last mouse-panning stick decay step for cadence-independent decay.
    last_pan_decay_at: Option<std::time::Instant>,
    /// Wire `NpadIdType` (`0..=7`, `32` Handheld, or `16` Unknown) of the most recently active controller.
    last_active_npad: u32,
    /// Whether host keyboard keys also drive Player 1's Pro Controller.
    pub keyboard_as_player1: bool,
    /// Configurable keyboard-to-Pro-Controller keymap for Player 1.
    pub keymap: KeyboardProKeymap,
    /// Most recent combined vibration value sent per player slot.
    pub vibration_values: [VibrationValue; MAX_CONTROLLERS],
    /// Independent Left (`[0]`) and Right (`[1]`) LRA actuator vibration values per player.
    vibration_actuators: [[VibrationValue; 2]; MAX_CONTROLLERS],
    /// When each of `vibration_actuators` stops unless the game refreshes it;
    /// `None` while it is still.
    vibration_expires_at: [[Option<std::time::Instant>; 2]; MAX_CONTROLLERS],
    /// Total vibration commands applied (telemetry for automated control tests).
    pub rumble_events_count: u64,
    npad_joy_hold_type: u64,
    /// The npad handheld-activation mode (`NpadHandheldActivationMode`: 0=Dual,
    /// 1=Single, 2=None). C# `IHidServer` defaults it to `Dual`.
    npad_handheld_activation_mode: u64,
    /// Boolean IPC settings (`vibration_permitted`, USB full-key, home button protection).
    flags: HidFlags,
    /// The six-axis (motion) sensor configuration (see [`SixAxisState`]).
    six_axis: SixAxisState,
    /// C# `_sevenSixAxisSensorFusionStrength` (a `float`): set by (308), read by (309).
    seven_six_axis_sensor_fusion_strength: f32,
    /// C# `_npadCommunicationMode`: `SetNpadCommunicationMode`(1000) writes it,
    /// `GetNpadCommunicationMode`(1001) reads it. Default `0`.
    npad_communication_mode: u64,
}

impl std::fmt::Debug for HidState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HidState")
            .field("npads", &self.npads)
            .field("has_gamepad_driver", &self.gamepad_driver.is_some())
            .field("keyboard_as_player1", &self.keyboard_as_player1)
            .field("touches", &self.touches.len())
            .finish_non_exhaustive()
    }
}

impl Default for HidState {
    fn default() -> Self {
        Self::new()
    }
}

impl HidState {
    /// Creates the default HID state (disconnected npads until the frontend
    /// configures controllers and an update tick connects them).
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared_memory: HidSharedMemory::new(),
            npads: NpadDevices::new(),
            gamepad_driver: None,
            dsu_client: None,
            dsu_slot: 0,
            stick_deadzone: 0.15,
            gyro_sensitivity: 1.0,
            rumble_strength: 1.0,
            mouse_panning_enabled: false,
            mouse_panning_sensitivity: 1.0,
            mouse_panning_stick: (0.0, 0.0),
            scripted_gamepad: None,
            scripted_gamepads: [None; MAX_CONTROLLERS],
            keyboard: KeyboardStateSnapshot::default(),
            mouse: MouseStateSnapshot::default(),
            touches: Vec::new(),
            motion: [None; MAX_CONTROLLERS],
            last_motion: [None; MAX_CONTROLLERS],
            motion_integrators: [SixAxisIntegrator::default(); MAX_CONTROLLERS],
            pending_mouse_delta: (0.0, 0.0),
            last_pan_decay_at: None,
            last_active_npad: 16, // NpadIdType::Unknown until a pad activates/reports input
            keyboard_as_player1: true,
            keymap: KeyboardProKeymap::default(),
            vibration_values: [VibrationValue::default(); MAX_CONTROLLERS],
            vibration_actuators: [[VibrationValue::default(); 2]; MAX_CONTROLLERS],
            vibration_expires_at: [[None; 2]; MAX_CONTROLLERS],
            rumble_events_count: 0,
            npad_joy_hold_type: 0,
            npad_handheld_activation_mode: 0, // Dual
            flags: HidFlags::default(),
            six_axis: SixAxisState::default(),
            seven_six_axis_sensor_fusion_strength: 0.0,
            npad_communication_mode: 0,
        }
    }

    /// Attach a host [`GamepadDriver`] (such as `GilrsGamepadDriver`).
    pub fn set_gamepad_driver(&mut self, driver: Arc<dyn GamepadDriver>) {
        self.gamepad_driver = Some(driver);
    }

    /// Updates Docked vs Handheld mode and configures Handheld slot 8 (`0x20`)
    /// when undocked (and disconnects it via `npads.docked = true` when docked).
    pub const fn set_docked(&mut self, docked: bool) {
        self.npads.docked = docked;
        if docked {
            if !self.npads.is_configured(0) {
                self.npads
                    .configure(0, crate::services::hid::controller_type::PRO_CONTROLLER);
            }
        } else {
            self.npads
                .configure(8, crate::services::hid::controller_type::HANDHELD);
        }
    }

    /// Accumulates raw relative Switch 2 Joy-Con 2 Optical Mouse motion `(dx, dy)`
    /// so border-clamped cursor coordinates still report continuous turning deltas.
    pub fn apply_mouse_optical_delta(&mut self, dx: f32, dy: f32) {
        if dx.is_finite() {
            self.pending_mouse_delta.0 = (self.pending_mouse_delta.0 + dx).clamp(-4096.0, 4096.0);
        }
        if dy.is_finite() {
            self.pending_mouse_delta.1 = (self.pending_mouse_delta.1 + dy).clamp(-4096.0, 4096.0);
        }
    }

    /// Returns the combined Player 1 + Handheld Switch button bitmask from the
    /// latest HID shared-memory snapshot (used by the Atmosphère Cheat VM
    /// keypad conditional opcode `0x8`). Reads `system_ext` so Pro, Handheld,
    /// Dual Joy-Con, Single Joy-Con L/R, GC, and Palma are all covered.
    #[must_use]
    pub fn player1_buttons_mask(&self) -> u64 {
        let p1 = self.shared_memory.npads.first().map_or(0, |n| {
            (n.system_ext.latest().buttons | n.full_key.latest().buttons).bits()
        });
        let hh = self.shared_memory.npads.get(8).map_or(0, |n| {
            (n.system_ext.latest().buttons
                | n.handheld.latest().buttons
                | n.full_key.latest().buttons)
                .bits()
        });
        p1 | hh
    }

    /// Look up the connected host gamepad mapped to `player` (`0..MAX_CONTROLLERS`).
    fn player_gamepad(&self, player: usize) -> Option<Arc<dyn ryujinx_input::Gamepad>> {
        let driver = self.gamepad_driver.as_ref()?;
        let ids = driver.gamepad_ids();
        let id = ids.get(host_pad_index(player))?;
        driver.gamepad(id)
    }

    /// Feeds a relative host mouse motion delta `(dx, dy)` into the virtual
    /// right analog stick when [`mouse_panning_enabled`](Self::mouse_panning_enabled)
    /// is active (`F7`). Non-finite deltas are ignored.
    pub fn apply_mouse_panning_delta(&mut self, dx: f32, dy: f32) {
        if !self.mouse_panning_enabled || !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let scale = self.mouse_panning_sensitivity.clamp(0.1, 4.0) * 0.018;
        self.mouse_panning_stick.0 = dx
            .mul_add(scale, self.mouse_panning_stick.0)
            .clamp(-1.0, 1.0);
        // Host mouse Y is positive-down; Switch right stick Y is positive-up.
        self.mouse_panning_stick.1 = dy
            .mul_add(-scale, self.mouse_panning_stick.1)
            .clamp(-1.0, 1.0);
    }

    /// Resets any residual Mouse-to-Stick deflection (e.g. when releasing cursor grab).
    pub const fn reset_mouse_panning(&mut self) {
        self.mouse_panning_stick = (0.0, 0.0);
    }

    /// Feeds a sanitized, clamped host mouse wheel scroll delta into the Switch
    /// HID mouse snapshot (consumed on the next [`tick_input`](Self::tick_input)).
    pub fn apply_mouse_wheel_delta(&mut self, dx: f32, dy: f32) {
        const MAX_SCROLL_STEP: f32 = 12.0;
        let sx = if dx.is_finite() {
            dx.clamp(-MAX_SCROLL_STEP, MAX_SCROLL_STEP)
        } else {
            0.0
        };
        let sy = if dy.is_finite() {
            dy.clamp(-MAX_SCROLL_STEP, MAX_SCROLL_STEP)
        } else {
            0.0
        };
        self.mouse.scroll.0 = (self.mouse.scroll.0 + sx).clamp(-MAX_SCROLL_STEP, MAX_SCROLL_STEP);
        self.mouse.scroll.1 = (self.mouse.scroll.1 + sy).clamp(-MAX_SCROLL_STEP, MAX_SCROLL_STEP);
    }

    /// Apply a guest vibration value to `player` actuator `position` (`0` = Left,
    /// `1` = Right) and forward combined L/R rumble to any mapped host gamepad
    /// when vibration is permitted.
    fn apply_vibration_pos(&mut self, player: usize, position: usize, value: VibrationValue) {
        self.apply_vibration_at(player, position, value, std::time::Instant::now());
    }

    /// [`apply_vibration_pos`](Self::apply_vibration_pos) as of `now`.
    fn apply_vibration_at(
        &mut self,
        player: usize,
        position: usize,
        value: VibrationValue,
        now: std::time::Instant,
    ) {
        if player >= MAX_CONTROLLERS {
            return;
        }
        let pos = position.min(1);
        self.vibration_actuators[player][pos] = value;
        // Each side has its own timer: refreshing one must not keep the other going.
        let vibrates = value.amplitude_low > 0.0 || value.amplitude_high > 0.0;
        self.vibration_expires_at[player][pos] = vibrates.then(|| now + VIBRATION_TIMEOUT);
        self.rumble_events_count = self.rumble_events_count.saturating_add(1);
        for other in 0..MAX_CONTROLLERS {
            if host_pad_index(other) == host_pad_index(player) {
                self.drop_expired_vibration(other, now);
            }
        }
        self.combine_vibration(player);
        self.forward_vibration(player, now);
    }

    /// Updates `player`'s combined vibration value from both actuators.
    fn combine_vibration(&mut self, player: usize) {
        let [left, right] = self.vibration_actuators[player];
        self.vibration_values[player] = VibrationValue {
            amplitude_low: left.amplitude_low.max(right.amplitude_low),
            frequency_low: if left.amplitude_low >= right.amplitude_low {
                left.frequency_low
            } else {
                right.frequency_low
            },
            amplitude_high: left.amplitude_high.max(right.amplitude_high),
            frequency_high: if left.amplitude_high >= right.amplitude_high {
                left.frequency_high
            } else {
                right.frequency_high
            },
        };
    }

    /// Sends what `player`'s host gamepad should be doing to it. Player 1 and
    /// Handheld share one, so neither may silence the other.
    fn forward_vibration(&self, player: usize, now: std::time::Instant) {
        let Some(pad) = self.player_gamepad(player) else {
            return;
        };
        let strength = if !self.flags.vibration_permitted {
            0.0
        } else if self.rumble_strength.is_finite() {
            self.rumble_strength.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let (mut low, mut high) = (0.0f32, 0.0f32);
        let mut remaining = std::time::Duration::ZERO;
        for other in 0..MAX_CONTROLLERS {
            if host_pad_index(other) != host_pad_index(player) {
                continue;
            }
            low = low.max(self.vibration_values[other].amplitude_low);
            high = high.max(self.vibration_values[other].amplitude_high);
            for expires_at in self.vibration_expires_at[other].iter().flatten() {
                remaining = remaining.max(expires_at.saturating_duration_since(now));
            }
        }
        let low = low.clamp(0.0, 1.0) * strength;
        let high = high.clamp(0.0, 1.0) * strength;
        if low > 0.0 || high > 0.0 {
            // The host stops by itself, even if the game is paused and nothing
            // ticks anymore.
            let duration_ms = remaining.as_micros().div_ceil(1000);
            pad.rumble(low, high, u32::try_from(duration_ms).unwrap_or(u32::MAX));
        } else {
            pad.rumble(0.0, 0.0, 0);
        }
    }

    /// Silences `player`'s actuators whose timer ran out, without telling the
    /// host gamepad. Returns whether there were any.
    fn drop_expired_vibration(&mut self, player: usize, now: std::time::Instant) -> bool {
        let mut any = false;
        for pos in 0..2 {
            if self.vibration_expires_at[player][pos].is_some_and(|at| at <= now) {
                self.vibration_expires_at[player][pos] = None;
                self.vibration_actuators[player][pos] = VibrationValue::default();
                any = true;
            }
        }
        if any {
            self.combine_vibration(player);
        }
        any
    }

    /// Stops every actuator the game stopped refreshing.
    fn expire_vibration(&mut self, now: std::time::Instant) {
        for player in 0..MAX_CONTROLLERS {
            if self.drop_expired_vibration(player, now) {
                self.forward_vibration(player, now);
            }
        }
    }

    /// Forgets what `player`'s actuators were doing, without telling the host
    /// gamepad. Returns whether any of them vibrated.
    fn clear_vibration(&mut self, player: usize) -> bool {
        let vibrated = self.vibration_expires_at[player] != [None; 2];
        self.vibration_values[player] = VibrationValue::default();
        self.vibration_actuators[player] = [VibrationValue::default(); 2];
        self.vibration_expires_at[player] = [None; 2];
        vibrated
    }

    /// Stops all active host gamepad vibration motors (e.g. `PermitVibration(false)`).
    fn stop_all_vibration(&mut self) {
        for player in 0..MAX_CONTROLLERS {
            self.clear_vibration(player);
            if let Some(pad) = self.player_gamepad(player) {
                pad.rumble(0.0, 0.0, 0);
            }
        }
    }

    /// Runs `update` on the npads, then stops the vibration of every player whose
    /// controller it connected, disconnected or changed the style of.
    fn update_npads(&mut self, update: impl FnOnce(&NpadDevices, &mut HidSharedMemory)) {
        let styles: [_; MAX_CONTROLLERS] =
            std::array::from_fn(|player| self.shared_memory.npads[player].style_set);
        update(&self.npads, &mut self.shared_memory);
        for (player, style) in styles.into_iter().enumerate() {
            if self.shared_memory.npads[player].style_set != style && self.clear_vibration(player) {
                self.forward_vibration(player, std::time::Instant::now());
            }
        }
    }

    /// One host input tick (C# `AppHost.UpdateFrame`): read live host gamepads,
    /// keyboard, mouse, touch, and six-axis motion into the HID shared memory.
    ///
    /// Adds one sample to every ring, each standing for 5 ms. Only the 200 Hz service
    /// tick may call this while a session runs, or games integrate motion too often.
    #[allow(clippy::too_many_lines)]
    pub fn tick_input(&mut self) {
        let mut inputs: Vec<(usize, GamepadInput)> = Vec::new();
        let mut motions: Vec<(usize, MotionInput)> = Vec::new();

        for player in 0..MAX_CONTROLLERS {
            if !self.npads.is_configured(player) {
                if player == 8 && !self.npads.docked {
                    self.npads
                        .configure(8, crate::services::hid::controller_type::HANDHELD);
                } else if self
                    .scripted_gamepads
                    .get(player)
                    .is_some_and(Option::is_some)
                    || (player < 8 && self.player_gamepad(player).is_some())
                {
                    self.npads.configure(
                        player,
                        crate::services::hid::controller_type::PRO_CONTROLLER,
                    );
                } else {
                    continue;
                }
            }
            let mut snap =
                self.player_gamepad(player)
                    .map_or_else(GamepadStateSnapshot::default, |pad| {
                        let mut s = read_live_gamepad(pad.as_ref());
                        let dz = self.stick_deadzone.clamp(0.0, 0.5);
                        let (lx, ly) = apply_radial_deadzone(s.stick(StickInputId::Left), dz);
                        let (rx, ry) = apply_radial_deadzone(s.stick(StickInputId::Right), dz);
                        s.set_stick(StickInputId::Left, lx, ly);
                        s.set_stick(StickInputId::Right, rx, ry);
                        let accel = sanitize_vec3(pad.motion(MotionInputId::Accelerometer), 16.0);
                        let gyro = sanitize_vec3(pad.motion(MotionInputId::Gyroscope), 2000.0);
                        let sens = self.gyro_sensitivity.clamp(0.1, 4.0);
                        if accel.iter().any(|&v| v != 0.0) || gyro.iter().any(|&v| v != 0.0) {
                            let sample =
                                self.motion_integrators[player].integrate(accel, gyro, sens);
                            motions.push((player, sample));
                        }
                        s
                    });

            // Feed live Cemuhook / DSU UDP 6-axis motion to Player 1 / Handheld.
            if player == 0 || player == 8 {
                if let Some(ref dsu) = self.dsu_client {
                    if let Some(sample) = dsu.latest_sample(self.dsu_slot) {
                        let sens = self.gyro_sensitivity.clamp(0.1, 4.0);
                        let accel = sanitize_vec3(sample.acceleration, 16.0);
                        let gyro = sanitize_vec3(sample.angular_velocity, 2000.0);
                        motions.retain(|&(p, _)| p != player);
                        let integrated =
                            self.motion_integrators[player].integrate(accel, gyro, sens);
                        motions.push((player, integrated));
                    }
                }
            }

            if (player == 0 || player == 8) && self.keyboard_as_player1 {
                let kb_snap = keyboard_to_gamepad_snapshot(&self.keyboard, &self.keymap);
                for &btn in &GamepadButtonInputId::ALL {
                    if kb_snap.is_pressed(btn) {
                        snap.set_pressed(btn, true);
                    }
                }
                let (klx, kly) = kb_snap.stick(StickInputId::Left);
                let (glx, gly) = snap.stick(StickInputId::Left);
                if klx != 0.0 || kly != 0.0 {
                    snap.set_stick(StickInputId::Left, klx, kly);
                } else {
                    snap.set_stick(StickInputId::Left, glx, gly);
                }
                let (krx, kry) = kb_snap.stick(StickInputId::Right);
                let (grx, gry) = snap.stick(StickInputId::Right);
                if krx != 0.0 || kry != 0.0 {
                    snap.set_stick(StickInputId::Right, krx, kry);
                } else {
                    snap.set_stick(StickInputId::Right, grx, gry);
                }
            }

            if (player == 0 || player == 8) && self.mouse_panning_enabled {
                let (px, py) = self.mouse_panning_stick;
                if px.abs() > 1e-4 || py.abs() > 1e-4 {
                    let (rx, ry) = snap.stick(StickInputId::Right);
                    snap.set_stick(
                        StickInputId::Right,
                        (rx + px).clamp(-1.0, 1.0),
                        (ry + py).clamp(-1.0, 1.0),
                    );
                }
            }

            if player == 0 || player == 8 {
                if let Some(ref scripted) = self.scripted_gamepad {
                    for &btn in &GamepadButtonInputId::ALL {
                        if scripted.is_pressed(btn) {
                            snap.set_pressed(btn, true);
                        }
                    }
                    let (slx, sly) = scripted.stick(StickInputId::Left);
                    if slx != 0.0 || sly != 0.0 {
                        snap.set_stick(StickInputId::Left, slx, sly);
                    }
                    let (srx, sry) = scripted.stick(StickInputId::Right);
                    if srx != 0.0 || sry != 0.0 {
                        snap.set_stick(StickInputId::Right, srx, sry);
                    }
                }
            }
            if let Some(Some(scripted)) = self.scripted_gamepads.get(player) {
                for &btn in &GamepadButtonInputId::ALL {
                    if scripted.is_pressed(btn) {
                        snap.set_pressed(btn, true);
                    }
                }
                let (slx, sly) = scripted.stick(StickInputId::Left);
                if slx != 0.0 || sly != 0.0 {
                    snap.set_stick(StickInputId::Left, slx, sly);
                }
                let (srx, sry) = scripted.stick(StickInputId::Right);
                if srx != 0.0 || sry != 0.0 {
                    snap.set_stick(StickInputId::Right, srx, sry);
                }
            }

            if let Some(m) = self.motion[player] {
                motions.retain(|&(p, _)| p != player);
                motions.push((player, m));
            }
            let mapped = map_snapshot(&snap);
            if !mapped.buttons.is_empty()
                || mapped.l_stick.dx.abs() > 8000
                || mapped.l_stick.dy.abs() > 8000
                || mapped.r_stick.dx.abs() > 8000
                || mapped.r_stick.dy.abs() > 8000
            {
                self.last_active_npad = index_to_npad_id(player);
            }
            inputs.push((player, mapped));
        }

        self.last_motion = [None; MAX_CONTROLLERS];
        for &(p, m) in &motions {
            if p < MAX_CONTROLLERS {
                self.last_motion[p] = Some(m);
            }
        }
        self.update_npads(|npads, shared| npads.update_with_motion(shared, &inputs, &motions));
        self.expire_vibration(std::time::Instant::now());
        if self.touches.is_empty() {
            self.shared_memory.update_empty_touch();
        } else {
            self.shared_memory.update_touch(&self.touches);
            // Advance per-finger touch attributes after publishing one sample:
            // `End` (bit 1) fingers are removed; `Start` (bit 0) fingers transition to `Held` (0).
            self.touches.retain_mut(|pt| {
                if (pt.attributes & 2) != 0 {
                    false
                } else {
                    pt.attributes &= !1;
                    true
                }
            });
        }
        self.shared_memory.update_keyboard(&self.keyboard);
        let raw_opt_delta =
            if self.pending_mouse_delta.0.abs() >= 0.5 || self.pending_mouse_delta.1.abs() >= 0.5 {
                #[allow(clippy::cast_possible_truncation)]
                let dx = self.pending_mouse_delta.0.trunc() as i32;
                #[allow(clippy::cast_possible_truncation)]
                let dy = self.pending_mouse_delta.1.trunc() as i32;
                #[allow(clippy::cast_precision_loss)]
                {
                    self.pending_mouse_delta.0 -= dx as f32;
                    self.pending_mouse_delta.1 -= dy as f32;
                }
                Some((dx, dy))
            } else {
                None
            };
        self.shared_memory
            .update_mouse_with_delta(&self.mouse, raw_opt_delta);
        // Mouse wheel delta is a per-sample impulse on Switch HID; clear after
        // publishing so a single wheel notch does not keep scrolling forever.
        self.mouse.scroll = (0.0, 0.0);
        // Smoothly decay mouse-panning right-stick velocity using wall-clock dt
        // so 60 Hz and 200 Hz tick cadences produce identical camera velocity.
        let now = std::time::Instant::now();
        let decay_dt = self
            .last_pan_decay_at
            .replace(now)
            .map_or(1.0 / 60.0, |prev| {
                now.saturating_duration_since(prev)
                    .as_secs_f32()
                    .clamp(0.0005, 0.05)
            });
        if self.mouse_panning_enabled {
            let decay = 0.35f32.powf(decay_dt * 60.0);
            self.mouse_panning_stick.0 *= decay;
            self.mouse_panning_stick.1 *= decay;
            if self.mouse_panning_stick.0.abs() < 0.005 {
                self.mouse_panning_stick.0 = 0.0;
            }
            if self.mouse_panning_stick.1.abs() < 0.005 {
                self.mouse_panning_stick.1 = 0.0;
            }
        }
        self.shared_memory.update_debug_pad();
    }
}

/// How long an actuator keeps vibrating after the game last refreshed it.
const VIBRATION_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(50);

/// Index of the host gamepad that drives `player`; Handheld shares Player 1's.
const fn host_pad_index(player: usize) -> usize {
    if player == 8 { 0 } else { player }
}

/// Replaces non-finite sensor readings (`NaN`/`Inf`) with `0.0` and clamps
/// every axis to `[-max_abs, max_abs]` (`SixAxis` safety guard).
fn sanitize_vec3(v: [f32; 3], max_abs: f32) -> [f32; 3] {
    [
        if v[0].is_finite() {
            v[0].clamp(-max_abs, max_abs)
        } else {
            0.0
        },
        if v[1].is_finite() {
            v[1].clamp(-max_abs, max_abs)
        } else {
            0.0
        },
        if v[2].is_finite() {
            v[2].clamp(-max_abs, max_abs)
        } else {
            0.0
        },
    ]
}

/// Applies a smooth radial inner deadzone `[0.0, 0.5]` to a normalized stick vector.
fn apply_radial_deadzone((x, y): (f32, f32), deadzone: f32) -> (f32, f32) {
    if deadzone <= 0.0 {
        return (x, y);
    }
    let mag = x.hypot(y);
    if mag <= deadzone {
        return (0.0, 0.0);
    }
    let rescaled = ((mag - deadzone) / (1.0 - deadzone)).clamp(0.0, 1.0);
    let factor = rescaled / mag;
    ((x * factor).clamp(-1.0, 1.0), (y * factor).clamp(-1.0, 1.0))
}

/// The `hid` service (`IHidServer`).
pub struct HidServer {
    state: Arc<Mutex<HidState>>,
    pending: Vec<Box<dyn IpcService>>,
    /// C# `_palmaOperationCompleteEvent`: `AcquirePalmaOperationCompleteEvent`(502)
    /// hands out a copy; the Palma operation commands signal it when they "complete".
    palma_operation_complete_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl HidServer {
    /// Creates the service over the shared HID state.
    #[must_use]
    pub fn new(state: Arc<Mutex<HidState>>) -> Self {
        Self {
            state,
            pending: Vec::new(),
            palma_operation_complete_event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }

    /// `ActivateNpad`(103) / `ActivateNpadWithRevision`(109) — C#
    /// `ActiveNpadImpl`: mark the npads active, then run
    /// [`SHARED_MEM_ENTRY_COUNT`] priming update passes (each runs `Remap`, so
    /// configured controllers connect synchronously here, signalling their
    /// style-set events, and the sample rings pre-fill).
    fn activate_npad(&self) -> ServiceReply {
        let mut state = self.state.lock();
        state.npads.active = true;
        for _ in 0..SHARED_MEM_ENTRY_COUNT {
            state.update_npads(NpadDevices::update_all_players_empty);
        }
        drop(state);
        ServiceReply::ok(vec![])
    }

    /// `SetSupportedNpadIdType`(102): the id array arrives in the request's
    /// pointer buffer; each id maps to an npad index via C#
    /// `HidUtils.GetIndexFromNpadIdType`. Clears then rebuilds the
    /// supported-player set (the connect/disconnect follows on the next
    /// update's `Remap`).
    fn set_supported_npad_id_type(&self, ctx: &ServiceContext) -> ServiceReply {
        let ids = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
        let mut state = self.state.lock();
        state.npads.clear_supported_players();
        for chunk in ids.chunks_exact(4) {
            let id = u32::from_le_bytes(chunk.try_into().unwrap_or([0; 4]));
            state.npads.set_supported_player(npad_id_to_index(id));
        }
        drop(state);
        ServiceReply::ok(vec![])
    }

    /// The joy-assignment-mode writers (122/123/124/133): npadId @ 0 selects
    /// the npad whose shared-memory `JoyAssignmentMode` is set.
    fn set_joy_assignment(&self, ctx: &ServiceContext, mode: u32) -> ServiceReply {
        let index = npad_id_to_index(read_u32(ctx.input, 0));
        if let Some(npad) = self.state.lock().shared_memory.npads.get_mut(index) {
            npad.joy_assignment_mode = mode;
        }
        ServiceReply::ok(vec![])
    }
}

/// The player-indicator LED pattern for an `NpadIdType` (C#
/// `IHidServer.GetPlayerLedPattern`). `Player1..=Player8` are `0`-based; any
/// other id (Handheld/Unknown) has no pattern.
const fn player_led_pattern(npad_id: u32) -> u64 {
    match npad_id {
        0 => 0b0001,
        1 => 0b0011,
        2 => 0b0111,
        3 => 0b1111,
        4 => 0b1001,
        5 => 0b0101,
        6 => 0b1101,
        7 => 0b0110,
        _ => 0,
    }
}

/// `ResultCode.InvalidNpadIdType` (Hid module 202, description 123): the `PlayerId`
/// in a `VibrationDeviceHandle` is not a valid `NpadIdType`.
const INVALID_NPAD_ID_TYPE: u32 = crate::services::result(202, 123);
/// `ResultCode.InvalidDeviceIndex` (Hid module 202, description 124): the
/// `VibrationDeviceHandle` position is greater than 1.
const INVALID_DEVICE_INDEX: u32 = crate::services::result(202, 124);

/// Converts a six-axis fusion / accelerometer parameter the way C# `IHidServer` does.
///
/// C# reads the value with `ReadInt32()` and assigns the result into a `float`
/// field — an `int`->`float` *numeric* conversion (not a bit reinterpret). These
/// parameters are log-only and never applied to sensor output, so only the
/// `Set`/`Get` round-trip is observable.
#[allow(clippy::cast_precision_loss)] // faithful mirror of C#'s implicit int->float
const fn int_param_to_f32(raw: i32) -> f32 {
    raw as f32
}

/// Reads a little-endian `i32` from `input` at `offset`, or `0` if out of range.
fn read_i32(input: &[u8], offset: usize) -> i32 {
    input
        .get(offset..offset + 4)
        .map_or(0, |b| i32::from_le_bytes(b.try_into().unwrap_or([0; 4])))
}

/// Reads a little-endian `u32` from `input` at `offset`, or `0` if out of range.
fn read_u32(input: &[u8], offset: usize) -> u32 {
    input
        .get(offset..offset + 4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])))
}

/// The `IActiveVibrationDeviceList` sub-object (C# `IActiveApplicationDeviceList`).
///
/// Vended by `CreateActiveVibrationDeviceList`(203). Its sole command activates a
/// vibration device; C# reads the handle, acks `Success`, and stores nothing (the
/// emulator drives no host rumble).
pub struct ActiveVibrationDeviceList;

impl IpcService for ActiveVibrationDeviceList {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ActivateVibrationDevice(VibrationDeviceHandle): C# reads the i32 handle
            // and returns Success (stores nothing).
            0 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl IpcService for HidServer {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateAppletResource -> IAppletResource.
            0 => {
                let shared_memory =
                    ServiceMemory::shared(Arc::clone(&self.state) as Arc<dyn MemorySource>);
                self.pending.push(Box::new(AppletResource {
                    shared_memory,
                    pending: Vec::new(),
                }));
                ServiceReply::ok(vec![])
            }
            // ActivateDebugPad(1): prime the debug-pad ring so guest readers
            // immediately observe `count >= 1` before the next periodic tick.
            1 => {
                self.state.lock().shared_memory.update_debug_pad();
                ServiceReply::ok(vec![])
            }
            // ActivateTouchScreen(11): prime the touch-screen ring with an
            // initial empty sample so `nn::hid::GetTouchScreenState` never
            // observes `count == 0` right after activation (preventing
            // uninitialized stack reads in games such as *Orbitals*).
            11 => {
                let mut st = self.state.lock();
                if st.shared_memory.latest_touch().sampling_number == 0 {
                    st.shared_memory.update_empty_touch();
                }
                drop(st);
                ServiceReply::ok(vec![])
            }
            // ActivateMouse(21) / ActivateDebugMouse(26): prime mouse ring.
            21 | 26 => {
                let mut st = self.state.lock();
                if st.shared_memory.latest_mouse().sampling_number == 0 {
                    st.shared_memory
                        .update_mouse(&MouseStateSnapshot::default());
                }
                drop(st);
                ServiceReply::ok(vec![])
            }
            // ActivateKeyboard(31): prime keyboard ring.
            31 => {
                self.state
                    .lock()
                    .shared_memory
                    .update_keyboard(&KeyboardStateSnapshot::default());
                ServiceReply::ok(vec![])
            }
            // DeactivateNpad (104), DisconnectNpad (107, a C# log-only stub),
            // MergeSingleJoyAsDualJoy(125), Start/StopLrAssignmentMode(126/127),
            // SwapNpadAssignment(130), SetNpadUseAnalogStickUseCenterClamp(134),
            // and Switch 2 [20.0.0+] Npad/Joy-Con 2 mode setters (136..=138):
            // C# reads the args and acks Success with no observable HLE state.
            // (The six-axis/vibration/console/palma/comms families are handled by
            // the range-delegating arms below, each in its own helper.)
            104
            | 107
            | 125..=127
            | 130
            | 134
            | 136..=138
            // Switch 2 (`Ounce`, HOS 20.0.0+/21.0.0+) HID extensions:
            //   3000..=3015 extended pad/keyboard mapping
            //   3110..=3113 Jcms (Joy-Con 2 optical mouse sensor)
            //   3130..=3143 Nmouse (Switch 2 pointer/mouse subsystem)
            //   3150        SetMouseLibraryVersion
            | 3000..=3015
            | 3110..=3113
            | 3130..=3132
            | 3134..=3143
            | 3150 => ServiceReply::ok(vec![]),
            // Switch 2 [20.0.0+] IHidServer::139 getter -> u64 (0 default).
            139 => ServiceReply::ok(0u64.to_le_bytes().to_vec()),
            // SetSupportedNpadIdType(aruid; npadId array in the pointer buffer).
            102 => self.set_supported_npad_id_type(ctx),
            // ActivateNpad(aruid) / ActivateNpadWithRevision(revision, aruid):
            // C# `ActiveNpadImpl` connects configured controllers synchronously
            // and pre-fills the sample rings with 17 priming updates.
            103 | 109 => self.activate_npad(),
            // SetNpadJoyAssignmentModeSingleByDefault(122) /
            // SetNpadJoyAssignmentModeSingle(123): write Single into the npad's
            // shared-memory JoyAssignmentMode.
            122 | 123 => self.set_joy_assignment(ctx, JOY_ASSIGNMENT_SINGLE),
            // SetNpadJoyAssignmentModeSingleWithDestination(133) -> (bool is_set, pad3, u32 npad_id):
            // updates joy assignment mode and returns `(false, 0)` (8 bytes).
            133 => {
                let _ = self.set_joy_assignment(ctx, JOY_ASSIGNMENT_SINGLE);
                ServiceReply::ok(vec![0u8; 8])
            }
            // SetNpadJoyAssignmentModeDual(npadId, aruid).
            124 => self.set_joy_assignment(ctx, JOY_ASSIGNMENT_DUAL),
            // IsUnintendedHomeButtonInputProtectionEnabled(u32, aruid) -> bool.
            131 => ServiceReply::ok(vec![u8::from(
                self.state.lock().flags.unintended_home_button_protection,
            )]),
            // EnableUnintendedHomeButtonInputProtection(bool, u32, aruid): the bool
            // is the first input byte.
            132 => {
                self.state.lock().flags.unintended_home_button_protection =
                    ctx.input.first().is_some_and(|&b| b != 0);
                ServiceReply::ok(vec![])
            }
            // AcquireNpadStyleSetUpdateEventHandle(npadId, aruid, styleSet) ->
            // event handle<copy>: THAT player's event (C# keeps one per npad),
            // signalled immediately ("games expect this event to be signaled
            // after calling this function") and re-signalled by `SetupNpad` on
            // every later connect/disconnect.
            106 => {
                let index = npad_id_to_index(read_u32(ctx.input, 0));
                let event = self.state.lock().npads.style_set_update_event(index);
                event.signal();
                self.pending_events.push(event);
                ServiceReply::ok(vec![])
            }
            // GetPlayerLedPattern(u32 npadId) -> u64 ledPattern.
            108 => {
                let npad_id = if ctx.input.len() >= 4 {
                    u32::from_le_bytes(ctx.input[0..4].try_into().unwrap_or([0; 4]))
                } else {
                    0
                };
                ServiceReply::ok(player_led_pattern(npad_id).to_le_bytes().to_vec())
            }
            // SetSupportedNpadStyleSet(pid, aruid, NpadStyleTag): style @ 0,
            // stored raw (C# casts the bits straight onto `ControllerType`).
            // Controllers re-match against the new mask on the next update.
            100 => {
                if ctx.input.len() >= 4 {
                    let bits = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap_or([0; 4]));
                    self.state.lock().npads.supported_style_sets = bits;
                }
                ServiceReply::ok(vec![])
            }
            // GetSupportedNpadStyleSet -> NpadStyleTag (u32).
            101 => {
                let bits = self.state.lock().npads.supported_style_sets;
                ServiceReply::ok(bits.to_le_bytes().to_vec())
            }
            // SetNpadJoyHoldType(aruid, NpadJoyHoldType): hold type @ 8.
            120 => {
                if ctx.input.len() >= 16 {
                    let value = u64::from_le_bytes(ctx.input[8..16].try_into().unwrap_or([0; 8]));
                    let mut st = self.state.lock();
                    st.npad_joy_hold_type = value;
                    st.npads.joy_hold_type = value;
                    st.shared_memory.joy_hold_type = u32::try_from(value).unwrap_or(1);
                }
                ServiceReply::ok(vec![])
            }
            // GetNpadJoyHoldType -> u64.
            121 => {
                let value = self.state.lock().npad_joy_hold_type;
                ServiceReply::ok(value.to_le_bytes().to_vec())
            }
            // SetNpadHandheldActivationMode(aruid, NpadHandheldActivationMode):
            // aruid @ 0, mode @ 8 (both i64). The SDK asserts on any non-Success
            // result -- this was the boot's `svcBreak`.
            128 => {
                if ctx.input.len() >= 16 {
                    let value = u64::from_le_bytes(ctx.input[8..16].try_into().unwrap_or([0; 8]));
                    self.state.lock().npad_handheld_activation_mode = value;
                }
                ServiceReply::ok(vec![])
            }
            // GetNpadHandheldActivationMode(aruid) -> NpadHandheldActivationMode (i64).
            129 => {
                let value = self.state.lock().npad_handheld_activation_mode;
                ServiceReply::ok(value.to_le_bytes().to_vec())
            }

            // The deferred command families, each faithfully ported in its own helper
            // (each range delegates to keep this dispatch small).
            60..=92 => self.six_axis(ctx),
            200..=220 => self.vibration(ctx),
            300..=310 | 320..=324 => self.console_six_axis(ctx),
            400..=406 => self.usb_device(ctx),
            500..=525 => self.palma(ctx),
            1000..=1004 => self.comms(ctx),
            // 3133 GetNmousePointerRanges -> (f32 min_x, f32 min_y, f32 max_x, f32 max_y).
            3133 => {
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&0.0f32.to_le_bytes());
                out.extend_from_slice(&0.0f32.to_le_bytes());
                out.extend_from_slice(&1920.0f32.to_le_bytes());
                out.extend_from_slice(&1080.0f32.to_le_bytes());
                ServiceReply::ok(out)
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

impl HidServer {
    /// Six-axis (motion) sensor + gesture commands (`IHidServer` 60-92).
    fn six_axis(&self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // Log-and-ack no-ops: Activate/Deactivate(Joy)SixAxisSensor(60/61/63/64),
            // Start/StopSixAxisSensor(66/67), ResetIsSixAxisSensorDeviceNewlyAssigned(89),
            // ActivateGesture(91)/SetGestureOutputRanges(92).
            60 | 61 | 63 | 64 | 66 | 67 | 89 | 91 | 92 => ServiceReply::ok(vec![]),
            // StoreSixAxisSensorCalibrationParameter(86): persist incoming
            // `SixAxisSensorCalibrationParameter` (`0x744` bytes) from send buffer 0.
            86 => {
                if let Some(buf) = ctx.request.send_data.first() {
                    if !buf.is_empty() {
                        self.state.lock().six_axis.calibration_parameter = Some(buf.clone());
                    }
                }
                ServiceReply::ok(vec![])
            }
            // LoadSixAxisSensorCalibrationParameter(87): return the previously
            // stored `0x744`-byte calibration blob (or clean zeroed defaults)
            // into out buffer 0 when provided.
            87 => {
                if let Some((addr, size)) = ctx.request.out_buffer(0) {
                    if addr != 0 && size > 0 {
                        let out_len = usize::try_from(size)
                            .unwrap_or(SIX_AXIS_CALIBRATION_PARAM_SIZE)
                            .min(SIX_AXIS_CALIBRATION_PARAM_SIZE);
                        let mut data = self
                            .state
                            .lock()
                            .six_axis
                            .calibration_parameter
                            .clone()
                            .unwrap_or_else(|| vec![0u8; SIX_AXIS_CALIBRATION_PARAM_SIZE]);
                        data.resize(out_len, 0);
                        return ServiceReply {
                            recv_data: data,
                            ..ServiceReply::ok(vec![])
                        };
                    }
                }
                ServiceReply::ok(vec![])
            }
            // GetSixAxisSensorIcInformation(88): returns the `0xC8`-byte
            // `SixAxisSensorIcInformation` describing the IMU's full-scale
            // angular rate (±2000 dps), acceleration range (±8 G), and noise/
            // sensitivity bounds. Delivered via `recv_data` when the caller
            // supplies an `OutPointer`/`OutBuffer` descriptor, or inline in
            // CMIF `output` otherwise.
            88 => {
                let ic_info = default_six_axis_ic_information();
                if ctx
                    .request
                    .out_buffer(0)
                    .is_some_and(|(addr, size)| addr != 0 && size > 0)
                {
                    ServiceReply {
                        recv_data: ic_info,
                        ..ServiceReply::ok(vec![])
                    }
                } else {
                    ServiceReply::ok(ic_info)
                }
            }
            // GetSixAxisSensorLifoHandle(62)/GetJoySixAxisSensorLifoHandle(65): C# sets
            // HandleDesc = MakeCopy(0), a null (0) copy handle.
            62 | 65 => ServiceReply {
                copy_handles: vec![0],
                ..ServiceReply::ok(vec![])
            },
            // IsSixAxisSensorFusionEnabled(68) -> bool.
            68 => ServiceReply::ok(vec![u8::from(self.state.lock().six_axis.fusion_enabled)]),
            // EnableSixAxisSensorFusion(69): Enabled = u32@0 != 0 (handle@4, aruid@8).
            69 => {
                self.state.lock().six_axis.fusion_enabled = read_u32(ctx.input, 0) != 0;
                ServiceReply::ok(vec![])
            }
            // SetSixAxisSensorFusionParameters(70): RevisePower@8, ReviseRange@12
            // (both read as i32 into float fields).
            70 => {
                let power = int_param_to_f32(read_i32(ctx.input, 8));
                let range = int_param_to_f32(read_i32(ctx.input, 12));
                let mut s = self.state.lock();
                s.six_axis.fusion_revise_power = power;
                s.six_axis.fusion_revise_range = range;
                drop(s);
                ServiceReply::ok(vec![])
            }
            // GetSixAxisSensorFusionParameters(71) -> (f32 RevisePower, f32 ReviseRange).
            71 => {
                let (power, range) = {
                    let s = self.state.lock();
                    (
                        s.six_axis.fusion_revise_power,
                        s.six_axis.fusion_revise_range,
                    )
                };
                let mut out = power.to_le_bytes().to_vec();
                out.extend_from_slice(&range.to_le_bytes());
                ServiceReply::ok(out)
            }
            // ResetSixAxisSensorFusionParameters(72): zero both.
            72 => {
                let mut s = self.state.lock();
                s.six_axis.fusion_revise_power = 0.0;
                s.six_axis.fusion_revise_range = 0.0;
                drop(s);
                ServiceReply::ok(vec![])
            }
            // SetAccelerometerParameters(73): X@8, Y@12 (i32 into float fields).
            73 => {
                let x = int_param_to_f32(read_i32(ctx.input, 8));
                let y = int_param_to_f32(read_i32(ctx.input, 12));
                let mut s = self.state.lock();
                s.six_axis.accelerometer_x = x;
                s.six_axis.accelerometer_y = y;
                drop(s);
                ServiceReply::ok(vec![])
            }
            // GetAccelerometerParameters(74) -> (f32 X, f32 Y).
            74 => {
                let (x, y) = {
                    let s = self.state.lock();
                    (s.six_axis.accelerometer_x, s.six_axis.accelerometer_y)
                };
                let mut out = x.to_le_bytes().to_vec();
                out.extend_from_slice(&y.to_le_bytes());
                ServiceReply::ok(out)
            }
            // ResetAccelerometerParameters(75): zero X and Y.
            75 => {
                let mut s = self.state.lock();
                s.six_axis.accelerometer_x = 0.0;
                s.six_axis.accelerometer_y = 0.0;
                drop(s);
                ServiceReply::ok(vec![])
            }
            // SetAccelerometerPlayMode(76): PlayMode(u32)@8.
            76 => {
                self.state.lock().six_axis.accelerometer_play_mode = read_u32(ctx.input, 8);
                ServiceReply::ok(vec![])
            }
            // GetAccelerometerPlayMode(77) -> u32 PlayMode.
            77 => ServiceReply::ok(
                self.state
                    .lock()
                    .six_axis
                    .accelerometer_play_mode
                    .to_le_bytes()
                    .to_vec(),
            ),
            // ResetAccelerometerPlayMode(78): reset to 0.
            78 => {
                self.state.lock().six_axis.accelerometer_play_mode = 0;
                ServiceReply::ok(vec![])
            }
            // SetGyroscopeZeroDriftMode(79): mode(i32, NO padding before it)@4.
            79 => {
                self.state.lock().six_axis.gyroscope_zero_drift_mode = read_i32(ctx.input, 4);
                ServiceReply::ok(vec![])
            }
            // GetGyroscopeZeroDriftMode(80) -> i32 mode.
            80 => ServiceReply::ok(
                self.state
                    .lock()
                    .six_axis
                    .gyroscope_zero_drift_mode
                    .to_le_bytes()
                    .to_vec(),
            ),
            // ResetGyroscopeZeroDriftMode(81): reset to Standard(1).
            81 => {
                self.state.lock().six_axis.gyroscope_zero_drift_mode = 1;
                ServiceReply::ok(vec![])
            }
            // IsSixAxisSensorAtRest(82) -> bool: true when live gyro velocity is near zero.
            82 => ServiceReply::ok(vec![u8::from(self.is_six_axis_at_rest(ctx))]),
            // IsFirmwareUpdateAvailableForSixAxisSensor(83) -> bool: readonly false.
            83 => ServiceReply::ok(vec![0]),
            // EnableSixAxisSensorUnalteredPassthrough(84): enabled = u32@0 != 0.
            84 => {
                self.state.lock().six_axis.unaltered_passthrough_enabled =
                    read_u32(ctx.input, 0) != 0;
                ServiceReply::ok(vec![])
            }
            // IsSixAxisSensorUnalteredPassthroughEnabled(85) -> bool.
            85 => ServiceReply::ok(vec![u8::from(
                self.state.lock().six_axis.unaltered_passthrough_enabled,
            )]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    /// Returns `true` when the player's six-axis sensor angular velocity is near zero
    /// (checks live DSU/host IMU motion in `last_motion` as well as manual `motion` overrides).
    fn is_six_axis_at_rest(&self, ctx: &ServiceContext) -> bool {
        let handle = read_u32(ctx.input, 0);
        let player = npad_id_to_index((handle >> 8) & 0xFF).min(MAX_CONTROLLERS - 1);
        let active = {
            let st = self.state.lock();
            st.motion[player].or(st.last_motion[player])
        };
        active.is_none_or(|m| {
            let speed_sq = m.angular_velocity[0].mul_add(
                m.angular_velocity[0],
                m.angular_velocity[1].mul_add(
                    m.angular_velocity[1],
                    m.angular_velocity[2] * m.angular_velocity[2],
                ),
            );
            speed_sq < 0.0025
        })
    }

    /// Vibration commands (`IHidServer` 200-211).
    fn vibration(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetVibrationDeviceInfo(200) -> VibrationDeviceValue{DeviceType, Position}
            // (two i32 enums, 8 bytes). Validates the handle first.
            200 => {
                let device_type = ctx.input.first().copied().unwrap_or(0);
                let player_id = ctx.input.get(1).copied().unwrap_or(0);
                let position = ctx.input.get(2).copied().unwrap_or(0);
                // HidUtils.IsValidNpadIdType: Player1..=Player8 (0..=7), Unknown(0x10),
                // Handheld(0x20).
                if !matches!(player_id, 0..=7 | 0x10 | 0x20) {
                    return ServiceReply::err(INVALID_NPAD_ID_TYPE);
                }
                if position > 1 {
                    return ServiceReply::err(INVALID_DEVICE_INDEX);
                }
                // Enum.IsDefined(NpadStyleIndex) -> LinearResonantActuator(1); else
                // DeviceType 8 -> GcErm(2); else None(0).
                let device: u32 = if matches!(device_type, 3..=7 | 32 | 33) {
                    1
                } else if device_type == 8 {
                    2
                } else {
                    0
                };
                // Only a LinearResonantActuator reports a position (pos 0 -> Left(1),
                // pos 1 -> Right(2)); position is guaranteed <= 1 here.
                let pos: u32 = if device == 1 {
                    u32::from(position) + 1
                } else {
                    0
                };
                let mut out = device.to_le_bytes().to_vec();
                out.extend_from_slice(&pos.to_le_bytes());
                ServiceReply::ok(out)
            }
            // SendVibrationValue(201) / SendVibrationValueInMode(213) [17.0+/S2]:
            // VibrationDeviceHandle(u32)@0 + VibrationValue(16B)@4.
            201 | 213 => {
                let player_id = u32::from(ctx.input.get(1).copied().unwrap_or(0));
                let pos = usize::from(ctx.input.get(2).copied().unwrap_or(0) & 1);
                let player = npad_id_to_index(player_id);
                if let Some(val) = ctx.input.get(4..20).and_then(VibrationValue::from_bytes) {
                    self.state.lock().apply_vibration_pos(player, pos, val);
                }
                ServiceReply::ok(vec![])
            }
            // SendVibrationValues(206) / SendVibrationValuesInMode(214) [17.0+/S2]:
            // send_data[0] = handles (u32[]), send_data[1] = values (16B[]).
            206 | 214 => {
                let handles = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
                let values = ctx.request.send_data.get(1).map_or(&[][..], Vec::as_slice);
                let mut state = self.state.lock();
                for (h_chunk, v_chunk) in handles.chunks_exact(4).zip(values.chunks_exact(16)) {
                    let player = npad_id_to_index(u32::from(h_chunk[1]));
                    let pos = usize::from(h_chunk[2] & 1);
                    if let Some(val) = VibrationValue::from_bytes(v_chunk) {
                        state.apply_vibration_pos(player, pos, val);
                    }
                }
                drop(state);
                ServiceReply::ok(vec![])
            }
            // SendVibrationValueInBool(212) [11.0+]: VibrationDeviceHandle@0, bool@4.
            212 => {
                let player_id = u32::from(ctx.input.get(1).copied().unwrap_or(0));
                let pos = usize::from(ctx.input.get(2).copied().unwrap_or(0) & 1);
                let on = ctx.input.get(4).is_some_and(|&b| b != 0);
                let player = npad_id_to_index(player_id);
                let amp = if on { 0.65 } else { 0.0 };
                let val = VibrationValue {
                    amplitude_low: amp,
                    amplitude_high: amp,
                    ..VibrationValue::default()
                };
                self.state.lock().apply_vibration_pos(player, pos, val);
                ServiceReply::ok(vec![])
            }
            // SendVibrationGcErmCommand(207), Begin/End PermitVibrationSession(209/210).
            207 | 209 | 210 => ServiceReply::ok(vec![]),
            // GetActualVibrationValue(202) -> VibrationValue (4 f32) for handle's L/R actuator.
            202 => {
                let player_id = u32::from(ctx.input.get(1).copied().unwrap_or(0));
                let pos = usize::from(ctx.input.get(2).copied().unwrap_or(0) & 1);
                let player = npad_id_to_index(player_id);
                let val = self
                    .state
                    .lock()
                    .vibration_actuators
                    .get(player)
                    .map_or_else(VibrationValue::default, |pair| pair[pos]);
                ServiceReply::ok(val.to_bytes().to_vec())
            }
            // CreateActiveVibrationDeviceList(203) -> IActiveVibrationDeviceList.
            203 => {
                self.pending.push(Box::new(ActiveVibrationDeviceList));
                ServiceReply::ok(vec![])
            }
            // PermitVibration(204): bool @ 0.
            204 => {
                let permitted = ctx.input.first().is_some_and(|&b| b != 0);
                let mut st = self.state.lock();
                st.flags.vibration_permitted = permitted;
                if !permitted {
                    st.stop_all_vibration();
                }
                drop(st);
                ServiceReply::ok(vec![])
            }
            // IsVibrationPermitted(205) -> bool.
            205 => ServiceReply::ok(vec![u8::from(self.state.lock().flags.vibration_permitted)]),
            // GetActualVibrationGcErmCommand(208) -> VibrationGcErmCommand (i64): C#'s
            // `_vibrationGcErmCommand` is a readonly long, never assigned (0).
            208 => ServiceReply::ok(0u64.to_le_bytes().to_vec()),
            // IsVibrationDeviceMounted(211) / IsOunceVibrationDeviceMounted(220) [S2] -> bool true.
            211 | 220 => ServiceReply::ok(vec![1]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    /// Console / seven-six-axis sensor & HOS 21.0+ Npad IMU commands (`IHidServer` 300-310, 320-324).
    fn console_six_axis(&self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // Console/seven-six-axis lifecycle (Activate/Start/Stop/Initialize/Finalize/
            // ResetTimestamp) and HOS 21.0+/23.0+ Npad IMU commands (320 EnableNpadImu,
            // 321 DisableNpadImu, 322 SetNpadImuSupportedFeatures, 323 EnableNpadImuHandle,
            // 324 DisableNpadImuHandle): return Success with no output.
            300..=307 | 310 | 320..=324 => ServiceReply::ok(vec![]),
            // SetSevenSixAxisSensorFusionStrength(308): Strength (f32 bits)@0.
            308 => {
                self.state.lock().seven_six_axis_sensor_fusion_strength =
                    f32::from_bits(read_u32(ctx.input, 0));
                ServiceReply::ok(vec![])
            }
            // GetSevenSixAxisSensorFusionStrength(309) -> f32 Strength.
            309 => ServiceReply::ok(
                self.state
                    .lock()
                    .seven_six_axis_sensor_fusion_strength
                    .to_le_bytes()
                    .to_vec(),
            ),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    /// USB / npad device-info commands (`IHidServer` 400-406).
    fn usb_device(&self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // IsUsbFullKeyControllerEnabled(400) -> bool.
            400 => ServiceReply::ok(vec![u8::from(
                self.state.lock().flags.usb_full_key_controller_enabled,
            )]),
            // EnableUsbFullKeyController(401): bool @ 0.
            401 => {
                self.state.lock().flags.usb_full_key_controller_enabled =
                    ctx.input.first().is_some_and(|&b| b != 0);
                ServiceReply::ok(vec![])
            }
            // IsUsbFullKeyControllerConnected(402)/HasBattery(403) -> bool true: C#
            // reports the full-key controller connected and an npad battery present.
            402 | 403 => ServiceReply::ok(vec![1]),
            // HasLeftRightBattery(404) -> (bool left, bool right): both present.
            404 => ServiceReply::ok(vec![1, 1]),
            // GetNpadInterfaceType(405)(u32 npadId) -> u8 (`0`=None, `1`=Bluetooth, `3`=Rail).
            405 => {
                let npad_id = read_u32(ctx.input, 0);
                let idx = npad_id_to_index(npad_id);
                let iface = {
                    let guard = self.state.lock();
                    if idx < MAX_CONTROLLERS && guard.npads.is_configured(idx) {
                        if idx == 8 { 3u8 } else { 1u8 }
                    } else {
                        0u8
                    }
                };
                ServiceReply::ok(vec![iface])
            }
            // GetNpadLeftRightInterfaceType(406)(u32 npadId) -> (u8 left, u8 right).
            406 => {
                let npad_id = read_u32(ctx.input, 0);
                let idx = npad_id_to_index(npad_id);
                let iface = {
                    let guard = self.state.lock();
                    if idx < MAX_CONTROLLERS && guard.npads.is_configured(idx) {
                        if idx == 8 { 3u8 } else { 1u8 }
                    } else {
                        0u8
                    }
                };
                ServiceReply::ok(vec![iface, iface])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    /// Palma (Poké Ball Plus) commands (`IHidServer` 500-525).
    fn palma(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetPalmaConnectionHandle(500) -> i32 handle: C# always writes 0.
            500 => ServiceReply::ok(0i32.to_le_bytes().to_vec()),
            // The Palma operation commands: InitializePalma(501), PlayPalmaActivity(504),
            // SetPalmaFrModeType(505), EnablePalmaStep(507), ResetPalmaStep(508),
            // WritePalmaApplicationSection(510). C# logs, signals
            // `_palmaOperationCompleteEvent`, and writes no output.
            501 | 504 | 505 | 507 | 508 | 510 => {
                self.palma_operation_complete_event.signal();
                ServiceReply::ok(vec![])
            }
            // AcquirePalmaOperationCompleteEvent(502) -> event handle<copy>.
            502 => {
                self.pending_events
                    .push(self.palma_operation_complete_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetPalmaOperationInfo(503) -> i64: C# always writes 0.
            503 => ServiceReply::ok(0i64.to_le_bytes().to_vec()),
            // Log-only Palma commands (Read*/SetPalmaUniqueCodeInvalid/
            // SetIsPalmaAllConnectable(522)/SetPalmaBoostMode(525)): C# logs and returns Success.
            506 | 509 | 511 | 512 | 522 | 525 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    /// Communication-mode + touch-screen config commands (`IHidServer` 1000-1004).
    fn comms(&self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // SetNpadCommunicationMode(1000): mode(i64)@0, aruid@8.
            1000 => {
                if let Some(b) = ctx.input.get(..8) {
                    self.state.lock().npad_communication_mode =
                        u64::from_le_bytes(b.try_into().unwrap_or([0; 8]));
                }
                ServiceReply::ok(vec![])
            }
            // GetNpadCommunicationMode(1001) -> i64 mode.
            1001 => ServiceReply::ok(
                self.state
                    .lock()
                    .npad_communication_mode
                    .to_le_bytes()
                    .to_vec(),
            ),
            // SetTouchScreenConfiguration(1002)/SetTouchScreenResolution(1004): C#
            // C# logs and returns Success with no output.
            1002 | 1004 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// The `IAppletResource` sub-object: exposes the HID shared-memory handle.
pub struct AppletResource {
    shared_memory: ServiceMemory,
    pending: Vec<ServiceMemory>,
}

impl IpcService for AppletResource {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetSharedMemoryHandle -> handle<copy> to the live npad/input block.
            0 => {
                self.pending.push(self.shared_memory.clone());
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_memories(&mut self) -> Vec<ServiceMemory> {
        std::mem::take(&mut self.pending)
    }
}

/// `hid:sys` (`IHidSystemServer`): system-level HID service queried by
/// system applets and modern Switch homebrew (`sphaira`, etc.).
///
/// Mirrors C# `Ryujinx.Horizon.Services.Hid.Hid.Ipc.HidSystemServer`.
pub struct HidSystemServer {
    state: Arc<Mutex<HidState>>,
}

impl HidSystemServer {
    /// Creates a `hid:sys` server backed by the shared [`HidState`].
    #[must_use]
    pub const fn new(state: Arc<Mutex<HidState>>) -> Self {
        Self { state }
    }
}

impl IpcService for HidSystemServer {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ApplyNpadSystemCommonPolicy(303) / EnableAssigningSingleOnSlSrPress(304) /
            // DisableAssigningSingleOnSlSrPress(305) / SetHomeButtonEnabled(308) / etc.
            301..=305 | 308..=313 | 321..=324 | 500..=510 => ServiceReply::ok(vec![]),
            // GetLastActiveNpad(306) -> u32 (`NpadIdType`: 0..=7 Player1..8, 32 Handheld, 16 Unknown)
            306 => {
                let active = {
                    let guard = self.state.lock();
                    let last_idx = npad_id_to_index(guard.last_active_npad);
                    if last_idx < MAX_CONTROLLERS && guard.npads.is_configured(last_idx) {
                        guard.last_active_npad
                    } else {
                        (0..MAX_CONTROLLERS)
                            .find(|&i| guard.npads.is_configured(i))
                            .map_or(16, index_to_npad_id)
                    }
                };
                ServiceReply::ok(active.to_le_bytes().to_vec())
            }
            // GetNpadSystemExtStyle(307) -> u64
            307 => {
                let style = u64::from(self.state.lock().npads.supported_style_sets);
                ServiceReply::ok(style.to_le_bytes().to_vec())
            }
            // GetAppletFooterUiType(314)(u32 npad_id) -> u8
            314 => {
                let npad_id = read_u32(ctx.input, 0);
                let idx = npad_id_to_index(npad_id);
                let ui_type = {
                    let guard = self.state.lock();
                    guard
                        .shared_memory
                        .npads
                        .get(idx)
                        .map_or(0, |n| n.applet_footer_ui_type)
                };
                let ui_type = if ui_type == 0 {
                    if idx == 8 { 1 } else { 3 }
                } else {
                    ui_type
                };
                ServiceReply::ok(vec![ui_type])
            }
            // GetUniquePadsFromNpad(100) / GetUniquePadIds(703) -> i64 count = 0
            100 | 703 => ServiceReply::ok(0i64.to_le_bytes().to_vec()),
            // GetMaskedSupportedNpadStyleSet(31) -> u32
            31 => {
                let style = self.state.lock().npads.supported_style_sets;
                ServiceReply::ok(style.to_le_bytes().to_vec())
            }
            320 => ServiceReply::ok(vec![0u8]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{HidServer, HidState};
    use crate::services::hid::shared_memory::NpadStyleTag;
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::server::{SM_HANDLE, ServerManager, service_name};
    use parking_lot::Mutex;
    use std::sync::Arc;

    fn req(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    fn out_result(reply: &[u8]) -> u32 {
        CmifOutHeader::parse(&HipcMessage::parse(reply).unwrap().raw_data)
            .unwrap()
            .result
    }

    fn out_u32(reply: &[u8]) -> u32 {
        u32::from_le_bytes(
            HipcMessage::parse(reply).unwrap().raw_data[16..20]
                .try_into()
                .unwrap(),
        )
    }

    /// E2E: a guest opens `hid`, creates an applet resource, fetches the
    /// shared-memory handle, and configures + reads back the supported style set.
    #[test]
    fn guest_drives_hid_over_ipc() {
        let state = Arc::new(Mutex::new(HidState::new()));
        let mut server = ServerManager::new();
        server.register_service("hid", Box::new(HidServer::new(Arc::clone(&state))));

        let get = req(1, &service_name("hid").to_le_bytes());
        let hid = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // CreateAppletResource -> IAppletResource sub-object.
        let reply = server.process(hid, &req(0, &[])).unwrap();
        assert_eq!(out_result(&reply), 0);
        let applet = HipcMessage::parse(&reply).unwrap().move_handles[0];
        assert_ne!(applet, hid);

        // GetSharedMemoryHandle -> a real handle backing the live input block.
        let reply = server.process(applet, &req(0, &[])).unwrap();
        let shm_handle = HipcMessage::parse(&reply).unwrap().copy_handles[0];
        // The handle reads the actual `0x40000`-byte shared memory (not a fake).
        let block = server.read_memory(shm_handle).expect("real shared memory");
        assert_eq!(block.len(), super::super::shared_memory::SHARED_MEMORY_SIZE);
        // It reflects live state: an input tick with a configured controller
        // changes the bytes the guest reads.
        let before = block;
        {
            let mut st = state.lock();
            st.npads.configure(
                0,
                crate::services::hid::npad_devices::controller_type::PRO_CONTROLLER,
            );
            st.tick_input();
        }
        assert_ne!(server.read_memory(shm_handle).unwrap(), before);

        // SetSupportedNpadStyleSet(FullKey | Handheld) then read it back.
        let style = (NpadStyleTag::FULL_KEY | NpadStyleTag::HANDHELD).bits();
        let mut args = style.to_le_bytes().to_vec();
        args.extend_from_slice(&[0u8; 12]); // padding + aruid
        assert_eq!(
            out_result(&server.process(hid, &req(100, &args)).unwrap()),
            0
        );
        let reply = server.process(hid, &req(101, &[0u8; 8])).unwrap();
        assert_eq!(out_u32(&reply), style);

        // SetNpadJoyHoldType(.., 1) then read it back; ActivateNpad succeeds
        // AND connects the configured Player1 synchronously (C# ActiveNpadImpl
        // runs the priming updates, which Remap/SetupNpad into shared memory).
        let mut hold = vec![0u8; 8]; // aruid
        hold.extend_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            out_result(&server.process(hid, &req(120, &hold)).unwrap()),
            0
        );
        let reply = server.process(hid, &req(121, &[0u8; 8])).unwrap();
        assert_eq!(
            u64::from_le_bytes(
                HipcMessage::parse(&reply).unwrap().raw_data[16..24]
                    .try_into()
                    .unwrap()
            ),
            1
        );
        assert_eq!(
            out_result(&server.process(hid, &req(103, &[0u8; 8])).unwrap()),
            0
        );
        let (active, style, ring_count) = {
            let st = state.lock();
            (
                st.npads.active,
                st.shared_memory.npads[0].style_set,
                st.shared_memory.npads[0].full_key.count(),
            )
        };
        assert!(active, "ActivateNpad set Npads.Active");
        assert_eq!(
            style,
            NpadStyleTag::FULL_KEY,
            "the configured Player1 ProController connected"
        );
        assert!(
            ring_count > 0,
            "the priming updates pre-filled the sample ring"
        );

        // ActivateNpadWithRevision (109): the controller-setup command the SDK
        // asserted on (svcBreak 0xf601) when it was unimplemented -- now acks.
        assert_eq!(
            out_result(&server.process(hid, &req(109, &[0u8; 16])).unwrap()),
            0
        );

        // SetNpadHandheldActivationMode (128): aruid @ 0, mode @ 8. Defaults to
        // Dual (0); set Single (1) and read it back via GetNpad... (129). This
        // was the boot's `svcBreak(0xf601)` when 128 was unimplemented.
        let reply = server.process(hid, &req(129, &[0u8; 8])).unwrap();
        assert_eq!(
            u64::from_le_bytes(
                HipcMessage::parse(&reply).unwrap().raw_data[16..24]
                    .try_into()
                    .unwrap()
            ),
            0 // Dual default
        );
        let mut mode = vec![0u8; 8]; // aruid
        mode.extend_from_slice(&1u64.to_le_bytes()); // Single
        assert_eq!(
            out_result(&server.process(hid, &req(128, &mode)).unwrap()),
            0
        );
        let reply = server.process(hid, &req(129, &[0u8; 8])).unwrap();
        assert_eq!(
            u64::from_le_bytes(
                HipcMessage::parse(&reply).unwrap().raw_data[16..24]
                    .try_into()
                    .unwrap()
            ),
            1
        );

        // GetPlayerLedPattern(Player1) -> 0b0001.
        let reply = server.process(hid, &req(108, &0u32.to_le_bytes())).unwrap();
        assert_eq!(out_result(&reply), 0);
        assert_eq!(
            u64::from_le_bytes(
                HipcMessage::parse(&reply).unwrap().raw_data[16..24]
                    .try_into()
                    .unwrap()
            ),
            0b0001
        );

        // AcquireNpadStyleSetUpdateEventHandle (106) -> a real (signalled) event
        // handle the game waits on.
        let reply = server.process(hid, &req(106, &[0u8; 16])).unwrap();
        assert_eq!(out_result(&reply), 0);
        let evt = HipcMessage::parse(&reply).unwrap().copy_handles[0];
        assert_ne!(evt, hid);
        assert_ne!(evt, 0);
    }

    #[test]
    fn npad_management_command_block() {
        let state = Arc::new(Mutex::new(HidState::new()));
        let mut server = ServerManager::new();
        server.register_service("hid", Box::new(HidServer::new(Arc::clone(&state))));
        let get = req(1, &service_name("hid").to_le_bytes());
        let hid = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // The void no-ops (merge/Lr-assignment/swap/center-clamp) ack Success.
        for id in [125u32, 126, 127, 130, 134] {
            assert_eq!(
                out_result(&server.process(hid, &req(id, &[0u8; 20])).unwrap()),
                0,
                "cmd {id}"
            );
        }

        // UnintendedHomeButtonInputProtection defaults false (131), is enabled (132),
        // then reads back true.
        let reply = server.process(hid, &req(131, &[0u8; 12])).unwrap();
        assert_eq!(HipcMessage::parse(&reply).unwrap().raw_data[16], 0);
        let mut on = vec![1u8];
        on.extend_from_slice(&[0u8; 12]);
        assert_eq!(out_result(&server.process(hid, &req(132, &on)).unwrap()), 0);
        let reply = server.process(hid, &req(131, &[0u8; 12])).unwrap();
        assert_eq!(HipcMessage::parse(&reply).unwrap().raw_data[16], 1);

        // SetNpadJoyAssignmentModeSingleWithDestination (133) -> (false, 0): the
        // emulator does no joy reassignment.
        let reply = server.process(hid, &req(133, &[0u8; 16])).unwrap();
        assert_eq!(out_result(&reply), 0);
        let raw = HipcMessage::parse(&reply).unwrap().raw_data;
        assert_eq!(raw[16], 0); // npadIdTypeIsSet = false
        assert_eq!(u32::from_le_bytes(raw[17..21].try_into().unwrap()), 0); // npadIdTypeSet
    }

    /// The reply's return-data bytes (after the 16-byte CMIF out header).
    fn out_data(reply: &[u8]) -> Vec<u8> {
        HipcMessage::parse(reply).unwrap().raw_data[16..].to_vec()
    }

    fn hid_server() -> (Arc<Mutex<HidState>>, ServerManager, u32) {
        let state = Arc::new(Mutex::new(HidState::new()));
        let mut server = ServerManager::new();
        server.register_service("hid", Box::new(HidServer::new(Arc::clone(&state))));
        let get = req(1, &service_name("hid").to_le_bytes());
        let hid = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];
        (state, server, hid)
    }

    /// The six-axis (motion) sensor + gesture family (`IHidServer` 60-92): lifecycle
    /// no-ops ack Success, and the fusion / accelerometer / gyroscope parameters
    /// round-trip through the stored state exactly as C# does.
    #[test]
    fn six_axis_sensor_command_family() {
        let (_state, mut server, hid) = hid_server();

        // Lifecycle no-ops ack Success (an unrouted id would svcBreak the SDK).
        for id in [60u32, 61, 66, 67, 91, 92] {
            assert_eq!(
                out_result(&server.process(hid, &req(id, &[0u8; 16])).unwrap()),
                0,
                "cmd {id}"
            );
        }

        // Fusion enabled: default false (68), enable via u32@0 (69), reads true.
        assert_eq!(
            out_data(&server.process(hid, &req(68, &[0u8; 16])).unwrap())[0],
            0
        );
        assert_eq!(
            out_result(&server.process(hid, &req(69, &1u32.to_le_bytes())).unwrap()),
            0
        );
        assert_eq!(
            out_data(&server.process(hid, &req(68, &[0u8; 16])).unwrap())[0],
            1
        );

        // Fusion params (70): C# reads RevisePower@8 / ReviseRange@12 as i32 into float
        // fields, so 5 and 7 become 5.0 and 7.0; GetSixAxisSensorFusionParameters(71)
        // echoes them.
        let mut args = vec![0u8; 8]; // handle@0 + pad@4
        args.extend_from_slice(&5i32.to_le_bytes()); // RevisePower@8
        args.extend_from_slice(&7i32.to_le_bytes()); // ReviseRange@12
        args.extend_from_slice(&0u64.to_le_bytes()); // aruid@16
        assert_eq!(
            out_result(&server.process(hid, &req(70, &args)).unwrap()),
            0
        );
        let d = out_data(&server.process(hid, &req(71, &[0u8; 16])).unwrap());
        assert_eq!(d[0..4], 5.0f32.to_le_bytes());
        assert_eq!(d[4..8], 7.0f32.to_le_bytes());

        // Gyroscope zero-drift mode defaults to Standard(1) (80); set Tight(2) via mode@4
        // (no padding) (79); reset (81) returns to Standard(1).
        let read_gyro = |server: &mut ServerManager| {
            i32::from_le_bytes(
                out_data(&server.process(hid, &req(80, &[0u8; 16])).unwrap())[0..4]
                    .try_into()
                    .unwrap(),
            )
        };
        assert_eq!(read_gyro(&mut server), 1);
        let mut m = vec![0u8; 4]; // handle@0
        m.extend_from_slice(&2i32.to_le_bytes()); // mode@4
        assert_eq!(out_result(&server.process(hid, &req(79, &m)).unwrap()), 0);
        assert_eq!(read_gyro(&mut server), 2);
        assert_eq!(
            out_result(&server.process(hid, &req(81, &[0u8; 16])).unwrap()),
            0
        );
        assert_eq!(read_gyro(&mut server), 1);

        // IsSixAxisSensorAtRest(82) -> true (no motion); firmware-update(83) -> false.
        assert_eq!(
            out_data(&server.process(hid, &req(82, &[0u8; 16])).unwrap())[0],
            1
        );
        assert_eq!(
            out_data(&server.process(hid, &req(83, &[0u8; 16])).unwrap())[0],
            0
        );

        // GetSixAxisSensorLifoHandle(62) -> a null (0) copy handle (C# MakeCopy(0)).
        let reply = server.process(hid, &req(62, &0i32.to_le_bytes())).unwrap();
        assert_eq!(HipcMessage::parse(&reply).unwrap().copy_handles, vec![0u32]);
    }

    /// The vibration / console / USB / Palma / communication-mode families: the C#
    /// return values (incl. the `_vibrationPermitted = true` default) and the vended
    /// `IActiveVibrationDeviceList` sub-object + Palma event.
    #[test]
    fn vibration_and_peripheral_command_families() {
        let (_state, mut server, hid) = hid_server();

        // Vibration permitted defaults to TRUE (C# ctor). IsVibrationPermitted(205).
        assert_eq!(
            out_data(&server.process(hid, &req(205, &[])).unwrap())[0],
            1
        );
        // PermitVibration(204) false, then reads back false.
        assert_eq!(
            out_result(&server.process(hid, &req(204, &[0u8])).unwrap()),
            0
        );
        assert_eq!(
            out_data(&server.process(hid, &req(205, &[])).unwrap())[0],
            0
        );

        // GetVibrationDeviceInfo(200) for a FullKey handle (DeviceType 3, Player1, pos 0)
        // -> LinearResonantActuator(1), Left(1).
        let d = out_data(&server.process(hid, &req(200, &[3u8, 0, 0, 0])).unwrap());
        assert_eq!(u32::from_le_bytes(d[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(d[4..8].try_into().unwrap()), 1);
        // Invalid npadId (9) -> non-Success (InvalidNpadIdType).
        assert_ne!(
            out_result(&server.process(hid, &req(200, &[3u8, 9, 0, 0])).unwrap()),
            0
        );

        // GetActualVibrationValue(202) -> neutral (0, 160, 0, 320).
        let d = out_data(&server.process(hid, &req(202, &[0u8; 12])).unwrap());
        assert_eq!(d[4..8], 160.0f32.to_le_bytes());
        assert_eq!(d[12..16], 320.0f32.to_le_bytes());
        // GcErmCommand(208) -> 0; IsVibrationDeviceMounted(211) -> true.
        assert_eq!(
            u64::from_le_bytes(
                out_data(&server.process(hid, &req(208, &[0u8; 12])).unwrap())[0..8]
                    .try_into()
                    .unwrap()
            ),
            0
        );
        assert_eq!(
            out_data(&server.process(hid, &req(211, &[0u8; 12])).unwrap())[0],
            1
        );

        // CreateActiveVibrationDeviceList(203) -> sub-object; its cmd 0 acks Success.
        let reply = server.process(hid, &req(203, &[])).unwrap();
        let dev_list = HipcMessage::parse(&reply).unwrap().move_handles[0];
        assert_eq!(
            out_result(
                &server
                    .process(dev_list, &req(0, &0i32.to_le_bytes()))
                    .unwrap()
            ),
            0
        );

        // Console seven-six-axis fusion strength: set f32 (308), read back (309).
        assert_eq!(
            out_result(
                &server
                    .process(hid, &req(308, &1.5f32.to_le_bytes()))
                    .unwrap()
            ),
            0
        );
        assert_eq!(
            out_data(&server.process(hid, &req(309, &[0u8; 8])).unwrap())[0..4],
            1.5f32.to_le_bytes()
        );
        // Console lifecycle no-op (300) acks Success.
        assert_eq!(
            out_result(&server.process(hid, &req(300, &[0u8; 8])).unwrap()),
            0
        );

        // USB device: Enable(401) then IsEnabled(400); Connected(402)/battery(404)/
        // interface type(406) fixed values.
        assert_eq!(
            out_data(&server.process(hid, &req(400, &[])).unwrap())[0],
            0
        );
        assert_eq!(
            out_result(&server.process(hid, &req(401, &[1u8])).unwrap()),
            0
        );
        assert_eq!(
            out_data(&server.process(hid, &req(400, &[])).unwrap())[0],
            1
        );
        assert_eq!(
            out_data(&server.process(hid, &req(402, &0u32.to_le_bytes())).unwrap())[0],
            1
        );
        let d = out_data(&server.process(hid, &req(404, &0u32.to_le_bytes())).unwrap());
        assert_eq!((d[0], d[1]), (1, 1));
        let d = out_data(&server.process(hid, &req(406, &0u32.to_le_bytes())).unwrap());
        assert_eq!((d[0], d[1]), (0, 0));

        // Palma: connection handle(500) -> 0; operation-complete event(502) -> a handle;
        // PlayPalmaActivity(504) signals + acks; GetPalmaOperationInfo(503) -> 0.
        assert_eq!(
            i32::from_le_bytes(
                out_data(&server.process(hid, &req(500, &[0u8; 12])).unwrap())[0..4]
                    .try_into()
                    .unwrap()
            ),
            0
        );
        let reply = server.process(hid, &req(502, &0i32.to_le_bytes())).unwrap();
        assert_ne!(
            HipcMessage::parse(&reply).unwrap().copy_handles,
            [] as [u32; 0]
        );
        assert_eq!(
            out_result(&server.process(hid, &req(504, &[0u8; 16])).unwrap()),
            0
        );
        assert_eq!(
            u64::from_le_bytes(
                out_data(&server.process(hid, &req(503, &[0u8; 4])).unwrap())[0..8]
                    .try_into()
                    .unwrap()
            ),
            0
        );

        // Communication mode: Set(1000) i64 mode 3, Get(1001) echoes it.
        let mut cm = 3u64.to_le_bytes().to_vec();
        cm.extend_from_slice(&0u64.to_le_bytes()); // aruid
        assert_eq!(
            out_result(&server.process(hid, &req(1000, &cm)).unwrap()),
            0
        );
        assert_eq!(
            u64::from_le_bytes(
                out_data(&server.process(hid, &req(1001, &[])).unwrap())[0..8]
                    .try_into()
                    .unwrap()
            ),
            3
        );
    }

    struct MockPad {
        rumble_log: Mutex<Vec<(f32, f32, u32)>>,
    }

    impl ryujinx_input::Gamepad for MockPad {
        fn id(&self) -> &'static str {
            "mock-pad-0"
        }
        fn name(&self) -> &'static str {
            "Mock Pad"
        }
        fn is_connected(&self) -> bool {
            true
        }
        fn features(&self) -> ryujinx_input::GamepadFeaturesFlag {
            ryujinx_input::GamepadFeaturesFlag::RUMBLE | ryujinx_input::GamepadFeaturesFlag::MOTION
        }
        fn is_pressed(&self, button: ryujinx_input::GamepadButtonInputId) -> bool {
            button == ryujinx_input::GamepadButtonInputId::B
        }
        fn stick(&self, stick: ryujinx_input::StickInputId) -> (f32, f32) {
            match stick {
                ryujinx_input::StickInputId::Left => (0.0, 0.5),
                _ => (0.0, 0.0),
            }
        }
        fn motion(&self, source: ryujinx_input::MotionInputId) -> [f32; 3] {
            match source {
                ryujinx_input::MotionInputId::Accelerometer => [0.0, 0.0, -1.0],
                ryujinx_input::MotionInputId::Gyroscope => [0.25, 0.0, 0.0],
                _ => [0.0; 3],
            }
        }
        fn set_trigger_threshold(&self, _threshold: f32) {}
        fn set_led(&self, _packed_rgb: u32) {}
        fn rumble(&self, low_frequency: f32, high_frequency: f32, duration_ms: u32) {
            self.rumble_log
                .lock()
                .push((low_frequency, high_frequency, duration_ms));
        }
    }

    struct MockDriver(Arc<MockPad>);
    impl ryujinx_input::GamepadDriver for MockDriver {
        fn driver_name(&self) -> &'static str {
            "mock"
        }
        fn gamepad_ids(&self) -> Vec<String> {
            vec!["mock-pad-0".to_owned()]
        }
        fn gamepad(&self, id: &str) -> Option<Arc<dyn ryujinx_input::Gamepad>> {
            (id == "mock-pad-0").then(|| Arc::clone(&self.0) as Arc<dyn ryujinx_input::Gamepad>)
        }
    }

    #[test]
    fn live_input_keyboard_gamepad_rumble_touch_and_motion() {
        use super::{MotionInput, TouchPoint, VibrationValue};
        use crate::services::hid::npad::NpadButton;
        use crate::services::hid::npad_devices::controller_type;
        use ryujinx_input::Key;

        let (state, mut server, hid) = hid_server();
        let pad = Arc::new(MockPad {
            rumble_log: Mutex::new(Vec::new()),
        });
        {
            let mut st = state.lock();
            st.set_gamepad_driver(Arc::new(MockDriver(Arc::clone(&pad))));
            st.npads.configure(0, controller_type::PRO_CONTROLLER);
            st.keyboard.set_pressed(Key::Z, true); // Pro Controller A
            st.keyboard.set_pressed(Key::D, true); // Left Stick +X
            st.touches.push(TouchPoint {
                delta_time: 0,
                attributes: 0,
                finger_id: 7,
                x: 640,
                y: 360,
                diameter_x: 10,
                diameter_y: 12,
                angle: 0,
            });
            st.motion[0] = Some(MotionInput {
                acceleration: [0.1, -0.2, -0.95],
                angular_velocity: [0.5, 0.0, 0.0],
                angle: [0.05, 0.0, 0.0],
                ..MotionInput::default()
            });
        }

        // ActivateNpad connects Player1, then tick_input writes live keyboard + gamepad + touch + motion.
        assert_eq!(
            out_result(&server.process(hid, &req(103, &[0u8; 8])).unwrap()),
            0
        );
        state.lock().tick_input();

        let (latest, touch, six) = {
            let st = state.lock();
            (
                st.shared_memory.npads[0].full_key.latest(),
                st.shared_memory.latest_touch(),
                st.shared_memory.npads[0].full_key_six_axis.latest(),
            )
        };
        assert!(
            latest.buttons.contains(NpadButton::A),
            "keyboard Z -> NpadButton::A"
        );
        assert!(
            latest.buttons.contains(NpadButton::B),
            "mock gamepad B -> NpadButton::B"
        );
        assert!(
            latest.analog_stick_l.x > 30_000,
            "keyboard D -> left stick +X"
        );
        assert_eq!(touch.touches_count, 1);
        assert_eq!(touch.touches[0].finger_id, 7);
        assert_eq!((touch.touches[0].x, touch.touches[0].y), (640, 360));
        assert!((six.angular_velocity[0] - 0.5).abs() < 1e-4);

        // IsSixAxisSensorAtRest(82) returns false (0) while gyro angular velocity is 0.5 rad/s.
        assert_eq!(
            out_data(&server.process(hid, &req(82, &[0u8; 16])).unwrap())[0],
            0
        );
        // Zeroing gyro velocity brings it back to rest -> true (1).
        state.lock().motion[0] = Some(MotionInput::default());
        assert_eq!(
            out_data(&server.process(hid, &req(82, &[0u8; 16])).unwrap())[0],
            1
        );

        // SendVibrationValue(201) -> forwards rumble to MockPad + readable via GetActualVibrationValue(202).
        let vib = VibrationValue {
            amplitude_low: 0.75,
            frequency_low: 160.0,
            amplitude_high: 0.4,
            frequency_high: 320.0,
        };
        let mut vib_args = vec![3u8, 0, 0, 0]; // VibrationDeviceHandle: FullKey, Player1, pos 0
        vib_args.extend_from_slice(&vib.to_bytes());
        assert_eq!(
            out_result(&server.process(hid, &req(201, &vib_args)).unwrap()),
            0
        );

        let log = pad.rumble_log.lock();
        assert_eq!(log.len(), 1);
        assert!((log[0].0 - 0.75).abs() < 1e-5);
        assert!((log[0].1 - 0.4).abs() < 1e-5);
        drop(log);

        let readback = out_data(
            &server
                .process(hid, &req(202, &[3u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
                .unwrap(),
        );
        let parsed = VibrationValue::from_bytes(&readback).expect("16B vibration value");
        assert!((parsed.amplitude_low - 0.75).abs() < 1e-5);
        assert!((parsed.amplitude_high - 0.4).abs() < 1e-5);

        // Rumble strength scaling (0.5x scales forwarded host rumble linearly; 0.0 silences it).
        state.lock().rumble_strength = 0.5;
        assert_eq!(
            out_result(&server.process(hid, &req(201, &vib_args)).unwrap()),
            0
        );
        {
            let log = pad.rumble_log.lock();
            let entry = (log.len(), log[1]);
            drop(log);
            assert_eq!(entry.0, 2);
            assert!((entry.1.0 - 0.375).abs() < 1e-5);
            assert!((entry.1.1 - 0.2).abs() < 1e-5);
        }
        state.lock().rumble_strength = 0.0;
        assert_eq!(
            out_result(&server.process(hid, &req(201, &vib_args)).unwrap()),
            0
        );
        {
            let (len, last) = {
                let log = pad.rumble_log.lock();
                (log.len(), log[2])
            };
            assert_eq!(len, 3);
            assert!(last.0.abs() < 1e-6);
            assert!(last.1.abs() < 1e-6);
        }
    }

    /// A docked state with a connected Player 1 Pro Controller on a mock pad.
    fn vibrating_state() -> (HidState, Arc<MockPad>) {
        use crate::services::hid::npad_devices::controller_type;

        let pad = Arc::new(MockPad {
            rumble_log: Mutex::new(Vec::new()),
        });
        let mut st = HidState::new();
        st.set_gamepad_driver(Arc::new(MockDriver(Arc::clone(&pad))));
        st.npads.configure(0, controller_type::PRO_CONTROLLER);
        st.tick_input();
        (st, pad)
    }

    fn vibration(amplitude: f32) -> super::VibrationValue {
        super::VibrationValue {
            amplitude_low: amplitude,
            amplitude_high: amplitude,
            ..super::VibrationValue::default()
        }
    }

    /// The host gamepad's most recent rumble command.
    fn last_rumble(pad: &MockPad) -> (f32, f32, u32) {
        *pad.rumble_log.lock().last().unwrap()
    }

    /// So far ahead that nothing expires by itself while a test runs.
    fn far_ahead() -> std::time::Instant {
        std::time::Instant::now() + std::time::Duration::from_secs(3600)
    }

    #[test]
    fn refreshing_one_side_does_not_keep_the_other_vibrating() {
        let (mut st, pad) = vibrating_state();
        let start = std::time::Instant::now();
        st.apply_vibration_at(0, 0, vibration(1.0), start);
        for elapsed in (5u32..=1000).step_by(5) {
            let now = start + std::time::Duration::from_millis(u64::from(elapsed));
            st.apply_vibration_at(0, 1, vibration(0.0), now);
            let expected = if elapsed < 50 {
                // The rest of the left side's 50 ms, not another 50.
                (1.0, 1.0, 50 - elapsed)
            } else {
                (0.0, 0.0, 0)
            };
            assert_eq!(last_rumble(&pad), expected, "at {elapsed} ms");
        }
        assert_eq!(st.vibration_values[0], super::VibrationValue::default());
    }

    #[test]
    fn each_side_expires_on_its_own() {
        let (mut st, pad) = vibrating_state();
        let start = std::time::Instant::now();
        let ms = std::time::Duration::from_millis;
        st.apply_vibration_at(0, 0, vibration(1.0), start);
        st.apply_vibration_at(0, 1, vibration(0.5), start + ms(30));
        st.expire_vibration(start + ms(49));
        assert_eq!(pad.rumble_log.lock().len(), 2);
        st.expire_vibration(start + ms(50));
        assert_eq!(last_rumble(&pad), (0.5, 0.5, 30));
        st.expire_vibration(start + ms(80));
        assert_eq!(last_rumble(&pad), (0.0, 0.0, 0));
        // A still motor is not told to stop again and again.
        st.expire_vibration(start + ms(200));
        assert_eq!(pad.rumble_log.lock().len(), 4);
    }

    #[test]
    fn a_refreshed_vibration_never_pauses() {
        let (mut st, pad) = vibrating_state();
        let start = std::time::Instant::now();
        // A 30 FPS game refreshing both sides, ticked at 200 Hz.
        for elapsed in (0..1000).step_by(5) {
            let now = start + std::time::Duration::from_millis(elapsed);
            if elapsed % 35 == 0 {
                st.apply_vibration_at(0, 0, vibration(1.0), now);
                st.apply_vibration_at(0, 1, vibration(0.25), now);
            }
            st.expire_vibration(now);
        }
        assert!(pad.rumble_log.lock().iter().all(|r| r.0 > 0.99 && r.2 > 0));
    }

    #[test]
    fn losing_or_changing_the_controller_stops_its_vibration() {
        use crate::services::hid::npad_devices::controller_type;

        let changes: [fn(&mut HidState); 3] = [
            |st| st.npads.clear_supported_players(),
            |st| st.npads.supported_style_sets = controller_type::JOYCON_PAIR,
            |st| st.npads.configure(0, controller_type::JOYCON_LEFT),
        ];
        for change in changes {
            let (mut st, pad) = vibrating_state();
            let later = far_ahead();
            st.apply_vibration_at(0, 0, vibration(1.0), later);
            st.apply_vibration_at(0, 1, vibration(1.0), later);
            st.tick_input();
            assert_eq!(pad.rumble_log.lock().len(), 2);

            change(&mut st);
            st.tick_input();
            assert_eq!(last_rumble(&pad), (0.0, 0.0, 0));
            assert_eq!(st.vibration_values[0], super::VibrationValue::default());
            // Zeroing one side later does not bring the other back.
            st.apply_vibration_at(0, 1, vibration(0.0), later);
            assert_eq!(last_rumble(&pad), (0.0, 0.0, 0));
        }
    }

    #[test]
    fn revoking_the_permission_forgets_running_vibrations() {
        let (state, mut server, hid) = hid_server();
        let (mut vibrating, pad) = vibrating_state();
        let later = far_ahead();
        vibrating.apply_vibration_at(0, 0, vibration(1.0), later);
        *state.lock() = vibrating;
        for permitted in [0u8, 1] {
            let reply = server.process(hid, &req(204, &[permitted])).unwrap();
            assert_eq!(out_result(&reply), 0);
        }
        assert_eq!(last_rumble(&pad), (0.0, 0.0, 0));
        state.lock().apply_vibration_at(0, 1, vibration(0.0), later);
        assert_eq!(last_rumble(&pad), (0.0, 0.0, 0));
    }

    #[test]
    fn handheld_does_not_silence_player_one_on_the_shared_pad() {
        let (mut st, pad) = vibrating_state();
        let later = far_ahead();
        st.set_docked(false);
        st.tick_input();
        st.apply_vibration_at(0, 0, vibration(0.75), later);
        st.apply_vibration_at(8, 0, vibration(0.0), later);
        assert_eq!(last_rumble(&pad), (0.75, 0.75, 50));
        st.apply_vibration_at(8, 1, vibration(1.0), later);
        assert_eq!(last_rumble(&pad), (1.0, 1.0, 50));
        // Docking disconnects Handheld only.
        st.set_docked(true);
        st.tick_input();
        let (low, high, _) = last_rumble(&pad);
        assert_eq!((low, high), (0.75, 0.75));
    }

    #[test]
    fn mouse_panning_and_wheel_delta_update_and_decay_cleanly() {
        use crate::services::hid::npad_devices::controller_type;

        let mut st = HidState::new();
        st.npads.active = true;
        st.npads.supported_style_sets = NpadStyleTag::FULL_KEY.bits();
        st.npads.configure(0, controller_type::PRO_CONTROLLER);

        st.mouse_panning_enabled = true;
        st.mouse_panning_sensitivity = 2.0;
        st.apply_mouse_panning_delta(20.0, -10.0);
        st.apply_mouse_wheel_delta(f32::NAN, 3.0);
        st.tick_input();

        let stick = st.shared_memory.npads[0].full_key.latest().analog_stick_r;
        assert!(
            stick.x > 10_000,
            "mouse +dx must pan right stick +X, got {}",
            stick.x
        );
        assert!(
            stick.y > 5_000,
            "mouse -dy must pan right stick +Y, got {}",
            stick.y
        );
        assert!(st.mouse.scroll.0.abs() < 1e-6);
        assert!(
            st.mouse.scroll.1.abs() < 1e-6,
            "wheel delta must clear after tick"
        );

        // After 10 simulated 16 ms ticks, mouse-panning stick must smoothly return to center.
        for _ in 0..10 {
            st.last_pan_decay_at =
                std::time::Instant::now().checked_sub(std::time::Duration::from_millis(16));
            st.tick_input();
        }
        let rested = st.shared_memory.npads[0].full_key.latest().analog_stick_r;
        assert_eq!(rested.x, 0);
        assert_eq!(rested.y, 0);
    }

    #[test]
    fn full_switch1_and_switch2_control_methods_end_to_end() {
        use super::{SixAxisIntegrator, VibrationValue};
        use crate::services::hid::devices::{MouseButton, TouchPoint};
        use crate::services::hid::npad::NpadButton;
        use crate::services::hid::npad_devices::controller_type;
        use ryujinx_input::{
            GamepadButtonInputId, GamepadStateSnapshot, Key, MouseButton as HostMouseButton,
            StickInputId,
        };

        let mut st = HidState::new();
        st.npads.active = true;
        st.npads.supported_style_sets = (NpadStyleTag::FULL_KEY
            | NpadStyleTag::HANDHELD
            | NpadStyleTag::JOY_DUAL
            | NpadStyleTag::JOY_LEFT
            | NpadStyleTag::JOY_RIGHT
            | NpadStyleTag::GC)
            .bits();

        // 1. Handheld mode connects slot 8 when undocked and disconnects when docked.
        st.set_docked(false);
        st.keyboard.set_pressed(Key::Z, true); // A button
        st.tick_input();
        assert_eq!(st.shared_memory.npads[8].style_set, NpadStyleTag::HANDHELD);
        assert!(
            st.shared_memory.npads[8]
                .handheld
                .latest()
                .buttons
                .contains(NpadButton::A)
        );
        assert_ne!(st.player1_buttons_mask() & NpadButton::A.bits(), 0);
        st.set_docked(true);
        st.tick_input();
        assert!(st.shared_memory.npads[8].style_set.is_empty());
        assert_eq!(st.shared_memory.npads[0].style_set, NpadStyleTag::FULL_KEY);
        st.keyboard.set_pressed(Key::Z, false);

        // 2. Multi-player P1..P4 independent scripted inputs.
        for (p, slot) in st.scripted_gamepads.iter_mut().enumerate().take(4) {
            let mut snap = GamepadStateSnapshot::default();
            snap.set_pressed(GamepadButtonInputId::B, p % 2 == 0);
            snap.set_pressed(GamepadButtonInputId::X, p % 2 == 1);
            *slot = Some(snap);
        }
        st.tick_input();
        for (p, npad) in st.shared_memory.npads.iter().enumerate().take(4) {
            let btns = npad.full_key.latest().buttons;
            assert_eq!(btns.contains(NpadButton::B), p % 2 == 0);
            assert_eq!(btns.contains(NpadButton::X), p % 2 == 1);
        }
        st.scripted_gamepads.fill(None);

        // 3. Single Joy-Con Left horizontal rotates stick + L_STICK_* + ABXY -> DPAD.
        st.npads.supported_style_sets = NpadStyleTag::JOY_LEFT.bits();
        st.npads.joy_hold_type = 1;
        st.shared_memory.joy_hold_type = 1;
        let mut s_left = GamepadStateSnapshot::default();
        s_left.set_pressed(GamepadButtonInputId::A, true);
        s_left.set_stick(StickInputId::Left, 0.0, 1.0);
        st.scripted_gamepads[0] = Some(s_left);
        st.tick_input();
        let jl = st.shared_memory.npads[0].joy_left.latest();
        assert!(jl.buttons.contains(NpadButton::DPAD_DOWN));
        assert!(jl.buttons.contains(NpadButton::L_STICK_RIGHT));
        assert!(jl.analog_stick_l.x > 20_000);
        st.scripted_gamepads[0] = None;

        // 4. SixAxis quaternion stays upright over 100 rest ticks (no 180-deg gravity flip).
        let mut integ = SixAxisIntegrator::default();
        for _ in 0..100 {
            integ.last_tick =
                std::time::Instant::now().checked_sub(std::time::Duration::from_millis(16));
            let m = integ.integrate([0.0, 0.0, -1.0], [0.0, 0.0, 0.0], 1.0);
            assert!(
                (m.direction[8] - 1.0).abs() < 1e-4,
                "rest gravity must not flip orientation, got dir[8]={}",
                m.direction[8]
            );
        }

        // 5. Touchscreen Start(1) -> Held(0) -> End(2) -> Empty lifecycle.
        st.touches.push(TouchPoint {
            delta_time: 0,
            attributes: 1,
            finger_id: 0,
            x: 640,
            y: 360,
            diameter_x: 20,
            diameter_y: 20,
            angle: 0,
        });
        st.tick_input();
        assert_eq!(st.shared_memory.latest_touch().touches_count, 1);
        assert_eq!(st.shared_memory.latest_touch().touches[0].attributes, 1);
        st.tick_input();
        assert_eq!(st.shared_memory.latest_touch().touches_count, 1);
        assert_eq!(st.shared_memory.latest_touch().touches[0].attributes, 0);
        st.touches[0].attributes = 2;
        st.tick_input();
        assert_eq!(st.shared_memory.latest_touch().touches_count, 1);
        assert_eq!(st.shared_memory.latest_touch().touches[0].attributes, 2);
        st.tick_input();
        assert_eq!(st.shared_memory.latest_touch().touches_count, 0);

        // 6. Switch 2 Joy-Con 2 Optical Mouse preserves continuous delta at clamped border
        //    plus Forward/Back USB mouse buttons.
        st.mouse.position = (1919.0, 540.0);
        st.mouse.set_pressed(HostMouseButton::Button4, true);
        st.mouse.set_pressed(HostMouseButton::Button5, true);
        st.apply_mouse_optical_delta(42.0, -15.0);
        st.tick_input();
        let m = st.shared_memory.latest_mouse();
        assert_eq!(m.x, 1919);
        assert_eq!(m.delta_x, 42);
        assert_eq!(m.delta_y, -15);
        assert!(m.buttons.contains(MouseButton::BACK | MouseButton::FORWARD));

        // 7. Zero-alloc serialize_into matches serialize() byte-for-byte.
        let mut buf = vec![0u8; crate::services::hid::shared_memory::SHARED_MEMORY_SIZE];
        st.shared_memory.serialize_into(&mut buf);
        assert_eq!(buf, st.shared_memory.serialize());

        // 8. Independent Left/Right LRA vibration actuators do not overwrite each other.
        st.npads.supported_style_sets = NpadStyleTag::FULL_KEY.bits();
        st.npads.configure(0, controller_type::PRO_CONTROLLER);
        st.apply_vibration_pos(
            0,
            0,
            VibrationValue {
                amplitude_low: 0.9,
                amplitude_high: 0.2,
                ..VibrationValue::default()
            },
        );
        st.apply_vibration_pos(
            0,
            1,
            VibrationValue {
                amplitude_low: 0.0,
                amplitude_high: 0.8,
                ..VibrationValue::default()
            },
        );
        assert!((st.vibration_actuators[0][0].amplitude_low - 0.9).abs() < 1e-5);
        assert!((st.vibration_actuators[0][1].amplitude_high - 0.8).abs() < 1e-5);
        assert!((st.vibration_values[0].amplitude_low - 0.9).abs() < 1e-5);
        assert!((st.vibration_values[0].amplitude_high - 0.8).abs() < 1e-5);
    }

    /// `GetSixAxisSensorIcInformation` (cmd 88) must return valid positive
    /// `0xC8`-byte LSM6DS3H IMU parameters (both inline and via out-pointer),
    /// and `ActivateTouchScreen` (cmd 11) must immediately prime the touch ring
    /// while `serialize_into` updates live shared memory in place without ever
    /// zeroing active ring counts.
    #[test]
    fn six_axis_ic_information_and_touch_activation_priming() {
        let (state, mut server, hid) = hid_server();

        // Inline CMIF reply path for cmd 88.
        let reply = server.process(hid, &req(88, &[0u8; 16])).unwrap();
        assert_eq!(out_result(&reply), 0);
        let ic_raw = out_data(&reply);
        assert!(ic_raw.len() >= 0xC8);
        let ic = &ic_raw[..0xC8];
        let angular_rate = f32::from_le_bytes(ic[0x00..0x04].try_into().unwrap());
        let accel_range = f32::from_le_bytes(ic[0x64..0x68].try_into().unwrap());
        assert!((angular_rate - 2000.0).abs() < 1e-3);
        assert!((accel_range - 8.0).abs() < 1e-3);
        for chunk in ic.chunks_exact(4) {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            assert!(
                v.is_finite() && v > 0.0,
                "expected positive finite IMU param, got {v}"
            );
        }

        // Out-pointer (`C` recv-list) reply path for cmd 88 and cmd 87/86 round-trip.
        let mut ptr_req = HipcMessage::parse(&req(88, &[0u8; 16])).unwrap();
        ptr_req.recv_list = vec![crate::sf::hipc::HipcRecvListDescriptor {
            address: 0x1000_0000,
            size: 0xC8,
        }];
        let out88 = server
            .process_with_send_buffers(hid, &ptr_req.encode(), vec![], None)
            .unwrap();
        assert_eq!(out88.recv_data, ic);

        // Store (86) + Load (87) calibration parameter round-trip + cmd 89 ack.
        let cal = vec![0x5Au8; 0x744];
        let out86 = server
            .process_with_send_buffers(hid, &req(86, &[0u8; 16]), vec![cal.clone()], None)
            .unwrap();
        assert_eq!(out_result(&out86.reply), 0);
        let mut load_req = HipcMessage::parse(&req(87, &[0u8; 16])).unwrap();
        load_req.recv_list = vec![crate::sf::hipc::HipcRecvListDescriptor {
            address: 0x2000_0000,
            size: 0x744,
        }];
        let out87 = server
            .process_with_send_buffers(hid, &load_req.encode(), vec![], None)
            .unwrap();
        assert_eq!(out87.recv_data, cal);
        assert_eq!(
            out_result(&server.process(hid, &req(89, &[0u8; 16])).unwrap()),
            0
        );

        // ActivateTouchScreen (11) immediately primes touch_screen so count >= 1.
        assert_eq!(state.lock().shared_memory.latest_touch().sampling_number, 0);
        assert_eq!(
            out_result(&server.process(hid, &req(11, &[0u8; 8])).unwrap()),
            0
        );
        assert_eq!(state.lock().shared_memory.latest_touch().sampling_number, 1);

        // Serializing directly into a pre-filled live shared-memory buffer must
        // preserve `touch_screen.count >= 1` and write exact zeroed touch slots.
        let mut live_shm = vec![0xEEu8; crate::services::hid::shared_memory::SHARED_MEMORY_SIZE];
        state.lock().shared_memory.serialize_into(&mut live_shm);
        let touch_count = u64::from_le_bytes(live_shm[0x418..0x420].try_into().unwrap());
        assert_eq!(touch_count, 1);
        let touches_count = i32::from_le_bytes(live_shm[0x430..0x434].try_into().unwrap());
        assert_eq!(touches_count, 0);
        // Reserved tail bytes inside the first touch entry must be zeroed (no stale 0xEE).
        assert_eq!(&live_shm[0x434..0x438], &[0u8; 4]);
    }
}
