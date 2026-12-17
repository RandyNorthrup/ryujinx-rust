// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The host input-driver interface a backend implements.
//!
//! A [`GamepadDriver`] enumerates connected [`Gamepad`]s; the HLE `hid` service
//! polls each gamepad's buttons/sticks/motion (or a [`GamepadStateSnapshot`]) to
//! build npad state. Port of C# `IGamepadDriver` / `IGamepad` / `IKeyboard` /
//! `IMouse`.

use std::sync::Arc;

use bitflags::bitflags;

use crate::button::{GamepadButtonInputId, MotionInputId, MouseButton, StickInputId};
use crate::key::Key;
use crate::snapshot::{GamepadStateSnapshot, KeyboardStateSnapshot, MouseStateSnapshot};

bitflags! {
    /// The optional features a gamepad supports. Port of C# `GamepadFeaturesFlag`
    /// (as real bit flags, so `Led` does not imply `Rumble`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct GamepadFeaturesFlag: u32 {
        /// The gamepad supports rumble.
        const RUMBLE = 1 << 0;
        /// The gamepad reports motion data.
        const MOTION = 1 << 1;
        /// The gamepad has a settable LED.
        const LED = 1 << 2;
    }
}

/// A connected gamepad a backend exposes. Port of C# `IGamepad`.
///
/// All methods take `&self`: a backend's polling thread and the HLE both read
/// the gamepad, so implementors provide interior synchronization.
pub trait Gamepad: Send + Sync {
    /// The backend-unique id of this gamepad.
    fn id(&self) -> &str;

    /// The human-readable name of this gamepad.
    fn name(&self) -> &str;

    /// Whether the gamepad is currently connected.
    fn is_connected(&self) -> bool;

    /// The optional features this gamepad supports.
    fn features(&self) -> GamepadFeaturesFlag;

    /// Whether `button` is currently pressed.
    fn is_pressed(&self, button: GamepadButtonInputId) -> bool;

    /// The `(x, y)` position of `stick` (each axis in `-1.0..=1.0`).
    fn stick(&self, stick: StickInputId) -> (f32, f32);

    /// The `(x, y, z)` motion data for `source` (zero if unsupported).
    fn motion(&self, source: MotionInputId) -> [f32; 3];

    /// Sets the analog trigger activation threshold.
    fn set_trigger_threshold(&self, threshold: f32);

    /// Sets the LED colour from a packed `0x00RRGGBB` value.
    fn set_led(&self, packed_rgb: u32);

    /// Turns the LED off.
    fn clear_led(&self) {
        self.set_led(0);
    }

    /// Plays a rumble effect for `duration_ms` milliseconds.
    fn rumble(&self, low_frequency: f32, high_frequency: f32, duration_ms: u32);

    /// Builds a full button + stick snapshot by polling the gamepad.
    fn state_snapshot(&self) -> GamepadStateSnapshot {
        let mut snapshot = GamepadStateSnapshot::default();
        for &button in &GamepadButtonInputId::ALL {
            snapshot.set_pressed(button, self.is_pressed(button));
        }
        for stick in [StickInputId::Left, StickInputId::Right] {
            let (x, y) = self.stick(stick);
            snapshot.set_stick(stick, x, y);
        }
        snapshot
    }
}

/// A backend that enumerates gamepads. Port of C# `IGamepadDriver`.
pub trait GamepadDriver: Send + Sync {
    /// The driver's name (a constant, e.g. `"gilrs"`, `"SDL3"`).
    fn driver_name(&self) -> &'static str;

    /// The ids of the gamepads this driver currently exposes.
    fn gamepad_ids(&self) -> Vec<String>;

    /// The gamepad with `id`, if connected.
    fn gamepad(&self, id: &str) -> Option<Arc<dyn Gamepad>>;

    /// Releases any cached gamepad state.
    fn clear(&self) {}
}

/// A keyboard, exposed as a [`Gamepad`] for uniform mapping. Port of C#
/// `IKeyboard`.
pub trait Keyboard: Gamepad {
    /// Whether `key` is currently pressed.
    fn is_key_pressed(&self, key: Key) -> bool;

    /// Builds a full key snapshot by polling the keyboard.
    fn keyboard_state_snapshot(&self) -> KeyboardStateSnapshot {
        let mut snapshot = KeyboardStateSnapshot::default();
        for &key in &Key::ALL {
            snapshot.set_pressed(key, self.is_key_pressed(key));
        }
        snapshot
    }
}

/// A mouse, exposed as a [`Gamepad`] for uniform mapping. Port of C# `IMouse`.
pub trait Mouse: Gamepad {
    /// Whether mouse `button` is currently pressed.
    fn is_button_pressed(&self, button: MouseButton) -> bool;

    /// The cursor position `(x, y)` in client pixels.
    fn position(&self) -> (f32, f32);

    /// The accumulated scroll `(x, y)`.
    fn scroll(&self) -> (f32, f32);

    /// The client area size `(width, height)` in pixels.
    fn client_size(&self) -> (u32, u32);

    /// Builds a snapshot of the mouse buttons, position, and scroll.
    fn mouse_state_snapshot(&self) -> MouseStateSnapshot {
        let mut snapshot = MouseStateSnapshot::default();
        snapshot.position = self.position();
        snapshot.scroll = self.scroll();
        for &button in &MouseButton::ALL {
            snapshot.set_pressed(button, self.is_button_pressed(button));
        }
        snapshot
    }
}

#[cfg(test)]
mod tests {
    use super::{Gamepad, GamepadFeaturesFlag};
    use crate::button::{GamepadButtonInputId, MotionInputId, StickInputId};

    struct FakePad {
        id: String,
        name: String,
    }
    impl Gamepad for FakePad {
        fn id(&self) -> &str {
            &self.id
        }
        fn name(&self) -> &str {
            &self.name
        }
        fn is_connected(&self) -> bool {
            true
        }
        fn features(&self) -> GamepadFeaturesFlag {
            GamepadFeaturesFlag::RUMBLE
        }
        fn is_pressed(&self, button: GamepadButtonInputId) -> bool {
            button == GamepadButtonInputId::A
        }
        fn stick(&self, stick: StickInputId) -> (f32, f32) {
            if stick == StickInputId::Left {
                (0.5, -0.5)
            } else {
                (0.0, 0.0)
            }
        }
        fn motion(&self, _source: MotionInputId) -> [f32; 3] {
            [0.0; 3]
        }
        fn set_trigger_threshold(&self, _threshold: f32) {}
        fn set_led(&self, _packed_rgb: u32) {}
        fn rumble(&self, _low: f32, _high: f32, _duration_ms: u32) {}
    }

    #[test]
    fn default_state_snapshot_polls_buttons_and_sticks() {
        let pad = FakePad {
            id: "fake".to_owned(),
            name: "Fake Pad".to_owned(),
        };
        let snapshot = pad.state_snapshot();
        assert!(snapshot.is_pressed(GamepadButtonInputId::A));
        assert!(!snapshot.is_pressed(GamepadButtonInputId::B));
        assert_eq!(snapshot.stick(StickInputId::Left), (0.5, -0.5));
    }

    #[test]
    fn features_are_real_bit_flags() {
        assert!(GamepadFeaturesFlag::RUMBLE.contains(GamepadFeaturesFlag::RUMBLE));
        assert!(!GamepadFeaturesFlag::LED.contains(GamepadFeaturesFlag::RUMBLE));
    }
}
