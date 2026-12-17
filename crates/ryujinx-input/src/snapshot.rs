// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Immutable input state snapshots a backend produces each poll and the HLE
//! reads. Port of C# `GamepadStateSnapshot` / `KeyboardStateSnapshot` /
//! `MouseStateSnapshot`.

use crate::button::{GamepadButtonInputId, MouseButton, StickInputId};
use crate::key::Key;

/// The number of sticks in a [`GamepadStateSnapshot`].
pub const STICK_COUNT: usize = StickInputId::Count as usize;
/// The number of buttons in a [`GamepadStateSnapshot`].
pub const BUTTON_COUNT: usize = GamepadButtonInputId::Count as usize;
/// The number of keys in a [`KeyboardStateSnapshot`].
pub const KEY_COUNT: usize = Key::Count as usize;
/// The number of buttons in a [`MouseStateSnapshot`].
pub const MOUSE_BUTTON_COUNT: usize = MouseButton::Count as usize;

/// A snapshot of a gamepad's buttons and analog sticks at one poll. Port of C#
/// `GamepadStateSnapshot`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GamepadStateSnapshot {
    joysticks: [[f32; 2]; STICK_COUNT],
    buttons: [bool; BUTTON_COUNT],
}

impl Default for GamepadStateSnapshot {
    fn default() -> Self {
        Self {
            joysticks: [[0.0; 2]; STICK_COUNT],
            buttons: [false; BUTTON_COUNT],
        }
    }
}

impl GamepadStateSnapshot {
    /// Whether `button` is pressed (an out-of-range / `Count` id reads `false`).
    #[must_use]
    pub fn is_pressed(&self, button: GamepadButtonInputId) -> bool {
        self.buttons.get(button.index()).copied().unwrap_or(false)
    }

    /// Sets `button`'s pressed state (an out-of-range / `Count` id is ignored).
    pub const fn set_pressed(&mut self, button: GamepadButtonInputId, value: bool) {
        let index = button.index();
        if index < BUTTON_COUNT {
            self.buttons[index] = value;
        }
    }

    /// The `(x, y)` position of `stick` (each axis in `-1.0..=1.0`).
    #[must_use]
    #[allow(clippy::tuple_array_conversions)]
    pub const fn stick(&self, stick: StickInputId) -> (f32, f32) {
        let index = stick.index();
        if index < STICK_COUNT {
            let [x, y] = self.joysticks[index];
            (x, y)
        } else {
            (0.0, 0.0)
        }
    }

    /// Sets the `(x, y)` position of `stick` (an out-of-range id is ignored).
    pub const fn set_stick(&mut self, stick: StickInputId, x: f32, y: f32) {
        let index = stick.index();
        if index < STICK_COUNT {
            self.joysticks[index] = [x, y];
        }
    }
}

/// A snapshot of a keyboard's key states at one poll. Port of C#
/// `KeyboardStateSnapshot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyboardStateSnapshot {
    keys: [bool; KEY_COUNT],
}

impl Default for KeyboardStateSnapshot {
    fn default() -> Self {
        Self {
            keys: [false; KEY_COUNT],
        }
    }
}

impl KeyboardStateSnapshot {
    /// Whether `key` is pressed (an out-of-range / `Count` key reads `false`).
    #[must_use]
    pub fn is_pressed(&self, key: Key) -> bool {
        self.keys.get(key.index()).copied().unwrap_or(false)
    }

    /// Sets `key`'s pressed state (an out-of-range / `Count` key is ignored).
    pub const fn set_pressed(&mut self, key: Key, value: bool) {
        let index = key.index();
        if index < KEY_COUNT {
            self.keys[index] = value;
        }
    }
}

/// A snapshot of a mouse's buttons, position, and scroll at one poll. Port of C#
/// `MouseStateSnapshot`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MouseStateSnapshot {
    buttons: [bool; MOUSE_BUTTON_COUNT],
    /// The cursor position `(x, y)`.
    pub position: (f32, f32),
    /// The accumulated scroll `(x, y)`.
    pub scroll: (f32, f32),
}

impl Default for MouseStateSnapshot {
    fn default() -> Self {
        Self {
            buttons: [false; MOUSE_BUTTON_COUNT],
            position: (0.0, 0.0),
            scroll: (0.0, 0.0),
        }
    }
}

impl MouseStateSnapshot {
    /// Whether `button` is pressed (an out-of-range / `Count` id reads `false`).
    #[must_use]
    pub fn is_pressed(&self, button: MouseButton) -> bool {
        self.buttons.get(button.index()).copied().unwrap_or(false)
    }

    /// Sets `button`'s pressed state (an out-of-range / `Count` id is ignored).
    pub const fn set_pressed(&mut self, button: MouseButton, value: bool) {
        let index = button.index();
        if index < MOUSE_BUTTON_COUNT {
            self.buttons[index] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GamepadStateSnapshot, KeyboardStateSnapshot, MouseStateSnapshot};
    use crate::button::{GamepadButtonInputId, MouseButton, StickInputId};
    use crate::key::Key;

    #[test]
    fn gamepad_snapshot_round_trips() {
        let mut snapshot = GamepadStateSnapshot::default();
        assert!(!snapshot.is_pressed(GamepadButtonInputId::A));
        snapshot.set_pressed(GamepadButtonInputId::A, true);
        assert!(snapshot.is_pressed(GamepadButtonInputId::A));
        assert!(!snapshot.is_pressed(GamepadButtonInputId::B));

        snapshot.set_stick(StickInputId::Left, 0.5, -0.25);
        assert_eq!(snapshot.stick(StickInputId::Left), (0.5, -0.25));
        assert_eq!(snapshot.stick(StickInputId::Right), (0.0, 0.0));
    }

    #[test]
    fn keyboard_and_mouse_snapshots() {
        let mut keyboard = KeyboardStateSnapshot::default();
        keyboard.set_pressed(Key::Space, true);
        assert!(keyboard.is_pressed(Key::Space));
        assert!(!keyboard.is_pressed(Key::Enter));

        let mut mouse = MouseStateSnapshot {
            position: (10.0, 20.0),
            ..MouseStateSnapshot::default()
        };
        mouse.set_pressed(MouseButton::Button1, true);
        assert!(mouse.is_pressed(MouseButton::Button1));
        assert!(!mouse.is_pressed(MouseButton::Button2));
        assert_eq!(mouse.position, (10.0, 20.0));
    }
}
