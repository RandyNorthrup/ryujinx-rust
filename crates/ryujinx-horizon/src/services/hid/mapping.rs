// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Maps host gamepad input to npad state. Port of the role of C#
//! `HidDevices/Types/GamepadInput` + `NpadDevices.UpdateInput`.
//!
//! The host layer ([`ryujinx_input`]) reports a [`GamepadStateSnapshot`]
//! (abstract buttons + analog sticks). [`map_snapshot`] converts it to a
//! [`GamepadInput`] (the npad button mask + scaled `i32` sticks), and
//! [`GamepadInput::to_npad_state`] copies that into the per-sample
//! [`NpadCommonState`] written to the shared-memory ring.

use ryujinx_input::{GamepadButtonInputId, GamepadStateSnapshot, StickInputId};

use super::npad::{AnalogStickState, NpadAttribute, NpadButton, NpadCommonState};

/// Positive full-scale stick magnitude (`short.MaxValue`).
const STICK_SCALE_POS: f32 = 32767.0;
/// Negative full-scale stick magnitude (`-short.MinValue`). The Switch stick range
/// is asymmetric: full deflection reaches `short.MinValue` (-32768), one past the
/// positive rail.
const STICK_SCALE_NEG: f32 = 32768.0;
/// How far a stick must tilt (`-1.0..=1.0`) before it registers as a direction
/// in the button mask (the stick-as-d-pad threshold).
const STICK_DIRECTION_THRESHOLD: f32 = 0.5;

/// One analog stick's scaled `i32` position. Port of C# `JoystickPosition`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JoystickPosition {
    /// The horizontal axis (`-32767..=32767`).
    pub dx: i32,
    /// The vertical axis (`-32767..=32767`).
    pub dy: i32,
}

/// Host input mapped to npad form: the pressed-button mask plus both sticks.
/// Port of C# `GamepadInput` (minus the player id, a routing concern).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GamepadInput {
    /// The pressed-button mask.
    pub buttons: NpadButton,
    /// The left analog stick.
    pub l_stick: JoystickPosition,
    /// The right analog stick.
    pub r_stick: JoystickPosition,
}

impl GamepadInput {
    /// Builds the per-sample npad state for this input with `sampling_number`.
    /// Mirrors `NpadDevices.UpdateInput` (a direct copy into `NpadCommonState`,
    /// flagged connected).
    #[must_use]
    pub const fn to_npad_state(self, sampling_number: u64) -> NpadCommonState {
        NpadCommonState {
            sampling_number,
            buttons: self.buttons,
            analog_stick_l: AnalogStickState {
                x: self.l_stick.dx,
                y: self.l_stick.dy,
            },
            analog_stick_r: AnalogStickState {
                x: self.r_stick.dx,
                y: self.r_stick.dy,
            },
            attributes: NpadAttribute::IS_CONNECTED,
        }
    }
}

/// The default (identity) mapping from an abstract gamepad button to its npad
/// button, including Switch 2 `GameChat` (`C` <- `Misc1`) and Pro 2 / Grip rear
/// buttons (`GL` <- `Paddle1`, `GR` <- `Paddle2`).
const fn button_to_npad(button: GamepadButtonInputId) -> NpadButton {
    use GamepadButtonInputId as G;
    match button {
        G::A => NpadButton::A,
        G::B => NpadButton::B,
        G::X => NpadButton::X,
        G::Y => NpadButton::Y,
        G::LeftStick => NpadButton::L_STICK,
        G::RightStick => NpadButton::R_STICK,
        G::LeftShoulder => NpadButton::L,
        G::RightShoulder => NpadButton::R,
        G::LeftTrigger => NpadButton::ZL,
        G::RightTrigger => NpadButton::ZR,
        G::DpadUp => NpadButton::DPAD_UP,
        G::DpadDown => NpadButton::DPAD_DOWN,
        G::DpadLeft => NpadButton::DPAD_LEFT,
        G::DpadRight => NpadButton::DPAD_RIGHT,
        G::Minus => NpadButton::MINUS,
        G::Plus => NpadButton::PLUS,
        G::Misc1 => NpadButton::C,
        G::Paddle1 => NpadButton::GL,
        G::Paddle2 => NpadButton::GR,
        G::SingleLeftTrigger0 => NpadButton::SL_LEFT,
        G::SingleRightTrigger0 => NpadButton::SR_LEFT,
        G::SingleLeftTrigger1 => NpadButton::SL_RIGHT,
        G::SingleRightTrigger1 => NpadButton::SR_RIGHT,
        _ => NpadButton::empty(),
    }
}

/// Scales a host stick axis (`-1.0..=1.0`) to the npad `i32` range. Mirrors C#
/// `NpadController.ClampAxis`: the `(short)` cast TRUNCATES toward zero (it does
/// not round), negatives scale by `-short.MinValue` (32768) to reach the
/// asymmetric -32768 rail while non-negatives scale by `short.MaxValue` (32767),
/// and the scaled value is clamped to the `short` range before truncation.
fn scale_axis(value: f32) -> i32 {
    let scaled = if value < 0.0 {
        (value * STICK_SCALE_NEG).max(f32::from(i16::MIN))
    } else {
        (value * STICK_SCALE_POS).min(f32::from(i16::MAX))
    };
    num_traits::cast::<f32, i32>(scaled.trunc()).unwrap_or(0)
}

/// The stick-as-d-pad bits for a stick at `(x, y)`, using `left`'s bit set when
/// `is_left`, else the right stick's.
fn stick_direction_bits(x: f32, y: f32, is_left: bool) -> NpadButton {
    let (left, up, right, down) = if is_left {
        (
            NpadButton::L_STICK_LEFT,
            NpadButton::L_STICK_UP,
            NpadButton::L_STICK_RIGHT,
            NpadButton::L_STICK_DOWN,
        )
    } else {
        (
            NpadButton::R_STICK_LEFT,
            NpadButton::R_STICK_UP,
            NpadButton::R_STICK_RIGHT,
            NpadButton::R_STICK_DOWN,
        )
    };
    let mut bits = NpadButton::empty();
    if x <= -STICK_DIRECTION_THRESHOLD {
        bits |= left;
    } else if x >= STICK_DIRECTION_THRESHOLD {
        bits |= right;
    }
    if y >= STICK_DIRECTION_THRESHOLD {
        bits |= up;
    } else if y <= -STICK_DIRECTION_THRESHOLD {
        bits |= down;
    }
    bits
}

/// Maps a host gamepad snapshot to npad input: the pressed-button mask (with the
/// stick-as-d-pad bits) plus the scaled `i32` sticks.
#[must_use]
pub fn map_snapshot(snapshot: &GamepadStateSnapshot) -> GamepadInput {
    let mut buttons = NpadButton::empty();
    for &button in &GamepadButtonInputId::ALL {
        if snapshot.is_pressed(button) {
            buttons |= button_to_npad(button);
        }
    }

    let (lx, ly) = snapshot.stick(StickInputId::Left);
    let (rx, ry) = snapshot.stick(StickInputId::Right);
    buttons |= stick_direction_bits(lx, ly, true);
    buttons |= stick_direction_bits(rx, ry, false);

    GamepadInput {
        buttons,
        l_stick: JoystickPosition {
            dx: scale_axis(lx),
            dy: scale_axis(ly),
        },
        r_stick: JoystickPosition {
            dx: scale_axis(rx),
            dy: scale_axis(ry),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{NpadButton, map_snapshot};
    use ryujinx_input::{GamepadButtonInputId, GamepadStateSnapshot, StickInputId};

    #[test]
    fn maps_buttons_and_scales_sticks() {
        let mut snapshot = GamepadStateSnapshot::default();
        snapshot.set_pressed(GamepadButtonInputId::A, true);
        snapshot.set_pressed(GamepadButtonInputId::LeftShoulder, true);
        snapshot.set_pressed(GamepadButtonInputId::RightTrigger, true);
        snapshot.set_stick(StickInputId::Left, 1.0, -1.0);

        let input = map_snapshot(&snapshot);
        assert!(input.buttons.contains(NpadButton::A));
        assert!(input.buttons.contains(NpadButton::L)); // left shoulder
        assert!(input.buttons.contains(NpadButton::ZR)); // right trigger
        assert!(!input.buttons.contains(NpadButton::B));
        // Full-right / full-down left stick -> scaled and direction bits. The
        // negative rail is the asymmetric -32768 (C# ClampAxis scales by 32768).
        assert_eq!(input.l_stick.dx, 32767);
        assert_eq!(input.l_stick.dy, -32768);
        assert!(input.buttons.contains(NpadButton::L_STICK_RIGHT));
        assert!(input.buttons.contains(NpadButton::L_STICK_DOWN));
    }

    /// C# `ClampAxis` truncates toward zero (the `(short)` cast) and uses an
    /// asymmetric negative scale (`-short.MinValue` == 32768), so a half-deflection
    /// truncates rather than rounding up and full-left reaches -32768.
    #[test]
    fn scales_axis_by_truncation_like_clamp_axis() {
        let mut snapshot = GamepadStateSnapshot::default();
        snapshot.set_stick(StickInputId::Left, 0.5, -1.0); // +half, full-down
        snapshot.set_stick(StickInputId::Right, 1.0, -0.5); // full-right, -half
        let input = map_snapshot(&snapshot);
        // +0.5 * 32767 == 16383.5 -> truncates to 16383 (rounding would give 16384).
        assert_eq!(input.l_stick.dx, 16383);
        // -1.0 reaches the asymmetric -32768 rail (scale 32768), not -32767.
        assert_eq!(input.l_stick.dy, -32768);
        // +1.0 * 32767 == 32767 (positive full-scale).
        assert_eq!(input.r_stick.dx, 32767);
        // -0.5 * 32768 == -16384.0 -> -16384.
        assert_eq!(input.r_stick.dy, -16384);
    }

    #[test]
    fn to_npad_state_copies_input() {
        let mut snapshot = GamepadStateSnapshot::default();
        snapshot.set_pressed(GamepadButtonInputId::Plus, true);
        let state = map_snapshot(&snapshot).to_npad_state(42);
        assert_eq!(state.sampling_number, 42);
        assert!(state.buttons.contains(NpadButton::PLUS));
        assert!(
            state
                .attributes
                .contains(super::NpadAttribute::IS_CONNECTED)
        );
    }

    #[test]
    fn maps_switch2_gamechat_and_grip_buttons() {
        let mut snapshot = GamepadStateSnapshot::default();
        snapshot.set_pressed(GamepadButtonInputId::Misc1, true);
        snapshot.set_pressed(GamepadButtonInputId::Paddle1, true);
        snapshot.set_pressed(GamepadButtonInputId::Paddle2, true);
        let input = map_snapshot(&snapshot);
        assert!(input.buttons.contains(NpadButton::C));
        assert!(input.buttons.contains(NpadButton::GL));
        assert!(input.buttons.contains(NpadButton::GR));
    }
}
