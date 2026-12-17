// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Abstract input identifiers.
//!
//! The gamepad buttons, sticks, motion sources, and mouse buttons a backend
//! reports and the HLE maps to npad state. Port of C# `GamepadButtonInputId` /
//! `StickInputId` / `MotionInputId` / `MouseButton`.

/// An abstract gamepad button. Port of C# `GamepadButtonInputId`.
///
/// `Count` is a sentinel = the number of real buttons (the size of a button
/// state array), not a button itself.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GamepadButtonInputId {
    /// No button bound.
    Unbound = 0,
    /// The A (east) button.
    A,
    /// The B (south) button.
    B,
    /// The X (north) button.
    X,
    /// The Y (west) button.
    Y,
    /// Left-stick click.
    LeftStick,
    /// Right-stick click.
    RightStick,
    /// Left shoulder (L).
    LeftShoulder,
    /// Right shoulder (R).
    RightShoulder,
    /// Left trigger (ZL).
    LeftTrigger,
    /// Right trigger (ZR).
    RightTrigger,
    /// D-pad up.
    DpadUp,
    /// D-pad down.
    DpadDown,
    /// D-pad left.
    DpadLeft,
    /// D-pad right.
    DpadRight,
    /// Minus / Back.
    Minus,
    /// Plus / Start.
    Plus,
    /// Guide / Home.
    Guide,
    /// Misc 1 (e.g. capture).
    Misc1,
    /// Paddle 1.
    Paddle1,
    /// Paddle 2.
    Paddle2,
    /// Paddle 3.
    Paddle3,
    /// Paddle 4.
    Paddle4,
    /// Touchpad click.
    Touchpad,
    /// Single-Joy-Con left SL/SR trigger 0.
    SingleLeftTrigger0,
    /// Single-Joy-Con right SL/SR trigger 0.
    SingleRightTrigger0,
    /// Single-Joy-Con left SL/SR trigger 1.
    SingleLeftTrigger1,
    /// Single-Joy-Con right SL/SR trigger 1.
    SingleRightTrigger1,
    /// Sentinel: the number of buttons.
    Count,
}

impl GamepadButtonInputId {
    /// Alias for [`Self::Minus`] (the Back button).
    pub const BACK: Self = Self::Minus;
    /// Alias for [`Self::Plus`] (the Start button).
    pub const START: Self = Self::Plus;

    /// The index of this button into a button-state array.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Every real button (everything except the `Count` sentinel), in order.
    pub const ALL: [Self; Self::Count as usize] = [
        Self::Unbound,
        Self::A,
        Self::B,
        Self::X,
        Self::Y,
        Self::LeftStick,
        Self::RightStick,
        Self::LeftShoulder,
        Self::RightShoulder,
        Self::LeftTrigger,
        Self::RightTrigger,
        Self::DpadUp,
        Self::DpadDown,
        Self::DpadLeft,
        Self::DpadRight,
        Self::Minus,
        Self::Plus,
        Self::Guide,
        Self::Misc1,
        Self::Paddle1,
        Self::Paddle2,
        Self::Paddle3,
        Self::Paddle4,
        Self::Touchpad,
        Self::SingleLeftTrigger0,
        Self::SingleRightTrigger0,
        Self::SingleLeftTrigger1,
        Self::SingleRightTrigger1,
    ];
}

/// An abstract analog stick. Port of C# `StickInputId`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StickInputId {
    /// No stick bound.
    Unbound = 0,
    /// The left stick.
    Left,
    /// The right stick.
    Right,
    /// Sentinel: the number of sticks.
    Count,
}

impl StickInputId {
    /// The index of this stick into a stick-state array.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// A motion-data source. Port of C# `MotionInputId`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MotionInputId {
    /// Invalid / unset.
    Invalid = 0,
    /// The primary accelerometer.
    Accelerometer,
    /// The primary gyroscope.
    Gyroscope,
    /// The secondary accelerometer (dual Joy-Con).
    SecondAccelerometer,
    /// The secondary gyroscope (dual Joy-Con).
    SecondGyroscope,
}

/// A mouse button. Port of C# `MouseButton`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseButton {
    /// Button 1 (left).
    Button1 = 0,
    /// Button 2 (right).
    Button2,
    /// Button 3 (middle).
    Button3,
    /// Button 4.
    Button4,
    /// Button 5.
    Button5,
    /// Button 6.
    Button6,
    /// Button 7.
    Button7,
    /// Button 8.
    Button8,
    /// Button 9.
    Button9,
    /// Sentinel: the number of mouse buttons.
    Count,
}

impl MouseButton {
    /// The index of this button into a mouse-button-state array.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Every real mouse button (everything except the `Count` sentinel), in order.
    pub const ALL: [Self; Self::Count as usize] = [
        Self::Button1,
        Self::Button2,
        Self::Button3,
        Self::Button4,
        Self::Button5,
        Self::Button6,
        Self::Button7,
        Self::Button8,
        Self::Button9,
    ];
}

#[cfg(test)]
mod tests {
    use super::{GamepadButtonInputId, MouseButton, StickInputId};

    #[test]
    fn button_indices_and_count() {
        assert_eq!(GamepadButtonInputId::Unbound.index(), 0);
        assert_eq!(GamepadButtonInputId::A.index(), 1);
        assert_eq!(GamepadButtonInputId::Count as usize, 28);
        // Back/Start are aliases for Minus/Plus.
        assert_eq!(GamepadButtonInputId::BACK, GamepadButtonInputId::Minus);
        assert_eq!(GamepadButtonInputId::START, GamepadButtonInputId::Plus);
    }

    #[test]
    fn stick_and_mouse_counts() {
        assert_eq!(StickInputId::Count as usize, 3);
        assert_eq!(MouseButton::Count as usize, 9);
    }
}
