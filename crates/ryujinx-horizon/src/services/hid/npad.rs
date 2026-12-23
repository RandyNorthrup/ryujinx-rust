// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The npad input-state types the HID shared memory exposes.
//!
//! Port of C# `Hid/Types/SharedMemory/Npad` (`NpadCommonState`,
//! `AnalogStickState`, `NpadButton`, `NpadAttribute`, `SixAxisSensorState`,
//! `DeviceType`, `NpadSystemProperties`, colors, `AppletFooterUiType`).
//!
//! `NpadCommonState` is the per-sample controller state a guest reads: the
//! pressed-button mask, the two analog sticks, and connection attributes. The
//! emulator builds it each frame from host input and writes it into the npad's
//! [`super::ring_lifo::RingLifo`].

use bitflags::bitflags;

use super::ring_lifo::SampledState;

bitflags! {
    /// The device kind(s) an npad exposes. Port of C# `DeviceType`
    /// (`Types/SharedMemory/Npad/DeviceType.cs`), written into
    /// `NpadInternalState.DeviceType` on connect.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct DeviceType: u32 {
        /// Pro Controller.
        const FULL_KEY = 1 << 0;
        /// Debug pad.
        const DEBUG_PAD = 1 << 1;
        /// Handheld left Joy-Con rail.
        const HANDHELD_LEFT = 1 << 2;
        /// Handheld right Joy-Con rail.
        const HANDHELD_RIGHT = 1 << 3;
        /// Detached left Joy-Con.
        const JOY_LEFT = 1 << 4;
        /// Detached right Joy-Con.
        const JOY_RIGHT = 1 << 5;
        /// Poké Ball Plus.
        const PALMA = 1 << 6;
        /// System controller.
        const SYSTEM = 1 << 31;
    }
}

bitflags! {
    /// Static npad capability/power flags. Port of C# `NpadSystemProperties`
    /// (`Types/SharedMemory/Npad/NpadSystemProperties.cs`, a `ulong`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct NpadSystemProperties: u64 {
        /// The dual pair is charging.
        const IS_CHARGING_JOY_DUAL = 1 << 0;
        /// The left Joy-Con is charging.
        const IS_CHARGING_JOY_LEFT = 1 << 1;
        /// The right Joy-Con is charging.
        const IS_CHARGING_JOY_RIGHT = 1 << 2;
        /// The dual pair is powered.
        const IS_POWERED_JOY_DUAL = 1 << 3;
        /// The left Joy-Con is powered.
        const IS_POWERED_JOY_LEFT = 1 << 4;
        /// The right Joy-Con is powered.
        const IS_POWERED_JOY_RIGHT = 1 << 5;
        /// A/B/X/Y-oriented buttons are present.
        const IS_ABXY_BUTTON_ORIENTED = 1 << 11;
        /// SL/SR-oriented buttons are present.
        const IS_SL_SR_BUTTON_ORIENTED = 1 << 12;
        /// The + button is present.
        const IS_PLUS_AVAILABLE = 1 << 13;
        /// The - button is present.
        const IS_MINUS_AVAILABLE = 1 << 14;
        /// Directional buttons are present.
        const IS_DIRECTIONAL_BUTTONS_AVAILABLE = 1 << 15;
    }
}

bitflags! {
    /// Six-axis sample attributes. Port of C# `SixAxisSensorAttribute`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct SixAxisSensorAttribute: u32 {
        /// The sensor is connected.
        const IS_CONNECTED = 1 << 0;
        /// The sample was interpolated.
        const IS_INTERPOLATED = 1 << 1;
    }
}

/// `NpadJoyAssignmentMode` values (C# enum): both Joy-Cons drive one npad.
pub const JOY_ASSIGNMENT_DUAL: u32 = 0;
/// `NpadJoyAssignmentMode::Single`: each Joy-Con is its own npad.
pub const JOY_ASSIGNMENT_SINGLE: u32 = 1;

/// The C# `NpadColor` values `NpadDevices.SetupNpad` writes (RGB, one per part).
pub mod npad_color {
    /// `NpadColor.BodyGray`.
    pub const BODY_GRAY: u32 = 0x0082_8282;
    /// `NpadColor.ButtonGray`.
    pub const BUTTON_GRAY: u32 = 0x000F_0F0F;
    /// `NpadColor.BodyNeonBlue` (left Joy-Con default).
    pub const BODY_NEON_BLUE: u32 = 0x000A_B9E6;
    /// `NpadColor.BodyNeonRed` (right Joy-Con default).
    pub const BODY_NEON_RED: u32 = 0x00FF_3C28;
}

/// C# `AppletFooterUiType` values `SetupNpad` assigns (a `u8` enum).
pub mod applet_footer_ui_type {
    /// No footer UI.
    pub const NONE: u8 = 0;
    /// Handheld with a left Joy-Con only.
    pub const HANDHELD_JOY_CON_LEFT_ONLY: u8 = 2;
    /// Handheld with a right Joy-Con only.
    pub const HANDHELD_JOY_CON_RIGHT_ONLY: u8 = 3;
    /// Handheld with both Joy-Cons attached.
    pub const HANDHELD_JOY_CON_LEFT_JOY_CON_RIGHT: u8 = 4;
    /// Detached dual Joy-Cons.
    pub const JOY_DUAL: u8 = 5;
    /// Detached dual, left only.
    pub const JOY_DUAL_LEFT_ONLY: u8 = 6;
    /// Detached dual, right only.
    pub const JOY_DUAL_RIGHT_ONLY: u8 = 7;
    /// Pro Controller.
    pub const SWITCH_PRO_CONTROLLER: u8 = 12;
}

/// `NpadBatteryLevel.Percent100` (levels are 0..=4 quarters).
pub const BATTERY_PERCENT_100: u32 = 4;

bitflags! {
    /// The pressed-button mask in an npad state sample. Port of C# `NpadButton`
    /// (the same bit layout as `ControllerKeys`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct NpadButton: u64 {
        /// The A button.
        const A = 1 << 0;
        /// The B button.
        const B = 1 << 1;
        /// The X button.
        const X = 1 << 2;
        /// The Y button.
        const Y = 1 << 3;
        /// Left-stick click.
        const L_STICK = 1 << 4;
        /// Right-stick click.
        const R_STICK = 1 << 5;
        /// The L shoulder.
        const L = 1 << 6;
        /// The R shoulder.
        const R = 1 << 7;
        /// The ZL trigger.
        const ZL = 1 << 8;
        /// The ZR trigger.
        const ZR = 1 << 9;
        /// The + button.
        const PLUS = 1 << 10;
        /// The - button.
        const MINUS = 1 << 11;
        /// D-pad left.
        const DPAD_LEFT = 1 << 12;
        /// D-pad up.
        const DPAD_UP = 1 << 13;
        /// D-pad right.
        const DPAD_RIGHT = 1 << 14;
        /// D-pad down.
        const DPAD_DOWN = 1 << 15;
        /// Left stick tilted left.
        const L_STICK_LEFT = 1 << 16;
        /// Left stick tilted up.
        const L_STICK_UP = 1 << 17;
        /// Left stick tilted right.
        const L_STICK_RIGHT = 1 << 18;
        /// Left stick tilted down.
        const L_STICK_DOWN = 1 << 19;
        /// Right stick tilted left.
        const R_STICK_LEFT = 1 << 20;
        /// Right stick tilted up.
        const R_STICK_UP = 1 << 21;
        /// Right stick tilted right.
        const R_STICK_RIGHT = 1 << 22;
        /// Right stick tilted down.
        const R_STICK_DOWN = 1 << 23;
        /// Single-Joy-Con left SL.
        const SL_LEFT = 1 << 24;
        /// Single-Joy-Con left SR.
        const SR_LEFT = 1 << 25;
        /// Single-Joy-Con right SL.
        const SL_RIGHT = 1 << 26;
        /// Single-Joy-Con right SR.
        const SR_RIGHT = 1 << 27;
        /// Palma / Poké Ball Plus verification bit.
        const VERIFICATION = 1 << 29;
        /// Handheld left B bit.
        const HANDHELD_LEFT_B = 1 << 30;
        /// N64 C-Left button.
        const LAGON_C_LEFT = 1 << 31;
        /// N64 C-Up button.
        const LAGON_C_UP = 1 << 32;
        /// N64 C-Right button.
        const LAGON_C_RIGHT = 1 << 33;
        /// N64 C-Down button.
        const LAGON_C_DOWN = 1 << 34;
        /// Switch 2 Joy-Con 2 / Pro 2 `C` (GameChat) button.
        const C = 1 << 36;
        /// Switch 2 Pro Controller 2 / Grip rear left (`GL`) button.
        const GL = 1 << 37;
        /// Switch 2 Pro Controller 2 / Grip rear right (`GR`) button.
        const GR = 1 << 38;
    }
}

bitflags! {
    /// Connection attributes in an npad state sample. Port of C# `NpadAttribute`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct NpadAttribute: u32 {
        /// The controller is connected.
        const IS_CONNECTED = 1 << 0;
        /// The controller is wired.
        const IS_WIRED = 1 << 1;
        /// The left half is connected.
        const IS_LEFT_CONNECTED = 1 << 2;
        /// The left half is wired.
        const IS_LEFT_WIRED = 1 << 3;
        /// The right half is connected.
        const IS_RIGHT_CONNECTED = 1 << 4;
        /// The right half is wired.
        const IS_RIGHT_WIRED = 1 << 5;
    }
}

/// One analog stick's position. Port of C# `AnalogStickState` (two `i32`s, each
/// roughly `-32767..=32767`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnalogStickState {
    /// The horizontal axis.
    pub x: i32,
    /// The vertical axis.
    pub y: i32,
}

impl AnalogStickState {
    /// Wire size of the struct.
    pub const SIZE: usize = 8;

    /// Serializes the stick into the start of `out`.
    pub fn write_into(self, out: &mut [u8]) {
        out[0..4].copy_from_slice(&self.x.to_le_bytes());
        out[4..8].copy_from_slice(&self.y.to_le_bytes());
    }
}

/// One per-sample npad controller state. Port of C# `NpadCommonState`
/// (`Pack = 1`): sampling number, buttons, both sticks, and attributes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NpadCommonState {
    /// The monotonic sampling number.
    pub sampling_number: u64,
    /// The pressed-button mask.
    pub buttons: NpadButton,
    /// The left analog stick.
    pub analog_stick_l: AnalogStickState,
    /// The right analog stick.
    pub analog_stick_r: AnalogStickState,
    /// The connection attributes.
    pub attributes: NpadAttribute,
}

impl NpadCommonState {
    /// Wire size: sampling(8) + buttons(8) + 2 sticks(16) + attributes(4) +
    /// reserved(4).
    pub const SIZE: usize = 40;
}

impl SampledState for NpadCommonState {
    // The full object, including its own leading sampling number.
    const OBJECT_SIZE: usize = Self::SIZE;

    fn sampling_number(&self) -> u64 {
        self.sampling_number
    }

    fn write_object(&self, out: &mut [u8]) {
        out[0..8].copy_from_slice(&self.sampling_number.to_le_bytes());
        out[8..16].copy_from_slice(&self.buttons.bits().to_le_bytes());
        self.analog_stick_l.write_into(&mut out[16..24]);
        self.analog_stick_r.write_into(&mut out[24..32]);
        out[32..36].copy_from_slice(&self.attributes.bits().to_le_bytes());
        out[36..40].fill(0);
    }
}

/// One per-sample six-axis (motion) state.
///
/// Port of C# `SixAxisSensorState` (`Pack = 1`, 0x60 bytes). Note the field
/// order: `DeltaTime` comes FIRST; the sampling number lives at offset 8 (C#
/// `ISampledDataStruct` special-cases this type's sampling-number offset).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SixAxisSensorState {
    /// Time delta since the previous sample.
    pub delta_time: u64,
    /// The monotonic sampling number (at byte offset 8, after `delta_time`).
    pub sampling_number: u64,
    /// Accelerometer vector.
    pub acceleration: [f32; 3],
    /// Gyroscope vector.
    pub angular_velocity: [f32; 3],
    /// Integrated rotation angles.
    pub angle: [f32; 3],
    /// 3x3 orientation matrix.
    pub direction: [f32; 9],
    /// Connection/interpolation attributes.
    pub attributes: SixAxisSensorAttribute,
}

impl SixAxisSensorState {
    /// Wire size: delta(8) + sampling(8) + 3 vectors(36) + matrix(36) +
    /// attributes(4) + reserved(4).
    pub const SIZE: usize = 0x60;
}

impl SampledState for SixAxisSensorState {
    const OBJECT_SIZE: usize = Self::SIZE;

    fn sampling_number(&self) -> u64 {
        self.sampling_number
    }

    fn write_object(&self, out: &mut [u8]) {
        out[0..8].copy_from_slice(&self.delta_time.to_le_bytes());
        out[8..16].copy_from_slice(&self.sampling_number.to_le_bytes());
        let mut offset = 16;
        for f in self
            .acceleration
            .iter()
            .chain(&self.angular_velocity)
            .chain(&self.angle)
            .chain(&self.direction)
        {
            out[offset..offset + 4].copy_from_slice(&f.to_le_bytes());
            offset += 4;
        }
        out[offset..offset + 4].copy_from_slice(&self.attributes.bits().to_le_bytes());
        out[offset + 4..Self::OBJECT_SIZE].fill(0);
    }
}

/// One GameCube-trigger sample.
///
/// Port of C# `NpadGcTriggerState` (0x10 bytes). The `GcTrigger` ring exists
/// in every npad block but C# `NpadDevices` never writes samples into it; it
/// is serialized as a freshly-created (empty) ring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NpadGcTriggerState {
    /// The monotonic sampling number.
    pub sampling_number: u64,
    /// Left analog trigger.
    pub trigger_l: u32,
    /// Right analog trigger.
    pub trigger_r: u32,
}

impl SampledState for NpadGcTriggerState {
    const OBJECT_SIZE: usize = 0x10;

    fn sampling_number(&self) -> u64 {
        self.sampling_number
    }

    fn write_object(&self, out: &mut [u8]) {
        out[0..8].copy_from_slice(&self.sampling_number.to_le_bytes());
        out[8..12].copy_from_slice(&self.trigger_l.to_le_bytes());
        out[12..16].copy_from_slice(&self.trigger_r.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::{AnalogStickState, NpadAttribute, NpadButton, NpadCommonState};
    use crate::services::hid::ring_lifo::SampledState;

    #[test]
    fn button_bits_match_layout() {
        assert_eq!(NpadButton::A.bits(), 1);
        assert_eq!(NpadButton::ZL.bits(), 1 << 8);
        assert_eq!(NpadButton::SR_RIGHT.bits(), 1 << 27);
    }

    #[test]
    fn common_state_serializes_object() {
        let state = NpadCommonState {
            sampling_number: 5,
            buttons: NpadButton::A | NpadButton::ZR,
            analog_stick_l: AnalogStickState { x: 100, y: -200 },
            analog_stick_r: AnalogStickState { x: 1, y: 2 },
            attributes: NpadAttribute::IS_CONNECTED | NpadAttribute::IS_WIRED,
        };
        assert_eq!(NpadCommonState::OBJECT_SIZE, 40);

        let mut out = [0u8; NpadCommonState::OBJECT_SIZE];
        state.write_object(&mut out);
        assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), 5); // object's sampling number
        assert_eq!(
            u64::from_le_bytes(out[8..16].try_into().unwrap()),
            (1 | (1 << 9))
        ); // buttons
        assert_eq!(i32::from_le_bytes(out[16..20].try_into().unwrap()), 100); // stick L x
        assert_eq!(i32::from_le_bytes(out[20..24].try_into().unwrap()), -200); // stick L y
        assert_eq!(u32::from_le_bytes(out[32..36].try_into().unwrap()), 0b11); // attributes
    }
}
