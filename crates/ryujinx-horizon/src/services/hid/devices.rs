// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The keyboard and mouse state the HID shared memory exposes. Port of C#
//! `Hid/Types/SharedMemory/Keyboard/KeyboardState` + `Mouse/MouseState`.
//!
//! Both are sampled states (like [`NpadCommonState`](super::npad::NpadCommonState))
//! written into their own [`RingLifo`](super::ring_lifo::RingLifo). The emulator
//! builds them each frame from the host keyboard/mouse snapshots.

use bitflags::bitflags;

use ryujinx_input::{
    Key, KeyboardStateSnapshot, MouseButton as HostMouseButton, MouseStateSnapshot,
};

use super::ring_lifo::SampledState;

bitflags! {
    /// Keyboard modifier flags in a [`KeyboardState`]. Port of C#
    /// `KeyboardModifier`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct KeyboardModifier: u64 {
        /// Either Control key.
        const CONTROL = 1 << 0;
        /// Either Shift key.
        const SHIFT = 1 << 1;
        /// The left Alt key.
        const LEFT_ALT = 1 << 2;
        /// The right Alt key.
        const RIGHT_ALT = 1 << 3;
        /// Either GUI / Win key.
        const GUI = 1 << 4;
        /// Caps Lock is active.
        const CAPS_LOCK = 1 << 8;
        /// Scroll Lock is active.
        const SCROLL_LOCK = 1 << 9;
        /// Num Lock is active.
        const NUM_LOCK = 1 << 10;
    }
}

bitflags! {
    /// Mouse button flags in a [`MouseState`]. Port of C# shared-memory
    /// `MouseButton`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct MouseButton: u32 {
        /// Left button.
        const LEFT = 1 << 0;
        /// Right button.
        const RIGHT = 1 << 1;
        /// Middle button.
        const MIDDLE = 1 << 2;
        /// Forward button.
        const FORWARD = 1 << 3;
        /// Back button.
        const BACK = 1 << 4;
    }
}

bitflags! {
    /// Mouse connection attributes in a [`MouseState`]. Port of C#
    /// `MouseAttribute`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct MouseAttribute: u32 {
        /// The mouse position is transferable between screens.
        const TRANSFERABLE = 1 << 0;
        /// The mouse is connected.
        const IS_CONNECTED = 1 << 1;
    }
}

/// One per-sample keyboard state. Port of C# `KeyboardState` (`Pack = 1`):
/// sampling number, modifier mask, and a 256-bit pressed-key bitmap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyboardState {
    /// The monotonic sampling number.
    pub sampling_number: u64,
    /// The active modifier keys.
    pub modifiers: KeyboardModifier,
    /// The pressed-key bitmap, indexed by HID usage code (256 bits = 4 `u64`).
    pub keys: [u64; 4],
}

impl KeyboardState {
    /// Wire size: sampling(8) + modifiers(8) + keys(32).
    pub const SIZE: usize = 48;
}

impl SampledState for KeyboardState {
    const OBJECT_SIZE: usize = Self::SIZE;

    fn sampling_number(&self) -> u64 {
        self.sampling_number
    }

    fn write_object(&self, out: &mut [u8]) {
        out[0..8].copy_from_slice(&self.sampling_number.to_le_bytes());
        out[8..16].copy_from_slice(&self.modifiers.bits().to_le_bytes());
        for (i, word) in self.keys.iter().enumerate() {
            out[16 + i * 8..24 + i * 8].copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// One per-sample mouse state. Port of C# `MouseState` (`Pack = 1`): sampling
/// number, absolute + delta position, wheel deltas, buttons, and attributes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MouseState {
    /// The monotonic sampling number.
    pub sampling_number: u64,
    /// Absolute X.
    pub x: i32,
    /// Absolute Y.
    pub y: i32,
    /// X delta since the last sample.
    pub delta_x: i32,
    /// Y delta since the last sample.
    pub delta_y: i32,
    /// Horizontal wheel delta.
    pub wheel_delta_x: i32,
    /// Vertical wheel delta.
    pub wheel_delta_y: i32,
    /// The pressed buttons.
    pub buttons: MouseButton,
    /// The connection attributes.
    pub attributes: MouseAttribute,
}

impl MouseState {
    /// Wire size: sampling(8) + 6 ints(24) + buttons(4) + attributes(4).
    pub const SIZE: usize = 40;
}

impl SampledState for MouseState {
    const OBJECT_SIZE: usize = Self::SIZE;

    fn write_object(&self, out: &mut [u8]) {
        out[0..8].copy_from_slice(&self.sampling_number.to_le_bytes());
        out[8..12].copy_from_slice(&self.x.to_le_bytes());
        out[12..16].copy_from_slice(&self.y.to_le_bytes());
        out[16..20].copy_from_slice(&self.delta_x.to_le_bytes());
        out[20..24].copy_from_slice(&self.delta_y.to_le_bytes());
        out[24..28].copy_from_slice(&self.wheel_delta_x.to_le_bytes());
        out[28..32].copy_from_slice(&self.wheel_delta_y.to_le_bytes());
        out[32..36].copy_from_slice(&self.buttons.bits().to_le_bytes());
        out[36..40].copy_from_slice(&self.attributes.bits().to_le_bytes());
    }

    fn sampling_number(&self) -> u64 {
        self.sampling_number
    }
}

/// One finger contact on the Switch capacitive touchscreen.
///
/// Port of C# `TouchState` (0x28 bytes, `Pack = 1`): `delta_time`(8),
/// `attributes`(4), `finger_id`(4), `x`(4), `y`(4), `diameter_x`(4),
/// `diameter_y`(4), `angle`(4), `_reserved`(4).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TouchPoint {
    /// Time delta since previous sample (ns).
    pub delta_time: u64,
    /// Touch attributes (bit 0 = start, bit 1 = end).
    pub attributes: u32,
    /// Finger identifier (`0..16`).
    pub finger_id: u32,
    /// Screen X coordinate (`0..1280`).
    pub x: u32,
    /// Screen Y coordinate (`0..720`).
    pub y: u32,
    /// Contact ellipse X diameter.
    pub diameter_x: u32,
    /// Contact ellipse Y diameter.
    pub diameter_y: u32,
    /// Contact rotation angle (degrees).
    pub angle: i32,
}

impl TouchPoint {
    /// Wire size of one `TouchState` entry.
    pub const SIZE: usize = 0x28;

    fn write_into(&self, out: &mut [u8]) {
        out[0..8].copy_from_slice(&self.delta_time.to_le_bytes());
        out[8..12].copy_from_slice(&self.attributes.to_le_bytes());
        out[12..16].copy_from_slice(&self.finger_id.to_le_bytes());
        out[16..20].copy_from_slice(&self.x.to_le_bytes());
        out[20..24].copy_from_slice(&self.y.to_le_bytes());
        out[24..28].copy_from_slice(&self.diameter_x.to_le_bytes());
        out[28..32].copy_from_slice(&self.diameter_y.to_le_bytes());
        out[32..36].copy_from_slice(&self.angle.to_le_bytes());
        // out[36..40] reserved (zero).
    }
}

/// One per-sample touch-screen state.
///
/// Port of C# `TouchScreenState` (0x290 bytes: sampling number, touch count,
/// reserved, then 16 `TouchState` slots of 0x28).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TouchScreenState {
    /// The monotonic sampling number.
    pub sampling_number: u64,
    /// The number of active touches (`0..=16`).
    pub touches_count: i32,
    /// Active touch contacts (`0..touches_count` valid).
    pub touches: [TouchPoint; 16],
}

impl SampledState for TouchScreenState {
    // sampling(8) + count(4) + reserved(4) + 16 * TouchState(0x28).
    const OBJECT_SIZE: usize = 0x290;

    fn sampling_number(&self) -> u64 {
        self.sampling_number
    }

    fn write_object(&self, out: &mut [u8]) {
        out[0..8].copy_from_slice(&self.sampling_number.to_le_bytes());
        out[8..12].copy_from_slice(&self.touches_count.to_le_bytes());
        let count = usize::try_from(self.touches_count).unwrap_or(0).min(16);
        for (i, pt) in self.touches.iter().take(count).enumerate() {
            let base = 16 + i * TouchPoint::SIZE;
            pt.write_into(&mut out[base..base + TouchPoint::SIZE]);
        }
    }
}

/// One per-sample debug-pad state. Port of C# `DebugPadState` (0x20 bytes).
/// Never driven by real input (C# `DebugPadDevice.Update` writes empty samples
/// each frame).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DebugPadState {
    /// The monotonic sampling number.
    pub sampling_number: u64,
}

impl SampledState for DebugPadState {
    // sampling(8) + attributes(4) + buttons(4) + stick R(8) + stick L(8).
    const OBJECT_SIZE: usize = 0x20;

    fn sampling_number(&self) -> u64 {
        self.sampling_number
    }

    fn write_object(&self, out: &mut [u8]) {
        out[0..8].copy_from_slice(&self.sampling_number.to_le_bytes());
        // attributes/buttons/sticks stay zeroed (no debug-pad input).
    }
}

/// The active modifier mask for a host keyboard snapshot.
fn modifiers_of(snapshot: &KeyboardStateSnapshot) -> KeyboardModifier {
    let mut modifiers = KeyboardModifier::empty();
    let set = |m: &mut KeyboardModifier, flag, pressed| {
        if pressed {
            *m |= flag;
        }
    };
    set(
        &mut modifiers,
        KeyboardModifier::CONTROL,
        snapshot.is_pressed(Key::ControlLeft) || snapshot.is_pressed(Key::ControlRight),
    );
    set(
        &mut modifiers,
        KeyboardModifier::SHIFT,
        snapshot.is_pressed(Key::ShiftLeft) || snapshot.is_pressed(Key::ShiftRight),
    );
    set(
        &mut modifiers,
        KeyboardModifier::LEFT_ALT,
        snapshot.is_pressed(Key::AltLeft),
    );
    set(
        &mut modifiers,
        KeyboardModifier::RIGHT_ALT,
        snapshot.is_pressed(Key::AltRight),
    );
    set(
        &mut modifiers,
        KeyboardModifier::GUI,
        snapshot.is_pressed(Key::WinLeft) || snapshot.is_pressed(Key::WinRight),
    );
    set(
        &mut modifiers,
        KeyboardModifier::CAPS_LOCK,
        snapshot.is_pressed(Key::CapsLock),
    );
    set(
        &mut modifiers,
        KeyboardModifier::SCROLL_LOCK,
        snapshot.is_pressed(Key::ScrollLock),
    );
    set(
        &mut modifiers,
        KeyboardModifier::NUM_LOCK,
        snapshot.is_pressed(Key::NumLock),
    );
    modifiers
}

/// Builds a keyboard state from a host snapshot with `sampling_number`.
///
/// The modifier mask is mapped; the per-key HID-usage bitmap is a follow-up (the
/// software-keyboard applet is the usual text-input path), so `keys` is empty.
#[must_use]
pub fn keyboard_state(snapshot: &KeyboardStateSnapshot, sampling_number: u64) -> KeyboardState {
    KeyboardState {
        sampling_number,
        modifiers: modifiers_of(snapshot),
        keys: [0; 4],
    }
}

/// Builds a mouse state from a host snapshot with `sampling_number`.
#[must_use]
pub fn mouse_state(snapshot: &MouseStateSnapshot, sampling_number: u64) -> MouseState {
    // C# `NpadManager` casts the host position/scroll with `(int)`, which
    // TRUNCATES toward zero rather than rounding.
    let to_int = |value: f32| num_traits::cast::<f32, i32>(value.trunc()).unwrap_or(0);
    let mut buttons = MouseButton::empty();
    if snapshot.is_pressed(HostMouseButton::Button1) {
        buttons |= MouseButton::LEFT;
    }
    if snapshot.is_pressed(HostMouseButton::Button2) {
        buttons |= MouseButton::RIGHT;
    }
    if snapshot.is_pressed(HostMouseButton::Button3) {
        buttons |= MouseButton::MIDDLE;
    }
    MouseState {
        sampling_number,
        x: to_int(snapshot.position.0),
        y: to_int(snapshot.position.1),
        delta_x: 0,
        delta_y: 0,
        wheel_delta_x: to_int(snapshot.scroll.0),
        wheel_delta_y: to_int(snapshot.scroll.1),
        buttons,
        attributes: MouseAttribute::TRANSFERABLE | MouseAttribute::IS_CONNECTED,
    }
}

#[cfg(test)]
mod tests {
    use super::{KeyboardModifier, MouseButton, keyboard_state, mouse_state};
    use crate::services::hid::ring_lifo::SampledState;
    use ryujinx_input::{
        Key, KeyboardStateSnapshot, MouseButton as HostMouseButton, MouseStateSnapshot,
    };

    #[test]
    fn keyboard_modifiers_map() {
        let mut snapshot = KeyboardStateSnapshot::default();
        snapshot.set_pressed(Key::ShiftLeft, true);
        snapshot.set_pressed(Key::ControlRight, true);
        let state = keyboard_state(&snapshot, 3);
        assert_eq!(state.sampling_number, 3);
        assert!(state.modifiers.contains(KeyboardModifier::SHIFT));
        assert!(state.modifiers.contains(KeyboardModifier::CONTROL));
        assert!(!state.modifiers.contains(KeyboardModifier::GUI));
        assert_eq!(super::KeyboardState::OBJECT_SIZE, 48);
    }

    #[test]
    fn mouse_state_maps_position_and_buttons() {
        let mut snapshot = MouseStateSnapshot::default();
        snapshot.position = (12.0, 34.0);
        snapshot.scroll = (0.0, 2.0);
        snapshot.set_pressed(HostMouseButton::Button1, true);
        let state = mouse_state(&snapshot, 9);
        assert_eq!((state.x, state.y), (12, 34));
        assert_eq!(state.wheel_delta_y, 2);
        assert!(state.buttons.contains(MouseButton::LEFT));
        assert!(!state.buttons.contains(MouseButton::RIGHT));
        assert_eq!(super::MouseState::OBJECT_SIZE, 40);

        // The host position is cast with C# `(int)` semantics: truncate toward
        // zero, never round. 12.9 -> 12 (rounding would give 13); -3.9 -> -3.
        let mut frac = MouseStateSnapshot::default();
        frac.position = (12.9, -3.9);
        let state = mouse_state(&frac, 1);
        assert_eq!((state.x, state.y), (12, -3));
    }
}
