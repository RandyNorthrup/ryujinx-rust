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
        out[36..40].fill(0);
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
        out[12..16].fill(0);
        let count = usize::try_from(self.touches_count).unwrap_or(0).min(16);
        for (i, pt) in self.touches.iter().take(count).enumerate() {
            let base = 16 + i * TouchPoint::SIZE;
            pt.write_into(&mut out[base..base + TouchPoint::SIZE]);
        }
        let tail = 16 + count * TouchPoint::SIZE;
        out[tail..Self::OBJECT_SIZE].fill(0);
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
        out[8..Self::OBJECT_SIZE].fill(0);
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

/// Maps a [`Key`] to its standard USB HID Keyboard/Keypad Page (`0x07`) usage code.
const fn key_to_hid_usage(key: Key) -> Option<u8> {
    match key {
        Key::A => Some(0x04),
        Key::B => Some(0x05),
        Key::C => Some(0x06),
        Key::D => Some(0x07),
        Key::E => Some(0x08),
        Key::F => Some(0x09),
        Key::G => Some(0x0A),
        Key::H => Some(0x0B),
        Key::I => Some(0x0C),
        Key::J => Some(0x0D),
        Key::K => Some(0x0E),
        Key::L => Some(0x0F),
        Key::M => Some(0x10),
        Key::N => Some(0x11),
        Key::O => Some(0x12),
        Key::P => Some(0x13),
        Key::Q => Some(0x14),
        Key::R => Some(0x15),
        Key::S => Some(0x16),
        Key::T => Some(0x17),
        Key::U => Some(0x18),
        Key::V => Some(0x19),
        Key::W => Some(0x1A),
        Key::X => Some(0x1B),
        Key::Y => Some(0x1C),
        Key::Z => Some(0x1D),
        Key::Number1 => Some(0x1E),
        Key::Number2 => Some(0x1F),
        Key::Number3 => Some(0x20),
        Key::Number4 => Some(0x21),
        Key::Number5 => Some(0x22),
        Key::Number6 => Some(0x23),
        Key::Number7 => Some(0x24),
        Key::Number8 => Some(0x25),
        Key::Number9 => Some(0x26),
        Key::Number0 => Some(0x27),
        Key::Enter => Some(0x28),
        Key::Escape => Some(0x29),
        Key::BackSpace => Some(0x2A),
        Key::Tab => Some(0x2B),
        Key::Space => Some(0x2C),
        Key::Minus => Some(0x2D),
        Key::Plus => Some(0x2E),
        Key::BracketLeft => Some(0x2F),
        Key::BracketRight => Some(0x30),
        Key::BackSlash => Some(0x31),
        Key::Semicolon => Some(0x33),
        Key::Quote => Some(0x34),
        Key::Grave | Key::Tilde => Some(0x35),
        Key::Comma => Some(0x36),
        Key::Period => Some(0x37),
        Key::Slash => Some(0x38),
        Key::CapsLock => Some(0x39),
        Key::F1 => Some(0x3A),
        Key::F2 => Some(0x3B),
        Key::F3 => Some(0x3C),
        Key::F4 => Some(0x3D),
        Key::F5 => Some(0x3E),
        Key::F6 => Some(0x3F),
        Key::F7 => Some(0x40),
        Key::F8 => Some(0x41),
        Key::F9 => Some(0x42),
        Key::F10 => Some(0x43),
        Key::F11 => Some(0x44),
        Key::F12 => Some(0x45),
        Key::PrintScreen => Some(0x46),
        Key::ScrollLock => Some(0x47),
        Key::Pause => Some(0x48),
        Key::Insert => Some(0x49),
        Key::Home => Some(0x4A),
        Key::PageUp => Some(0x4B),
        Key::Delete => Some(0x4C),
        Key::End => Some(0x4D),
        Key::PageDown => Some(0x4E),
        Key::Right => Some(0x4F),
        Key::Left => Some(0x50),
        Key::Down => Some(0x51),
        Key::Up => Some(0x52),
        Key::NumLock => Some(0x53),
        Key::KeypadDivide => Some(0x54),
        Key::KeypadMultiply => Some(0x55),
        Key::KeypadSubtract => Some(0x56),
        Key::KeypadAdd => Some(0x57),
        Key::KeypadEnter => Some(0x58),
        Key::Keypad1 => Some(0x59),
        Key::Keypad2 => Some(0x5A),
        Key::Keypad3 => Some(0x5B),
        Key::Keypad4 => Some(0x5C),
        Key::Keypad5 => Some(0x5D),
        Key::Keypad6 => Some(0x5E),
        Key::Keypad7 => Some(0x5F),
        Key::Keypad8 => Some(0x60),
        Key::Keypad9 => Some(0x61),
        Key::Keypad0 => Some(0x62),
        Key::KeypadDecimal => Some(0x63),
        Key::Menu => Some(0x65),
        Key::F13 => Some(0x68),
        Key::F14 => Some(0x69),
        Key::F15 => Some(0x6A),
        Key::F16 => Some(0x6B),
        Key::F17 => Some(0x6C),
        Key::F18 => Some(0x6D),
        Key::F19 => Some(0x6E),
        Key::F20 => Some(0x6F),
        Key::F21 => Some(0x70),
        Key::F22 => Some(0x71),
        Key::F23 => Some(0x72),
        Key::F24 => Some(0x73),
        Key::Clear => Some(0x9C),
        Key::ControlLeft => Some(0xE0),
        Key::ShiftLeft => Some(0xE1),
        Key::AltLeft => Some(0xE2),
        Key::WinLeft => Some(0xE3),
        Key::ControlRight => Some(0xE4),
        Key::ShiftRight => Some(0xE5),
        Key::AltRight => Some(0xE6),
        Key::WinRight => Some(0xE7),
        _ => None,
    }
}

/// Builds a keyboard state from a host snapshot with `sampling_number`, populating
/// both the modifier mask and the full 256-bit USB HID usage bitmap.
#[must_use]
pub fn keyboard_state(snapshot: &KeyboardStateSnapshot, sampling_number: u64) -> KeyboardState {
    let mut keys = [0u64; 4];
    for &key in &Key::ALL {
        if snapshot.is_pressed(key) {
            if let Some(usage) = key_to_hid_usage(key) {
                let word = usize::from(usage >> 6);
                let bit = u32::from(usage & 63);
                keys[word] |= 1u64 << bit;
            }
        }
    }
    KeyboardState {
        sampling_number,
        modifiers: modifiers_of(snapshot),
        keys,
    }
}

/// Builds a mouse state from a host snapshot with optional optical delta.
///
/// Accepts `sampling_number`, optional previous position `(prev_x, prev_y)`,
/// and optional raw optical relative delta `(raw_dx, raw_dy)` (used by Switch 2
/// Joy-Con 2 Optical Mouse so edge-clamping `(x, y)` never zeroes out
/// continuous FPS turning deltas).
#[must_use]
pub fn mouse_state_with_delta(
    snapshot: &MouseStateSnapshot,
    sampling_number: u64,
    prev_pos: Option<(i32, i32)>,
    extra_delta: Option<(i32, i32)>,
) -> MouseState {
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
    if snapshot.is_pressed(HostMouseButton::Button4) {
        buttons |= MouseButton::BACK;
    }
    if snapshot.is_pressed(HostMouseButton::Button5) {
        buttons |= MouseButton::FORWARD;
    }
    let x = to_int(snapshot.position.0);
    let y = to_int(snapshot.position.1);
    let (delta_x, delta_y) = extra_delta.unwrap_or_else(|| {
        prev_pos.map_or((0, 0), |(px, py)| {
            (x.saturating_sub(px), y.saturating_sub(py))
        })
    });
    MouseState {
        sampling_number,
        x,
        y,
        delta_x,
        delta_y,
        wheel_delta_x: to_int(snapshot.scroll.0),
        wheel_delta_y: to_int(snapshot.scroll.1),
        buttons,
        attributes: MouseAttribute::TRANSFERABLE | MouseAttribute::IS_CONNECTED,
    }
}

/// Builds a mouse state from a host snapshot with `sampling_number` and optional
/// previous position `(prev_x, prev_y)` to compute per-sample cursor deltas.
#[must_use]
pub fn mouse_state_with_prev(
    snapshot: &MouseStateSnapshot,
    sampling_number: u64,
    prev_pos: Option<(i32, i32)>,
) -> MouseState {
    mouse_state_with_delta(snapshot, sampling_number, prev_pos, None)
}

/// Builds a mouse state from a host snapshot with `sampling_number`.
#[must_use]
pub fn mouse_state(snapshot: &MouseStateSnapshot, sampling_number: u64) -> MouseState {
    mouse_state_with_prev(snapshot, sampling_number, None)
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
