// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The keyboard key identifier. Port of C# `Ryujinx.Input.Key`.

/// A keyboard key. `Count` is a sentinel = the number of keys (the size of a
/// key-state array), `Unbound` means no key bound, `Unknown` an unmapped key.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
    /// An unmapped / unknown key.
    Unknown = 0,
    /// The `ShiftLeft` key.
    ShiftLeft,
    /// The `ShiftRight` key.
    ShiftRight,
    /// The `ControlLeft` key.
    ControlLeft,
    /// The `ControlRight` key.
    ControlRight,
    /// The `AltLeft` key.
    AltLeft,
    /// The `AltRight` key.
    AltRight,
    /// The `WinLeft` key.
    WinLeft,
    /// The `WinRight` key.
    WinRight,
    /// The `Menu` key.
    Menu,
    /// The `F1` key.
    F1,
    /// The `F2` key.
    F2,
    /// The `F3` key.
    F3,
    /// The `F4` key.
    F4,
    /// The `F5` key.
    F5,
    /// The `F6` key.
    F6,
    /// The `F7` key.
    F7,
    /// The `F8` key.
    F8,
    /// The `F9` key.
    F9,
    /// The `F10` key.
    F10,
    /// The `F11` key.
    F11,
    /// The `F12` key.
    F12,
    /// The `F13` key.
    F13,
    /// The `F14` key.
    F14,
    /// The `F15` key.
    F15,
    /// The `F16` key.
    F16,
    /// The `F17` key.
    F17,
    /// The `F18` key.
    F18,
    /// The `F19` key.
    F19,
    /// The `F20` key.
    F20,
    /// The `F21` key.
    F21,
    /// The `F22` key.
    F22,
    /// The `F23` key.
    F23,
    /// The `F24` key.
    F24,
    /// The `F25` key.
    F25,
    /// The `F26` key.
    F26,
    /// The `F27` key.
    F27,
    /// The `F28` key.
    F28,
    /// The `F29` key.
    F29,
    /// The `F30` key.
    F30,
    /// The `F31` key.
    F31,
    /// The `F32` key.
    F32,
    /// The `F33` key.
    F33,
    /// The `F34` key.
    F34,
    /// The `F35` key.
    F35,
    /// The `Up` key.
    Up,
    /// The `Down` key.
    Down,
    /// The `Left` key.
    Left,
    /// The `Right` key.
    Right,
    /// The `Enter` key.
    Enter,
    /// The `Escape` key.
    Escape,
    /// The `Space` key.
    Space,
    /// The `Tab` key.
    Tab,
    /// The `BackSpace` key.
    BackSpace,
    /// The `Insert` key.
    Insert,
    /// The `Delete` key.
    Delete,
    /// The `PageUp` key.
    PageUp,
    /// The `PageDown` key.
    PageDown,
    /// The `Home` key.
    Home,
    /// The `End` key.
    End,
    /// The `CapsLock` key.
    CapsLock,
    /// The `ScrollLock` key.
    ScrollLock,
    /// The `PrintScreen` key.
    PrintScreen,
    /// The `Pause` key.
    Pause,
    /// The `NumLock` key.
    NumLock,
    /// The `Clear` key.
    Clear,
    /// The `Keypad0` key.
    Keypad0,
    /// The `Keypad1` key.
    Keypad1,
    /// The `Keypad2` key.
    Keypad2,
    /// The `Keypad3` key.
    Keypad3,
    /// The `Keypad4` key.
    Keypad4,
    /// The `Keypad5` key.
    Keypad5,
    /// The `Keypad6` key.
    Keypad6,
    /// The `Keypad7` key.
    Keypad7,
    /// The `Keypad8` key.
    Keypad8,
    /// The `Keypad9` key.
    Keypad9,
    /// The `KeypadDivide` key.
    KeypadDivide,
    /// The `KeypadMultiply` key.
    KeypadMultiply,
    /// The `KeypadSubtract` key.
    KeypadSubtract,
    /// The `KeypadAdd` key.
    KeypadAdd,
    /// The `KeypadDecimal` key.
    KeypadDecimal,
    /// The `KeypadEnter` key.
    KeypadEnter,
    /// The `A` key.
    A,
    /// The `B` key.
    B,
    /// The `C` key.
    C,
    /// The `D` key.
    D,
    /// The `E` key.
    E,
    /// The `F` key.
    F,
    /// The `G` key.
    G,
    /// The `H` key.
    H,
    /// The `I` key.
    I,
    /// The `J` key.
    J,
    /// The `K` key.
    K,
    /// The `L` key.
    L,
    /// The `M` key.
    M,
    /// The `N` key.
    N,
    /// The `O` key.
    O,
    /// The `P` key.
    P,
    /// The `Q` key.
    Q,
    /// The `R` key.
    R,
    /// The `S` key.
    S,
    /// The `T` key.
    T,
    /// The `U` key.
    U,
    /// The `V` key.
    V,
    /// The `W` key.
    W,
    /// The `X` key.
    X,
    /// The `Y` key.
    Y,
    /// The `Z` key.
    Z,
    /// The `Number0` key.
    Number0,
    /// The `Number1` key.
    Number1,
    /// The `Number2` key.
    Number2,
    /// The `Number3` key.
    Number3,
    /// The `Number4` key.
    Number4,
    /// The `Number5` key.
    Number5,
    /// The `Number6` key.
    Number6,
    /// The `Number7` key.
    Number7,
    /// The `Number8` key.
    Number8,
    /// The `Number9` key.
    Number9,
    /// The `Tilde` key.
    Tilde,
    /// The `Grave` key.
    Grave,
    /// The `Minus` key.
    Minus,
    /// The `Plus` key.
    Plus,
    /// The `BracketLeft` key.
    BracketLeft,
    /// The `BracketRight` key.
    BracketRight,
    /// The `Semicolon` key.
    Semicolon,
    /// The `Quote` key.
    Quote,
    /// The `Comma` key.
    Comma,
    /// The `Period` key.
    Period,
    /// The `Slash` key.
    Slash,
    /// The `BackSlash` key.
    BackSlash,
    /// No key bound.
    Unbound,
    /// Sentinel: the number of keys.
    Count,
}

impl Key {
    /// The index of this key into a key-state array.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Every real key (everything except the `Count` sentinel), in order.
    pub const ALL: [Self; Self::Count as usize] = [
        Self::Unknown,
        Self::ShiftLeft,
        Self::ShiftRight,
        Self::ControlLeft,
        Self::ControlRight,
        Self::AltLeft,
        Self::AltRight,
        Self::WinLeft,
        Self::WinRight,
        Self::Menu,
        Self::F1,
        Self::F2,
        Self::F3,
        Self::F4,
        Self::F5,
        Self::F6,
        Self::F7,
        Self::F8,
        Self::F9,
        Self::F10,
        Self::F11,
        Self::F12,
        Self::F13,
        Self::F14,
        Self::F15,
        Self::F16,
        Self::F17,
        Self::F18,
        Self::F19,
        Self::F20,
        Self::F21,
        Self::F22,
        Self::F23,
        Self::F24,
        Self::F25,
        Self::F26,
        Self::F27,
        Self::F28,
        Self::F29,
        Self::F30,
        Self::F31,
        Self::F32,
        Self::F33,
        Self::F34,
        Self::F35,
        Self::Up,
        Self::Down,
        Self::Left,
        Self::Right,
        Self::Enter,
        Self::Escape,
        Self::Space,
        Self::Tab,
        Self::BackSpace,
        Self::Insert,
        Self::Delete,
        Self::PageUp,
        Self::PageDown,
        Self::Home,
        Self::End,
        Self::CapsLock,
        Self::ScrollLock,
        Self::PrintScreen,
        Self::Pause,
        Self::NumLock,
        Self::Clear,
        Self::Keypad0,
        Self::Keypad1,
        Self::Keypad2,
        Self::Keypad3,
        Self::Keypad4,
        Self::Keypad5,
        Self::Keypad6,
        Self::Keypad7,
        Self::Keypad8,
        Self::Keypad9,
        Self::KeypadDivide,
        Self::KeypadMultiply,
        Self::KeypadSubtract,
        Self::KeypadAdd,
        Self::KeypadDecimal,
        Self::KeypadEnter,
        Self::A,
        Self::B,
        Self::C,
        Self::D,
        Self::E,
        Self::F,
        Self::G,
        Self::H,
        Self::I,
        Self::J,
        Self::K,
        Self::L,
        Self::M,
        Self::N,
        Self::O,
        Self::P,
        Self::Q,
        Self::R,
        Self::S,
        Self::T,
        Self::U,
        Self::V,
        Self::W,
        Self::X,
        Self::Y,
        Self::Z,
        Self::Number0,
        Self::Number1,
        Self::Number2,
        Self::Number3,
        Self::Number4,
        Self::Number5,
        Self::Number6,
        Self::Number7,
        Self::Number8,
        Self::Number9,
        Self::Tilde,
        Self::Grave,
        Self::Minus,
        Self::Plus,
        Self::BracketLeft,
        Self::BracketRight,
        Self::Semicolon,
        Self::Quote,
        Self::Comma,
        Self::Period,
        Self::Slash,
        Self::BackSlash,
        Self::Unbound,
    ];
}

#[cfg(test)]
mod tests {
    use super::Key;

    #[test]
    fn key_indices_and_count() {
        assert_eq!(Key::Unknown.index(), 0);
        assert_eq!(Key::ShiftLeft.index(), 1);
        assert_eq!(Key::A.index(), 82);
        assert_eq!(Key::Count as usize, 131);
    }
}
