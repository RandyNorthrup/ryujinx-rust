// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Register shift types.

/// ARM register shift type (2 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShiftType {
    /// Logical shift left.
    Lsl = 0,
    /// Logical shift right.
    Lsr = 1,
    /// Arithmetic shift right.
    Asr = 2,
    /// Rotate right.
    Ror = 3,
}

impl ShiftType {
    /// Create from a raw 2-bit value.
    #[must_use]
    pub const fn from_raw(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Lsl),
            1 => Some(Self::Lsr),
            2 => Some(Self::Asr),
            3 => Some(Self::Ror),
            _ => None,
        }
    }

    /// Create from a raw value, truncating to 2 bits.
    #[must_use]
    pub const fn from_raw_truncate(value: u8) -> Self {
        // SAFETY: masking to 2 bits always yields 0..=3.
        unsafe { std::mem::transmute::<u8, Self>(value & 0x3) }
    }
}
