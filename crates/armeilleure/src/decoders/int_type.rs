// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Integer type encodings used for extend operations.

/// Integer type (3 bits) used by extend-register addressing modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IntType {
    /// Unsigned byte (8 bits).
    UInt8 = 0,
    /// Unsigned halfword (16 bits).
    UInt16 = 1,
    /// Unsigned word (32 bits).
    UInt32 = 2,
    /// Unsigned doubleword (64 bits).
    UInt64 = 3,
    /// Signed byte (8 bits).
    Int8 = 4,
    /// Signed halfword (16 bits).
    Int16 = 5,
    /// Signed word (32 bits).
    Int32 = 6,
    /// Signed doubleword (64 bits).
    Int64 = 7,
}

impl IntType {
    /// Create from a raw 3-bit value.
    #[must_use]
    pub const fn from_raw(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::UInt8),
            1 => Some(Self::UInt16),
            2 => Some(Self::UInt32),
            3 => Some(Self::UInt64),
            4 => Some(Self::Int8),
            5 => Some(Self::Int16),
            6 => Some(Self::Int32),
            7 => Some(Self::Int64),
            _ => None,
        }
    }
}
