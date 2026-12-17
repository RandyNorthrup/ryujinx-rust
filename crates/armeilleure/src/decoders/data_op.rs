// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ALU data operation types.

/// ALU data processing operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DataOp {
    /// Address calculation (ADR/ADRP).
    Adr = 0,
    /// Arithmetic operation (ADD/SUB).
    Arithmetic = 1,
    /// Logical operation (AND/ORR/EOR).
    Logical = 2,
    /// Bitfield operation (BFM/SBFM/UBFM).
    BitField = 3,
}

impl DataOp {
    /// Create from a raw 2-bit value.
    #[must_use]
    pub const fn from_raw(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Adr),
            1 => Some(Self::Arithmetic),
            2 => Some(Self::Logical),
            3 => Some(Self::BitField),
            _ => None,
        }
    }
}
