// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Register size classification.

/// Operand register size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RegisterSize {
    /// 32-bit integer register (W-register).
    Int32 = 0,
    /// 64-bit integer register (X-register).
    Int64 = 1,
    /// 64-bit SIMD register (D-register).
    Simd64 = 2,
    /// 128-bit SIMD register (Q-register).
    Simd128 = 3,
}

impl RegisterSize {
    /// Number of bits for this register size.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::Int32 => 32,
            Self::Int64 | Self::Simd64 => 64,
            Self::Simd128 => 128,
        }
    }

    /// Number of bytes for this register size.
    #[must_use]
    pub const fn bytes(self) -> u32 {
        self.bits() / 8
    }

    /// Number of 16-bit pairs for this register size.
    #[must_use]
    pub const fn pairs(self) -> u32 {
        self.bits() / 16
    }
}
