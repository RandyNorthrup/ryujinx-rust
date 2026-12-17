// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 128-bit vector type used by the CPU state, `CryptoHelper`, `SoftFloat`, and
//! `SoftFallback` at runtime.

#![allow(dead_code)]

use std::fmt;
use std::ops::{
    BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl, ShlAssign, Shr,
    ShrAssign,
};

/// A 128-bit vector stored as two `u64` elements (little-endian lane order).
#[derive(Clone, Copy, Default, Eq, PartialEq, Hash)]
#[repr(C)]
pub struct V128 {
    e0: u64,
    e1: u64,
}

impl V128 {
    /// All-zero vector.
    pub const ZERO: Self = Self { e0: 0, e1: 0 };

    /// Construct from two `u64` halves (e0 = low, e1 = high).
    #[must_use]
    pub const fn from_u64(e0: u64, e1: u64) -> Self {
        Self { e0, e1 }
    }

    /// Construct from two `i64` halves.
    #[must_use]
    pub const fn from_i64(e0: i64, e1: i64) -> Self {
        Self {
            e0: e0 as u64,
            e1: e1 as u64,
        }
    }

    /// Construct from four `u32` elements.
    #[must_use]
    pub const fn from_u32(e0: u32, e1: u32, e2: u32, e3: u32) -> Self {
        Self {
            e0: (e0 as u64) | ((e1 as u64) << 32),
            e1: (e2 as u64) | ((e3 as u64) << 32),
        }
    }

    /// Construct from four `i32` elements.
    #[must_use]
    pub const fn from_i32(e0: i32, e1: i32, e2: i32, e3: i32) -> Self {
        Self::from_u32(e0 as u32, e1 as u32, e2 as u32, e3 as u32)
    }

    /// Construct from four `f32` elements.
    #[must_use]
    pub const fn from_f32(e0: f32, e1: f32, e2: f32, e3: f32) -> Self {
        Self::from_u32(e0.to_bits(), e1.to_bits(), e2.to_bits(), e3.to_bits())
    }

    /// Construct from two `f64` elements.
    #[must_use]
    pub const fn from_f64(e0: f64, e1: f64) -> Self {
        Self::from_u64(e0.to_bits(), e1.to_bits())
    }

    /// Construct from a 16-byte array (little-endian).
    #[must_use]
    pub fn from_bytes(data: &[u8; 16]) -> Self {
        let mut lo = [0u8; 8];
        let mut hi = [0u8; 8];
        lo.copy_from_slice(&data[..8]);
        hi.copy_from_slice(&data[8..]);
        Self {
            e0: u64::from_le_bytes(lo),
            e1: u64::from_le_bytes(hi),
        }
    }

    /// Construct from a byte slice (must be >= 16 bytes).
    #[must_use]
    pub fn from_byte_slice(data: &[u8]) -> Self {
        assert!(data.len() >= 16, "V128::from_byte_slice: need >= 16 bytes");
        let mut lo = [0u8; 8];
        let mut hi = [0u8; 8];
        lo.copy_from_slice(&data[..8]);
        hi.copy_from_slice(&data[8..16]);
        Self {
            e0: u64::from_le_bytes(lo),
            e1: u64::from_le_bytes(hi),
        }
    }

    /// Convert to a 16-byte array (little-endian).
    #[must_use]
    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.e0.to_le_bytes());
        out[8..].copy_from_slice(&self.e1.to_le_bytes());
        out
    }

    // ----- Element accessors -----

    /// Get low 64-bit element.
    #[must_use]
    pub const fn get_u64_e0(self) -> u64 {
        self.e0
    }
    /// Get high 64-bit element.
    #[must_use]
    pub const fn get_u64_e1(self) -> u64 {
        self.e1
    }

    /// Extract a `u32` at the given lane index (0..3).
    #[must_use]
    pub fn extract_u32(self, index: usize) -> u32 {
        assert!(index < 4);
        let word = if index < 2 { self.e0 } else { self.e1 };
        let shift = (index & 1) * 32;
        (word >> shift) as u32
    }

    /// Extract a `u16` at the given lane index (0..7).
    #[must_use]
    pub fn extract_u16(self, index: usize) -> u16 {
        assert!(index < 8);
        let word = if index < 4 { self.e0 } else { self.e1 };
        let shift = (index & 3) * 16;
        (word >> shift) as u16
    }

    /// Extract a `u8` at the given byte index (0..15).
    #[must_use]
    pub fn extract_u8(self, index: usize) -> u8 {
        assert!(index < 16);
        let word = if index < 8 { self.e0 } else { self.e1 };
        let shift = (index & 7) * 8;
        (word >> shift) as u8
    }

    /// Insert a `u32` at the given lane index (0..3).
    pub fn insert_u32(&mut self, index: usize, value: u32) {
        assert!(index < 4);
        let word = if index < 2 {
            &mut self.e0
        } else {
            &mut self.e1
        };
        let shift = (index & 1) * 32;
        let mask = !(0xFFFF_FFFFu64 << shift);
        *word = (*word & mask) | (u64::from(value) << shift);
    }

    /// Insert a `u16` at the given lane index (0..7).
    pub fn insert_u16(&mut self, index: usize, value: u16) {
        assert!(index < 8);
        let word = if index < 4 {
            &mut self.e0
        } else {
            &mut self.e1
        };
        let shift = (index & 3) * 16;
        let mask = !(0xFFFFu64 << shift);
        *word = (*word & mask) | (u64::from(value) << shift);
    }

    /// Insert a `u8` at the given byte index (0..15).
    pub fn insert_u8(&mut self, index: usize, value: u8) {
        assert!(index < 16);
        let word = if index < 8 {
            &mut self.e0
        } else {
            &mut self.e1
        };
        let shift = (index & 7) * 8;
        let mask = !(0xFFu64 << shift);
        *word = (*word & mask) | (u64::from(value) << shift);
    }

    /// Extract a `u64` at the given lane index (0..1).
    #[must_use]
    pub fn extract_u64(self, index: usize) -> u64 {
        assert!(index < 2);
        if index == 0 { self.e0 } else { self.e1 }
    }

    /// Insert a `u64` at the given lane index (0..1).
    pub fn insert_u64(&mut self, index: usize, value: u64) {
        assert!(index < 2);
        if index == 0 {
            self.e0 = value;
        } else {
            self.e1 = value;
        }
    }

    /// Extract an `f32` at the given lane index (0..3).
    #[must_use]
    pub fn extract_f32(self, index: usize) -> f32 {
        f32::from_bits(self.extract_u32(index))
    }

    /// Extract an `f64` at the given lane index (0..1).
    #[must_use]
    pub fn extract_f64(self, index: usize) -> f64 {
        assert!(index < 2);
        f64::from_bits(if index == 0 { self.e0 } else { self.e1 })
    }
}

// ----- Bitwise operators -----

impl BitAnd for V128 {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self {
            e0: self.e0 & rhs.e0,
            e1: self.e1 & rhs.e1,
        }
    }
}

impl BitOr for V128 {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self {
            e0: self.e0 | rhs.e0,
            e1: self.e1 | rhs.e1,
        }
    }
}

impl BitXor for V128 {
    type Output = Self;
    fn bitxor(self, rhs: Self) -> Self {
        Self {
            e0: self.e0 ^ rhs.e0,
            e1: self.e1 ^ rhs.e1,
        }
    }
}

impl Not for V128 {
    type Output = Self;
    fn not(self) -> Self {
        Self {
            e0: !self.e0,
            e1: !self.e1,
        }
    }
}

impl Shl<i32> for V128 {
    type Output = Self;
    fn shl(self, shift: i32) -> Self {
        if shift == 0 {
            return self;
        }
        let shift = shift as u32;
        let shift_out = self.e0 >> (64 - shift);
        Self {
            e0: self.e0 << shift,
            e1: (self.e1 << shift) | shift_out,
        }
    }
}

impl Shr<i32> for V128 {
    type Output = Self;
    fn shr(self, shift: i32) -> Self {
        if shift == 0 {
            return self;
        }
        let shift = shift as u32;
        let shift_out = self.e1 & ((1u64 << shift) - 1);
        Self {
            e0: (self.e0 >> shift) | (shift_out << (64 - shift)),
            e1: self.e1 >> shift,
        }
    }
}

impl BitAndAssign for V128 {
    fn bitand_assign(&mut self, rhs: Self) {
        *self = *self & rhs;
    }
}

impl BitOrAssign for V128 {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

impl BitXorAssign for V128 {
    fn bitxor_assign(&mut self, rhs: Self) {
        *self = *self ^ rhs;
    }
}

impl ShlAssign<i32> for V128 {
    fn shl_assign(&mut self, shift: i32) {
        *self = *self << shift;
    }
}

impl ShrAssign<i32> for V128 {
    fn shr_assign(&mut self, shift: i32) {
        *self = *self >> shift;
    }
}

impl fmt::Debug for V128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "V128(0x{:016X}{:016X})", self.e1, self.e0)
    }
}

impl fmt::Display for V128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:016X}{:016X}", self.e1, self.e0)
    }
}
