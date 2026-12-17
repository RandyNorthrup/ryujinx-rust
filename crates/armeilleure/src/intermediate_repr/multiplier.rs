// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Address scale multiplier for x86 SIB addressing.

/// Scale multiplier for memory operand index registers.
///
/// Values are the log2 of the actual multiplier:
/// `X1` = 0 (1x), `X2` = 1 (2x), `X4` = 2 (4x), `X8` = 3 (8x), `X16` = 4 (16x).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Multiplier {
    /// Scale by 1 (no scaling).
    #[default]
    X1 = 0,
    /// Scale by 2.
    X2 = 1,
    /// Scale by 4.
    X4 = 2,
    /// Scale by 8.
    X8 = 3,
    /// Scale by 16.
    X16 = 4,
}

impl Multiplier {
    /// Return the actual scale value (1, 2, 4, 8, or 16).
    #[must_use]
    pub const fn value(self) -> u32 {
        1 << (self as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_values() {
        assert_eq!(Multiplier::X1.value(), 1);
        assert_eq!(Multiplier::X2.value(), 2);
        assert_eq!(Multiplier::X4.value(), 4);
        assert_eq!(Multiplier::X8.value(), 8);
        assert_eq!(Multiplier::X16.value(), 16);
    }

    #[test]
    fn default_is_x1() {
        assert_eq!(Multiplier::default(), Multiplier::X1);
    }
}
