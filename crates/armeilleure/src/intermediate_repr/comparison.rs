// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Comparison operators for conditional branches and selects.

/// Comparison condition for branch-if and conditional-select operations.
///
/// Variants are deliberately numbered so that `inverse()` is simply XOR with 1:
/// `Equal` (0) <-> `NotEqual` (1), `Greater` (2) <-> `LessOrEqual` (3), etc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Comparison {
    /// `==`
    Equal = 0,
    /// `!=`
    NotEqual = 1,
    /// `>` (signed)
    Greater = 2,
    /// `<=` (signed)
    LessOrEqual = 3,
    /// `>` (unsigned)
    GreaterUi = 4,
    /// `<=` (unsigned)
    LessOrEqualUi = 5,
    /// `>=` (signed)
    GreaterOrEqual = 6,
    /// `<` (signed)
    Less = 7,
    /// `>=` (unsigned)
    GreaterOrEqualUi = 8,
    /// `<` (unsigned)
    LessUi = 9,
}

impl Comparison {
    /// Return the logical inverse comparison (XOR bit 0).
    #[must_use]
    pub const fn inverse(self) -> Self {
        // SAFETY: all pairs (0,1), (2,3), (4,5), (6,7), (8,9) are valid variants.
        // XOR with 1 always maps to a valid discriminant.
        #[allow(unsafe_code)]
        unsafe {
            core::mem::transmute(self as u8 ^ 1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_pairs() {
        assert_eq!(Comparison::Equal.inverse(), Comparison::NotEqual);
        assert_eq!(Comparison::NotEqual.inverse(), Comparison::Equal);
        assert_eq!(Comparison::Greater.inverse(), Comparison::LessOrEqual);
        assert_eq!(Comparison::LessOrEqual.inverse(), Comparison::Greater);
        assert_eq!(Comparison::GreaterUi.inverse(), Comparison::LessOrEqualUi);
        assert_eq!(Comparison::LessOrEqualUi.inverse(), Comparison::GreaterUi);
        assert_eq!(Comparison::GreaterOrEqual.inverse(), Comparison::Less);
        assert_eq!(Comparison::Less.inverse(), Comparison::GreaterOrEqual);
        assert_eq!(Comparison::GreaterOrEqualUi.inverse(), Comparison::LessUi);
        assert_eq!(Comparison::LessUi.inverse(), Comparison::GreaterOrEqualUi);
    }

    #[test]
    fn double_inverse_is_identity() {
        for v in 0..10u8 {
            #[allow(unsafe_code)]
            let c: Comparison = unsafe { core::mem::transmute(v) };
            assert_eq!(c.inverse().inverse(), c);
        }
    }
}
