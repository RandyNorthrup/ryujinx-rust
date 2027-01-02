// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM condition codes.
//!
//! These correspond to the 4-bit condition field used by `AArch32` instructions
//! and `AArch64` conditional branches/compares.

/// ARM condition code (4 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Condition {
    /// Equal (Z == 1).
    Eq = 0,
    /// Not equal (Z == 0).
    Ne = 1,
    /// Carry set / unsigned higher or same (C == 1).
    GeUn = 2,
    /// Carry clear / unsigned lower (C == 0).
    LtUn = 3,
    /// Minus / negative (N == 1).
    Mi = 4,
    /// Plus / positive or zero (N == 0).
    Pl = 5,
    /// Overflow (V == 1).
    Vs = 6,
    /// No overflow (V == 0).
    Vc = 7,
    /// Unsigned higher (C == 1 && Z == 0).
    GtUn = 8,
    /// Unsigned lower or same (C == 0 || Z == 1).
    LeUn = 9,
    /// Signed greater than or equal (N == V).
    Ge = 10,
    /// Signed less than (N != V).
    Lt = 11,
    /// Signed greater than (Z == 0 && N == V).
    Gt = 12,
    /// Signed less than or equal (Z == 1 || N != V).
    Le = 13,
    /// Always (unconditional).
    Al = 14,
    /// Never (unconditional, architecturally same as Al).
    Nv = 15,
}

impl Condition {
    /// Invert the condition by flipping bit 0.
    #[must_use]
    pub const fn inverse(self) -> Self {
        // SAFETY: flipping bit 0 of a 4-bit condition code always yields
        // another valid 4-bit condition code (0..=15).
        unsafe { std::mem::transmute(self as u8 ^ 1) }
    }

    /// Whether the condition is true for the flags `nzcv` (N is bit 3, V is bit 0).
    #[must_use]
    pub const fn holds(self, nzcv: u32) -> bool {
        let n = nzcv & 0b1000 != 0;
        let z = nzcv & 0b0100 != 0;
        let c = nzcv & 0b0010 != 0;
        let v = nzcv & 0b0001 != 0;
        match self {
            Self::Eq => z,
            Self::Ne => !z,
            Self::GeUn => c,
            Self::LtUn => !c,
            Self::Mi => n,
            Self::Pl => !n,
            Self::Vs => v,
            Self::Vc => !v,
            Self::GtUn => c && !z,
            Self::LeUn => !c || z,
            Self::Ge => n == v,
            Self::Lt => n != v,
            Self::Gt => !z && n == v,
            Self::Le => z || n != v,
            Self::Al | Self::Nv => true,
        }
    }

    /// Create a condition from a raw 4-bit value.
    ///
    /// Returns `None` if the value is out of range.
    #[must_use]
    pub const fn from_raw(value: u8) -> Option<Self> {
        if value > 15 {
            return None;
        }
        // SAFETY: We just checked the range.
        Some(unsafe { std::mem::transmute::<u8, Self>(value) })
    }

    /// Create a condition from a raw value, truncating to 4 bits.
    #[must_use]
    pub const fn from_raw_truncate(value: u8) -> Self {
        // SAFETY: masking to 4 bits always yields 0..=15.
        unsafe { std::mem::transmute::<u8, Self>(value & 0xF) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_flips_bit0() {
        assert_eq!(Condition::Eq.inverse(), Condition::Ne);
        assert_eq!(Condition::Ne.inverse(), Condition::Eq);
        assert_eq!(Condition::Ge.inverse(), Condition::Lt);
        assert_eq!(Condition::Lt.inverse(), Condition::Ge);
        assert_eq!(Condition::Al.inverse(), Condition::Nv);
    }

    #[test]
    fn from_raw_valid() {
        assert_eq!(Condition::from_raw(0), Some(Condition::Eq));
        assert_eq!(Condition::from_raw(14), Some(Condition::Al));
        assert_eq!(Condition::from_raw(15), Some(Condition::Nv));
    }

    #[test]
    fn from_raw_invalid() {
        assert_eq!(Condition::from_raw(16), None);
        assert_eq!(Condition::from_raw(255), None);
    }
}
