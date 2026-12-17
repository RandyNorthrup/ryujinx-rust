// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Register type classification for the IR.

/// Classification of a hardware register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RegisterType {
    /// General-purpose integer register.
    Integer = 0,
    /// SIMD / floating-point vector register.
    Vector = 1,
    /// CPU condition-flag register.
    Flag = 2,
    /// Floating-point status flag register (ARM).
    FpFlag = 3,
}

/// A physical or virtual register reference, packed as `(type << 24) | index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Register {
    index: i32,
    reg_type: RegisterType,
}

impl Register {
    /// Create a new register reference.
    #[must_use]
    pub const fn new(index: i32, reg_type: RegisterType) -> Self {
        Self { index, reg_type }
    }

    /// Register index (bottom 24 bits when packed).
    #[must_use]
    pub const fn index(self) -> i32 {
        self.index
    }

    /// Register type.
    #[must_use]
    pub const fn reg_type(self) -> RegisterType {
        self.reg_type
    }

    /// Pack into a `u64` value: `(reg_type << 24) | (index & 0xFF_FFFF)`.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub const fn pack(self) -> u64 {
        ((self.reg_type as u64) << 24) | ((self.index as u64) & 0x00FF_FFFF)
    }

    /// Unpack from a `u64` value produced by [`pack`](Self::pack).
    ///
    /// # Panics
    ///
    /// Panics if the register-type bits (byte at bits 24..31) are not a valid
    /// [`RegisterType`] discriminant (0..=3).
    #[must_use]
    pub const fn unpack(value: u64) -> Self {
        let index = (value & 0x00FF_FFFF) as i32;
        let raw_type = ((value >> 24) & 0xFF) as u8;
        let reg_type = match raw_type {
            0 => RegisterType::Integer,
            1 => RegisterType::Vector,
            2 => RegisterType::Flag,
            3 => RegisterType::FpFlag,
            _ => panic!("invalid RegisterType discriminant"),
        };
        Self { index, reg_type }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_roundtrip() {
        let r = Register::new(42, RegisterType::Vector);
        let packed = r.pack();
        let unpacked = Register::unpack(packed);
        assert_eq!(unpacked.index(), 42);
        assert_eq!(unpacked.reg_type(), RegisterType::Vector);
    }

    #[test]
    fn pack_layout() {
        let r = Register::new(0x123, RegisterType::Flag);
        // Flag = 2, so packed = (2 << 24) | 0x123 = 0x0200_0123
        assert_eq!(r.pack(), 0x0200_0123);
    }

    #[test]
    fn all_register_types() {
        for (i, ty) in [
            RegisterType::Integer,
            RegisterType::Vector,
            RegisterType::Flag,
            RegisterType::FpFlag,
        ]
        .iter()
        .enumerate()
        {
            let r = Register::new(i as i32, *ty);
            let rt = Register::unpack(r.pack());
            assert_eq!(rt.reg_type(), *ty);
            assert_eq!(rt.index(), i as i32);
        }
    }
}
