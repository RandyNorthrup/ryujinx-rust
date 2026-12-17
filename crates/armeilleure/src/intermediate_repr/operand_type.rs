// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Operand type (data width) for the IR.

use super::register_type::RegisterType;

/// The data type of an IR operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum OperandType {
    /// No type (sentinel / default).
    #[default]
    None = 0,
    /// 32-bit integer.
    I32 = 1,
    /// 64-bit integer.
    I64 = 2,
    /// 32-bit IEEE 754 float.
    FP32 = 3,
    /// 64-bit IEEE 754 double.
    FP64 = 4,
    /// 128-bit SIMD vector.
    V128 = 5,
}

impl OperandType {
    /// Returns `true` for integer types (`I32` or `I64`).
    #[must_use]
    pub const fn is_integer(self) -> bool {
        matches!(self, Self::I32 | Self::I64)
    }

    /// Map this operand type to its corresponding register file.
    ///
    /// # Panics
    ///
    /// Panics if called on [`OperandType::None`].
    #[must_use]
    pub const fn register_type(self) -> RegisterType {
        match self {
            Self::I32 | Self::I64 => RegisterType::Integer,
            Self::FP32 | Self::FP64 | Self::V128 => RegisterType::Vector,
            Self::None => panic!("OperandType::None has no register type"),
        }
    }

    /// Size of the type in bytes.
    ///
    /// # Panics
    ///
    /// Panics if called on [`OperandType::None`].
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::FP32 | Self::I32 => 4,
            Self::FP64 | Self::I64 => 8,
            Self::V128 => 16,
            Self::None => panic!("OperandType::None has no byte size"),
        }
    }

    /// Log2 of the type size in bytes.
    ///
    /// # Panics
    ///
    /// Panics if called on [`OperandType::None`].
    #[must_use]
    pub const fn byte_size_log2(self) -> u32 {
        match self {
            Self::FP32 | Self::I32 => 2,
            Self::FP64 | Self::I64 => 3,
            Self::V128 => 4,
            Self::None => panic!("OperandType::None has no byte size"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_none() {
        assert_eq!(OperandType::default(), OperandType::None);
    }

    #[test]
    fn is_integer() {
        assert!(OperandType::I32.is_integer());
        assert!(OperandType::I64.is_integer());
        assert!(!OperandType::FP32.is_integer());
        assert!(!OperandType::FP64.is_integer());
        assert!(!OperandType::V128.is_integer());
        assert!(!OperandType::None.is_integer());
    }

    #[test]
    fn register_types() {
        assert_eq!(OperandType::I32.register_type(), RegisterType::Integer);
        assert_eq!(OperandType::I64.register_type(), RegisterType::Integer);
        assert_eq!(OperandType::FP32.register_type(), RegisterType::Vector);
        assert_eq!(OperandType::FP64.register_type(), RegisterType::Vector);
        assert_eq!(OperandType::V128.register_type(), RegisterType::Vector);
    }

    #[test]
    fn byte_sizes() {
        assert_eq!(OperandType::I32.byte_size(), 4);
        assert_eq!(OperandType::I64.byte_size(), 8);
        assert_eq!(OperandType::FP32.byte_size(), 4);
        assert_eq!(OperandType::FP64.byte_size(), 8);
        assert_eq!(OperandType::V128.byte_size(), 16);
    }

    #[test]
    fn byte_sizes_log2() {
        assert_eq!(OperandType::I32.byte_size_log2(), 2);
        assert_eq!(OperandType::I64.byte_size_log2(), 3);
        assert_eq!(OperandType::FP32.byte_size_log2(), 2);
        assert_eq!(OperandType::FP64.byte_size_log2(), 3);
        assert_eq!(OperandType::V128.byte_size_log2(), 4);
    }

    #[test]
    fn byte_size_consistency() {
        for ty in [
            OperandType::I32,
            OperandType::I64,
            OperandType::FP32,
            OperandType::FP64,
            OperandType::V128,
        ] {
            assert_eq!(1u32 << ty.byte_size_log2(), ty.byte_size());
        }
    }
}
