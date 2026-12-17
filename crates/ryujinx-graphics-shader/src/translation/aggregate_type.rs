// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Aggregate (compound) type descriptors used during translation.

use bitflags::bitflags;

bitflags! {
    /// Describes a scalar, vector, or array type used in the shader IR.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct AggregateType: u16 {
        /// Invalid / uninitialised.
        const INVALID = 0;
        /// Void (no value).
        const VOID = 1;
        /// Boolean (32-bit in hardware).
        const BOOL = 2;
        /// 32-bit float.
        const FP32 = 3;
        /// 64-bit float.
        const FP64 = 4;
        /// Signed 32-bit integer.
        const S32 = 5;
        /// Unsigned 32-bit integer.
        const U32 = 6;
        /// Mask isolating the element type (lower 8 bits).
        const ELEMENT_TYPE_MASK = 0xFF;
        /// Scalar (element count = 1).
        const SCALAR = 0 << 8;
        /// 2-element vector.
        const VECTOR2 = 1 << 8;
        /// 3-element vector.
        const VECTOR3 = 2 << 8;
        /// 4-element vector.
        const VECTOR4 = 3 << 8;
        /// Mask isolating the element count field.
        const ELEMENT_COUNT_MASK = 3 << 8;
        /// Array flag.
        const ARRAY = 1 << 10;
    }
}

/// Shift for the element-count field within [`AggregateType`].
pub const ELEMENT_COUNT_SHIFT: u32 = 8;

impl AggregateType {
    /// Returns the element type (lower byte), stripping count and array bits.
    #[must_use]
    pub const fn element_type(self) -> Self {
        Self::from_bits_truncate(self.bits() & Self::ELEMENT_TYPE_MASK.bits())
    }

    /// Returns the byte size of a value of this type.
    #[must_use]
    pub const fn size_in_bytes(self) -> u32 {
        let elem = match self.bits() & Self::ELEMENT_TYPE_MASK.bits() {
            x if x == Self::BOOL.bits() => 4,
            x if x == Self::FP32.bits() => 4,
            x if x == Self::S32.bits() => 4,
            x if x == Self::U32.bits() => 4,
            x if x == Self::FP64.bits() => 8,
            _ => 0,
        };
        let count = match self.bits() & Self::ELEMENT_COUNT_MASK.bits() {
            x if x == Self::VECTOR2.bits() => 2,
            x if x == Self::VECTOR3.bits() => 3,
            x if x == Self::VECTOR4.bits() => 4,
            _ => 1,
        };
        elem * count
    }

    /// Creates a vector type from a scalar type and a component count (from
    /// index mask `popcount`).
    #[must_use]
    pub const fn with_vector_count(self, count: u32) -> Self {
        let base = self.bits() & Self::ELEMENT_TYPE_MASK.bits();
        let vec_bits = match count {
            2 => Self::VECTOR2.bits(),
            3 => Self::VECTOR3.bits(),
            4 => Self::VECTOR4.bits(),
            _ => 0,
        };
        Self::from_bits_truncate(base | vec_bits)
    }
}

impl From<crate::enums::AggregateType> for AggregateType {
    fn from(value: crate::enums::AggregateType) -> Self {
        match value {
            crate::enums::AggregateType::Void => Self::VOID,
            crate::enums::AggregateType::Bool => Self::BOOL,
            crate::enums::AggregateType::FP32 => Self::FP32,
            crate::enums::AggregateType::FP64 => Self::FP64,
            crate::enums::AggregateType::S32 => Self::S32,
            crate::enums::AggregateType::U32 => Self::U32,
        }
    }
}
