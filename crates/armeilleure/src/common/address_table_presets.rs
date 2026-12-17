// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Predefined address table level configurations for ARM.
//!
//! Mirrors the C# `AddressTablePresets` class with preset multi-level
//! configurations for 32-bit and 64-bit guest address spaces, both
//! dense and sparse (giant/tiny) variants.

use super::address_table_level::AddressTableLevel;

/// Dense (non-sparse) 64-bit preset: 5 levels covering bits `[47:2]`.
pub const LEVELS_64BIT: &[AddressTableLevel] = &[
    AddressTableLevel::new(31, 17),
    AddressTableLevel::new(23, 8),
    AddressTableLevel::new(15, 8),
    AddressTableLevel::new(7, 8),
    AddressTableLevel::new(2, 5),
];

/// Dense (non-sparse) 32-bit preset: 5 levels covering bits `[47:1]`.
pub const LEVELS_32BIT: &[AddressTableLevel] = &[
    AddressTableLevel::new(31, 17),
    AddressTableLevel::new(23, 8),
    AddressTableLevel::new(15, 8),
    AddressTableLevel::new(7, 8),
    AddressTableLevel::new(1, 6),
];

/// Sparse "giant" 64-bit preset: 2 levels for maximum performance.
pub const LEVELS_64BIT_SPARSE_GIANT: &[AddressTableLevel] =
    &[AddressTableLevel::new(38, 1), AddressTableLevel::new(2, 36)];

/// Sparse "giant" 32-bit preset: 2 levels for maximum performance.
pub const LEVELS_32BIT_SPARSE_GIANT: &[AddressTableLevel] =
    &[AddressTableLevel::new(31, 1), AddressTableLevel::new(1, 30)];

/// Sparse "tiny" 64-bit preset: 2 levels, lower memory usage.
pub const LEVELS_64BIT_SPARSE_TINY: &[AddressTableLevel] =
    &[AddressTableLevel::new(11, 28), AddressTableLevel::new(2, 9)];

/// Sparse "tiny" 32-bit preset: 2 levels, lower memory usage.
pub const LEVELS_32BIT_SPARSE_TINY: &[AddressTableLevel] =
    &[AddressTableLevel::new(10, 22), AddressTableLevel::new(1, 9)];

/// Get the ARM address table preset for the given configuration.
#[must_use]
pub const fn get_arm_preset(
    for_64_bits: bool,
    sparse: bool,
    low_power: bool,
) -> &'static [AddressTableLevel] {
    if sparse {
        if low_power {
            if for_64_bits {
                LEVELS_64BIT_SPARSE_TINY
            } else {
                LEVELS_32BIT_SPARSE_TINY
            }
        } else {
            if for_64_bits {
                LEVELS_64BIT_SPARSE_GIANT
            } else {
                LEVELS_32BIT_SPARSE_GIANT
            }
        }
    } else {
        if for_64_bits {
            LEVELS_64BIT
        } else {
            LEVELS_32BIT
        }
    }
}
