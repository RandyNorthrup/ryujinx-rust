// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Register file layout constants.

/// Constants describing the register file layout.
pub struct RegisterConsts;

impl RegisterConsts {
    /// Number of integer registers.
    pub const INT_REGS_COUNT: i32 = 32;
    /// Number of vector registers.
    pub const VEC_REGS_COUNT: i32 = 32;
    /// Number of flag registers.
    pub const FLAGS_COUNT: i32 = 32;
    /// Number of FP flag registers.
    pub const FP_FLAGS_COUNT: i32 = 32;
    /// Combined integer + vector register count.
    pub const INT_AND_VEC_REGS_COUNT: i32 = Self::INT_REGS_COUNT + Self::VEC_REGS_COUNT;
    /// Offset of the FP flags region in the register file.
    pub const FP_FLAGS_OFFSET: i32 =
        Self::INT_REGS_COUNT + Self::VEC_REGS_COUNT + Self::FLAGS_COUNT;
    /// Total number of registers in the file.
    pub const TOTAL_COUNT: i32 =
        Self::INT_REGS_COUNT + Self::VEC_REGS_COUNT + Self::FLAGS_COUNT + Self::FP_FLAGS_COUNT;
    /// Index of the zero register.
    pub const ZERO_INDEX: i32 = 31;
}
