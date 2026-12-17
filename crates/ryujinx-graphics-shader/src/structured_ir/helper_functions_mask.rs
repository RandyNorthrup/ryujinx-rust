// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Flags indicating which helper functions are needed by generated code.

use bitflags::bitflags;

bitflags! {
    /// Bitmask of NVIDIA-specific helper functions required by the shader.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct HelperFunctionsMask: u32 {
        /// Signed 32-bit multiply-high emulation.
        const MULTIPLY_HIGH_S32 = 1 << 2;
        /// Unsigned 32-bit multiply-high emulation.
        const MULTIPLY_HIGH_U32 = 1 << 3;
        /// Swizzle-add emulation.
        const SWIZZLE_ADD = 1 << 10;
        /// Fragment shader interlock emulation.
        const FSI = 1 << 11;
    }
}
