// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Storage buffer descriptor layout.

/// Storage buffer address and size information (GPU descriptor layout).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct SbDescriptor {
    /// Low 32 bits of the buffer address.
    pub address_low: u32,
    /// High 32 bits of the buffer address.
    pub address_high: u32,
    /// Buffer size in bytes.
    pub size: i32,
    /// Padding.
    pub padding: i32,
}

impl SbDescriptor {
    /// Packs the 64-bit GPU virtual address.
    #[must_use]
    pub const fn pack_address(&self) -> u64 {
        self.address_low as u64 | ((self.address_high as u64) << 32)
    }
}
