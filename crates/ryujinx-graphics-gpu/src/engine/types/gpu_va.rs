// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Split GPU virtual address.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct GpuVa {
    /// High 32 bits.
    pub high: u32,
    /// Low 32 bits.
    pub low: u32,
}

// SAFETY: both fields are `u32`, which has no invalid bit patterns, so a
// `GpuVa` is valid for any byte contents -- it may be read by value from a
// register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for GpuVa {}

impl GpuVa {
    /// Packs the split address into a 64-bit address value.
    #[must_use]
    pub const fn pack(self) -> u64 {
        self.low as u64 | ((self.high as u64) << 32)
    }
}
