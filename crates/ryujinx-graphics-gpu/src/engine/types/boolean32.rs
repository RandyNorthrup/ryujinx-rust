// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Boolean value, stored as a 32-bit integer in memory.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct Boolean32(u32);

// SAFETY: the struct is a transparent wrapper over a single `u32`, which has
// no invalid bit pattern (truthiness is decided by bit 0 on conversion), so a
// `Boolean32` is valid for any byte contents -- it may be read by value from
// the register file via `DeviceState::field`.
unsafe impl ryujinx_graphics_device::RegisterField for Boolean32 {}

impl Boolean32 {
    /// Creates a new `Boolean32` from a raw u32 value.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }
}

impl From<Boolean32> for bool {
    fn from(value: Boolean32) -> Self {
        (value.0 & 1) != 0
    }
}

impl From<bool> for Boolean32 {
    fn from(value: bool) -> Self {
        Self(u32::from(value))
    }
}
