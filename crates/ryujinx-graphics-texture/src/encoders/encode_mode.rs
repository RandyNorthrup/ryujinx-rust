// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// BC7 encoder mode selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum EncodeMode {
    /// Fast encoding (fewer partition candidates).
    Fast = 0,
    /// Exhaustive encoding (all partition candidates).
    Exhaustive = 1,
}

impl EncodeMode {
    /// Mode mask for extracting the base mode from a combined flags value.
    pub const MODE_MASK: u32 = 0xff;
    /// Flag bit indicating multithreaded encoding.
    pub const MULTITHREADED: u32 = 1 << 8;
}
