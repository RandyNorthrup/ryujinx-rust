// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// A contiguous region described by an offset and size in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    /// Byte offset of the region start.
    pub offset: i32,
    /// Byte size of the region.
    pub size: i32,
}

impl Region {
    /// Create a new region.
    #[must_use]
    pub const fn new(offset: i32, size: i32) -> Self {
        Self { offset, size }
    }
}
