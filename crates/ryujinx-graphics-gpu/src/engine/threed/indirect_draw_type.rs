// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Indirect draw type flags.

use bitflags::bitflags;

bitflags! {
    /// Indirect draw type, which can be indexed or non-indexed, with or without a draw count.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct IndirectDrawType: u32 {
        /// Indexed draw flag.
        const INDEXED = 1 << 0;
        /// Draw count flag.
        const COUNT = 1 << 1;
    }
}

impl IndirectDrawType {
    /// Non-indexed draw without draw count.
    pub const DRAW_INDIRECT: Self = Self::empty();
    /// Indexed draw without draw count.
    pub const DRAW_INDEXED_INDIRECT: Self = Self::INDEXED;
    /// Non-indexed draw with draw count.
    pub const DRAW_INDIRECT_COUNT: Self = Self::COUNT;
    /// Indexed draw with draw count.
    pub const DRAW_INDEXED_INDIRECT_COUNT: Self = Self::INDEXED.union(Self::COUNT);
}
