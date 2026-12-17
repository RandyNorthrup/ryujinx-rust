// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_shader::enums::BufferUsageFlags;
use ryujinx_memory::range::MultiRange;

/// Memory range used for buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferBounds {
    /// Physical memory ranges where the buffer is mapped.
    pub range: MultiRange,
    /// Buffer usage flags.
    pub flags: BufferUsageFlags,
}

impl BufferBounds {
    /// Creates a new buffer region.
    #[must_use]
    pub const fn new(range: MultiRange, flags: BufferUsageFlags) -> Self {
        Self { range, flags }
    }

    /// Returns `true` if the backing memory for the buffer does not exist.
    #[must_use]
    pub fn is_unmapped(&self) -> bool {
        self.range.is_unmapped()
    }
}
