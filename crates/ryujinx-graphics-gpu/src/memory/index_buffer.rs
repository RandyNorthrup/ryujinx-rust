// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_gal::IndexType;
use ryujinx_memory::range::MultiRange;

/// GPU index buffer information.
#[derive(Debug, Clone)]
pub struct IndexBuffer {
    /// Physical memory ranges.
    pub range: MultiRange,
    /// Index element type.
    pub index_type: IndexType,
}
