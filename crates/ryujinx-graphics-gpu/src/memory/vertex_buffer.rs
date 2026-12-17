// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_memory::range::MultiRange;

/// GPU vertex buffer information.
#[derive(Debug, Clone)]
pub struct VertexBuffer {
    /// Physical memory ranges.
    pub range: MultiRange,
    /// Stride in bytes.
    pub stride: i32,
    /// Instance divisor.
    pub divisor: i32,
}
