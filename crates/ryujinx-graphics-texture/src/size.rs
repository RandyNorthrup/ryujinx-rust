// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Texture dimensions (width, height, depth).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    /// Width in pixels (or blocks for compressed formats).
    pub width: i32,
    /// Height in pixels (or blocks for compressed formats).
    pub height: i32,
    /// Depth (for 3D textures).
    pub depth: i32,
}

impl Size {
    /// Create a new size.
    #[must_use]
    pub const fn new(width: i32, height: i32, depth: i32) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }
}
