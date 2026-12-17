// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_gal::Format;

/// Texture format information.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatInfo {
    /// The format of the texture data.
    pub format: Format,
    /// Block width for compressed formats (1 for non-compressed).
    pub block_width: u8,
    /// Block height for compressed formats (1 for non-compressed).
    pub block_height: u8,
    /// Bytes occupied by a single pixel in memory.
    pub bytes_per_pixel: u8,
    /// Maximum number of components defined (in RGBA order).
    pub components: u8,
}

impl FormatInfo {
    /// An invalid texture format.
    pub const INVALID: Self = Self::new(Format::R8Unorm, 0, 0, 0, 0);

    /// A default, generic RGBA8 texture format.
    pub const DEFAULT: Self = Self::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);

    /// Constructs a new `FormatInfo`.
    #[must_use]
    pub const fn new(
        format: Format,
        block_width: u8,
        block_height: u8,
        bytes_per_pixel: u8,
        components: u8,
    ) -> Self {
        Self {
            format,
            block_width,
            block_height,
            bytes_per_pixel,
            components,
        }
    }

    /// Returns `true` if this is a compressed format (block size > 1).
    #[must_use]
    pub const fn is_compressed(&self) -> bool {
        (self.block_width | self.block_height) != 1
    }
}

impl Default for FormatInfo {
    fn default() -> Self {
        Self::DEFAULT
    }
}
