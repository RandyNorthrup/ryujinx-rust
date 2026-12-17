// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Depth-stencil render target format.

use ryujinx_graphics_gal::Format;

use crate::image::FormatInfo;

/// Depth-stencil texture format enum (Maxwell ZT format codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(missing_docs)]
pub enum ZetaFormat {
    Zf32 = 0xa,
    Z16 = 0x13,
    Z24S8 = 0x14,
    X8Z24 = 0x15,
    S8Z24 = 0x16,
    S8Uint = 0x17,
    Zf32X24S8 = 0x19,
}

impl ZetaFormat {
    /// Converts to host-compatible [`FormatInfo`].
    #[must_use]
    pub const fn convert(self) -> FormatInfo {
        match self {
            Self::Zf32 => FormatInfo::new(Format::D32Float, 1, 1, 4, 1),
            Self::Z16 => FormatInfo::new(Format::D16Unorm, 1, 1, 2, 1),
            Self::Z24S8 => FormatInfo::new(Format::D24UnormS8Uint, 1, 1, 4, 2),
            Self::X8Z24 => FormatInfo::new(Format::X8UintD24Unorm, 1, 1, 4, 1),
            Self::S8Z24 => FormatInfo::new(Format::S8UintD24Unorm, 1, 1, 4, 2),
            Self::S8Uint => FormatInfo::new(Format::S8Uint, 1, 1, 1, 1),
            Self::Zf32X24S8 => FormatInfo::new(Format::D32FloatS8Uint, 1, 1, 8, 2),
        }
    }
}
