// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Color render target texture format.

use ryujinx_graphics_gal::Format;

use crate::image::FormatInfo;

/// Color texture format enum (Maxwell RT format codes).
///
/// `TryFromPrimitive` gives a safe `u32` -> `ColorFormat` conversion for parsing
/// the format out of a guest-written register (an unknown code yields `Err`,
/// avoiding the undefined behaviour a raw `transmute` would have on an invalid
/// discriminant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::TryFromPrimitive)]
#[repr(u32)]
#[allow(missing_docs)]
pub enum ColorFormat {
    R32G32B32A32Float = 0xc0,
    R32G32B32A32Sint = 0xc1,
    R32G32B32A32Uint = 0xc2,
    R32G32B32X32Float = 0xc3,
    R32G32B32X32Sint = 0xc4,
    R32G32B32X32Uint = 0xc5,
    R16G16B16X16Unorm = 0xc6,
    R16G16B16X16Snorm = 0xc7,
    R16G16B16X16Sint = 0xc8,
    R16G16B16X16Uint = 0xc9,
    R16G16B16A16Float = 0xca,
    R32G32Float = 0xcb,
    R32G32Sint = 0xcc,
    R32G32Uint = 0xcd,
    R16G16B16X16Float = 0xce,
    B8G8R8A8Unorm = 0xcf,
    B8G8R8A8Srgb = 0xd0,
    R10G10B10A2Unorm = 0xd1,
    R10G10B10A2Uint = 0xd2,
    R8G8B8A8Unorm = 0xd5,
    R8G8B8A8Srgb = 0xd6,
    R8G8B8X8Snorm = 0xd7,
    R8G8B8X8Sint = 0xd8,
    R8G8B8X8Uint = 0xd9,
    R16G16Unorm = 0xda,
    R16G16Snorm = 0xdb,
    R16G16Sint = 0xdc,
    R16G16Uint = 0xdd,
    R16G16Float = 0xde,
    B10G10R10A2Unorm = 0xdf,
    R11G11B10Float = 0xe0,
    R32Sint = 0xe3,
    R32Uint = 0xe4,
    R32Float = 0xe5,
    B8G8R8X8Unorm = 0xe6,
    B8G8R8X8Srgb = 0xe7,
    B5G6R5Unorm = 0xe8,
    B5G5R5A1Unorm = 0xe9,
    R8G8Unorm = 0xea,
    R8G8Snorm = 0xeb,
    R8G8Sint = 0xec,
    R8G8Uint = 0xed,
    R16Unorm = 0xee,
    R16Snorm = 0xef,
    R16Sint = 0xf0,
    R16Uint = 0xf1,
    R16Float = 0xf2,
    R8Unorm = 0xf3,
    R8Snorm = 0xf4,
    R8Sint = 0xf5,
    R8Uint = 0xf6,
    A8Unorm = 0xf7,
    B5G5R5X1Unorm = 0xf8,
    R8G8B8X8Unorm = 0xf9,
    R8G8B8X8Srgb = 0xfa,
}

impl ColorFormat {
    /// Converts to host-compatible [`FormatInfo`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub const fn convert(self) -> FormatInfo {
        match self {
            Self::R32G32B32A32Float => FormatInfo::new(Format::R32G32B32A32Float, 1, 1, 16, 4),
            Self::R32G32B32A32Sint => FormatInfo::new(Format::R32G32B32A32Sint, 1, 1, 16, 4),
            Self::R32G32B32A32Uint => FormatInfo::new(Format::R32G32B32A32Uint, 1, 1, 16, 4),
            Self::R32G32B32X32Float => FormatInfo::new(Format::R32G32B32A32Float, 1, 1, 16, 4),
            Self::R32G32B32X32Sint => FormatInfo::new(Format::R32G32B32A32Sint, 1, 1, 16, 4),
            Self::R32G32B32X32Uint => FormatInfo::new(Format::R32G32B32A32Uint, 1, 1, 16, 4),
            Self::R16G16B16X16Unorm => FormatInfo::new(Format::R16G16B16A16Unorm, 1, 1, 8, 4),
            Self::R16G16B16X16Snorm => FormatInfo::new(Format::R16G16B16A16Snorm, 1, 1, 8, 4),
            Self::R16G16B16X16Sint => FormatInfo::new(Format::R16G16B16A16Sint, 1, 1, 8, 4),
            Self::R16G16B16X16Uint => FormatInfo::new(Format::R16G16B16A16Uint, 1, 1, 8, 4),
            Self::R16G16B16A16Float => FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4),
            Self::R32G32Float => FormatInfo::new(Format::R32G32Float, 1, 1, 8, 2),
            Self::R32G32Sint => FormatInfo::new(Format::R32G32Sint, 1, 1, 8, 2),
            Self::R32G32Uint => FormatInfo::new(Format::R32G32Uint, 1, 1, 8, 2),
            Self::R16G16B16X16Float => FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4),
            Self::B8G8R8A8Unorm => FormatInfo::new(Format::B8G8R8A8Unorm, 1, 1, 4, 4),
            Self::B8G8R8A8Srgb => FormatInfo::new(Format::B8G8R8A8Srgb, 1, 1, 4, 4),
            Self::R10G10B10A2Unorm => FormatInfo::new(Format::R10G10B10A2Unorm, 1, 1, 4, 4),
            Self::R10G10B10A2Uint => FormatInfo::new(Format::R10G10B10A2Uint, 1, 1, 4, 4),
            Self::R8G8B8A8Unorm => FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            Self::R8G8B8A8Srgb => FormatInfo::new(Format::R8G8B8A8Srgb, 1, 1, 4, 4),
            Self::R8G8B8X8Snorm => FormatInfo::new(Format::R8G8B8A8Snorm, 1, 1, 4, 4),
            Self::R8G8B8X8Sint => FormatInfo::new(Format::R8G8B8A8Sint, 1, 1, 4, 4),
            Self::R8G8B8X8Uint => FormatInfo::new(Format::R8G8B8A8Uint, 1, 1, 4, 4),
            Self::R16G16Unorm => FormatInfo::new(Format::R16G16Unorm, 1, 1, 4, 2),
            Self::R16G16Snorm => FormatInfo::new(Format::R16G16Snorm, 1, 1, 4, 2),
            Self::R16G16Sint => FormatInfo::new(Format::R16G16Sint, 1, 1, 4, 2),
            Self::R16G16Uint => FormatInfo::new(Format::R16G16Uint, 1, 1, 4, 2),
            Self::R16G16Float => FormatInfo::new(Format::R16G16Float, 1, 1, 4, 2),
            Self::B10G10R10A2Unorm => FormatInfo::new(Format::B10G10R10A2Unorm, 1, 1, 4, 4),
            Self::R11G11B10Float => FormatInfo::new(Format::R11G11B10Float, 1, 1, 4, 3),
            Self::R32Sint => FormatInfo::new(Format::R32Sint, 1, 1, 4, 1),
            Self::R32Uint => FormatInfo::new(Format::R32Uint, 1, 1, 4, 1),
            Self::R32Float => FormatInfo::new(Format::R32Float, 1, 1, 4, 1),
            Self::B8G8R8X8Unorm => FormatInfo::new(Format::B8G8R8A8Unorm, 1, 1, 4, 4),
            Self::B8G8R8X8Srgb => FormatInfo::new(Format::B8G8R8A8Srgb, 1, 1, 4, 4),
            Self::B5G6R5Unorm => FormatInfo::new(Format::B5G6R5Unorm, 1, 1, 2, 3),
            Self::B5G5R5A1Unorm => FormatInfo::new(Format::B5G5R5A1Unorm, 1, 1, 2, 4),
            Self::R8G8Unorm => FormatInfo::new(Format::R8G8Unorm, 1, 1, 2, 2),
            Self::R8G8Snorm => FormatInfo::new(Format::R8G8Snorm, 1, 1, 2, 2),
            Self::R8G8Sint => FormatInfo::new(Format::R8G8Sint, 1, 1, 2, 2),
            Self::R8G8Uint => FormatInfo::new(Format::R8G8Uint, 1, 1, 2, 2),
            Self::R16Unorm => FormatInfo::new(Format::R16Unorm, 1, 1, 2, 1),
            Self::R16Snorm => FormatInfo::new(Format::R16Snorm, 1, 1, 2, 1),
            Self::R16Sint => FormatInfo::new(Format::R16Sint, 1, 1, 2, 1),
            Self::R16Uint => FormatInfo::new(Format::R16Uint, 1, 1, 2, 1),
            Self::R16Float => FormatInfo::new(Format::R16Float, 1, 1, 2, 1),
            Self::R8Unorm => FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1),
            Self::R8Snorm => FormatInfo::new(Format::R8Snorm, 1, 1, 1, 1),
            Self::R8Sint => FormatInfo::new(Format::R8Sint, 1, 1, 1, 1),
            Self::R8Uint => FormatInfo::new(Format::R8Uint, 1, 1, 1, 1),
            Self::A8Unorm => FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1),
            Self::B5G5R5X1Unorm => FormatInfo::new(Format::B5G5R5A1Unorm, 1, 1, 2, 4),
            Self::R8G8B8X8Unorm => FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            Self::R8G8B8X8Srgb => FormatInfo::new(Format::R8G8B8A8Srgb, 1, 1, 4, 4),
        }
    }

    /// Returns `true` if the format has no alpha component (RGBX).
    #[must_use]
    pub const fn no_alpha(self) -> bool {
        matches!(
            self,
            Self::R32G32B32X32Float
                | Self::R32G32B32X32Sint
                | Self::R32G32B32X32Uint
                | Self::R16G16B16X16Unorm
                | Self::R16G16B16X16Snorm
                | Self::R16G16B16X16Sint
                | Self::R16G16B16X16Uint
                | Self::R16G16B16X16Float
                | Self::R8G8B8X8Snorm
                | Self::R8G8B8X8Sint
                | Self::R8G8B8X8Uint
                | Self::B8G8R8X8Unorm
                | Self::B8G8R8X8Srgb
                | Self::B5G5R5X1Unorm
                | Self::R8G8B8X8Unorm
                | Self::R8G8B8X8Srgb
        )
    }
}
