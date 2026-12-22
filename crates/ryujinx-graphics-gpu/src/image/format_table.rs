// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Static lookup tables mapping GPU texture and vertex attribute format codes
//! to [`FormatInfo`] / [`Format`] values.

use ryujinx_graphics_gal::Format;

use super::FormatInfo;

/// Try getting texture format info from an encoded Maxwell texture descriptor integer.
///
/// The `encoded` value comes directly from the texture descriptor register.
/// If `is_srgb` is `true`, the sRGB bit is set before lookup.
///
/// Returns `None` when the encoded value has no known mapping.
#[must_use]
pub fn try_get_texture_format(encoded: u32, is_srgb: bool) -> Option<FormatInfo> {
    let is_packed = (encoded & 0x8000_0000) != 0;
    let mut key = encoded & !0x8000_0000;

    if is_srgb {
        key |= 1 << 19;
    }

    let mut info = texture_format_lookup(key)?;

    if is_packed && !info.format.is_depth_or_stencil() {
        info = match info.bytes_per_pixel {
            1 => FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1),
            2 => FormatInfo::new(Format::R16Unorm, 1, 1, 2, 1),
            4 => FormatInfo::new(Format::R32Uint, 1, 1, 4, 1),
            8 => FormatInfo::new(Format::R32G32Uint, 1, 1, 8, 2),
            16 => FormatInfo::new(Format::R32G32B32A32Uint, 1, 1, 16, 4),
            _ => info,
        };
    }

    Some(info)
}

/// Try getting a vertex attribute [`Format`] from an encoded Maxwell attribute register.
///
/// Returns `None` when the encoded value has no known mapping.
#[must_use]
pub const fn try_get_attrib_format(encoded: u32) -> Option<Format> {
    #[allow(clippy::match_same_arms)]
    match encoded {
        // R8
        0x13a0_0000 => Some(Format::R8Unorm),
        0x0ba0_0000 => Some(Format::R8Snorm),
        0x23a0_0000 => Some(Format::R8Uint),
        0x1ba0_0000 => Some(Format::R8Sint),
        // R16
        0x3b60_0000 => Some(Format::R16Float),
        0x1360_0000 => Some(Format::R16Unorm),
        0x0b60_0000 => Some(Format::R16Snorm),
        0x2360_0000 => Some(Format::R16Uint),
        0x1b60_0000 => Some(Format::R16Sint),
        // R32
        0x3a40_0000 => Some(Format::R32Float),
        0x2240_0000 => Some(Format::R32Uint),
        0x1a40_0000 => Some(Format::R32Sint),
        // R8G8
        0x1300_0000 => Some(Format::R8G8Unorm),
        0x0b00_0000 => Some(Format::R8G8Snorm),
        0x2300_0000 => Some(Format::R8G8Uint),
        0x1b00_0000 => Some(Format::R8G8Sint),
        // R16G16
        0x39e0_0000 => Some(Format::R16G16Float),
        0x11e0_0000 => Some(Format::R16G16Unorm),
        0x09e0_0000 => Some(Format::R16G16Snorm),
        0x21e0_0000 => Some(Format::R16G16Uint),
        0x19e0_0000 => Some(Format::R16G16Sint),
        // R32G32
        0x3880_0000 => Some(Format::R32G32Float),
        0x2080_0000 => Some(Format::R32G32Uint),
        0x1880_0000 => Some(Format::R32G32Sint),
        // R8G8B8
        0x1260_0000 => Some(Format::R8G8B8Unorm),
        0x0a60_0000 => Some(Format::R8G8B8Snorm),
        0x2260_0000 => Some(Format::R8G8B8Uint),
        0x1a60_0000 => Some(Format::R8G8B8Sint),
        // R16G16B16
        0x38a0_0000 => Some(Format::R16G16B16Float),
        0x10a0_0000 => Some(Format::R16G16B16Unorm),
        0x08a0_0000 => Some(Format::R16G16B16Snorm),
        0x20a0_0000 => Some(Format::R16G16B16Uint),
        0x18a0_0000 => Some(Format::R16G16B16Sint),
        // R32G32B32
        0x3840_0000 => Some(Format::R32G32B32Float),
        0x2040_0000 => Some(Format::R32G32B32Uint),
        0x1840_0000 => Some(Format::R32G32B32Sint),
        // R8G8B8A8
        0x1140_0000 => Some(Format::R8G8B8A8Unorm),
        0x0940_0000 => Some(Format::R8G8B8A8Snorm),
        0x2140_0000 => Some(Format::R8G8B8A8Uint),
        0x1940_0000 => Some(Format::R8G8B8A8Sint),
        // R16G16B16A16
        0x3860_0000 => Some(Format::R16G16B16A16Float),
        0x1060_0000 => Some(Format::R16G16B16A16Unorm),
        0x0860_0000 => Some(Format::R16G16B16A16Snorm),
        0x2060_0000 => Some(Format::R16G16B16A16Uint),
        0x1860_0000 => Some(Format::R16G16B16A16Sint),
        // R32G32B32A32
        0x3820_0000 => Some(Format::R32G32B32A32Float),
        0x2020_0000 => Some(Format::R32G32B32A32Uint),
        0x1820_0000 => Some(Format::R32G32B32A32Sint),
        // A2B10G10R10
        0x1600_0000 => Some(Format::R10G10B10A2Unorm),
        0x2600_0000 => Some(Format::R10G10B10A2Uint),
        // B10G11R11
        0x3e20_0000 => Some(Format::R11G11B10Float),
        // Scaled
        0x2ba0_0000 => Some(Format::R8Uscaled),
        0x33a0_0000 => Some(Format::R8Sscaled),
        0x2b60_0000 => Some(Format::R16Uscaled),
        0x3360_0000 => Some(Format::R16Sscaled),
        0x2a40_0000 => Some(Format::R32Uscaled),
        0x3240_0000 => Some(Format::R32Sscaled),
        0x2b00_0000 => Some(Format::R8G8Uscaled),
        0x3300_0000 => Some(Format::R8G8Sscaled),
        0x29e0_0000 => Some(Format::R16G16Uscaled),
        0x31e0_0000 => Some(Format::R16G16Sscaled),
        0x2880_0000 => Some(Format::R32G32Uscaled),
        0x3080_0000 => Some(Format::R32G32Sscaled),
        0x2a60_0000 => Some(Format::R8G8B8Uscaled),
        0x3260_0000 => Some(Format::R8G8B8Sscaled),
        0x28a0_0000 => Some(Format::R16G16B16Uscaled),
        0x30a0_0000 => Some(Format::R16G16B16Sscaled),
        0x2840_0000 => Some(Format::R32G32B32Uscaled),
        0x3040_0000 => Some(Format::R32G32B32Sscaled),
        0x2940_0000 => Some(Format::R8G8B8A8Uscaled),
        0x3140_0000 => Some(Format::R8G8B8A8Sscaled),
        0x2860_0000 => Some(Format::R16G16B16A16Uscaled),
        0x3060_0000 => Some(Format::R16G16B16A16Sscaled),
        0x2820_0000 => Some(Format::R32G32B32A32Uscaled),
        0x3020_0000 => Some(Format::R32G32B32A32Sscaled),
        0x0e00_0000 => Some(Format::R10G10B10A2Snorm),
        0x1e00_0000 => Some(Format::R10G10B10A2Sint),
        0x2e00_0000 => Some(Format::R10G10B10A2Uscaled),
        0x3600_0000 => Some(Format::R10G10B10A2Sscaled),
        // A8B8G8R8 (special)
        0x25e0_0000 => Some(Format::A8B8G8R8Uint),
        _ => None,
    }
}

/// Try getting a single-component vertex attribute format from an encoded
/// Maxwell attribute register.
///
/// Returns `(format, components_count)` where `format` is the single-component
/// equivalent and `components_count` is the original number of components.
/// Some formats are converted (e.g. Uscaled -> Uint) because GPUs do not
/// support them as buffer texture formats.
#[must_use]
pub const fn try_get_single_component_attrib_format(encoded: u32) -> Option<(Format, i32)> {
    #[allow(clippy::match_same_arms)]
    match encoded {
        // R8
        0x13a0_0000 => Some((Format::R8Unorm, 1)),
        0x0ba0_0000 => Some((Format::R8Snorm, 1)),
        0x23a0_0000 => Some((Format::R8Uint, 1)),
        0x1ba0_0000 => Some((Format::R8Sint, 1)),
        // R16
        0x3b60_0000 => Some((Format::R16Float, 1)),
        0x1360_0000 => Some((Format::R16Unorm, 1)),
        0x0b60_0000 => Some((Format::R16Snorm, 1)),
        0x2360_0000 => Some((Format::R16Uint, 1)),
        0x1b60_0000 => Some((Format::R16Sint, 1)),
        // R32
        0x3a40_0000 => Some((Format::R32Float, 1)),
        0x2240_0000 => Some((Format::R32Uint, 1)),
        0x1a40_0000 => Some((Format::R32Sint, 1)),
        // R8G8 -> R8 x2
        0x1300_0000 => Some((Format::R8Unorm, 2)),
        0x0b00_0000 => Some((Format::R8Snorm, 2)),
        0x2300_0000 => Some((Format::R8Uint, 2)),
        0x1b00_0000 => Some((Format::R8Sint, 2)),
        // R16G16 -> R16 x2
        0x39e0_0000 => Some((Format::R16Float, 2)),
        0x11e0_0000 => Some((Format::R16Unorm, 2)),
        0x09e0_0000 => Some((Format::R16Snorm, 2)),
        0x21e0_0000 => Some((Format::R16Uint, 2)),
        0x19e0_0000 => Some((Format::R16Sint, 2)),
        // R32G32 -> R32 x2
        0x3880_0000 => Some((Format::R32Float, 2)),
        0x2080_0000 => Some((Format::R32Uint, 2)),
        0x1880_0000 => Some((Format::R32Sint, 2)),
        // R8G8B8 -> R8 x3
        0x1260_0000 => Some((Format::R8Unorm, 3)),
        0x0a60_0000 => Some((Format::R8Snorm, 3)),
        0x2260_0000 => Some((Format::R8Uint, 3)),
        0x1a60_0000 => Some((Format::R8Sint, 3)),
        // R16G16B16 -> R16 x3
        0x38a0_0000 => Some((Format::R16Float, 3)),
        0x10a0_0000 => Some((Format::R16Unorm, 3)),
        0x08a0_0000 => Some((Format::R16Snorm, 3)),
        0x20a0_0000 => Some((Format::R16Uint, 3)),
        0x18a0_0000 => Some((Format::R16Sint, 3)),
        // R32G32B32 -> R32 x3
        0x3840_0000 => Some((Format::R32Float, 3)),
        0x2040_0000 => Some((Format::R32Uint, 3)),
        0x1840_0000 => Some((Format::R32Sint, 3)),
        // R8G8B8A8 -> R8 x4
        0x1140_0000 => Some((Format::R8Unorm, 4)),
        0x0940_0000 => Some((Format::R8Snorm, 4)),
        0x2140_0000 => Some((Format::R8Uint, 4)),
        0x1940_0000 => Some((Format::R8Sint, 4)),
        // R16G16B16A16 -> R16 x4
        0x3860_0000 => Some((Format::R16Float, 4)),
        0x1060_0000 => Some((Format::R16Unorm, 4)),
        0x0860_0000 => Some((Format::R16Snorm, 4)),
        0x2060_0000 => Some((Format::R16Uint, 4)),
        0x1860_0000 => Some((Format::R16Sint, 4)),
        // R32G32B32A32 -> R32 x4
        0x3820_0000 => Some((Format::R32Float, 4)),
        0x2020_0000 => Some((Format::R32Uint, 4)),
        0x1820_0000 => Some((Format::R32Sint, 4)),
        // A2B10G10R10
        0x1600_0000 => Some((Format::R10G10B10A2Unorm, 4)),
        0x2600_0000 => Some((Format::R10G10B10A2Uint, 4)),
        // B10G11R11
        0x3e20_0000 => Some((Format::R11G11B10Float, 3)),
        // Scaled -> converted to Int/Uint for buffer texture compat
        0x2ba0_0000 => Some((Format::R8Uint, 1)),
        0x33a0_0000 => Some((Format::R8Sint, 1)),
        0x2b60_0000 => Some((Format::R16Uint, 1)),
        0x3360_0000 => Some((Format::R16Sint, 1)),
        0x2a40_0000 => Some((Format::R32Uint, 1)),
        0x3240_0000 => Some((Format::R32Sint, 1)),
        0x2b00_0000 => Some((Format::R8Uint, 2)),
        0x3300_0000 => Some((Format::R8Sint, 2)),
        0x29e0_0000 => Some((Format::R16Uint, 2)),
        0x31e0_0000 => Some((Format::R16Sint, 2)),
        0x2880_0000 => Some((Format::R32Uint, 2)),
        0x3080_0000 => Some((Format::R32Sint, 2)),
        0x2a60_0000 => Some((Format::R8Uint, 3)),
        0x3260_0000 => Some((Format::R8Sint, 3)),
        0x28a0_0000 => Some((Format::R16Uint, 3)),
        0x30a0_0000 => Some((Format::R16Sint, 3)),
        0x2840_0000 => Some((Format::R32Uint, 3)),
        0x3040_0000 => Some((Format::R32Sint, 3)),
        0x2940_0000 => Some((Format::R8Uint, 4)),
        0x3140_0000 => Some((Format::R8Sint, 4)),
        0x2860_0000 => Some((Format::R16Uint, 4)),
        0x3060_0000 => Some((Format::R16Sint, 4)),
        0x2820_0000 => Some((Format::R32Uint, 4)),
        0x3020_0000 => Some((Format::R32Sint, 4)),
        0x0e00_0000 => Some((Format::R10G10B10A2Uint, 4)),
        0x1e00_0000 => Some((Format::R10G10B10A2Uint, 4)),
        0x2e00_0000 => Some((Format::R10G10B10A2Uint, 4)),
        0x3600_0000 => Some((Format::R10G10B10A2Sint, 4)),
        _ => None,
    }
}

/// Internal lookup: encoded texture format key -> `FormatInfo`.
const fn texture_format_lookup(key: u32) -> Option<FormatInfo> {
    #[allow(clippy::match_same_arms)]
    let info = match key {
        // -- R8 --
        0x0002_491d => FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1),
        0x0001_249d => FormatInfo::new(Format::R8Snorm, 1, 1, 1, 1),
        0x0004_921d => FormatInfo::new(Format::R8Uint, 1, 1, 1, 1),
        0x0003_6d9d => FormatInfo::new(Format::R8Sint, 1, 1, 1, 1),
        // -- R16 --
        0x0007_ff9b => FormatInfo::new(Format::R16Float, 1, 1, 2, 1),
        0x0002_491b => FormatInfo::new(Format::R16Unorm, 1, 1, 2, 1),
        0x0001_249b => FormatInfo::new(Format::R16Snorm, 1, 1, 2, 1),
        0x0004_921b => FormatInfo::new(Format::R16Uint, 1, 1, 2, 1),
        0x0003_6d9b => FormatInfo::new(Format::R16Sint, 1, 1, 2, 1),
        // -- R32 --
        0x0007_ff8f => FormatInfo::new(Format::R32Float, 1, 1, 4, 1),
        0x0004_920f => FormatInfo::new(Format::R32Uint, 1, 1, 4, 1),
        0x0003_6d8f => FormatInfo::new(Format::R32Sint, 1, 1, 4, 1),
        // -- G8R8 --
        0x0002_4918 => FormatInfo::new(Format::R8G8Unorm, 1, 1, 2, 2),
        0x0001_2498 => FormatInfo::new(Format::R8G8Snorm, 1, 1, 2, 2),
        0x0004_9218 => FormatInfo::new(Format::R8G8Uint, 1, 1, 2, 2),
        0x0003_6d98 => FormatInfo::new(Format::R8G8Sint, 1, 1, 2, 2),
        // -- R16G16 --
        0x0007_ff8c => FormatInfo::new(Format::R16G16Float, 1, 1, 4, 2),
        0x0002_490c => FormatInfo::new(Format::R16G16Unorm, 1, 1, 4, 2),
        0x0001_248c => FormatInfo::new(Format::R16G16Snorm, 1, 1, 4, 2),
        0x0004_920c => FormatInfo::new(Format::R16G16Uint, 1, 1, 4, 2),
        0x0003_6d8c => FormatInfo::new(Format::R16G16Sint, 1, 1, 4, 2),
        // -- R32G32 --
        0x0007_ff84 => FormatInfo::new(Format::R32G32Float, 1, 1, 8, 2),
        0x0004_9204 => FormatInfo::new(Format::R32G32Uint, 1, 1, 8, 2),
        0x0003_6d84 => FormatInfo::new(Format::R32G32Sint, 1, 1, 8, 2),
        // -- R32G32B32 --
        0x0007_ff82 => FormatInfo::new(Format::R32G32B32Float, 1, 1, 12, 3),
        0x0004_9202 => FormatInfo::new(Format::R32G32B32Uint, 1, 1, 12, 3),
        0x0003_6d82 => FormatInfo::new(Format::R32G32B32Sint, 1, 1, 12, 3),
        // -- A8B8G8R8 --
        0x0002_4908 => FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
        0x0001_2488 => FormatInfo::new(Format::R8G8B8A8Snorm, 1, 1, 4, 4),
        0x0004_9208 => FormatInfo::new(Format::R8G8B8A8Uint, 1, 1, 4, 4),
        0x0003_6d88 => FormatInfo::new(Format::R8G8B8A8Sint, 1, 1, 4, 4),
        // -- R16G16B16A16 --
        0x0007_ff83 => FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4),
        0x0002_4903 => FormatInfo::new(Format::R16G16B16A16Unorm, 1, 1, 8, 4),
        0x0001_2483 => FormatInfo::new(Format::R16G16B16A16Snorm, 1, 1, 8, 4),
        0x0004_9203 => FormatInfo::new(Format::R16G16B16A16Uint, 1, 1, 8, 4),
        0x0003_6d83 => FormatInfo::new(Format::R16G16B16A16Sint, 1, 1, 8, 4),
        // -- R32G32B32A32 --
        0x0007_ff81 => FormatInfo::new(Format::R32G32B32A32Float, 1, 1, 16, 4),
        0x0004_9201 => FormatInfo::new(Format::R32G32B32A32Uint, 1, 1, 16, 4),
        0x0003_6d81 => FormatInfo::new(Format::R32G32B32A32Sint, 1, 1, 16, 4),
        // -- Depth / Stencil --
        0x0002_493a => FormatInfo::new(Format::D16Unorm, 1, 1, 2, 1),
        0x0004_913a => FormatInfo::new(Format::D16Unorm, 1, 1, 2, 1),
        0x0002_4baf => FormatInfo::new(Format::D32Float, 1, 1, 4, 1),
        0x0004_93af => FormatInfo::new(Format::D32Float, 1, 1, 4, 1),
        0x0007_ffaf => FormatInfo::new(Format::D32Float, 1, 1, 4, 1),
        0x0002_490d => FormatInfo::new(Format::S8UintD24Unorm, 1, 1, 4, 2),
        0x0002_510d => FormatInfo::new(Format::S8UintD24Unorm, 1, 1, 4, 2),
        0x0004_910d => FormatInfo::new(Format::S8UintD24Unorm, 1, 1, 4, 2),
        0x0002_4a0e => FormatInfo::new(Format::D24UnormS8Uint, 1, 1, 4, 2),
        0x0004_8a0e => FormatInfo::new(Format::D24UnormS8Uint, 1, 1, 4, 2),
        0x0002_4a29 => FormatInfo::new(Format::D24UnormS8Uint, 1, 1, 4, 2),
        0x0004_8a29 => FormatInfo::new(Format::D24UnormS8Uint, 1, 1, 4, 2),
        0x0002_492a => FormatInfo::new(Format::X8UintD24Unorm, 1, 1, 4, 2),
        0x0002_512a => FormatInfo::new(Format::X8UintD24Unorm, 1, 1, 4, 2),
        0x0004_912a => FormatInfo::new(Format::X8UintD24Unorm, 1, 1, 4, 2),
        0x0002_492b => FormatInfo::new(Format::S8UintD24Unorm, 1, 1, 4, 2),
        0x0002_512b => FormatInfo::new(Format::S8UintD24Unorm, 1, 1, 4, 2),
        0x0004_912b => FormatInfo::new(Format::S8UintD24Unorm, 1, 1, 4, 2),
        0x0002_5385 => FormatInfo::new(Format::D32FloatS8Uint, 1, 1, 8, 2),
        0x0004_9385 => FormatInfo::new(Format::D32FloatS8Uint, 1, 1, 8, 2),
        0x0007_f385 => FormatInfo::new(Format::D32FloatS8Uint, 1, 1, 8, 2),
        0x0002_53b0 => FormatInfo::new(Format::D32FloatS8Uint, 1, 1, 8, 2),
        0x0004_93b0 => FormatInfo::new(Format::D32FloatS8Uint, 1, 1, 8, 2),
        0x0007_f3b0 => FormatInfo::new(Format::D32FloatS8Uint, 1, 1, 8, 2),
        // -- sRGB --
        0x000a_4908 => FormatInfo::new(Format::R8G8B8A8Srgb, 1, 1, 4, 4),
        // -- Packed small --
        0x0002_491e => FormatInfo::new(Format::R4G4Unorm, 1, 1, 1, 2),
        0x0002_4912 => FormatInfo::new(Format::R4G4B4A4Unorm, 1, 1, 2, 4),
        0x0002_4914 => FormatInfo::new(Format::R5G5B5A1Unorm, 1, 1, 2, 4),
        0x0002_4915 => FormatInfo::new(Format::R5G6B5Unorm, 1, 1, 2, 3),
        // -- A2B10G10R10 --
        0x0002_4909 => FormatInfo::new(Format::R10G10B10A2Unorm, 1, 1, 4, 4),
        0x0004_9209 => FormatInfo::new(Format::R10G10B10A2Uint, 1, 1, 4, 4),
        // -- Special float --
        0x0007_ffa1 => FormatInfo::new(Format::R11G11B10Float, 1, 1, 4, 3),
        0x0007_ffa0 => FormatInfo::new(Format::R9G9B9E5Float, 1, 1, 4, 4),
        // -- BC --
        0x0002_4924 => FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4),
        0x0002_4925 => FormatInfo::new(Format::Bc2Unorm, 4, 4, 16, 4),
        0x0002_4926 => FormatInfo::new(Format::Bc3Unorm, 4, 4, 16, 4),
        0x000a_4924 => FormatInfo::new(Format::Bc1RgbaSrgb, 4, 4, 8, 4),
        0x000a_4925 => FormatInfo::new(Format::Bc2Srgb, 4, 4, 16, 4),
        0x000a_4926 => FormatInfo::new(Format::Bc3Srgb, 4, 4, 16, 4),
        0x0002_4927 => FormatInfo::new(Format::Bc4Unorm, 4, 4, 8, 1),
        0x0001_24a7 => FormatInfo::new(Format::Bc4Snorm, 4, 4, 8, 1),
        0x0002_4928 => FormatInfo::new(Format::Bc5Unorm, 4, 4, 16, 2),
        0x0001_24a8 => FormatInfo::new(Format::Bc5Snorm, 4, 4, 16, 2),
        0x0002_4917 => FormatInfo::new(Format::Bc7Unorm, 4, 4, 16, 4),
        0x000a_4917 => FormatInfo::new(Format::Bc7Srgb, 4, 4, 16, 4),
        0x0007_ff90 => FormatInfo::new(Format::Bc6HSfloat, 4, 4, 16, 4),
        0x0007_ff91 => FormatInfo::new(Format::Bc6HUfloat, 4, 4, 16, 4),
        // -- ETC2 --
        0x0002_4906 => FormatInfo::new(Format::Etc2RgbUnorm, 4, 4, 8, 3),
        0x0002_490a => FormatInfo::new(Format::Etc2RgbPtaUnorm, 4, 4, 8, 4),
        0x0002_490b => FormatInfo::new(Format::Etc2RgbaUnorm, 4, 4, 16, 4),
        0x000a_4906 => FormatInfo::new(Format::Etc2RgbSrgb, 4, 4, 8, 3),
        0x000a_490a => FormatInfo::new(Format::Etc2RgbPtaSrgb, 4, 4, 8, 4),
        0x000a_490b => FormatInfo::new(Format::Etc2RgbaSrgb, 4, 4, 16, 4),
        // -- ASTC (unorm) --
        0x0002_4940 => FormatInfo::new(Format::Astc4x4Unorm, 4, 4, 16, 4),
        0x0002_4950 => FormatInfo::new(Format::Astc5x4Unorm, 5, 4, 16, 4),
        0x0002_4941 => FormatInfo::new(Format::Astc5x5Unorm, 5, 5, 16, 4),
        0x0002_4951 => FormatInfo::new(Format::Astc6x5Unorm, 6, 5, 16, 4),
        0x0002_4942 => FormatInfo::new(Format::Astc6x6Unorm, 6, 6, 16, 4),
        0x0002_4955 => FormatInfo::new(Format::Astc8x5Unorm, 8, 5, 16, 4),
        0x0002_4952 => FormatInfo::new(Format::Astc8x6Unorm, 8, 6, 16, 4),
        0x0002_4944 => FormatInfo::new(Format::Astc8x8Unorm, 8, 8, 16, 4),
        0x0002_4956 => FormatInfo::new(Format::Astc10x5Unorm, 10, 5, 16, 4),
        0x0002_4957 => FormatInfo::new(Format::Astc10x6Unorm, 10, 6, 16, 4),
        0x0002_4953 => FormatInfo::new(Format::Astc10x8Unorm, 10, 8, 16, 4),
        0x0002_4945 => FormatInfo::new(Format::Astc10x10Unorm, 10, 10, 16, 4),
        0x0002_4954 => FormatInfo::new(Format::Astc12x10Unorm, 12, 10, 16, 4),
        0x0002_4946 => FormatInfo::new(Format::Astc12x12Unorm, 12, 12, 16, 4),
        // -- ASTC (sRGB) --
        0x000a_4940 => FormatInfo::new(Format::Astc4x4Srgb, 4, 4, 16, 4),
        0x000a_4950 => FormatInfo::new(Format::Astc5x4Srgb, 5, 4, 16, 4),
        0x000a_4941 => FormatInfo::new(Format::Astc5x5Srgb, 5, 5, 16, 4),
        0x000a_4951 => FormatInfo::new(Format::Astc6x5Srgb, 6, 5, 16, 4),
        0x000a_4942 => FormatInfo::new(Format::Astc6x6Srgb, 6, 6, 16, 4),
        0x000a_4955 => FormatInfo::new(Format::Astc8x5Srgb, 8, 5, 16, 4),
        0x000a_4952 => FormatInfo::new(Format::Astc8x6Srgb, 8, 6, 16, 4),
        0x000a_4944 => FormatInfo::new(Format::Astc8x8Srgb, 8, 8, 16, 4),
        0x000a_4956 => FormatInfo::new(Format::Astc10x5Srgb, 10, 5, 16, 4),
        0x000a_4957 => FormatInfo::new(Format::Astc10x6Srgb, 10, 6, 16, 4),
        0x000a_4953 => FormatInfo::new(Format::Astc10x8Srgb, 10, 8, 16, 4),
        0x000a_4945 => FormatInfo::new(Format::Astc10x10Srgb, 10, 10, 16, 4),
        0x000a_4954 => FormatInfo::new(Format::Astc12x10Srgb, 12, 10, 16, 4),
        0x000a_4946 => FormatInfo::new(Format::Astc12x12Srgb, 12, 12, 16, 4),
        // -- A5B5G5R1 --
        0x0002_4913 => FormatInfo::new(Format::A1B5G5R5Unorm, 1, 1, 2, 4),
        _ => return None,
    };
    Some(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_r8g8b8a8_unorm() {
        let info = try_get_texture_format(0x0002_4908, false).unwrap();
        assert_eq!(info.format, Format::R8G8B8A8Unorm);
        assert_eq!(info.block_width, 1);
        assert_eq!(info.block_height, 1);
        assert_eq!(info.bytes_per_pixel, 4);
        assert_eq!(info.components, 4);
    }

    #[test]
    fn texture_r8g8b8a8_srgb_via_flag() {
        // Without srgb flag -> Unorm
        let info = try_get_texture_format(0x0002_4908, false).unwrap();
        assert_eq!(info.format, Format::R8G8B8A8Unorm);
        // With srgb flag -> Srgb
        let info = try_get_texture_format(0x0002_4908, true).unwrap();
        assert_eq!(info.format, Format::R8G8B8A8Srgb);
    }

    #[test]
    fn texture_depth_formats() {
        let info = try_get_texture_format(0x0002_493a, false).unwrap();
        assert_eq!(info.format, Format::D16Unorm);
        assert_eq!(info.bytes_per_pixel, 2);

        let info = try_get_texture_format(0x0007_ffaf, false).unwrap();
        assert_eq!(info.format, Format::D32Float);

        let info = try_get_texture_format(0x0002_4a29, false).unwrap();
        assert_eq!(info.format, Format::D24UnormS8Uint);

        let info = try_get_texture_format(0x0002_510d, false).unwrap();
        assert_eq!(info.format, Format::S8UintD24Unorm);
        assert_eq!(info.bytes_per_pixel, 4);

        let info = try_get_texture_format(0x0002_512b, false).unwrap();
        assert_eq!(info.format, Format::S8UintD24Unorm);
        assert_eq!(info.bytes_per_pixel, 4);

        let info = try_get_texture_format(0x0002_512a, false).unwrap();
        assert_eq!(info.format, Format::X8UintD24Unorm);

        let info = try_get_texture_format(0x0004_9385, false).unwrap();
        assert_eq!(info.format, Format::D32FloatS8Uint);
    }

    #[test]
    fn texture_bc1_compressed() {
        let info = try_get_texture_format(0x0002_4924, false).unwrap();
        assert_eq!(info.format, Format::Bc1RgbaUnorm);
        assert_eq!(info.block_width, 4);
        assert_eq!(info.block_height, 4);
        assert_eq!(info.bytes_per_pixel, 8);
    }

    #[test]
    fn texture_astc_dimensions() {
        let info = try_get_texture_format(0x0002_4953, false).unwrap();
        assert_eq!(info.format, Format::Astc10x8Unorm);
        assert_eq!(info.block_width, 10);
        assert_eq!(info.block_height, 8);
    }

    #[test]
    fn texture_invalid_returns_none() {
        assert!(try_get_texture_format(0xDEAD_BEEF, false).is_none());
        assert!(try_get_texture_format(0x0000_0000, false).is_none());
    }

    #[test]
    fn texture_packed_aliases_non_depth() {
        // R8G8B8A8Unorm is 4 bpp, packed -> R32Uint single component
        let info = try_get_texture_format(0x8002_4908, false).unwrap();
        assert_eq!(info.format, Format::R32Uint);
        assert_eq!(info.bytes_per_pixel, 4);
        assert_eq!(info.components, 1);
    }

    #[test]
    fn texture_packed_preserves_depth() {
        // D16Unorm with packed flag should stay D16Unorm
        let info = try_get_texture_format(0x8002_493a, false).unwrap();
        assert_eq!(info.format, Format::D16Unorm);
        assert_eq!(info.bytes_per_pixel, 2);
        assert_eq!(info.components, 1);
    }

    #[test]
    fn texture_packed_8bpp() {
        // R32G32Uint is 8 bpp, packed -> R32G32Uint 2 components
        let info = try_get_texture_format(0x8004_9204, false).unwrap();
        assert_eq!(info.format, Format::R32G32Uint);
        assert_eq!(info.bytes_per_pixel, 8);
        assert_eq!(info.components, 2);
    }

    #[test]
    fn texture_packed_1bpp() {
        // R8Unorm is 1 bpp, packed -> R8Unorm single component
        let info = try_get_texture_format(0x8002_491d, false).unwrap();
        assert_eq!(info.format, Format::R8Unorm);
        assert_eq!(info.bytes_per_pixel, 1);
        assert_eq!(info.components, 1);
    }

    #[test]
    fn attrib_r8g8b8a8_unorm() {
        let fmt = try_get_attrib_format(0x1140_0000).unwrap();
        assert_eq!(fmt, Format::R8G8B8A8Unorm);
    }

    #[test]
    fn attrib_r32_float() {
        let fmt = try_get_attrib_format(0x3a40_0000).unwrap();
        assert_eq!(fmt, Format::R32Float);
    }

    #[test]
    fn attrib_invalid_returns_none() {
        assert!(try_get_attrib_format(0xDEAD_BEEF).is_none());
    }

    #[test]
    fn single_component_r8g8b8a8_unorm() {
        let (fmt, count) = try_get_single_component_attrib_format(0x1140_0000).unwrap();
        assert_eq!(fmt, Format::R8Unorm);
        assert_eq!(count, 4);
    }

    #[test]
    fn single_component_r32g32_float() {
        let (fmt, count) = try_get_single_component_attrib_format(0x3880_0000).unwrap();
        assert_eq!(fmt, Format::R32Float);
        assert_eq!(count, 2);
    }

    #[test]
    fn single_component_scaled_converts() {
        // R8Uscaled -> R8Uint, 1 component
        let (fmt, count) = try_get_single_component_attrib_format(0x2ba0_0000).unwrap();
        assert_eq!(fmt, Format::R8Uint);
        assert_eq!(count, 1);
    }

    #[test]
    fn single_component_invalid_returns_none() {
        assert!(try_get_single_component_attrib_format(0xDEAD_BEEF).is_none());
    }
}
