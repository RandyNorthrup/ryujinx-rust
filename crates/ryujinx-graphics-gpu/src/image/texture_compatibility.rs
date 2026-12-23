// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_common::utilities::bit_utils::{align_up_i32, div_round_up_i32};
use ryujinx_graphics_gal::{Capabilities, Format, Target};
use ryujinx_graphics_texture::Size;
use ryujinx_graphics_texture::size_calculator;

use super::FormatInfo;
use super::TextureMatchQuality;
use super::TextureSearchFlags;
use super::TextureViewCompatibility;
use super::texture_info::TextureInfo;

/// Stride alignment in bytes for linear textures.
const STRIDE_ALIGNMENT: i32 = 32;

/// Compressed format classification for view compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormatClass {
    Unclassified,
    Bc1Rgba,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6,
    Bc7,
    Etc2Rgb,
    Etc2Rgba,
    Astc4x4,
    Astc5x4,
    Astc5x5,
    Astc6x5,
    Astc6x6,
    Astc8x5,
    Astc8x6,
    Astc8x8,
    Astc10x5,
    Astc10x6,
    Astc10x8,
    Astc10x10,
    Astc12x10,
    Astc12x12,
}

/// Checks if a format is host incompatible.
#[must_use]
pub fn is_format_host_incompatible(
    info: &TextureInfo,
    caps: &Capabilities,
    enable_texture_recompression: bool,
) -> bool {
    let original = info.format_info.format;
    to_host_compatible_format(info, caps, enable_texture_recompression).format != original
}

/// Returns `true` when software-decoded ASTC textures should be re-encoded to
/// hardware BC7 (`Bc7Unorm` / `Bc7Srgb`) for 4x lower host VRAM and texture
/// bandwidth on desktop GPUs without native ASTC support.
#[inline]
#[must_use]
pub const fn can_recompress_astc_to_bc7(
    target: Target,
    caps: &Capabilities,
    enable_texture_recompression: bool,
) -> bool {
    enable_texture_recompression
        && !caps.supports_astc_compression
        && caps.supports_bc67_compression
        && !matches!(target, Target::TextureBuffer)
        && (!matches!(target, Target::Texture3D) || caps.supports_3d_texture_compression)
}

/// Converts an incompatible format to a host compatible format, or returns
/// the format directly if already host compatible.
#[must_use]
pub fn to_host_compatible_format(
    info: &TextureInfo,
    caps: &Capabilities,
    enable_texture_recompression: bool,
) -> FormatInfo {
    let fmt = info.format_info.format;

    if !caps.supports_astc_compression {
        let recompress_bc7 =
            can_recompress_astc_to_bc7(info.target, caps, enable_texture_recompression);
        if fmt.is_astc_unorm() {
            return if recompress_bc7 {
                FormatInfo::new(Format::Bc7Unorm, 4, 4, 16, 4)
            } else {
                FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4)
            };
        }

        if fmt.is_astc_srgb() {
            return if recompress_bc7 {
                FormatInfo::new(Format::Bc7Srgb, 4, 4, 16, 4)
            } else {
                FormatInfo::new(Format::R8G8B8A8Srgb, 1, 1, 4, 4)
            };
        }
    }

    if !host_supports_bc_format(fmt, info.target, caps) {
        match fmt {
            Format::Bc1RgbaSrgb | Format::Bc2Srgb | Format::Bc3Srgb | Format::Bc7Srgb => {
                return FormatInfo::new(Format::R8G8B8A8Srgb, 1, 1, 4, 4);
            }
            Format::Bc1RgbaUnorm | Format::Bc2Unorm | Format::Bc3Unorm | Format::Bc7Unorm => {
                return FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
            }
            Format::Bc4Unorm => {
                return FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1);
            }
            Format::Bc4Snorm => {
                return FormatInfo::new(Format::R8Snorm, 1, 1, 1, 1);
            }
            Format::Bc5Unorm => {
                return FormatInfo::new(Format::R8G8Unorm, 1, 1, 2, 2);
            }
            Format::Bc5Snorm => {
                return FormatInfo::new(Format::R8G8Snorm, 1, 1, 2, 2);
            }
            Format::Bc6HSfloat | Format::Bc6HUfloat => {
                return FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
            }
            _ => {}
        }
    }

    if !caps.supports_etc2_compression {
        match fmt {
            Format::Etc2RgbaSrgb | Format::Etc2RgbPtaSrgb | Format::Etc2RgbSrgb => {
                return FormatInfo::new(Format::R8G8B8A8Srgb, 1, 1, 4, 4);
            }
            Format::Etc2RgbaUnorm | Format::Etc2RgbPtaUnorm | Format::Etc2RgbUnorm => {
                return FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
            }
            _ => {}
        }
    }

    if !caps.supports_r4g4_format && fmt == Format::R4G4Unorm {
        return if caps.supports_r4g4b4a4_format {
            FormatInfo::new(Format::R4G4B4A4Unorm, 1, 1, 2, 4)
        } else {
            FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4)
        };
    }

    if fmt == Format::R4G4B4A4Unorm && !caps.supports_r4g4b4a4_format {
        return FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
    }

    if fmt != Format::R4G4B4A4Unorm
        && !caps.supports_5bit_component_format
        && fmt.is_16_bit_packed()
    {
        let f = if fmt.is_bgr() {
            Format::B8G8R8A8Unorm
        } else {
            Format::R8G8B8A8Unorm
        };
        return FormatInfo::new(f, 1, 1, 4, 4);
    }

    info.format_info
}

/// Checks if the host API supports a given BC format.
#[must_use]
pub fn host_supports_bc_format(format: Format, target: Target, caps: &Capabilities) -> bool {
    let not_3d_or_3d_ok = target != Target::Texture3D || caps.supports_3d_texture_compression;

    match format {
        Format::Bc1RgbaSrgb
        | Format::Bc1RgbaUnorm
        | Format::Bc2Srgb
        | Format::Bc2Unorm
        | Format::Bc3Srgb
        | Format::Bc3Unorm => caps.supports_bc123_compression && not_3d_or_3d_ok,

        Format::Bc4Unorm | Format::Bc4Snorm | Format::Bc5Unorm | Format::Bc5Snorm => {
            caps.supports_bc45_compression && not_3d_or_3d_ok
        }

        Format::Bc6HSfloat | Format::Bc6HUfloat | Format::Bc7Srgb | Format::Bc7Unorm => {
            caps.supports_bc67_compression && not_3d_or_3d_ok
        }

        _ => true,
    }
}

/// Determines whether a texture can flush its data back to guest memory.
#[must_use]
pub fn can_texture_flush(
    info: &TextureInfo,
    caps: &Capabilities,
    enable_texture_recompression: bool,
) -> bool {
    if is_format_host_incompatible(info, caps, enable_texture_recompression) {
        return false;
    }

    !matches!(
        info.target,
        Target::Texture2DMultisample | Target::Texture2DMultisampleArray
    )
}

/// Checks if the texture format matches between two textures.
#[must_use]
pub fn format_matches(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    for_sampler: bool,
    depth_alias: bool,
) -> TextureMatchQuality {
    if is_valid_depth_as_color_alias(lhs.format_info.format, rhs.format_info.format)
        && (for_sampler || depth_alias)
    {
        return TextureMatchQuality::FormatAlias;
    }

    if depth_alias {
        if lhs.format_info.format == Format::S8Uint && rhs.format_info.format == Format::R8Unorm {
            return TextureMatchQuality::FormatAlias;
        }

        if matches!(
            lhs.format_info.format,
            Format::D24UnormS8Uint | Format::S8UintD24Unorm | Format::X8UintD24Unorm
        ) && rhs.format_info.format == Format::B8G8R8A8Unorm
        {
            return TextureMatchQuality::FormatAlias;
        }

        if lhs.format_info.format == Format::D32FloatS8Uint
            && rhs.format_info.format == Format::R32G32Float
        {
            return TextureMatchQuality::FormatAlias;
        }
    }

    if lhs.format_info.format == rhs.format_info.format {
        TextureMatchQuality::Perfect
    } else {
        TextureMatchQuality::NoMatch
    }
}

/// Checks if the texture layout matches between two textures.
#[must_use]
pub const fn layout_matches(lhs: &TextureInfo, rhs: &TextureInfo) -> bool {
    if lhs.is_linear != rhs.is_linear {
        return false;
    }

    if rhs.is_linear {
        lhs.stride == rhs.stride
    } else {
        lhs.gob_blocks_in_y == rhs.gob_blocks_in_y && lhs.gob_blocks_in_z == rhs.gob_blocks_in_z
    }
}

/// Obtain the minimum compatibility level of two view compatibility results.
#[must_use]
pub const fn propagate_view_compatibility(
    first: TextureViewCompatibility,
    second: TextureViewCompatibility,
) -> TextureViewCompatibility {
    if (first as i32) < (second as i32) {
        first
    } else {
        second
    }
}

/// Checks if the sizes of two texture levels are copy compatible.
#[must_use]
pub fn copy_size_matches(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    lhs_level: i32,
    rhs_level: i32,
) -> bool {
    let size = get_aligned_size(lhs, lhs_level);
    let other_size = get_aligned_size(rhs, rhs_level);

    if size.width == other_size.width && size.height == other_size.height {
        return true;
    }

    if lhs.is_linear && rhs.is_linear {
        let stride = align_up_i32(1.max(lhs.stride >> lhs_level), STRIDE_ALIGNMENT);
        return stride == rhs.stride;
    }

    false
}

/// Checks if the sizes of two textures are view compatible.
#[must_use]
pub fn view_size_matches(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    exact: bool,
    level: i32,
) -> TextureViewCompatibility {
    let lhs_aligned_size = get_aligned_size(lhs, level);
    let rhs_aligned_size = get_aligned_size(rhs, 0);

    let lhs_size = get_size_in_blocks(lhs, level);
    let rhs_size = get_size_in_blocks(rhs, 0);

    let mut aligned_width_matches = lhs_aligned_size.width == rhs_aligned_size.width;

    if lhs.format_info.bytes_per_pixel != rhs.format_info.bytes_per_pixel
        && is_incompatible_format_aliasing_allowed(&lhs.format_info, &rhs.format_info)
    {
        let alignment = i32::from(lhs.format_info.bytes_per_pixel)
            .max(i32::from(rhs.format_info.bytes_per_pixel));

        let lhs_stride = align_up_i32(
            lhs_size.width * i32::from(lhs.format_info.bytes_per_pixel),
            alignment,
        );
        let rhs_stride = align_up_i32(
            rhs_size.width * i32::from(rhs.format_info.bytes_per_pixel),
            alignment,
        );

        aligned_width_matches = lhs_stride == rhs_stride;
    }

    let mut result = TextureViewCompatibility::Full;

    if rhs.target == Target::Texture3D && lhs_size.depth != rhs_size.depth {
        result = TextureViewCompatibility::CopyOnly;
    }

    if aligned_width_matches && lhs_size.height == rhs_size.height {
        return if (exact && lhs_size.width != rhs_size.width) || lhs_size.width < rhs_size.width {
            TextureViewCompatibility::CopyOnly
        } else {
            result
        };
    }

    if lhs.is_linear && rhs.is_linear && lhs_size.height == rhs_size.height {
        let stride = align_up_i32(1.max(lhs.stride >> level), STRIDE_ALIGNMENT);
        return if stride == rhs.stride {
            TextureViewCompatibility::CopyOnly
        } else {
            TextureViewCompatibility::LayoutIncompatible
        };
    }

    if lhs.target.is_multisample() != rhs.target.is_multisample()
        && aligned_width_matches
        && lhs_aligned_size.height == rhs_aligned_size.height
    {
        return TextureViewCompatibility::CopyOnly;
    }

    TextureViewCompatibility::LayoutIncompatible
}

/// Checks if the child texture fits within the parent's level and layer bounds.
#[must_use]
pub const fn view_sub_images_in_bounds(
    parent: &TextureInfo,
    child: &TextureInfo,
    layer: i32,
    level: i32,
) -> TextureViewCompatibility {
    if level + child.levels <= parent.levels && layer + child.get_slices() <= parent.get_slices() {
        TextureViewCompatibility::Full
    } else {
        TextureViewCompatibility::LayoutIncompatible
    }
}

/// Checks if the texture sizes match.
#[must_use]
pub fn size_matches(lhs: &TextureInfo, rhs: &TextureInfo, exact: bool) -> bool {
    if lhs.get_layers() != rhs.get_layers() {
        return false;
    }

    let lhs_size = get_size_in_blocks(lhs, 0);
    let rhs_size = get_size_in_blocks(rhs, 0);

    if exact || lhs.is_linear || rhs.is_linear {
        lhs_size.width == rhs_size.width
            && lhs_size.height == rhs_size.height
            && lhs_size.depth == rhs_size.depth
    } else {
        let lhs_aligned = get_aligned_size(lhs, 0);
        let rhs_aligned = get_aligned_size(rhs, 0);

        lhs_aligned.width == rhs_aligned.width
            && lhs_size.width >= rhs_size.width
            && lhs_size.height == rhs_size.height
            && lhs_size.depth == rhs_size.depth
    }
}

/// Gets the aligned sizes for given dimensions using the specified texture info.
fn get_aligned_size_from_dims(info: &TextureInfo, width: i32, height: i32, depth: i32) -> Size {
    if info.is_linear {
        size_calculator::get_linear_aligned_size(
            width,
            height,
            i32::from(info.format_info.block_width),
            i32::from(info.format_info.block_height),
            i32::from(info.format_info.bytes_per_pixel),
        )
    } else {
        size_calculator::get_block_linear_aligned_size(
            width,
            height,
            depth,
            i32::from(info.format_info.block_width),
            i32::from(info.format_info.block_height),
            i32::from(info.format_info.bytes_per_pixel),
            info.gob_blocks_in_y,
            info.gob_blocks_in_z,
            info.gob_blocks_in_tile_x,
        )
    }
}

/// Gets the aligned sizes of the specified texture information at a mip level.
#[must_use]
pub fn get_aligned_size(info: &TextureInfo, level: i32) -> Size {
    let width = 1.max(info.width >> level);
    let height = 1.max(info.height >> level);
    let depth = 1.max(info.get_depth() >> level);

    get_aligned_size_from_dims(info, width, height, depth)
}

/// Gets the size in blocks for the given texture information at a mip level.
#[must_use]
pub fn get_size_in_blocks(info: &TextureInfo, level: i32) -> Size {
    let width = 1.max(info.width >> level);
    let height = 1.max(info.height >> level);
    let depth = 1.max(info.get_depth() >> level);

    Size::new(
        div_round_up_i32(width, i32::from(info.format_info.block_width)),
        div_round_up_i32(height, i32::from(info.format_info.block_height)),
        depth,
    )
}

/// Check if the view layout is compatible at a given level.
#[must_use]
pub fn view_layout_compatible(lhs: &TextureInfo, rhs: &TextureInfo, level: i32) -> bool {
    if lhs.is_linear != rhs.is_linear {
        return false;
    }

    if rhs.is_linear {
        let stride = align_up_i32(1.max(lhs.stride >> level), STRIDE_ALIGNMENT);
        stride == rhs.stride
    } else {
        let height = 1.max(lhs.height >> level);
        let depth = 1.max(lhs.get_depth() >> level);

        let (gob_y, gob_z) = size_calculator::get_mip_gob_block_sizes(
            height,
            depth,
            i32::from(lhs.format_info.block_height),
            lhs.gob_blocks_in_y,
            lhs.gob_blocks_in_z,
            level,
        );

        gob_y == rhs.gob_blocks_in_y && gob_z == rhs.gob_blocks_in_z
    }
}

/// Check if the view layout is compatible between two levels.
#[must_use]
pub fn view_layout_compatible_two_levels(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    lhs_level: i32,
    rhs_level: i32,
) -> bool {
    if lhs.is_linear != rhs.is_linear {
        return false;
    }

    if rhs.is_linear {
        let lhs_stride = align_up_i32(1.max(lhs.stride >> lhs_level), STRIDE_ALIGNMENT);
        let rhs_stride = align_up_i32(1.max(rhs.stride >> rhs_level), STRIDE_ALIGNMENT);
        lhs_stride == rhs_stride
    } else {
        let lhs_height = 1.max(lhs.height >> lhs_level);
        let lhs_depth = 1.max(lhs.get_depth() >> lhs_level);

        let (lhs_gob_y, lhs_gob_z) = size_calculator::get_mip_gob_block_sizes(
            lhs_height,
            lhs_depth,
            i32::from(lhs.format_info.block_height),
            lhs.gob_blocks_in_y,
            lhs.gob_blocks_in_z,
            lhs_level,
        );

        let rhs_height = 1.max(rhs.height >> rhs_level);
        let rhs_depth = 1.max(rhs.get_depth() >> rhs_level);

        let (rhs_gob_y, rhs_gob_z) = size_calculator::get_mip_gob_block_sizes(
            rhs_height,
            rhs_depth,
            i32::from(rhs.format_info.block_height),
            rhs.gob_blocks_in_y,
            rhs.gob_blocks_in_z,
            rhs_level,
        );

        lhs_gob_y == rhs_gob_y && lhs_gob_z == rhs_gob_z
    }
}

/// Checks view format compatibility between two textures.
#[must_use]
pub fn view_format_compatible(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    caps: &Capabilities,
    flags: TextureSearchFlags,
    enable_texture_recompression: bool,
) -> TextureViewCompatibility {
    let lhs_format = &lhs.format_info;
    let rhs_format = &rhs.format_info;

    if lhs_format.format.is_depth_or_stencil() || rhs_format.format.is_depth_or_stencil() {
        let for_sampler = flags.contains(TextureSearchFlags::FOR_SAMPLER);
        let depth_alias = flags.contains(TextureSearchFlags::DEPTH_ALIAS);

        let match_quality = format_matches(lhs, rhs, for_sampler, depth_alias);

        return match match_quality {
            TextureMatchQuality::Perfect => TextureViewCompatibility::Full,
            TextureMatchQuality::FormatAlias => TextureViewCompatibility::FormatAlias,
            _ => {
                if is_valid_color_as_depth_alias(lhs_format.format, rhs_format.format)
                    || is_valid_depth_as_color_alias(lhs_format.format, rhs_format.format)
                {
                    TextureViewCompatibility::CopyOnly
                } else {
                    TextureViewCompatibility::Incompatible
                }
            }
        };
    }

    if is_format_host_incompatible(lhs, caps, enable_texture_recompression)
        || is_format_host_incompatible(rhs, caps, enable_texture_recompression)
    {
        return if lhs_format.format == rhs_format.format {
            TextureViewCompatibility::Full
        } else {
            TextureViewCompatibility::Incompatible
        };
    }

    if lhs_format.is_compressed() && rhs_format.is_compressed() {
        let lhs_class = get_format_class(lhs_format.format);
        let rhs_class = get_format_class(rhs_format.format);

        return if lhs_class == rhs_class {
            TextureViewCompatibility::Full
        } else {
            TextureViewCompatibility::Incompatible
        };
    }

    if lhs_format.bytes_per_pixel == rhs_format.bytes_per_pixel {
        return if lhs_format.is_compressed() == rhs_format.is_compressed() {
            TextureViewCompatibility::Full
        } else {
            TextureViewCompatibility::CopyOnly
        };
    }

    if is_incompatible_format_aliasing_allowed(lhs_format, rhs_format) {
        return TextureViewCompatibility::CopyOnly;
    }

    TextureViewCompatibility::Incompatible
}

/// Checks if valid to alias a color format as depth.
fn is_valid_color_as_depth_alias(lhs: Format, rhs: Format) -> bool {
    (lhs == Format::R32Float && rhs == Format::D32Float)
        || (lhs == Format::R16Unorm && rhs == Format::D16Unorm)
}

/// Checks if valid to alias a depth format as color.
fn is_valid_depth_as_color_alias(lhs: Format, rhs: Format) -> bool {
    (lhs == Format::D32Float && rhs == Format::R32Float)
        || (lhs == Format::D16Unorm && rhs == Format::R16Unorm)
}

/// Checks if incompatible format aliasing should be allowed.
fn is_incompatible_format_aliasing_allowed(lhs: &FormatInfo, rhs: &FormatInfo) -> bool {
    let (lhs, rhs) = if rhs.bytes_per_pixel < lhs.bytes_per_pixel {
        (rhs, lhs)
    } else {
        (lhs, rhs)
    };

    (lhs.format == Format::R8G8B8A8Unorm && rhs.format == Format::R32G32B32A32Float)
        || (lhs.format == Format::R8Unorm && rhs.format == Format::R8G8B8A8Unorm)
        || (lhs.format == Format::R8Unorm && rhs.format == Format::R32Uint)
}

/// Check if the view targets are compatible.
#[must_use]
pub fn view_target_compatible(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    caps: &Capabilities,
) -> TextureViewCompatibility {
    let result = match lhs.target {
        Target::Texture1D | Target::Texture1DArray => {
            matches!(rhs.target, Target::Texture1D | Target::Texture1DArray)
        }

        Target::Texture2D => matches!(rhs.target, Target::Texture2D | Target::Texture2DArray),

        Target::Texture2DArray => {
            if matches!(rhs.target, Target::Cubemap | Target::CubemapArray) {
                return if caps.supports_cubemap_view {
                    TextureViewCompatibility::Full
                } else {
                    TextureViewCompatibility::CopyOnly
                };
            }
            matches!(rhs.target, Target::Texture2D | Target::Texture2DArray)
        }

        Target::Cubemap | Target::CubemapArray => {
            if matches!(rhs.target, Target::Texture2D | Target::Texture2DArray) {
                return if caps.supports_cubemap_view {
                    TextureViewCompatibility::Full
                } else {
                    TextureViewCompatibility::CopyOnly
                };
            }
            matches!(rhs.target, Target::Cubemap | Target::CubemapArray)
        }

        Target::Texture2DMultisample | Target::Texture2DMultisampleArray => {
            if matches!(rhs.target, Target::Texture2D | Target::Texture2DArray) {
                return TextureViewCompatibility::CopyOnly;
            }
            matches!(
                rhs.target,
                Target::Texture2DMultisample | Target::Texture2DMultisampleArray
            )
        }

        Target::Texture3D => {
            if rhs.target == Target::Texture2D {
                return TextureViewCompatibility::CopyOnly;
            }
            rhs.target == Target::Texture3D
        }

        _ => false,
    };

    if result {
        TextureViewCompatibility::Full
    } else {
        TextureViewCompatibility::Incompatible
    }
}

/// Checks if the texture shader sampling parameters match.
#[must_use]
pub fn sampler_params_matches(lhs: &TextureInfo, rhs: &TextureInfo) -> bool {
    lhs.depth_stencil_mode == rhs.depth_stencil_mode
        && lhs.swizzle_r == rhs.swizzle_r
        && lhs.swizzle_g == rhs.swizzle_g
        && lhs.swizzle_b == rhs.swizzle_b
        && lhs.swizzle_a == rhs.swizzle_a
}

/// Check if the texture target and samples count match.
#[must_use]
pub fn target_and_samples_compatible(lhs: &TextureInfo, rhs: &TextureInfo) -> bool {
    lhs.target == rhs.target
        && lhs.samples_in_x == rhs.samples_in_x
        && lhs.samples_in_y == rhs.samples_in_y
}

/// Gets the format class for compressed textures.
const fn get_format_class(format: Format) -> FormatClass {
    match format {
        Format::Bc1RgbaSrgb | Format::Bc1RgbaUnorm => FormatClass::Bc1Rgba,
        Format::Bc2Srgb | Format::Bc2Unorm => FormatClass::Bc2,
        Format::Bc3Srgb | Format::Bc3Unorm => FormatClass::Bc3,
        Format::Bc4Snorm | Format::Bc4Unorm => FormatClass::Bc4,
        Format::Bc5Snorm | Format::Bc5Unorm => FormatClass::Bc5,
        Format::Bc6HSfloat | Format::Bc6HUfloat => FormatClass::Bc6,
        Format::Bc7Srgb | Format::Bc7Unorm => FormatClass::Bc7,
        Format::Etc2RgbSrgb | Format::Etc2RgbUnorm => FormatClass::Etc2Rgb,
        Format::Etc2RgbaSrgb | Format::Etc2RgbaUnorm => FormatClass::Etc2Rgba,
        Format::Astc4x4Srgb | Format::Astc4x4Unorm => FormatClass::Astc4x4,
        Format::Astc5x4Srgb | Format::Astc5x4Unorm => FormatClass::Astc5x4,
        Format::Astc5x5Srgb | Format::Astc5x5Unorm => FormatClass::Astc5x5,
        Format::Astc6x5Srgb | Format::Astc6x5Unorm => FormatClass::Astc6x5,
        Format::Astc6x6Srgb | Format::Astc6x6Unorm => FormatClass::Astc6x6,
        Format::Astc8x5Srgb | Format::Astc8x5Unorm => FormatClass::Astc8x5,
        Format::Astc8x6Srgb | Format::Astc8x6Unorm => FormatClass::Astc8x6,
        Format::Astc8x8Srgb | Format::Astc8x8Unorm => FormatClass::Astc8x8,
        Format::Astc10x5Srgb | Format::Astc10x5Unorm => FormatClass::Astc10x5,
        Format::Astc10x6Srgb | Format::Astc10x6Unorm => FormatClass::Astc10x6,
        Format::Astc10x8Srgb | Format::Astc10x8Unorm => FormatClass::Astc10x8,
        Format::Astc10x10Srgb | Format::Astc10x10Unorm => FormatClass::Astc10x10,
        Format::Astc12x10Srgb | Format::Astc12x10Unorm => FormatClass::Astc12x10,
        Format::Astc12x12Srgb | Format::Astc12x12Unorm => FormatClass::Astc12x12,
        _ => FormatClass::Unclassified,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_gal::SwizzleComponent;

    fn make_caps_all() -> Capabilities {
        Capabilities {
            supports_astc_compression: true,
            supports_bc123_compression: true,
            supports_bc45_compression: true,
            supports_bc67_compression: true,
            supports_etc2_compression: true,
            supports_3d_texture_compression: true,
            supports_r4g4_format: true,
            supports_r4g4b4a4_format: true,
            supports_5bit_component_format: true,
            supports_cubemap_view: true,
            ..Default::default()
        }
    }

    fn make_caps_none() -> Capabilities {
        Capabilities {
            supports_astc_compression: false,
            supports_bc123_compression: false,
            supports_bc45_compression: false,
            supports_bc67_compression: false,
            supports_etc2_compression: false,
            supports_3d_texture_compression: false,
            supports_r4g4_format: false,
            supports_r4g4b4a4_format: false,
            supports_5bit_component_format: false,
            supports_cubemap_view: false,
            ..Default::default()
        }
    }

    fn make_info_with_format(format: Format, bw: u8, bh: u8, bpp: u8, comps: u8) -> TextureInfo {
        TextureInfo {
            format_info: FormatInfo::new(format, bw, bh, bpp, comps),
            ..Default::default()
        }
    }

    // -- to_host_compatible_format tests --

    #[test]
    fn host_compatible_passthrough_when_all_supported() {
        let caps = make_caps_all();
        let info = make_info_with_format(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let result = to_host_compatible_format(&info, &caps, false);
        assert_eq!(result.format, Format::R8G8B8A8Unorm);
    }

    #[test]
    fn astc_unorm_decompressed_no_recompression() {
        let caps = make_caps_none();
        let info = make_info_with_format(Format::Astc4x4Unorm, 4, 4, 16, 4);
        let result = to_host_compatible_format(&info, &caps, false);
        assert_eq!(result.format, Format::R8G8B8A8Unorm);
    }

    #[test]
    fn astc_unorm_recompressed_to_bc7() {
        let mut caps = make_caps_none();
        let info = make_info_with_format(Format::Astc4x4Unorm, 4, 4, 16, 4);
        // Without host BC6/BC7 support, safely falls back to RGBA8.
        let result_no_bc7 = to_host_compatible_format(&info, &caps, true);
        assert_eq!(result_no_bc7.format, Format::R8G8B8A8Unorm);

        // With host BC6/BC7 support, recompresses to hardware BC7 (4x VRAM reduction).
        caps.supports_bc67_compression = true;
        let result_bc7 = to_host_compatible_format(&info, &caps, true);
        assert_eq!(result_bc7.format, Format::Bc7Unorm);
        assert_eq!(result_bc7.block_width, 4);
        assert_eq!(result_bc7.block_height, 4);
        assert_eq!(result_bc7.bytes_per_pixel, 16);

        let srgb_info = make_info_with_format(Format::Astc8x8Srgb, 8, 8, 16, 4);
        let result_srgb_bc7 = to_host_compatible_format(&srgb_info, &caps, true);
        assert_eq!(result_srgb_bc7.format, Format::Bc7Srgb);
    }

    #[test]
    fn astc_srgb_decompressed() {
        let caps = make_caps_none();
        let info = make_info_with_format(Format::Astc4x4Srgb, 4, 4, 16, 4);
        let result = to_host_compatible_format(&info, &caps, false);
        assert_eq!(result.format, Format::R8G8B8A8Srgb);
    }

    #[test]
    fn bc1_unsupported_fallback() {
        let caps = make_caps_none();
        let info = make_info_with_format(Format::Bc1RgbaUnorm, 4, 4, 8, 4);
        let result = to_host_compatible_format(&info, &caps, false);
        assert_eq!(result.format, Format::R8G8B8A8Unorm);
    }

    #[test]
    fn bc4_unorm_fallback() {
        let caps = make_caps_none();
        let info = make_info_with_format(Format::Bc4Unorm, 4, 4, 8, 1);
        let result = to_host_compatible_format(&info, &caps, false);
        assert_eq!(result.format, Format::R8Unorm);
    }

    #[test]
    fn etc2_unsupported_fallback_srgb() {
        let caps = make_caps_none();
        let info = make_info_with_format(Format::Etc2RgbSrgb, 4, 4, 8, 3);
        let result = to_host_compatible_format(&info, &caps, false);
        assert_eq!(result.format, Format::R8G8B8A8Srgb);
    }

    #[test]
    fn r4g4_fallback_to_r4g4b4a4() {
        let mut caps = make_caps_none();
        caps.supports_r4g4b4a4_format = true;
        let info = make_info_with_format(Format::R4G4Unorm, 1, 1, 1, 2);
        let result = to_host_compatible_format(&info, &caps, false);
        assert_eq!(result.format, Format::R4G4B4A4Unorm);
    }

    #[test]
    fn is_format_host_incompatible_true_for_astc_without_support() {
        let caps = make_caps_none();
        let info = make_info_with_format(Format::Astc5x5Unorm, 5, 5, 16, 4);
        assert!(is_format_host_incompatible(&info, &caps, false));
    }

    #[test]
    fn is_format_host_incompatible_false_when_supported() {
        let caps = make_caps_all();
        let info = make_info_with_format(Format::Astc5x5Unorm, 5, 5, 16, 4);
        assert!(!is_format_host_incompatible(&info, &caps, false));
    }

    // -- host_supports_bc_format tests --

    #[test]
    fn bc_format_support_check() {
        let caps = make_caps_all();
        assert!(host_supports_bc_format(
            Format::Bc1RgbaUnorm,
            Target::Texture2D,
            &caps
        ));
    }

    #[test]
    fn bc_format_3d_no_compression() {
        let mut caps = make_caps_all();
        caps.supports_3d_texture_compression = false;
        assert!(!host_supports_bc_format(
            Format::Bc1RgbaUnorm,
            Target::Texture3D,
            &caps
        ));
    }

    // -- can_texture_flush tests --

    #[test]
    fn can_flush_normal_texture() {
        let caps = make_caps_all();
        let info = make_info_with_format(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        assert!(can_texture_flush(&info, &caps, false));
    }

    #[test]
    fn cannot_flush_multisample() {
        let caps = make_caps_all();
        let info = TextureInfo {
            target: Target::Texture2DMultisample,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            ..Default::default()
        };
        assert!(!can_texture_flush(&info, &caps, false));
    }

    // -- format_matches tests --

    #[test]
    fn format_matches_perfect() {
        let a = make_info_with_format(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let b = make_info_with_format(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        assert_eq!(
            format_matches(&a, &b, false, false),
            TextureMatchQuality::Perfect
        );
    }

    #[test]
    fn format_matches_no_match() {
        let a = make_info_with_format(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let b = make_info_with_format(Format::R8Unorm, 1, 1, 1, 1);
        assert_eq!(
            format_matches(&a, &b, false, false),
            TextureMatchQuality::NoMatch
        );
    }

    #[test]
    fn format_matches_depth_as_color_alias() {
        let a = make_info_with_format(Format::D32Float, 1, 1, 4, 1);
        let b = make_info_with_format(Format::R32Float, 1, 1, 4, 1);
        assert_eq!(
            format_matches(&a, &b, true, false),
            TextureMatchQuality::FormatAlias
        );
    }

    // -- layout_matches tests --

    #[test]
    fn layout_matches_linear_same_stride() {
        let a = TextureInfo {
            is_linear: true,
            stride: 256,
            ..Default::default()
        };
        let b = TextureInfo {
            is_linear: true,
            stride: 256,
            ..Default::default()
        };
        assert!(layout_matches(&a, &b));
    }

    #[test]
    fn layout_mismatch_linear_vs_block() {
        let a = TextureInfo {
            is_linear: true,
            ..Default::default()
        };
        let b = TextureInfo {
            is_linear: false,
            ..Default::default()
        };
        assert!(!layout_matches(&a, &b));
    }

    // -- view_target_compatible tests --

    #[test]
    fn view_target_2d_array_to_cubemap_with_support() {
        let caps = make_caps_all();
        let lhs = TextureInfo {
            target: Target::Texture2DArray,
            ..Default::default()
        };
        let rhs = TextureInfo {
            target: Target::Cubemap,
            ..Default::default()
        };
        assert_eq!(
            view_target_compatible(&lhs, &rhs, &caps),
            TextureViewCompatibility::Full
        );
    }

    #[test]
    fn view_target_2d_array_to_cubemap_without_support() {
        let caps = make_caps_none();
        let lhs = TextureInfo {
            target: Target::Texture2DArray,
            ..Default::default()
        };
        let rhs = TextureInfo {
            target: Target::Cubemap,
            ..Default::default()
        };
        assert_eq!(
            view_target_compatible(&lhs, &rhs, &caps),
            TextureViewCompatibility::CopyOnly
        );
    }

    #[test]
    fn view_target_3d_to_2d_copy_only() {
        let caps = make_caps_all();
        let lhs = TextureInfo {
            target: Target::Texture3D,
            ..Default::default()
        };
        let rhs = TextureInfo {
            target: Target::Texture2D,
            ..Default::default()
        };
        assert_eq!(
            view_target_compatible(&lhs, &rhs, &caps),
            TextureViewCompatibility::CopyOnly
        );
    }

    // -- sampler_params_matches tests --

    #[test]
    fn sampler_params_match() {
        let a = TextureInfo::default();
        let b = TextureInfo::default();
        assert!(sampler_params_matches(&a, &b));
    }

    #[test]
    fn sampler_params_swizzle_mismatch() {
        let a = TextureInfo::default();
        let b = TextureInfo {
            swizzle_r: SwizzleComponent::Blue,
            ..Default::default()
        };
        assert!(!sampler_params_matches(&a, &b));
    }

    // -- target_and_samples_compatible --

    #[test]
    fn target_and_samples_match() {
        let a = TextureInfo {
            target: Target::Texture2DMultisample,
            samples_in_x: 2,
            samples_in_y: 2,
            ..Default::default()
        };
        let b = TextureInfo {
            target: Target::Texture2DMultisample,
            samples_in_x: 2,
            samples_in_y: 2,
            ..Default::default()
        };
        assert!(target_and_samples_compatible(&a, &b));
    }

    // -- get_size_in_blocks --

    #[test]
    fn size_in_blocks_compressed() {
        let info = TextureInfo {
            width: 64,
            height: 64,
            depth_or_layers: 1,
            target: Target::Texture2D,
            format_info: FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4),
            ..Default::default()
        };
        let size = get_size_in_blocks(&info, 0);
        assert_eq!(size.width, 16);
        assert_eq!(size.height, 16);
        assert_eq!(size.depth, 1);
    }

    // -- view_sub_images_in_bounds --

    #[test]
    fn sub_images_in_bounds() {
        let parent = TextureInfo {
            levels: 8,
            depth_or_layers: 6,
            target: Target::Texture2DArray,
            ..Default::default()
        };
        let child = TextureInfo {
            levels: 3,
            depth_or_layers: 2,
            target: Target::Texture2DArray,
            ..Default::default()
        };
        assert_eq!(
            view_sub_images_in_bounds(&parent, &child, 0, 0),
            TextureViewCompatibility::Full
        );
    }

    #[test]
    fn sub_images_out_of_bounds() {
        let parent = TextureInfo {
            levels: 4,
            depth_or_layers: 2,
            target: Target::Texture2DArray,
            ..Default::default()
        };
        let child = TextureInfo {
            levels: 3,
            depth_or_layers: 2,
            target: Target::Texture2DArray,
            ..Default::default()
        };
        assert_eq!(
            view_sub_images_in_bounds(&parent, &child, 0, 2),
            TextureViewCompatibility::LayoutIncompatible
        );
    }

    // -- propagate_view_compatibility --

    #[test]
    fn propagate_takes_minimum() {
        assert_eq!(
            propagate_view_compatibility(
                TextureViewCompatibility::Full,
                TextureViewCompatibility::CopyOnly
            ),
            TextureViewCompatibility::CopyOnly
        );
    }
}
