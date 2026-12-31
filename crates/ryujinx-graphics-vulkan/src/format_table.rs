// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GAL [`Format`] to Vulkan [`vk::Format`] conversion table and device format
//! capability queries.
//!
//! Port of C# `Ryujinx.Graphics.Vulkan.FormatTable` and
//! `Ryujinx.Graphics.Vulkan.FormatCapabilities`.

use ash::vk;
use ryujinx_graphics_gal::Format;

/// Map every GAL [`Format`] to its corresponding Vulkan [`vk::Format`].
///
/// Mirrors C# `FormatTable.GetFormat(Format)`. Formats with no direct Vulkan
/// counterpart (such as 32-bit scaled vertex formats) return
/// [`vk::Format::UNDEFINED`].
#[must_use]
#[allow(clippy::too_many_lines)] // Exhaustive 148-variant format mapping table.
pub const fn gal_to_vk_format(format: Format) -> vk::Format {
    match format {
        Format::R8Unorm => vk::Format::R8_UNORM,
        Format::R8Snorm => vk::Format::R8_SNORM,
        Format::R8Uint => vk::Format::R8_UINT,
        Format::R8Sint => vk::Format::R8_SINT,
        Format::R16Float => vk::Format::R16_SFLOAT,
        Format::R16Unorm => vk::Format::R16_UNORM,
        Format::R16Snorm => vk::Format::R16_SNORM,
        Format::R16Uint => vk::Format::R16_UINT,
        Format::R16Sint => vk::Format::R16_SINT,
        Format::R32Float => vk::Format::R32_SFLOAT,
        Format::R32Uint => vk::Format::R32_UINT,
        Format::R32Sint => vk::Format::R32_SINT,
        Format::R8G8Unorm => vk::Format::R8G8_UNORM,
        Format::R8G8Snorm => vk::Format::R8G8_SNORM,
        Format::R8G8Uint => vk::Format::R8G8_UINT,
        Format::R8G8Sint => vk::Format::R8G8_SINT,
        Format::R16G16Float => vk::Format::R16G16_SFLOAT,
        Format::R16G16Unorm => vk::Format::R16G16_UNORM,
        Format::R16G16Snorm => vk::Format::R16G16_SNORM,
        Format::R16G16Uint => vk::Format::R16G16_UINT,
        Format::R16G16Sint => vk::Format::R16G16_SINT,
        Format::R32G32Float => vk::Format::R32G32_SFLOAT,
        Format::R32G32Uint => vk::Format::R32G32_UINT,
        Format::R32G32Sint => vk::Format::R32G32_SINT,
        Format::R8G8B8Unorm => vk::Format::R8G8B8_UNORM,
        Format::R8G8B8Snorm => vk::Format::R8G8B8_SNORM,
        Format::R8G8B8Uint => vk::Format::R8G8B8_UINT,
        Format::R8G8B8Sint => vk::Format::R8G8B8_SINT,
        Format::R16G16B16Float => vk::Format::R16G16B16_SFLOAT,
        Format::R16G16B16Unorm => vk::Format::R16G16B16_UNORM,
        Format::R16G16B16Snorm => vk::Format::R16G16B16_SNORM,
        Format::R16G16B16Uint => vk::Format::R16G16B16_UINT,
        Format::R16G16B16Sint => vk::Format::R16G16B16_SINT,
        Format::R32G32B32Float => vk::Format::R32G32B32_SFLOAT,
        Format::R32G32B32Uint => vk::Format::R32G32B32_UINT,
        Format::R32G32B32Sint => vk::Format::R32G32B32_SINT,
        Format::R8G8B8A8Unorm => vk::Format::R8G8B8A8_UNORM,
        Format::R8G8B8A8Snorm => vk::Format::R8G8B8A8_SNORM,
        Format::R8G8B8A8Uint | Format::A8B8G8R8Uint => vk::Format::R8G8B8A8_UINT,
        Format::R8G8B8A8Sint => vk::Format::R8G8B8A8_SINT,
        Format::R16G16B16A16Float => vk::Format::R16G16B16A16_SFLOAT,
        Format::R16G16B16A16Unorm => vk::Format::R16G16B16A16_UNORM,
        Format::R16G16B16A16Snorm => vk::Format::R16G16B16A16_SNORM,
        Format::R16G16B16A16Uint => vk::Format::R16G16B16A16_UINT,
        Format::R16G16B16A16Sint => vk::Format::R16G16B16A16_SINT,
        Format::R32G32B32A32Float => vk::Format::R32G32B32A32_SFLOAT,
        Format::R32G32B32A32Uint => vk::Format::R32G32B32A32_UINT,
        Format::R32G32B32A32Sint => vk::Format::R32G32B32A32_SINT,
        Format::S8Uint => vk::Format::S8_UINT,
        Format::D16Unorm => vk::Format::D16_UNORM,
        Format::S8UintD24Unorm | Format::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        Format::X8UintD24Unorm => vk::Format::X8_D24_UNORM_PACK32,
        Format::D32Float => vk::Format::D32_SFLOAT,
        Format::D32FloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
        Format::R8G8B8A8Srgb => vk::Format::R8G8B8A8_SRGB,
        Format::R4G4Unorm => vk::Format::R4G4_UNORM_PACK8,
        Format::R4G4B4A4Unorm => vk::Format::A4B4G4R4_UNORM_PACK16_EXT,
        Format::R5G5B5X1Unorm | Format::R5G5B5A1Unorm | Format::B5G5R5A1Unorm => {
            vk::Format::A1R5G5B5_UNORM_PACK16
        }
        Format::R5G6B5Unorm | Format::B5G6R5Unorm => vk::Format::R5G6B5_UNORM_PACK16,
        Format::R10G10B10A2Unorm => vk::Format::A2B10G10R10_UNORM_PACK32,
        Format::R10G10B10A2Uint => vk::Format::A2B10G10R10_UINT_PACK32,
        Format::R11G11B10Float => vk::Format::B10G11R11_UFLOAT_PACK32,
        Format::R9G9B9E5Float => vk::Format::E5B9G9R9_UFLOAT_PACK32,
        Format::Bc1RgbaUnorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
        Format::Bc2Unorm => vk::Format::BC2_UNORM_BLOCK,
        Format::Bc3Unorm => vk::Format::BC3_UNORM_BLOCK,
        Format::Bc1RgbaSrgb => vk::Format::BC1_RGBA_SRGB_BLOCK,
        Format::Bc2Srgb => vk::Format::BC2_SRGB_BLOCK,
        Format::Bc3Srgb => vk::Format::BC3_SRGB_BLOCK,
        Format::Bc4Unorm => vk::Format::BC4_UNORM_BLOCK,
        Format::Bc4Snorm => vk::Format::BC4_SNORM_BLOCK,
        Format::Bc5Unorm => vk::Format::BC5_UNORM_BLOCK,
        Format::Bc5Snorm => vk::Format::BC5_SNORM_BLOCK,
        Format::Bc7Unorm => vk::Format::BC7_UNORM_BLOCK,
        Format::Bc7Srgb => vk::Format::BC7_SRGB_BLOCK,
        Format::Bc6HSfloat => vk::Format::BC6H_SFLOAT_BLOCK,
        Format::Bc6HUfloat => vk::Format::BC6H_UFLOAT_BLOCK,
        Format::Etc2RgbUnorm => vk::Format::ETC2_R8G8B8_UNORM_BLOCK,
        Format::Etc2RgbaUnorm => vk::Format::ETC2_R8G8B8A8_UNORM_BLOCK,
        Format::Etc2RgbPtaUnorm => vk::Format::ETC2_R8G8B8A1_UNORM_BLOCK,
        Format::Etc2RgbSrgb => vk::Format::ETC2_R8G8B8_SRGB_BLOCK,
        Format::Etc2RgbaSrgb => vk::Format::ETC2_R8G8B8A8_SRGB_BLOCK,
        Format::Etc2RgbPtaSrgb => vk::Format::ETC2_R8G8B8A1_SRGB_BLOCK,
        Format::R8Uscaled => vk::Format::R8_USCALED,
        Format::R8Sscaled => vk::Format::R8_SSCALED,
        Format::R16Uscaled => vk::Format::R16_USCALED,
        Format::R16Sscaled => vk::Format::R16_SSCALED,
        Format::R8G8Uscaled => vk::Format::R8G8_USCALED,
        Format::R8G8Sscaled => vk::Format::R8G8_SSCALED,
        Format::R16G16Uscaled => vk::Format::R16G16_USCALED,
        Format::R16G16Sscaled => vk::Format::R16G16_SSCALED,
        Format::R8G8B8Uscaled => vk::Format::R8G8B8_USCALED,
        Format::R8G8B8Sscaled => vk::Format::R8G8B8_SSCALED,
        Format::R16G16B16Uscaled => vk::Format::R16G16B16_USCALED,
        Format::R16G16B16Sscaled => vk::Format::R16G16B16_SSCALED,
        Format::R8G8B8A8Uscaled => vk::Format::R8G8B8A8_USCALED,
        Format::R8G8B8A8Sscaled => vk::Format::R8G8B8A8_SSCALED,
        Format::R16G16B16A16Uscaled => vk::Format::R16G16B16A16_USCALED,
        Format::R16G16B16A16Sscaled => vk::Format::R16G16B16A16_SSCALED,
        Format::R10G10B10A2Snorm => vk::Format::A2B10G10R10_SNORM_PACK32,
        Format::R10G10B10A2Sint => vk::Format::A2B10G10R10_SINT_PACK32,
        Format::R10G10B10A2Uscaled => vk::Format::A2B10G10R10_USCALED_PACK32,
        Format::R10G10B10A2Sscaled => vk::Format::A2B10G10R10_SSCALED_PACK32,
        Format::Astc4x4Unorm => vk::Format::ASTC_4X4_UNORM_BLOCK,
        Format::Astc5x4Unorm => vk::Format::ASTC_5X4_UNORM_BLOCK,
        Format::Astc5x5Unorm => vk::Format::ASTC_5X5_UNORM_BLOCK,
        Format::Astc6x5Unorm => vk::Format::ASTC_6X5_UNORM_BLOCK,
        Format::Astc6x6Unorm => vk::Format::ASTC_6X6_UNORM_BLOCK,
        Format::Astc8x5Unorm => vk::Format::ASTC_8X5_UNORM_BLOCK,
        Format::Astc8x6Unorm => vk::Format::ASTC_8X6_UNORM_BLOCK,
        Format::Astc8x8Unorm => vk::Format::ASTC_8X8_UNORM_BLOCK,
        Format::Astc10x5Unorm => vk::Format::ASTC_10X5_UNORM_BLOCK,
        Format::Astc10x6Unorm => vk::Format::ASTC_10X6_UNORM_BLOCK,
        Format::Astc10x8Unorm => vk::Format::ASTC_10X8_UNORM_BLOCK,
        Format::Astc10x10Unorm => vk::Format::ASTC_10X10_UNORM_BLOCK,
        Format::Astc12x10Unorm => vk::Format::ASTC_12X10_UNORM_BLOCK,
        Format::Astc12x12Unorm => vk::Format::ASTC_12X12_UNORM_BLOCK,
        Format::Astc4x4Srgb => vk::Format::ASTC_4X4_SRGB_BLOCK,
        Format::Astc5x4Srgb => vk::Format::ASTC_5X4_SRGB_BLOCK,
        Format::Astc5x5Srgb => vk::Format::ASTC_5X5_SRGB_BLOCK,
        Format::Astc6x5Srgb => vk::Format::ASTC_6X5_SRGB_BLOCK,
        Format::Astc6x6Srgb => vk::Format::ASTC_6X6_SRGB_BLOCK,
        Format::Astc8x5Srgb => vk::Format::ASTC_8X5_SRGB_BLOCK,
        Format::Astc8x6Srgb => vk::Format::ASTC_8X6_SRGB_BLOCK,
        Format::Astc8x8Srgb => vk::Format::ASTC_8X8_SRGB_BLOCK,
        Format::Astc10x5Srgb => vk::Format::ASTC_10X5_SRGB_BLOCK,
        Format::Astc10x6Srgb => vk::Format::ASTC_10X6_SRGB_BLOCK,
        Format::Astc10x8Srgb => vk::Format::ASTC_10X8_SRGB_BLOCK,
        Format::Astc10x10Srgb => vk::Format::ASTC_10X10_SRGB_BLOCK,
        Format::Astc12x10Srgb => vk::Format::ASTC_12X10_SRGB_BLOCK,
        Format::Astc12x12Srgb => vk::Format::ASTC_12X12_SRGB_BLOCK,
        Format::A1B5G5R5Unorm => vk::Format::R5G5B5A1_UNORM_PACK16,
        Format::B8G8R8A8Unorm => vk::Format::B8G8R8A8_UNORM,
        Format::B8G8R8A8Srgb => vk::Format::B8G8R8A8_SRGB,
        Format::B10G10R10A2Unorm => vk::Format::A2R10G10B10_UNORM_PACK32,
        Format::R32Uscaled
        | Format::R32Sscaled
        | Format::R32G32Uscaled
        | Format::R32G32Sscaled
        | Format::R32G32B32Uscaled
        | Format::R32G32B32Sscaled
        | Format::R32G32B32A32Uscaled
        | Format::R32G32B32A32Sscaled => vk::Format::UNDEFINED,
    }
}

/// Image aspect mask for a GAL [`Format`].
#[must_use]
pub const fn format_aspect_flags(format: Format) -> vk::ImageAspectFlags {
    if format.is_depth_or_stencil() {
        let mut flags = vk::ImageAspectFlags::empty();
        if format.has_depth() {
            flags = vk::ImageAspectFlags::from_raw(
                flags.as_raw() | vk::ImageAspectFlags::DEPTH.as_raw(),
            );
        }
        if format.has_stencil() {
            flags = vk::ImageAspectFlags::from_raw(
                flags.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw(),
            );
        }
        flags
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

/// Select a supported Vulkan image format and compatible [`vk::ImageUsageFlags`]
/// for a texture on `physical_device`.
///
/// Mirrors C# `FormatCapabilities.ConvertToVkFormat` + `TextureStorage` usage
/// selection: falls back to an equivalent supported format when the exact format
/// is not supported by the GPU (e.g. `D24_UNORM_S8_UINT` -> `D32_SFLOAT_S8_UINT`
/// on AMD, RGB8 -> RGBA8, unsupported ASTC/packed -> `R8G8B8A8_UNORM`), and sets
/// only usage bits backed by `optimal_tiling_features`.
#[must_use]
pub fn select_image_format_and_usage(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    format: Format,
) -> (vk::Format, vk::ImageUsageFlags, vk::ImageAspectFlags) {
    let primary = gal_to_vk_format(format);
    let candidates: &[vk::Format] = if format.is_depth_or_stencil() {
        match primary {
            vk::Format::D24_UNORM_S8_UINT => &[
                vk::Format::D24_UNORM_S8_UINT,
                vk::Format::D32_SFLOAT_S8_UINT,
            ],
            vk::Format::X8_D24_UNORM_PACK32 => {
                &[vk::Format::X8_D24_UNORM_PACK32, vk::Format::D32_SFLOAT]
            }
            vk::Format::D16_UNORM => &[vk::Format::D16_UNORM, vk::Format::D32_SFLOAT],
            vk::Format::S8_UINT => &[vk::Format::S8_UINT, vk::Format::D32_SFLOAT_S8_UINT],
            other => &[other, vk::Format::D32_SFLOAT_S8_UINT],
        }
    } else {
        match primary {
            vk::Format::UNDEFINED => &[vk::Format::R8G8B8A8_UNORM],
            vk::Format::R8G8B8_UNORM => &[vk::Format::R8G8B8_UNORM, vk::Format::R8G8B8A8_UNORM],
            vk::Format::R8G8B8_SNORM => &[vk::Format::R8G8B8_SNORM, vk::Format::R8G8B8A8_SNORM],
            vk::Format::R8G8B8_UINT => &[vk::Format::R8G8B8_UINT, vk::Format::R8G8B8A8_UINT],
            vk::Format::R8G8B8_SINT => &[vk::Format::R8G8B8_SINT, vk::Format::R8G8B8A8_SINT],
            vk::Format::R16G16B16_SFLOAT => &[
                vk::Format::R16G16B16_SFLOAT,
                vk::Format::R16G16B16A16_SFLOAT,
            ],
            vk::Format::A4B4G4R4_UNORM_PACK16_EXT => &[
                vk::Format::A4B4G4R4_UNORM_PACK16_EXT,
                vk::Format::R4G4B4A4_UNORM_PACK16,
                vk::Format::R8G8B8A8_UNORM,
            ],
            vk::Format::R32G32B32_SFLOAT => &[
                vk::Format::R32G32B32_SFLOAT,
                vk::Format::R32G32B32A32_SFLOAT,
            ],
            other => &[other, vk::Format::R8G8B8A8_UNORM],
        }
    };

    let required_passes: &[vk::FormatFeatureFlags] = if format.is_depth_or_stencil() {
        // Prefer depth/stencil candidates that also support `SAMPLED_IMAGE` so
        // binding them to a `SAMPLED_IMAGE` descriptor never lacks `VK_IMAGE_USAGE_SAMPLED_BIT`.
        &[
            vk::FormatFeatureFlags::from_raw(
                vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT.as_raw()
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE.as_raw(),
            ),
            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
        ]
    } else {
        &[vk::FormatFeatureFlags::SAMPLED_IMAGE]
    };

    for &required in required_passes {
        for &cand in candidates {
            if cand == vk::Format::UNDEFINED {
                continue;
            }
            // SAFETY: `physical_device` belongs to `instance`.
            let props =
                unsafe { instance.get_physical_device_format_properties(physical_device, cand) };
            let feats = props.optimal_tiling_features;
            if feats.contains(required) {
                let mut usage =
                    vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
                if feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
                    usage |= vk::ImageUsageFlags::SAMPLED;
                }
                if feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
                    usage |= vk::ImageUsageFlags::STORAGE;
                }
                if feats.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
                    usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
                }
                if feats.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
                    usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
                }
                let aspect = aspect_for_vk_format(cand, format);
                return (cand, usage, aspect);
            }
        }
    }

    // Final guaranteed fallback.
    if format.is_depth_or_stencil() {
        (
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        )
    } else {
        (
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )
    }
}

/// Derive the Vulkan aspect mask from the chosen Vulkan format (falling back to
/// the GAL format's aspect mask).
const fn aspect_for_vk_format(vk_fmt: vk::Format, gal_fmt: Format) -> vk::ImageAspectFlags {
    match vk_fmt {
        vk::Format::D16_UNORM | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT => {
            vk::ImageAspectFlags::DEPTH
        }
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::from_raw(
                vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw(),
            )
        }
        _ => format_aspect_flags(gal_fmt),
    }
}

/// Returns whether all `formats` support `flags` under optimal tiling on
/// `physical_device` (mirrors C# `FormatCapabilities.OptimalFormatsSupport`).
#[must_use]
pub fn optimal_formats_support(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    flags: vk::FormatFeatureFlags,
    formats: &[Format],
) -> bool {
    formats.iter().all(|&fmt| {
        let vk_fmt = gal_to_vk_format(fmt);
        if vk_fmt == vk::Format::UNDEFINED {
            return false;
        }
        // SAFETY: `physical_device` belongs to `instance`.
        let props =
            unsafe { instance.get_physical_device_format_properties(physical_device, vk_fmt) };
        props.optimal_tiling_features.contains(flags)
    })
}

/// Byte size of one texel (or compressed block) for a Vulkan format, used when
/// computing staging buffer sizes for image uploads and readbacks.
#[must_use]
pub const fn vk_format_block_info(format: vk::Format) -> (u32, u32, u32) {
    match format {
        vk::Format::R8_UNORM
        | vk::Format::R8_SNORM
        | vk::Format::R8_UINT
        | vk::Format::R8_SINT
        | vk::Format::R4G4_UNORM_PACK8
        | vk::Format::S8_UINT => (1, 1, 1),

        vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_SNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT
        | vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SINT
        | vk::Format::D16_UNORM
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::R5G5B5A1_UNORM_PACK16
        | vk::Format::A4B4G4R4_UNORM_PACK16_EXT
        | vk::Format::R4G4B4A4_UNORM_PACK16 => (1, 1, 2),

        vk::Format::R8G8B8_UNORM
        | vk::Format::R8G8B8_SNORM
        | vk::Format::R8G8B8_UINT
        | vk::Format::R8G8B8_SINT
        | vk::Format::R8G8B8_USCALED
        | vk::Format::R8G8B8_SSCALED => (1, 1, 3),

        vk::Format::R16G16B16_SFLOAT
        | vk::Format::R16G16B16_UNORM
        | vk::Format::R16G16B16_SNORM
        | vk::Format::R16G16B16_UINT
        | vk::Format::R16G16B16_SINT
        | vk::Format::R16G16B16_USCALED
        | vk::Format::R16G16B16_SSCALED => (1, 1, 6),

        vk::Format::R32G32B32_SFLOAT | vk::Format::R32G32B32_UINT | vk::Format::R32G32B32_SINT => {
            (1, 1, 12)
        }

        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT
        | vk::Format::D32_SFLOAT_S8_UINT => (1, 1, 8),

        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => (1, 1, 16),

        vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK
        | vk::Format::ETC2_R8G8B8_UNORM_BLOCK
        | vk::Format::ETC2_R8G8B8_SRGB_BLOCK
        | vk::Format::ETC2_R8G8B8A1_UNORM_BLOCK
        | vk::Format::ETC2_R8G8B8A1_SRGB_BLOCK => (4, 4, 8),

        vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK
        | vk::Format::ETC2_R8G8B8A8_UNORM_BLOCK
        | vk::Format::ETC2_R8G8B8A8_SRGB_BLOCK
        | vk::Format::ASTC_4X4_UNORM_BLOCK
        | vk::Format::ASTC_4X4_SRGB_BLOCK => (4, 4, 16),

        vk::Format::ASTC_5X4_UNORM_BLOCK | vk::Format::ASTC_5X4_SRGB_BLOCK => (5, 4, 16),
        vk::Format::ASTC_5X5_UNORM_BLOCK | vk::Format::ASTC_5X5_SRGB_BLOCK => (5, 5, 16),
        vk::Format::ASTC_6X5_UNORM_BLOCK | vk::Format::ASTC_6X5_SRGB_BLOCK => (6, 5, 16),
        vk::Format::ASTC_6X6_UNORM_BLOCK | vk::Format::ASTC_6X6_SRGB_BLOCK => (6, 6, 16),
        vk::Format::ASTC_8X5_UNORM_BLOCK | vk::Format::ASTC_8X5_SRGB_BLOCK => (8, 5, 16),
        vk::Format::ASTC_8X6_UNORM_BLOCK | vk::Format::ASTC_8X6_SRGB_BLOCK => (8, 6, 16),
        vk::Format::ASTC_8X8_UNORM_BLOCK | vk::Format::ASTC_8X8_SRGB_BLOCK => (8, 8, 16),
        vk::Format::ASTC_10X5_UNORM_BLOCK | vk::Format::ASTC_10X5_SRGB_BLOCK => (10, 5, 16),
        vk::Format::ASTC_10X6_UNORM_BLOCK | vk::Format::ASTC_10X6_SRGB_BLOCK => (10, 6, 16),
        vk::Format::ASTC_10X8_UNORM_BLOCK | vk::Format::ASTC_10X8_SRGB_BLOCK => (10, 8, 16),
        vk::Format::ASTC_10X10_UNORM_BLOCK | vk::Format::ASTC_10X10_SRGB_BLOCK => (10, 10, 16),
        vk::Format::ASTC_12X10_UNORM_BLOCK | vk::Format::ASTC_12X10_SRGB_BLOCK => (12, 10, 16),
        vk::Format::ASTC_12X12_UNORM_BLOCK | vk::Format::ASTC_12X12_SRGB_BLOCK => (12, 12, 16),

        // Default 32-bit texels (R8G8B8A8, B8G8R8A8, R32, R16G16, D32, D24S8, A2B10G10R10, B10G11R11).
        _ => (1, 1, 4),
    }
}

/// Host linear row stride alignment in bytes, matching
/// `ryujinx_graphics_texture::layout_converter::HOST_STRIDE_ALIGNMENT`.
pub const HOST_STRIDE_ALIGNMENT: usize = 4;

/// Compute the tightly packed byte size of a `width`x`height` image of `format`.
#[must_use]
pub const fn vk_format_image_byte_size(format: vk::Format, width: u32, height: u32) -> usize {
    let (bw, bh, bpb) = vk_format_block_info(format);
    let blocks_x = width.div_ceil(bw) as usize;
    let blocks_y = height.div_ceil(bh) as usize;
    blocks_x * blocks_y * (bpb as usize)
}

/// Compute the host-aligned row stride in bytes (`align_up(blocks_x * bpb, 4)`)
/// matching `ryujinx-graphics-texture`'s linear texture layout.
#[must_use]
pub const fn vk_format_aligned_row_stride(format: vk::Format, width: u32) -> usize {
    let (bw, _, bpb) = vk_format_block_info(format);
    let blocks_x = width.div_ceil(bw) as usize;
    let tight_row = blocks_x * (bpb as usize);
    (tight_row + HOST_STRIDE_ALIGNMENT - 1) & !(HOST_STRIDE_ALIGNMENT - 1)
}

/// Compute the host-aligned byte size (`aligned_row_stride * blocks_y`) of a
/// `width`x`height` image of `format`, matching `ryujinx-graphics-texture`.
#[must_use]
pub const fn vk_format_aligned_image_byte_size(
    format: vk::Format,
    width: u32,
    height: u32,
) -> usize {
    let (_, bh, _) = vk_format_block_info(format);
    let blocks_y = height.div_ceil(bh) as usize;
    vk_format_aligned_row_stride(format, width) * blocks_y
}

/// Whether `format` is a block-compressed format (BC, ETC2, ASTC).
#[must_use]
pub const fn vk_format_is_compressed(format: vk::Format) -> bool {
    let (bw, bh, _) = vk_format_block_info(format);
    bw > 1 || bh > 1
}

/// Returns the usual view formats (including `format` itself) for an
/// uncompressed image when the guest does not reinterpret its texels.
///
/// GPUs only keep an image losslessly compressed while these all share an
/// encoding, which makes restricting creation to this list worthwhile.
/// Returns an empty slice for formats that are not usual for render targets.
#[must_use]
pub const fn vk_format_usual_view_formats(format: vk::Format) -> &'static [vk::Format] {
    match format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
            &[vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB]
        }
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
            &[vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB]
        }
        vk::Format::A8B8G8R8_UNORM_PACK32 | vk::Format::A8B8G8R8_SRGB_PACK32 => &[
            vk::Format::A8B8G8R8_UNORM_PACK32,
            vk::Format::A8B8G8R8_SRGB_PACK32,
        ],
        vk::Format::R16G16B16A16_SFLOAT => &[vk::Format::R16G16B16A16_SFLOAT],
        vk::Format::R16G16_SFLOAT => &[vk::Format::R16G16_SFLOAT],
        vk::Format::A2B10G10R10_UNORM_PACK32 => &[vk::Format::A2B10G10R10_UNORM_PACK32],
        vk::Format::R32_SFLOAT => &[vk::Format::R32_SFLOAT],
        vk::Format::R16_UNORM => &[vk::Format::R16_UNORM],
        vk::Format::R8_UNORM => &[vk::Format::R8_UNORM],
        vk::Format::R8G8_UNORM => &[vk::Format::R8G8_UNORM],
        vk::Format::R8G8B8A8_SNORM => &[vk::Format::R8G8B8A8_SNORM],
        vk::Format::B10G11R11_UFLOAT_PACK32 => &[vk::Format::B10G11R11_UFLOAT_PACK32],
        _ => &[],
    }
}

/// Whether `format` is an integer color format (Vulkan forbids `Filter::LINEAR` blits on these).
#[must_use]
pub const fn vk_format_is_integer(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8_UINT
            | vk::Format::R8_SINT
            | vk::Format::R16_UINT
            | vk::Format::R16_SINT
            | vk::Format::R32_UINT
            | vk::Format::R32_SINT
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8_SINT
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16_SINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32_SINT
            | vk::Format::R8G8B8_UINT
            | vk::Format::R8G8B8_SINT
            | vk::Format::R16G16B16_UINT
            | vk::Format::R16G16B16_SINT
            | vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::A2B10G10R10_SINT_PACK32
            | vk::Format::A8B8G8R8_UINT_PACK32
            | vk::Format::A8B8G8R8_SINT_PACK32
    )
}

/// Returns `true` when `physical_device` advertises `flags` in `buffer_features`
/// for `vk_format`.
#[must_use]
pub fn buffer_vk_format_supports(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    flags: vk::FormatFeatureFlags,
    vk_format: vk::Format,
) -> bool {
    if vk_format == vk::Format::UNDEFINED {
        return false;
    }
    // SAFETY: `physical_device` belongs to `instance`.
    let props =
        unsafe { instance.get_physical_device_format_properties(physical_device, vk_format) };
    props.buffer_features.contains(flags)
}

/// Convert a GAL vertex attribute [`Format`] to a host-supported Vulkan vertex
/// buffer format (`VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT`).
///
/// Mirrors C# `FormatCapabilities.ConvertToVertexVkFormat`: GPUs such as Intel
/// Iris Xe do not support 3-component 8/16-bit vertex formats (e.g.
/// `R16G16B16_SINT` used by GameCube/Wii ports like Pikmin 1+2), so promote
/// unsupported 3-component formats to their 4-component equivalents (safe under
/// `robustBufferAccess` with the original guest stride).
#[must_use]
pub fn convert_to_vertex_vk_format(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    format: Format,
) -> vk::Format {
    let primary = gal_to_vk_format(format);
    if primary == vk::Format::UNDEFINED {
        return primary;
    }
    if buffer_vk_format_supports(
        instance,
        physical_device,
        vk::FormatFeatureFlags::VERTEX_BUFFER,
        primary,
    ) {
        return primary;
    }
    let fallback = match format {
        Format::R16G16B16Float => vk::Format::R16G16B16A16_SFLOAT,
        Format::R16G16B16Sint => vk::Format::R16G16B16A16_SINT,
        Format::R16G16B16Uint => vk::Format::R16G16B16A16_UINT,
        Format::R16G16B16Unorm => vk::Format::R16G16B16A16_UNORM,
        Format::R16G16B16Snorm => vk::Format::R16G16B16A16_SNORM,
        Format::R16G16B16Uscaled => vk::Format::R16G16B16A16_USCALED,
        Format::R16G16B16Sscaled => vk::Format::R16G16B16A16_SSCALED,
        Format::R8G8B8Unorm => vk::Format::R8G8B8A8_UNORM,
        Format::R8G8B8Snorm => vk::Format::R8G8B8A8_SNORM,
        Format::R8G8B8Uint => vk::Format::R8G8B8A8_UINT,
        Format::R8G8B8Sint => vk::Format::R8G8B8A8_SINT,
        Format::R8G8B8Uscaled => vk::Format::R8G8B8A8_USCALED,
        Format::R8G8B8Sscaled => vk::Format::R8G8B8A8_SSCALED,
        Format::R32G32B32Float => vk::Format::R32G32B32A32_SFLOAT,
        Format::R32G32B32Uint => vk::Format::R32G32B32A32_UINT,
        Format::R32G32B32Sint => vk::Format::R32G32B32A32_SINT,
        Format::A8B8G8R8Uint => vk::Format::A8B8G8R8_UINT_PACK32,
        _ => return primary,
    };
    if buffer_vk_format_supports(
        instance,
        physical_device,
        vk::FormatFeatureFlags::VERTEX_BUFFER,
        fallback,
    ) {
        fallback
    } else {
        primary
    }
}

/// Returns `true` if every scaled vertex format whose integer counterpart is
/// supported by `physical_device` also advertises `VERTEX_BUFFER` support.
/// Mirrors C# `FormatCapabilities.SupportsScaledVertexFormats`.
#[must_use]
pub fn supports_scaled_vertex_formats(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> bool {
    const PAIRS: [(Format, Format); 18] = [
        (Format::R8Uscaled, Format::R8Uint),
        (Format::R8Sscaled, Format::R8Sint),
        (Format::R16Uscaled, Format::R16Uint),
        (Format::R16Sscaled, Format::R16Sint),
        (Format::R8G8Uscaled, Format::R8G8Uint),
        (Format::R8G8Sscaled, Format::R8G8Sint),
        (Format::R16G16Uscaled, Format::R16G16Uint),
        (Format::R16G16Sscaled, Format::R16G16Sint),
        (Format::R8G8B8Uscaled, Format::R8G8B8Uint),
        (Format::R8G8B8Sscaled, Format::R8G8B8Sint),
        (Format::R16G16B16Uscaled, Format::R16G16B16Uint),
        (Format::R16G16B16Sscaled, Format::R16G16B16Sint),
        (Format::R8G8B8A8Uscaled, Format::R8G8B8A8Uint),
        (Format::R8G8B8A8Sscaled, Format::R8G8B8A8Sint),
        (Format::R16G16B16A16Uscaled, Format::R16G16B16A16Uint),
        (Format::R16G16B16A16Sscaled, Format::R16G16B16A16Sint),
        (Format::R10G10B10A2Uscaled, Format::R10G10B10A2Uint),
        (Format::R10G10B10A2Sscaled, Format::R10G10B10A2Sint),
    ];
    for (scaled, int_fmt) in PAIRS {
        let scaled_ok = buffer_vk_format_supports(
            instance,
            physical_device,
            vk::FormatFeatureFlags::VERTEX_BUFFER,
            gal_to_vk_format(scaled),
        );
        let int_ok = buffer_vk_format_supports(
            instance,
            physical_device,
            vk::FormatFeatureFlags::VERTEX_BUFFER,
            gal_to_vk_format(int_fmt),
        );
        if !scaled_ok && int_ok {
            return false;
        }
    }
    true
}

/// Returns `true` if `physical_device` supports 3D optimal-tiling compressed
/// images (probed via `vkGetPhysicalDeviceImageFormatProperties` on BC1/BC7).
#[must_use]
pub fn supports_3d_compressed_formats(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> bool {
    const PROBE: [vk::Format; 2] = [
        vk::Format::BC1_RGBA_UNORM_BLOCK,
        vk::Format::BC7_UNORM_BLOCK,
    ];
    PROBE.iter().all(|&fmt| {
        // SAFETY: `physical_device` belongs to `instance`.
        unsafe {
            instance.get_physical_device_image_format_properties(
                physical_device,
                fmt,
                vk::ImageType::TYPE_3D,
                vk::ImageTiling::OPTIMAL,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageCreateFlags::empty(),
            )
        }
        .is_ok()
    })
}

/// Returns `true` if `physical_device` supports `UNIFORM_TEXEL_BUFFER` for
/// signed-normalized (`SNORM`) texel buffer formats.
#[must_use]
pub fn supports_snorm_texel_buffers(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> bool {
    const PROBE: [vk::Format; 4] = [
        vk::Format::R8_SNORM,
        vk::Format::R8G8_SNORM,
        vk::Format::R8G8B8A8_SNORM,
        vk::Format::R16_SNORM,
    ];
    PROBE.iter().all(|&fmt| {
        buffer_vk_format_supports(
            instance,
            physical_device,
            vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER,
            fmt,
        )
    })
}

/// Unpack combined depth+stencil bytes into separate `DEPTH` (4 BPP) and `STENCIL` (1 BPP) planes.
///
/// Supports `S8D24`, `D24S8`, and `D32FS8`, converting `D24 -> F32` when the host
/// image falls back to `D32_SFLOAT_S8_UINT` (e.g. AMD GPUs). Returns `None` if
/// `(gal_fmt, aspect)` is not a combined depth+stencil format.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn unpack_depth_stencil_planes(
    gal_fmt: Format,
    vk_fmt: vk::Format,
    aspect: vk::ImageAspectFlags,
    src: &[u8],
    texel_count: usize,
) -> Option<(Vec<u8>, Vec<u8>)> {
    if !aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        return None;
    }
    let to_f32 = vk_fmt == vk::Format::D32_SFLOAT_S8_UINT;
    let mut depth_plane = Vec::with_capacity(texel_count * 4);
    let mut stencil_plane = Vec::with_capacity(texel_count);

    match gal_fmt {
        Format::D32FloatS8Uint => {
            for i in 0..texel_count {
                let off = i * 8;
                if off + 5 <= src.len() {
                    depth_plane.extend_from_slice(&src[off..off + 4]);
                    stencil_plane.push(src[off + 4]);
                } else {
                    depth_plane.extend_from_slice(&0u32.to_le_bytes());
                    stencil_plane.push(0);
                }
            }
        }
        Format::S8UintD24Unorm => {
            for i in 0..texel_count {
                let off = i * 4;
                let word = if off + 4 <= src.len() {
                    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
                } else {
                    0
                };
                let s8 = (word & 0xFF) as u8;
                let d24 = word >> 8;
                if to_f32 {
                    let f = (d24 as f32) / 16_777_215.0;
                    depth_plane.extend_from_slice(&f.to_le_bytes());
                } else {
                    depth_plane.extend_from_slice(&d24.to_le_bytes());
                }
                stencil_plane.push(s8);
            }
        }
        Format::D24UnormS8Uint => {
            for i in 0..texel_count {
                let off = i * 4;
                let word = if off + 4 <= src.len() {
                    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
                } else {
                    0
                };
                let d24 = word & 0x00FF_FFFF;
                let s8 = (word >> 24) as u8;
                if to_f32 {
                    let f = (d24 as f32) / 16_777_215.0;
                    depth_plane.extend_from_slice(&f.to_le_bytes());
                } else {
                    depth_plane.extend_from_slice(&d24.to_le_bytes());
                }
                stencil_plane.push(s8);
            }
        }
        _ => return None,
    }

    Some((depth_plane, stencil_plane))
}

/// Pack separate `DEPTH` (4 BPP) and `STENCIL` (1 BPP) planes back into guest format.
///
/// Reconstructs `S8D24`, `D24S8`, or `D32FS8`, converting `F32 -> D24` when reading
/// back from a `D32_SFLOAT_S8_UINT` fallback image.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn pack_depth_stencil_planes(
    gal_fmt: Format,
    vk_fmt: vk::Format,
    depth_plane: &[u8],
    stencil_plane: &[u8],
    texel_count: usize,
) -> Vec<u8> {
    let from_f32 = vk_fmt == vk::Format::D32_SFLOAT_S8_UINT;
    match gal_fmt {
        Format::D32FloatS8Uint => {
            let mut out = Vec::with_capacity(texel_count * 8);
            for i in 0..texel_count {
                let doff = i * 4;
                if doff + 4 <= depth_plane.len() {
                    out.extend_from_slice(&depth_plane[doff..doff + 4]);
                } else {
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
                out.push(stencil_plane.get(i).copied().unwrap_or(0));
                out.extend_from_slice(&[0u8; 3]);
            }
            out
        }
        Format::S8UintD24Unorm | Format::D24UnormS8Uint => {
            let mut out = Vec::with_capacity(texel_count * 4);
            for i in 0..texel_count {
                let doff = i * 4;
                let d_raw = if doff + 4 <= depth_plane.len() {
                    u32::from_le_bytes([
                        depth_plane[doff],
                        depth_plane[doff + 1],
                        depth_plane[doff + 2],
                        depth_plane[doff + 3],
                    ])
                } else {
                    0
                };
                let d24 = if from_f32 {
                    let f = f32::from_bits(d_raw).clamp(0.0, 1.0);
                    (f * 16_777_215.0).round() as u32 & 0x00FF_FFFF
                } else {
                    d_raw & 0x00FF_FFFF
                };
                let s8 = u32::from(stencil_plane.get(i).copied().unwrap_or(0));
                let packed = if gal_fmt == Format::S8UintD24Unorm {
                    (d24 << 8) | s8
                } else {
                    (s8 << 24) | d24
                };
                out.extend_from_slice(&packed.to_le_bytes());
            }
            out
        }
        _ => depth_plane.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usual_view_formats_are_the_format_or_its_srgb_twins() {
        for (unorm, srgb) in [
            (vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB),
            (vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB),
            (
                vk::Format::A8B8G8R8_UNORM_PACK32,
                vk::Format::A8B8G8R8_SRGB_PACK32,
            ),
        ] {
            assert_eq!(vk_format_usual_view_formats(unorm), [unorm, srgb]);
            assert_eq!(vk_format_usual_view_formats(srgb), [unorm, srgb]);
        }
        for format in [
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R16G16_SFLOAT,
            vk::Format::A2B10G10R10_UNORM_PACK32,
            vk::Format::R32_SFLOAT,
            vk::Format::R16_UNORM,
            vk::Format::R8_UNORM,
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8B8A8_SNORM,
            vk::Format::B10G11R11_UFLOAT_PACK32,
        ] {
            assert_eq!(vk_format_usual_view_formats(format), [format]);
        }
        for format in [
            vk::Format::R32_UINT,
            vk::Format::BC7_SRGB_BLOCK,
            vk::Format::D32_SFLOAT,
            vk::Format::UNDEFINED,
        ] {
            assert_eq!(vk_format_usual_view_formats(format), []);
        }
    }

    #[test]
    fn maps_common_color_depth_and_compressed_formats() {
        assert_eq!(
            gal_to_vk_format(Format::R8G8B8A8Unorm),
            vk::Format::R8G8B8A8_UNORM
        );
        assert_eq!(
            gal_to_vk_format(Format::B8G8R8A8Unorm),
            vk::Format::B8G8R8A8_UNORM
        );
        assert_eq!(
            gal_to_vk_format(Format::R16G16B16A16Float),
            vk::Format::R16G16B16A16_SFLOAT
        );
        assert_eq!(gal_to_vk_format(Format::D32Float), vk::Format::D32_SFLOAT);
        assert_eq!(
            gal_to_vk_format(Format::D32FloatS8Uint),
            vk::Format::D32_SFLOAT_S8_UINT
        );
        assert_eq!(
            gal_to_vk_format(Format::Bc7Unorm),
            vk::Format::BC7_UNORM_BLOCK
        );
        assert_eq!(
            gal_to_vk_format(Format::Astc4x4Unorm),
            vk::Format::ASTC_4X4_UNORM_BLOCK
        );
        assert_eq!(
            format_aspect_flags(Format::R8G8B8A8Unorm),
            vk::ImageAspectFlags::COLOR
        );
        assert_eq!(
            format_aspect_flags(Format::D32Float),
            vk::ImageAspectFlags::DEPTH
        );
        assert_eq!(
            format_aspect_flags(Format::D32FloatS8Uint),
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
        assert_eq!(
            vk_format_image_byte_size(vk::Format::R8G8B8A8_UNORM, 16, 16),
            1024
        );
        assert_eq!(
            vk_format_image_byte_size(vk::Format::BC7_UNORM_BLOCK, 16, 16),
            256
        );
    }

    #[test]
    fn vertex_format_fallback_resolves_to_supported_format() {
        let Ok(device) = crate::device::VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        for fmt in [
            Format::R16G16B16Sint,
            Format::R16G16B16Uint,
            Format::R16G16B16Float,
            Format::R16G16B16Unorm,
            Format::R16G16B16Snorm,
            Format::R8G8B8Uint,
            Format::R8G8B8Sint,
            Format::R8G8B8Unorm,
            Format::R8G8B8Snorm,
            Format::R32G32B32Float,
            Format::R32G32B32Uint,
            Format::R8G8B8A8Uint,
        ] {
            let resolved = device.vertex_vk_format(fmt);
            assert!(
                buffer_vk_format_supports(
                    device.instance(),
                    device.physical_device(),
                    vk::FormatFeatureFlags::VERTEX_BUFFER,
                    resolved,
                ),
                "resolved vertex format {resolved:?} for {fmt:?} must support VERTEX_BUFFER",
            );
        }
    }
}
