// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader texture property conversion -- `SamplerType` to `Target`, `TextureFormat` to `FormatInfo`.

use ryujinx_graphics_gal::{Format, Target};
use ryujinx_graphics_shader::enums::{SamplerType, TextureFormat};

use crate::image::FormatInfo;

/// Converts a sampler type to a texture target, stripping the shadow flag.
#[must_use]
pub fn get_target(sampler_type: SamplerType) -> Target {
    // Strip shadow bit -- it does not affect target selection.
    let t = SamplerType::from_bits(sampler_type.bits() & !SamplerType::SHADOW.bits());

    if t == SamplerType::TEXTURE_1D {
        Target::Texture1D
    } else if t == SamplerType::TEXTURE_BUFFER {
        Target::TextureBuffer
    } else if t
        == SamplerType::from_bits(SamplerType::TEXTURE_1D.bits() | SamplerType::ARRAY.bits())
    {
        Target::Texture1DArray
    } else if t == SamplerType::TEXTURE_2D {
        Target::Texture2D
    } else if t
        == SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::ARRAY.bits())
    {
        Target::Texture2DArray
    } else if t
        == SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::MULTISAMPLE.bits())
    {
        Target::Texture2DMultisample
    } else if t
        == SamplerType::from_bits(
            SamplerType::TEXTURE_2D.bits()
                | SamplerType::MULTISAMPLE.bits()
                | SamplerType::ARRAY.bits(),
        )
    {
        Target::Texture2DMultisampleArray
    } else if t == SamplerType::TEXTURE_3D {
        Target::Texture3D
    } else if t == SamplerType::TEXTURE_CUBE {
        Target::Cubemap
    } else if t
        == SamplerType::from_bits(SamplerType::TEXTURE_CUBE.bits() | SamplerType::ARRAY.bits())
    {
        Target::CubemapArray
    } else {
        eprintln!("[GPU] Invalid sampler type {sampler_type:?}");
        Target::Texture2D
    }
}

/// Converts a shader image format to format info (GAL format + layout params).
#[must_use]
pub const fn get_format_info(format: TextureFormat) -> FormatInfo {
    match format {
        TextureFormat::R8Unorm => FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1),
        TextureFormat::R8Snorm => FormatInfo::new(Format::R8Snorm, 1, 1, 1, 1),
        TextureFormat::R8Uint => FormatInfo::new(Format::R8Uint, 1, 1, 1, 1),
        TextureFormat::R8Sint => FormatInfo::new(Format::R8Sint, 1, 1, 1, 1),
        TextureFormat::R16Float => FormatInfo::new(Format::R16Float, 1, 1, 2, 1),
        TextureFormat::R16Unorm => FormatInfo::new(Format::R16Unorm, 1, 1, 2, 1),
        TextureFormat::R16Snorm => FormatInfo::new(Format::R16Snorm, 1, 1, 2, 1),
        TextureFormat::R16Uint => FormatInfo::new(Format::R16Uint, 1, 1, 2, 1),
        TextureFormat::R16Sint => FormatInfo::new(Format::R16Sint, 1, 1, 2, 1),
        TextureFormat::R32Float => FormatInfo::new(Format::R32Float, 1, 1, 4, 1),
        TextureFormat::R32Uint => FormatInfo::new(Format::R32Uint, 1, 1, 4, 1),
        TextureFormat::R32Sint => FormatInfo::new(Format::R32Sint, 1, 1, 4, 1),
        TextureFormat::R8G8Unorm => FormatInfo::new(Format::R8G8Unorm, 1, 1, 2, 2),
        TextureFormat::R8G8Snorm => FormatInfo::new(Format::R8G8Snorm, 1, 1, 2, 2),
        TextureFormat::R8G8Uint => FormatInfo::new(Format::R8G8Uint, 1, 1, 2, 2),
        TextureFormat::R8G8Sint => FormatInfo::new(Format::R8G8Sint, 1, 1, 2, 2),
        TextureFormat::R16G16Float => FormatInfo::new(Format::R16G16Float, 1, 1, 4, 2),
        TextureFormat::R16G16Unorm => FormatInfo::new(Format::R16G16Unorm, 1, 1, 4, 2),
        TextureFormat::R16G16Snorm => FormatInfo::new(Format::R16G16Snorm, 1, 1, 4, 2),
        TextureFormat::R16G16Uint => FormatInfo::new(Format::R16G16Uint, 1, 1, 4, 2),
        TextureFormat::R16G16Sint => FormatInfo::new(Format::R16G16Sint, 1, 1, 4, 2),
        TextureFormat::R32G32Float => FormatInfo::new(Format::R32G32Float, 1, 1, 8, 2),
        TextureFormat::R32G32Uint => FormatInfo::new(Format::R32G32Uint, 1, 1, 8, 2),
        TextureFormat::R32G32Sint => FormatInfo::new(Format::R32G32Sint, 1, 1, 8, 2),
        TextureFormat::R8G8B8A8Unorm => FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
        TextureFormat::R8G8B8A8Snorm => FormatInfo::new(Format::R8G8B8A8Snorm, 1, 1, 4, 4),
        TextureFormat::R8G8B8A8Uint => FormatInfo::new(Format::R8G8B8A8Uint, 1, 1, 4, 4),
        TextureFormat::R8G8B8A8Sint => FormatInfo::new(Format::R8G8B8A8Sint, 1, 1, 4, 4),
        TextureFormat::R16G16B16A16Float => FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4),
        TextureFormat::R16G16B16A16Unorm => FormatInfo::new(Format::R16G16B16A16Unorm, 1, 1, 8, 4),
        TextureFormat::R16G16B16A16Snorm => FormatInfo::new(Format::R16G16B16A16Snorm, 1, 1, 8, 4),
        TextureFormat::R16G16B16A16Uint => FormatInfo::new(Format::R16G16B16A16Uint, 1, 1, 8, 4),
        TextureFormat::R16G16B16A16Sint => FormatInfo::new(Format::R16G16B16A16Sint, 1, 1, 8, 4),
        TextureFormat::R32G32B32A32Float => FormatInfo::new(Format::R32G32B32A32Float, 1, 1, 16, 4),
        TextureFormat::R32G32B32A32Uint => FormatInfo::new(Format::R32G32B32A32Uint, 1, 1, 16, 4),
        TextureFormat::R32G32B32A32Sint => FormatInfo::new(Format::R32G32B32A32Sint, 1, 1, 16, 4),
        TextureFormat::R10G10B10A2Unorm => FormatInfo::new(Format::R10G10B10A2Unorm, 1, 1, 4, 4),
        TextureFormat::R10G10B10A2Uint => FormatInfo::new(Format::R10G10B10A2Uint, 1, 1, 4, 4),
        TextureFormat::R11G11B10Float => FormatInfo::new(Format::R11G11B10Float, 1, 1, 4, 3),
        _ => FormatInfo::INVALID,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_target_mapping() {
        assert_eq!(get_target(SamplerType::TEXTURE_1D), Target::Texture1D);
        assert_eq!(get_target(SamplerType::TEXTURE_2D), Target::Texture2D);
        assert_eq!(get_target(SamplerType::TEXTURE_3D), Target::Texture3D);
        assert_eq!(get_target(SamplerType::TEXTURE_CUBE), Target::Cubemap);
        assert_eq!(
            get_target(SamplerType::TEXTURE_BUFFER),
            Target::TextureBuffer
        );
    }

    #[test]
    fn array_target_mapping() {
        let t1d_arr =
            SamplerType::from_bits(SamplerType::TEXTURE_1D.bits() | SamplerType::ARRAY.bits());
        assert_eq!(get_target(t1d_arr), Target::Texture1DArray);

        let t2d_arr =
            SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::ARRAY.bits());
        assert_eq!(get_target(t2d_arr), Target::Texture2DArray);

        let cube_arr =
            SamplerType::from_bits(SamplerType::TEXTURE_CUBE.bits() | SamplerType::ARRAY.bits());
        assert_eq!(get_target(cube_arr), Target::CubemapArray);
    }

    #[test]
    fn multisample_target_mapping() {
        let t2d_ms = SamplerType::from_bits(
            SamplerType::TEXTURE_2D.bits() | SamplerType::MULTISAMPLE.bits(),
        );
        assert_eq!(get_target(t2d_ms), Target::Texture2DMultisample);

        let t2d_ms_arr = SamplerType::from_bits(
            SamplerType::TEXTURE_2D.bits()
                | SamplerType::MULTISAMPLE.bits()
                | SamplerType::ARRAY.bits(),
        );
        assert_eq!(get_target(t2d_ms_arr), Target::Texture2DMultisampleArray);
    }

    #[test]
    fn shadow_stripped() {
        let shadow_2d =
            SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::SHADOW.bits());
        assert_eq!(get_target(shadow_2d), Target::Texture2D);
    }

    #[test]
    fn format_info_r8() {
        let info = get_format_info(TextureFormat::R8Unorm);
        assert_eq!(info.format, Format::R8Unorm);
        assert_eq!(info.bytes_per_pixel, 1);
        assert_eq!(info.components, 1);
    }

    #[test]
    fn format_info_rgba32() {
        let info = get_format_info(TextureFormat::R32G32B32A32Float);
        assert_eq!(info.format, Format::R32G32B32A32Float);
        assert_eq!(info.bytes_per_pixel, 16);
        assert_eq!(info.components, 4);
    }

    #[test]
    fn format_info_unknown() {
        let info = get_format_info(TextureFormat::Unknown);
        assert_eq!(info, FormatInfo::INVALID);
    }
}
