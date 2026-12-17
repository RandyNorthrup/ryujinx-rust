// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_gal::Target;
use ryujinx_graphics_shader::enums::SamplerType;

/// Texture target on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TextureTarget {
    /// 1D texture.
    Texture1D = 0,
    /// 2D texture.
    #[default]
    Texture2D = 1,
    /// 3D texture.
    Texture3D = 2,
    /// Cubemap.
    Cubemap = 3,
    /// 1D array texture.
    Texture1DArray = 4,
    /// 2D array texture.
    Texture2DArray = 5,
    /// Buffer texture.
    TextureBuffer = 6,
    /// 2D rectangle texture.
    Texture2DRect = 7,
    /// Cubemap array.
    CubemapArray = 8,
}

/// Texture target conversion utilities.
pub struct TextureTargetConverter;

impl TextureTargetConverter {
    /// Converts [`TextureTarget`] to host-compatible [`Target`].
    #[must_use]
    pub const fn convert(target: TextureTarget, is_multisample: bool) -> Target {
        if is_multisample {
            match target {
                TextureTarget::Texture2D => Target::Texture2DMultisample,
                TextureTarget::Texture2DArray => Target::Texture2DMultisampleArray,
                _ => Target::Texture1D,
            }
        } else {
            match target {
                TextureTarget::Texture1D => Target::Texture1D,
                TextureTarget::Texture2D | TextureTarget::Texture2DRect => Target::Texture2D,
                TextureTarget::Texture3D => Target::Texture3D,
                TextureTarget::Texture1DArray => Target::Texture1DArray,
                TextureTarget::Texture2DArray => Target::Texture2DArray,
                TextureTarget::Cubemap => Target::Cubemap,
                TextureTarget::CubemapArray => Target::CubemapArray,
                TextureTarget::TextureBuffer => Target::TextureBuffer,
            }
        }
    }

    /// Converts [`TextureTarget`] to a shader [`SamplerType`].
    #[must_use]
    pub const fn convert_sampler_type(target: TextureTarget) -> SamplerType {
        match target {
            TextureTarget::Texture1D => SamplerType::TEXTURE_1D,
            TextureTarget::Texture2D | TextureTarget::Texture2DRect => SamplerType::TEXTURE_2D,
            TextureTarget::Texture3D => SamplerType::TEXTURE_3D,
            TextureTarget::Cubemap => SamplerType::TEXTURE_CUBE,
            TextureTarget::Texture1DArray => {
                SamplerType::from_bits(SamplerType::TEXTURE_1D.bits() | SamplerType::ARRAY.bits())
            }
            TextureTarget::Texture2DArray => {
                SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::ARRAY.bits())
            }
            TextureTarget::TextureBuffer => SamplerType::TEXTURE_BUFFER,
            TextureTarget::CubemapArray => {
                SamplerType::from_bits(SamplerType::TEXTURE_CUBE.bits() | SamplerType::ARRAY.bits())
            }
        }
    }
}
