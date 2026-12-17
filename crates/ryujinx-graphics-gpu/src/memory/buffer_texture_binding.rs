// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_gal::ShaderStage;
use ryujinx_memory::range::MultiRange;

use crate::image::TextureBindingInfo;

/// A buffer binding to apply to a buffer texture.
#[derive(Debug, Clone)]
pub struct BufferTextureBinding<Tex> {
    /// Shader stage accessing the texture.
    pub stage: ShaderStage,
    /// The buffer texture.
    pub texture: Tex,
    /// Physical ranges of memory where the buffer texture data is located.
    pub range: MultiRange,
    /// The image or sampler binding info for the buffer texture.
    pub binding_info: TextureBindingInfo,
    /// Whether the binding is for an image or a sampler.
    pub is_image: bool,
}

impl<Tex> BufferTextureBinding<Tex> {
    /// Create a new buffer texture binding.
    #[must_use]
    pub const fn new(
        stage: ShaderStage,
        texture: Tex,
        range: MultiRange,
        binding_info: TextureBindingInfo,
        is_image: bool,
    ) -> Self {
        Self {
            stage,
            texture,
            range,
            binding_info,
            is_image,
        }
    }
}

/// A buffer binding to apply to a buffer texture array element.
#[derive(Debug, Clone)]
pub struct BufferTextureArrayBinding<Arr, Tex> {
    /// Backend texture or image array.
    pub array: Arr,
    /// The buffer texture.
    pub texture: Tex,
    /// Physical ranges of memory where the buffer texture data is located.
    pub range: MultiRange,
    /// The image or sampler binding info for the buffer texture.
    pub binding_info: TextureBindingInfo,
    /// Index of the binding on the array.
    pub index: i32,
}

impl<Arr, Tex> BufferTextureArrayBinding<Arr, Tex> {
    /// Create a new buffer texture array binding.
    #[must_use]
    pub const fn new(
        array: Arr,
        texture: Tex,
        range: MultiRange,
        binding_info: TextureBindingInfo,
        index: i32,
    ) -> Self {
        Self {
            array,
            texture,
            range,
            binding_info,
            index,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_gal::{Format, Target};
    use ryujinx_graphics_shader::enums::TextureUsageFlags;

    use crate::image::FormatInfo;

    fn make_binding_info() -> TextureBindingInfo {
        TextureBindingInfo::new(
            Target::TextureBuffer,
            FormatInfo::new(Format::R32Float, 1, 1, 4, 1),
            0,
            0,
            1,
            0,
            0,
            TextureUsageFlags::empty(),
        )
    }

    #[test]
    fn buffer_texture_binding_fields() {
        let binding = BufferTextureBinding::new(
            ShaderStage::Fragment,
            42u32,
            MultiRange::single(0x1000, 256),
            make_binding_info(),
            true,
        );
        assert_eq!(binding.stage, ShaderStage::Fragment);
        assert_eq!(binding.texture, 42u32);
        assert!(binding.is_image);
    }

    #[test]
    fn buffer_texture_array_binding_fields() {
        let binding = BufferTextureArrayBinding::new(
            "array_backend",
            99u64,
            MultiRange::single(0x2000, 512),
            make_binding_info(),
            7,
        );
        assert_eq!(binding.array, "array_backend");
        assert_eq!(binding.texture, 99u64);
        assert_eq!(binding.index, 7);
    }
}
