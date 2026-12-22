// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_gal::{DepthStencilMode, SwizzleComponent, Target};
use ryujinx_graphics_texture::{size_calculator, size_info::SizeInfo};

use super::FormatInfo;

/// Texture information.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureInfo {
    /// Address of the texture in GPU mapped memory.
    pub gpu_address: u64,
    /// The width of the texture.
    pub width: i32,
    /// The height of the texture, or layers count for 1D array textures.
    pub height: i32,
    /// The depth of the texture (for 3D textures), or layers count for array textures.
    pub depth_or_layers: i32,
    /// The number of mipmap levels of the texture.
    pub levels: i32,
    /// The number of samples in the X direction for multisampled textures.
    pub samples_in_x: i32,
    /// The number of samples in the Y direction for multisampled textures.
    pub samples_in_y: i32,
    /// The number of bytes per line for linear textures.
    pub stride: i32,
    /// Whether the texture is a linear texture.
    pub is_linear: bool,
    /// GOB blocks in the Y direction, for block linear textures.
    pub gob_blocks_in_y: i32,
    /// GOB blocks in the Z direction, for block linear textures.
    pub gob_blocks_in_z: i32,
    /// Number of GOB blocks per tile in the X direction, for block linear textures.
    pub gob_blocks_in_tile_x: i32,
    /// Whether the texture uses Turing/Ampere (`Switch 2`) GOB intra-tile sector order
    /// (bits 5 and 6 swapped relative to Tegra X1). Always `false` on Maxwell / Switch 1.
    pub ampere_gob: bool,
    /// Texture target type.
    pub target: Target,
    /// Texture format information.
    pub format_info: FormatInfo,
    /// Depth-stencil mode of the texture.
    pub depth_stencil_mode: DepthStencilMode,
    /// Texture swizzle for the red color channel.
    pub swizzle_r: SwizzleComponent,
    /// Texture swizzle for the green color channel.
    pub swizzle_g: SwizzleComponent,
    /// Texture swizzle for the blue color channel.
    pub swizzle_b: SwizzleComponent,
    /// Texture swizzle for the alpha color channel.
    pub swizzle_a: SwizzleComponent,
}

impl TextureInfo {
    /// Total number of samples for multisampled textures.
    #[must_use]
    pub const fn samples(&self) -> i32 {
        self.samples_in_x * self.samples_in_y
    }

    /// Gets the real texture depth. Returns 1 for any target other than 3D textures.
    #[must_use]
    pub fn get_depth(&self) -> i32 {
        Self::get_depth_static(self.target, self.depth_or_layers)
    }

    /// Gets the real texture depth for a given target. Returns 1 for non-3D targets.
    #[must_use]
    pub fn get_depth_static(target: Target, depth_or_layers: i32) -> i32 {
        if target == Target::Texture3D {
            depth_or_layers
        } else {
            1
        }
    }

    /// Gets the number of layers. Returns 1 for non-array textures, 6 for cubemaps.
    #[must_use]
    pub const fn get_layers(&self) -> i32 {
        Self::get_layers_static(self.target, self.depth_or_layers)
    }

    /// Gets the number of layers for a given target.
    #[must_use]
    pub const fn get_layers_static(target: Target, depth_or_layers: i32) -> i32 {
        match target {
            Target::Texture2DArray | Target::Texture2DMultisampleArray => depth_or_layers,
            Target::CubemapArray => depth_or_layers * 6,
            Target::Cubemap => 6,
            _ => 1,
        }
    }

    /// Gets the number of 2D slices of the texture.
    #[must_use]
    pub const fn get_slices(&self) -> i32 {
        match self.target {
            Target::Texture3D | Target::Texture2DArray | Target::Texture2DMultisampleArray => {
                self.depth_or_layers
            }
            Target::CubemapArray => self.depth_or_layers * 6,
            Target::Cubemap => 6,
            _ => 1,
        }
    }

    /// Calculates the size information from the texture information.
    #[must_use]
    pub fn calculate_size_info(&self, layer_size: i32) -> SizeInfo {
        if self.target == Target::TextureBuffer {
            SizeInfo::new_linear(self.width * i32::from(self.format_info.bytes_per_pixel))
        } else if self.is_linear {
            size_calculator::get_linear_texture_size(
                self.stride,
                self.height,
                i32::from(self.format_info.block_height),
            )
        } else {
            size_calculator::get_block_linear_texture_size(
                self.width,
                self.height,
                self.get_depth(),
                self.levels,
                self.get_layers(),
                i32::from(self.format_info.block_width),
                i32::from(self.format_info.block_height),
                i32::from(self.format_info.bytes_per_pixel),
                self.gob_blocks_in_y,
                self.gob_blocks_in_z,
                self.gob_blocks_in_tile_x,
                layer_size,
            )
        }
    }

    /// Creates texture information with a different format, keeping all other fields.
    #[must_use]
    pub const fn create_info_with_format(&self, format_info: FormatInfo) -> Self {
        Self {
            format_info,
            ..*self
        }
    }

    /// Creates texture information for a mipmap level view of `parent`.
    ///
    /// Mirrors C# `TextureInfo.CreateInfoForLevelView`.
    #[must_use]
    pub fn create_info_for_level_view(
        &self,
        parent: &Self,
        first_level: i32,
        parent_format: bool,
    ) -> Self {
        let mut width = (parent.width >> first_level).max(1);
        let mut height = (parent.height >> first_level).max(1);

        if parent.format_info.is_compressed() && !self.format_info.is_compressed() {
            let bw = i32::from(parent.format_info.block_width);
            let bh = i32::from(parent.format_info.block_height);
            width = (width + bw - 1) / bw;
            height = (height + bh - 1) / bh;
        } else if !parent.format_info.is_compressed() && self.format_info.is_compressed() {
            width *= i32::from(self.format_info.block_width);
            height *= i32::from(self.format_info.block_height);
        }

        let depth_or_layers = if self.target == Target::Texture3D {
            (parent.depth_or_layers >> first_level).max(1)
        } else {
            self.depth_or_layers
        };

        let mut target = self.target;
        let mut samples_in_x = self.samples_in_x;
        let mut samples_in_y = self.samples_in_y;

        if target == Target::Texture2D && parent.target == Target::Texture2DMultisample {
            target = Target::Texture2DMultisample;
            samples_in_x = parent.samples_in_x;
            samples_in_y = parent.samples_in_y;
        }

        Self {
            width,
            height,
            depth_or_layers,
            samples_in_x,
            samples_in_y,
            target,
            format_info: if parent_format {
                parent.format_info
            } else {
                self.format_info
            },
            ..*self
        }
    }
}

impl Default for TextureInfo {
    fn default() -> Self {
        Self {
            gpu_address: 0,
            width: 0,
            height: 0,
            depth_or_layers: 0,
            levels: 0,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 0,
            gob_blocks_in_z: 0,
            gob_blocks_in_tile_x: 0,
            ampere_gob: false,
            target: Target::Texture2D,
            format_info: FormatInfo::default(),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_gal::Format;

    fn make_info(target: Target, depth_or_layers: i32) -> TextureInfo {
        TextureInfo {
            depth_or_layers,
            target,
            ..Default::default()
        }
    }

    #[test]
    fn samples_product() {
        let info = TextureInfo {
            samples_in_x: 2,
            samples_in_y: 4,
            ..Default::default()
        };
        assert_eq!(info.samples(), 8);
    }

    #[test]
    fn get_depth_3d() {
        let info = make_info(Target::Texture3D, 16);
        assert_eq!(info.get_depth(), 16);
    }

    #[test]
    fn get_depth_non_3d() {
        let info = make_info(Target::Texture2D, 8);
        assert_eq!(info.get_depth(), 1);
    }

    #[test]
    fn get_layers_2d_array() {
        let info = make_info(Target::Texture2DArray, 10);
        assert_eq!(info.get_layers(), 10);
    }

    #[test]
    fn get_layers_2d_ms_array() {
        let info = make_info(Target::Texture2DMultisampleArray, 5);
        assert_eq!(info.get_layers(), 5);
    }

    #[test]
    fn get_layers_cubemap_array() {
        let info = make_info(Target::CubemapArray, 3);
        assert_eq!(info.get_layers(), 18);
    }

    #[test]
    fn get_layers_cubemap() {
        let info = make_info(Target::Cubemap, 99);
        assert_eq!(info.get_layers(), 6);
    }

    #[test]
    fn get_layers_non_array() {
        let info = make_info(Target::Texture2D, 42);
        assert_eq!(info.get_layers(), 1);
    }

    #[test]
    fn get_slices_3d() {
        let info = make_info(Target::Texture3D, 8);
        assert_eq!(info.get_slices(), 8);
    }

    #[test]
    fn get_slices_2d_array() {
        let info = make_info(Target::Texture2DArray, 4);
        assert_eq!(info.get_slices(), 4);
    }

    #[test]
    fn get_slices_cubemap_array() {
        let info = make_info(Target::CubemapArray, 2);
        assert_eq!(info.get_slices(), 12);
    }

    #[test]
    fn get_slices_cubemap() {
        let info = make_info(Target::Cubemap, 0);
        assert_eq!(info.get_slices(), 6);
    }

    #[test]
    fn get_slices_2d() {
        let info = make_info(Target::Texture2D, 0);
        assert_eq!(info.get_slices(), 1);
    }

    #[test]
    fn calculate_size_info_buffer() {
        let info = TextureInfo {
            target: Target::TextureBuffer,
            width: 256,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            ..Default::default()
        };
        let size = info.calculate_size_info(0);
        assert_eq!(size.total_size, 1024);
    }

    #[test]
    fn calculate_size_info_linear() {
        let info = TextureInfo {
            target: Target::Texture2D,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            levels: 1,
            stride: 256,
            is_linear: true,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            ..Default::default()
        };
        let size = info.calculate_size_info(0);
        assert!(size.total_size > 0);
    }

    #[test]
    fn calculate_size_info_block_linear() {
        let info = TextureInfo {
            target: Target::Texture2D,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            levels: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 2,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            ..Default::default()
        };
        let size = info.calculate_size_info(0);
        assert!(size.total_size > 0);
    }

    #[test]
    fn create_info_with_format_preserves_other_fields() {
        let info = TextureInfo {
            gpu_address: 0x1000,
            width: 128,
            height: 64,
            target: Target::Texture2D,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            ..Default::default()
        };
        let new_format = FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1);
        let new_info = info.create_info_with_format(new_format);
        assert_eq!(new_info.format_info, new_format);
        assert_eq!(new_info.gpu_address, 0x1000);
        assert_eq!(new_info.width, 128);
        assert_eq!(new_info.height, 64);
        assert_eq!(new_info.target, Target::Texture2D);
    }

    #[test]
    fn static_get_depth() {
        assert_eq!(TextureInfo::get_depth_static(Target::Texture3D, 32), 32);
        assert_eq!(TextureInfo::get_depth_static(Target::Texture2D, 32), 1);
    }

    #[test]
    fn static_get_layers() {
        assert_eq!(TextureInfo::get_layers_static(Target::CubemapArray, 4), 24);
        assert_eq!(TextureInfo::get_layers_static(Target::Cubemap, 0), 6);
        assert_eq!(TextureInfo::get_layers_static(Target::Texture2D, 0), 1);
    }
}
