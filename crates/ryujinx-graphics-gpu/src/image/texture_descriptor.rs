// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Maxwell texture descriptor -- 8 x u32 words with bitfield accessors.

use crate::image::{
    ITextureDescriptor, TextureComponent, TextureDescriptorType, TextureMsaaMode, TextureTarget,
};

/// Maxwell texture descriptor as stored in the GPU texture pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(C)]
pub struct TextureDescriptor {
    /// Word 0: format, swizzle.
    pub word0: u32,
    /// Word 1: address low.
    pub word1: u32,
    /// Word 2: address high, descriptor type.
    pub word2: u32,
    /// Word 3: stride/GOB blocks, levels.
    pub word3: u32,
    /// Word 4: width, sRGB, target.
    pub word4: u32,
    /// Word 5: height, depth, coord normalized.
    pub word5: u32,
    /// Word 6.
    pub word6: u32,
    /// Word 7: base level, max level, MSAA mode.
    pub word7: u32,
}

impl TextureDescriptor {
    /// Decodes a 3-bit Maxwell/Ampere swizzle component without UB on reserved value `1`.
    #[inline]
    const fn decode_swizzle(bits: u32) -> TextureComponent {
        match bits {
            0 => TextureComponent::Zero,
            2 => TextureComponent::Red,
            3 => TextureComponent::Green,
            4 => TextureComponent::Blue,
            5 => TextureComponent::Alpha,
            6 => TextureComponent::OneSI,
            7 => TextureComponent::OneF,
            _ => TextureComponent::Zero,
        }
    }

    /// Unpacks the texture red channel swizzle.
    #[must_use]
    pub const fn unpack_swizzle_r(&self) -> TextureComponent {
        Self::decode_swizzle((self.word0 >> 19) & 7)
    }

    /// Unpacks the texture green channel swizzle.
    #[must_use]
    pub const fn unpack_swizzle_g(&self) -> TextureComponent {
        Self::decode_swizzle((self.word0 >> 22) & 7)
    }

    /// Unpacks the texture blue channel swizzle.
    #[must_use]
    pub const fn unpack_swizzle_b(&self) -> TextureComponent {
        Self::decode_swizzle((self.word0 >> 25) & 7)
    }

    /// Unpacks the texture alpha channel swizzle.
    #[must_use]
    pub const fn unpack_swizzle_a(&self) -> TextureComponent {
        Self::decode_swizzle((self.word0 >> 28) & 7)
    }

    /// Unpacks the 40-bit GPU virtual address.
    #[must_use]
    pub const fn unpack_address(&self) -> u64 {
        self.word1 as u64 | ((self.word2 as u64 & 0xffff) << 32)
    }

    /// Unpacks the texture descriptor type (defines layout).
    #[must_use]
    pub const fn unpack_texture_descriptor_type(&self) -> TextureDescriptorType {
        match (self.word2 >> 21) & 7 {
            0 => TextureDescriptorType::Buffer,
            1 => TextureDescriptorType::LinearColorKey,
            2 => TextureDescriptorType::Linear,
            3 => TextureDescriptorType::BlockLinear,
            4 => TextureDescriptorType::BlockLinearColorKey,
            _ => TextureDescriptorType::BlockLinear,
        }
    }

    /// On Ampere (`Switch 2` / `GA10B`), TIC word 2 bit 24 selects legacy
    /// Tegra X1 GOB sector order (`1`) instead of Ampere's default bit-5/6-swapped
    /// GOB order (`0`).
    #[must_use]
    pub const fn unpack_tegra_x1_gob(&self) -> bool {
        (self.word2 & (1 << 24)) != 0
    }

    /// Unpacks the stride (bytes per line) for linear textures. Always 32-byte aligned.
    #[must_use]
    pub const fn unpack_stride(&self) -> i32 {
        ((self.word3 & 0xffff) << 5) as i32
    }

    /// Unpacks GOB blocks in X (always 1, ignored by GPU).
    #[must_use]
    pub const fn unpack_gob_blocks_in_x(&self) -> i32 {
        1 << (self.word3 & 7)
    }

    /// Unpacks GOB blocks in Y (power of 2, max 32).
    #[must_use]
    pub const fn unpack_gob_blocks_in_y(&self) -> i32 {
        1 << ((self.word3 >> 3) & 7)
    }

    /// Unpacks GOB blocks in Z (power of 2, max 32; must be 1 for non-3D).
    #[must_use]
    pub const fn unpack_gob_blocks_in_z(&self) -> i32 {
        1 << ((self.word3 >> 6) & 7)
    }

    /// Unpacks GOB blocks per tile in X (sparse textures; 1 otherwise).
    #[must_use]
    pub const fn unpack_gob_blocks_in_tile_x(&self) -> i32 {
        1 << ((self.word3 >> 10) & 7)
    }

    /// Unpacks the number of mipmap levels.
    #[must_use]
    pub const fn unpack_levels(&self) -> i32 {
        ((self.word3 >> 28) as i32) + 1
    }

    /// Unpacks the base level texture width.
    #[must_use]
    pub const fn unpack_width(&self) -> i32 {
        ((self.word4 & 0xffff) as i32) + 1
    }

    /// Unpacks the width of a buffer texture.
    #[must_use]
    pub const fn unpack_buffer_texture_width(&self) -> i32 {
        (((self.word4 & 0xffff) | (self.word3 << 16)) as i32) + 1
    }

    /// Unpacks the base level texture height (or array layers for 1D array).
    #[must_use]
    pub const fn unpack_height(&self) -> i32 {
        ((self.word5 & 0xffff) as i32) + 1
    }

    /// Unpacks the depth, array layers, or cubemap faces.
    #[must_use]
    pub const fn unpack_depth(&self) -> i32 {
        (((self.word5 >> 16) & 0x3fff) as i32) + 1
    }

    /// Unpacks the base mipmap level.
    #[must_use]
    pub const fn unpack_base_level(&self) -> i32 {
        (self.word7 & 0xf) as i32
    }

    /// Unpacks the maximum mipmap level (inclusive).
    #[must_use]
    pub const fn unpack_max_level_inclusive(&self) -> i32 {
        ((self.word7 >> 4) & 0xf) as i32
    }

    /// Unpacks the multisampled texture mode without UB on reserved/uninitialized values.
    #[must_use]
    pub const fn unpack_texture_msaa_mode(&self) -> TextureMsaaMode {
        match (self.word7 >> 8) & 0xf {
            0 => TextureMsaaMode::Ms1x1,
            2 => TextureMsaaMode::Ms2x2,
            4 => TextureMsaaMode::Ms4x2,
            5 => TextureMsaaMode::Ms2x1,
            6 => TextureMsaaMode::Ms4x4,
            _ => TextureMsaaMode::Ms1x1,
        }
    }
}

impl ITextureDescriptor for TextureDescriptor {
    fn unpack_format(&self) -> u32 {
        self.word0 & 0x8007_ffff
    }

    fn unpack_texture_target(&self) -> TextureTarget {
        match (self.word4 >> 23) & 0xf {
            0 => TextureTarget::Texture1D,
            1 => TextureTarget::Texture2D,
            2 => TextureTarget::Texture3D,
            3 => TextureTarget::Cubemap,
            4 => TextureTarget::Texture1DArray,
            5 => TextureTarget::Texture2DArray,
            6 => TextureTarget::TextureBuffer,
            7 => TextureTarget::Texture2DRect,
            8 => TextureTarget::CubemapArray,
            _ => TextureTarget::Texture2D,
        }
    }

    fn unpack_srgb(&self) -> bool {
        (self.word4 & (1 << 22)) != 0
    }

    fn unpack_texture_coord_normalized(&self) -> bool {
        (self.word5 & (1 << 31)) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_desc() -> TextureDescriptor {
        TextureDescriptor {
            word0: 0,
            word1: 0,
            word2: 0,
            word3: 0,
            word4: 0,
            word5: 0,
            word6: 0,
            word7: 0,
        }
    }

    #[test]
    fn width_height_depth() {
        let mut d = make_desc();
        // width = word4 & 0xffff + 1
        d.word4 = 63; // width = 64
        d.word5 = 31; // height = 32
        d.word5 |= 15 << 16; // depth = 16
        assert_eq!(d.unpack_width(), 64);
        assert_eq!(d.unpack_height(), 32);
        assert_eq!(d.unpack_depth(), 16);
    }

    #[test]
    fn address_packing() {
        let mut d = make_desc();
        d.word1 = 0xDEAD_BEEF;
        d.word2 = 0x1234;
        assert_eq!(d.unpack_address(), 0x1234_DEAD_BEEF);
    }

    #[test]
    fn srgb_flag() {
        let mut d = make_desc();
        assert!(!d.unpack_srgb());
        d.word4 = 1 << 22;
        assert!(d.unpack_srgb());
    }

    #[test]
    fn gob_blocks() {
        let mut d = make_desc();
        d.word3 = (3 << 3) | 2; // gob_y=8, gob_x=4
        assert_eq!(d.unpack_gob_blocks_in_x(), 4);
        assert_eq!(d.unpack_gob_blocks_in_y(), 8);
    }
}
