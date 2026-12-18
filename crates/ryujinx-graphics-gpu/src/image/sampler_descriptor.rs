// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Maxwell sampler descriptor -- 4 x u32 words + 4 border color floats with bitfield accessors.

use ryujinx_graphics_gal::enums::{AddressMode, CompareMode, CompareOp, MagFilter, MinFilter};

use crate::image::{ReductionFilter, SamplerMinFilter, SamplerMipFilter};

/// 5-bit fixed-point to f32 conversion LUT (32 entries).
static F5_TO_F32_LUT: [f32; 32] = [
    0.0,
    0.055_555_556,
    0.1,
    0.136_363_64,
    0.166_666_67,
    0.192_307_7,
    0.214_285_72,
    0.233_333_33,
    0.25,
    0.277_777_8,
    0.3,
    0.318_181_8,
    0.333_333_34,
    0.346_153_86,
    0.357_142_87,
    0.366_666_67,
    0.375,
    0.388_888_9,
    0.4,
    0.409_090_9,
    0.416_666_66,
    0.423_076_93,
    0.428_571_43,
    0.433_333_34,
    0.4375,
    0.444_444_45,
    0.45,
    0.454_545_47,
    0.458_333_34,
    0.461_538_46,
    0.464_285_7,
    0.466_666_67,
];

/// Max anisotropy LUT (8 entries, indexed by 3-bit field).
static MAX_ANISOTROPY_LUT: [f32; 8] = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0];

/// 8-bit fractional to f32 conversion factor.
const FRAC8_TO_F32: f32 = 1.0 / 256.0;

/// Maxwell sampler descriptor as stored in the GPU sampler pool.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct SamplerDescriptor {
    /// Word 0: address modes, compare mode/op, sRGB, max anisotropy.
    pub word0: u32,
    /// Word 1: mag/min filter, seamless cubemap, reduction, LOD bias/snap.
    pub word1: u32,
    /// Word 2: min/max LOD.
    pub word2: u32,
    /// Word 3.
    pub word3: u32,
    /// Border color red component.
    pub border_color_r: f32,
    /// Border color green component.
    pub border_color_g: f32,
    /// Border color blue component.
    pub border_color_b: f32,
    /// Border color alpha component.
    pub border_color_a: f32,
}

impl SamplerDescriptor {
    const fn address_mode_from_bits(bits: u32) -> AddressMode {
        match bits & 7 {
            0 => AddressMode::Repeat,
            1 => AddressMode::MirroredRepeat,
            2 => AddressMode::ClampToEdge,
            3 => AddressMode::ClampToBorder,
            4 => AddressMode::Clamp,
            5 => AddressMode::MirrorClampToEdge,
            6 => AddressMode::MirrorClampToBorder,
            _ => AddressMode::MirrorClamp,
        }
    }

    /// Unpacks texture wrap mode along the U axis.
    #[must_use]
    pub const fn unpack_address_u(&self) -> AddressMode {
        Self::address_mode_from_bits(self.word0)
    }

    /// Unpacks texture wrap mode along the V axis.
    #[must_use]
    pub const fn unpack_address_v(&self) -> AddressMode {
        Self::address_mode_from_bits(self.word0 >> 3)
    }

    /// Unpacks texture wrap mode along the P axis.
    #[must_use]
    pub const fn unpack_address_p(&self) -> AddressMode {
        Self::address_mode_from_bits(self.word0 >> 6)
    }

    /// Unpacks depth comparison mode (relevant for shadow samplers).
    #[must_use]
    pub const fn unpack_compare_mode(&self) -> CompareMode {
        if ((self.word0 >> 9) & 1) != 0 {
            CompareMode::CompareRToTexture
        } else {
            CompareMode::None
        }
    }

    /// Unpacks depth comparison operation. Values 1..=8 map to `CompareOp`.
    #[must_use]
    pub const fn unpack_compare_op(&self) -> CompareOp {
        match (self.word0 >> 10) & 7 {
            0 => CompareOp::Never,
            1 => CompareOp::Less,
            2 => CompareOp::Equal,
            3 => CompareOp::LessOrEqual,
            4 => CompareOp::Greater,
            5 => CompareOp::NotEqual,
            6 => CompareOp::GreaterOrEqual,
            _ => CompareOp::Always,
        }
    }

    /// Returns `true` if sRGB conversion is enabled.
    #[must_use]
    pub const fn unpack_srgb(&self) -> bool {
        (self.word0 & (1 << 13)) != 0
    }

    /// Unpacks and converts the max anisotropy value via LUT.
    #[must_use]
    pub fn unpack_max_anisotropy(&self) -> f32 {
        MAX_ANISOTROPY_LUT[((self.word0 >> 20) & 7) as usize]
    }

    /// Unpacks the magnification filter (safe against invalid 0/3 encodings).
    #[must_use]
    pub const fn unpack_mag_filter(&self) -> MagFilter {
        match self.word1 & 3 {
            2 => MagFilter::Linear,
            _ => MagFilter::Nearest,
        }
    }

    /// Unpacks the combined minification + mipmap filter (safe against invalid 0/3 encodings).
    #[must_use]
    pub const fn unpack_min_filter(&self) -> MinFilter {
        let min_filter = match (self.word1 >> 4) & 3 {
            2 => SamplerMinFilter::Linear,
            _ => SamplerMinFilter::Nearest,
        };
        let mip_filter = match (self.word1 >> 6) & 3 {
            2 => SamplerMipFilter::Nearest,
            3 => SamplerMipFilter::Linear,
            _ => SamplerMipFilter::None,
        };
        Self::convert_filter(min_filter, mip_filter)
    }

    /// Converts separate min/mip filter enums into a single host-API-compatible `MinFilter`.
    #[must_use]
    const fn convert_filter(
        min_filter: SamplerMinFilter,
        mip_filter: SamplerMipFilter,
    ) -> MinFilter {
        match mip_filter {
            SamplerMipFilter::None => match min_filter {
                SamplerMinFilter::Nearest => MinFilter::Nearest,
                SamplerMinFilter::Linear => MinFilter::Linear,
            },
            SamplerMipFilter::Nearest => match min_filter {
                SamplerMinFilter::Nearest => MinFilter::NearestMipmapNearest,
                SamplerMinFilter::Linear => MinFilter::LinearMipmapNearest,
            },
            SamplerMipFilter::Linear => match min_filter {
                SamplerMinFilter::Nearest => MinFilter::NearestMipmapLinear,
                SamplerMinFilter::Linear => MinFilter::LinearMipmapLinear,
            },
        }
    }

    /// Returns `true` if seamless cubemap filtering is enabled.
    #[must_use]
    pub const fn unpack_seamless_cubemap(&self) -> bool {
        (self.word1 & (1 << 9)) != 0
    }

    /// Unpacks the reduction filter (safe against reserved encoding `3`).
    #[must_use]
    pub const fn unpack_reduction_filter(&self) -> ReductionFilter {
        match (self.word1 >> 10) & 3 {
            1 => ReductionFilter::Minimum,
            2 => ReductionFilter::Maximum,
            _ => ReductionFilter::Average,
        }
    }

    /// Unpacks the level-of-detail bias (signed 13-bit fixed-point).
    #[must_use]
    pub fn unpack_mip_lod_bias(&self) -> f32 {
        let mut fixed_value = (self.word1 >> 12) as i32 & 0x1fff;
        // Sign-extend from 13 bits.
        fixed_value = (fixed_value << 19) >> 19;
        fixed_value as f32 * FRAC8_TO_F32
    }

    /// Unpacks the LOD snap value via LUT.
    #[must_use]
    pub fn unpack_lod_snap(&self) -> f32 {
        F5_TO_F32_LUT[((self.word1 >> 26) & 0x1f) as usize]
    }

    /// Unpacks the minimum LOD value.
    #[must_use]
    pub fn unpack_min_lod(&self) -> f32 {
        (self.word2 & 0xfff) as f32 * FRAC8_TO_F32
    }

    /// Unpacks the maximum LOD value.
    #[must_use]
    pub fn unpack_max_lod(&self) -> f32 {
        ((self.word2 >> 12) & 0xfff) as f32 * FRAC8_TO_F32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_desc() -> SamplerDescriptor {
        SamplerDescriptor {
            word0: 0,
            word1: 0,
            word2: 0,
            word3: 0,
            border_color_r: 0.0,
            border_color_g: 0.0,
            border_color_b: 0.0,
            border_color_a: 0.0,
        }
    }

    #[test]
    fn address_modes() {
        let mut d = make_desc();
        d.word0 = 3 | (4 << 3) | (5 << 6);
        assert_eq!(d.unpack_address_u(), AddressMode::ClampToBorder);
        assert_eq!(d.unpack_address_v(), AddressMode::Clamp);
        assert_eq!(d.unpack_address_p(), AddressMode::MirrorClampToEdge);
    }

    #[test]
    fn compare_op() {
        let mut d = make_desc();
        // Field value 4 + 1 = 5 = CompareOp::Greater
        d.word0 = 4 << 10;
        assert_eq!(d.unpack_compare_op(), CompareOp::Greater);
    }

    #[test]
    fn convert_filter_combinations() {
        assert_eq!(
            SamplerDescriptor::convert_filter(SamplerMinFilter::Nearest, SamplerMipFilter::None),
            MinFilter::Nearest
        );
        assert_eq!(
            SamplerDescriptor::convert_filter(SamplerMinFilter::Linear, SamplerMipFilter::Linear),
            MinFilter::LinearMipmapLinear
        );
        assert_eq!(
            SamplerDescriptor::convert_filter(SamplerMinFilter::Nearest, SamplerMipFilter::Linear),
            MinFilter::NearestMipmapLinear
        );
    }

    #[test]
    fn mip_lod_bias_negative() {
        let mut d = make_desc();
        // -256 in 13-bit signed: 0x1F00
        d.word1 = 0x1F00 << 12;
        let bias = d.unpack_mip_lod_bias();
        assert!((bias - (-1.0)).abs() < 0.01);
    }

    #[test]
    fn max_anisotropy() {
        let mut d = make_desc();
        d.word0 = 3 << 20; // index 3 = 6.0
        assert!((d.unpack_max_anisotropy() - 6.0).abs() < f32::EPSILON);
    }
}
