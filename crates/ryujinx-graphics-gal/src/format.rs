// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture and vertex buffer format definitions.
//!
//! Corresponds to C# `Ryujinx.Graphics.GAL.Format` with 148 variants covering
//! R/RG/RGB/RGBA, depth/stencil, packed, BC, ETC2, and ASTC formats.

/// GPU texture/vertex format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(missing_docs)]
pub enum Format {
    R8Unorm = 0,
    R8Snorm = 1,
    R8Uint = 2,
    R8Sint = 3,
    R16Float = 4,
    R16Unorm = 5,
    R16Snorm = 6,
    R16Uint = 7,
    R16Sint = 8,
    R32Float = 9,
    R32Uint = 10,
    R32Sint = 11,
    R8G8Unorm = 12,
    R8G8Snorm = 13,
    R8G8Uint = 14,
    R8G8Sint = 15,
    R16G16Float = 16,
    R16G16Unorm = 17,
    R16G16Snorm = 18,
    R16G16Uint = 19,
    R16G16Sint = 20,
    R32G32Float = 21,
    R32G32Uint = 22,
    R32G32Sint = 23,
    R8G8B8Unorm = 24,
    R8G8B8Snorm = 25,
    R8G8B8Uint = 26,
    R8G8B8Sint = 27,
    R16G16B16Float = 28,
    R16G16B16Unorm = 29,
    R16G16B16Snorm = 30,
    R16G16B16Uint = 31,
    R16G16B16Sint = 32,
    R32G32B32Float = 33,
    R32G32B32Uint = 34,
    R32G32B32Sint = 35,
    R8G8B8A8Unorm = 36,
    R8G8B8A8Snorm = 37,
    R8G8B8A8Uint = 38,
    R8G8B8A8Sint = 39,
    R16G16B16A16Float = 40,
    R16G16B16A16Unorm = 41,
    R16G16B16A16Snorm = 42,
    R16G16B16A16Uint = 43,
    R16G16B16A16Sint = 44,
    R32G32B32A32Float = 45,
    R32G32B32A32Uint = 46,
    R32G32B32A32Sint = 47,
    S8Uint = 48,
    D16Unorm = 49,
    S8UintD24Unorm = 50,
    D32Float = 51,
    D24UnormS8Uint = 52,
    D32FloatS8Uint = 53,
    R8G8B8A8Srgb = 54,
    R4G4Unorm = 55,
    R4G4B4A4Unorm = 56,
    R5G5B5X1Unorm = 57,
    R5G5B5A1Unorm = 58,
    R5G6B5Unorm = 59,
    R10G10B10A2Unorm = 60,
    R10G10B10A2Uint = 61,
    R11G11B10Float = 62,
    R9G9B9E5Float = 63,
    Bc1RgbaUnorm = 64,
    Bc2Unorm = 65,
    Bc3Unorm = 66,
    Bc1RgbaSrgb = 67,
    Bc2Srgb = 68,
    Bc3Srgb = 69,
    Bc4Unorm = 70,
    Bc4Snorm = 71,
    Bc5Unorm = 72,
    Bc5Snorm = 73,
    Bc7Unorm = 74,
    Bc7Srgb = 75,
    Bc6HSfloat = 76,
    Bc6HUfloat = 77,
    Etc2RgbUnorm = 78,
    Etc2RgbaUnorm = 79,
    Etc2RgbPtaUnorm = 80,
    Etc2RgbSrgb = 81,
    Etc2RgbaSrgb = 82,
    Etc2RgbPtaSrgb = 83,
    R8Uscaled = 84,
    R8Sscaled = 85,
    R16Uscaled = 86,
    R16Sscaled = 87,
    R32Uscaled = 88,
    R32Sscaled = 89,
    R8G8Uscaled = 90,
    R8G8Sscaled = 91,
    R16G16Uscaled = 92,
    R16G16Sscaled = 93,
    R32G32Uscaled = 94,
    R32G32Sscaled = 95,
    R8G8B8Uscaled = 96,
    R8G8B8Sscaled = 97,
    R16G16B16Uscaled = 98,
    R16G16B16Sscaled = 99,
    R32G32B32Uscaled = 100,
    R32G32B32Sscaled = 101,
    R8G8B8A8Uscaled = 102,
    R8G8B8A8Sscaled = 103,
    R16G16B16A16Uscaled = 104,
    R16G16B16A16Sscaled = 105,
    R32G32B32A32Uscaled = 106,
    R32G32B32A32Sscaled = 107,
    R10G10B10A2Snorm = 108,
    R10G10B10A2Sint = 109,
    R10G10B10A2Uscaled = 110,
    R10G10B10A2Sscaled = 111,
    Astc4x4Unorm = 112,
    Astc5x4Unorm = 113,
    Astc5x5Unorm = 114,
    Astc6x5Unorm = 115,
    Astc6x6Unorm = 116,
    Astc8x5Unorm = 117,
    Astc8x6Unorm = 118,
    Astc8x8Unorm = 119,
    Astc10x5Unorm = 120,
    Astc10x6Unorm = 121,
    Astc10x8Unorm = 122,
    Astc10x10Unorm = 123,
    Astc12x10Unorm = 124,
    Astc12x12Unorm = 125,
    Astc4x4Srgb = 126,
    Astc5x4Srgb = 127,
    Astc5x5Srgb = 128,
    Astc6x5Srgb = 129,
    Astc6x6Srgb = 130,
    Astc8x5Srgb = 131,
    Astc8x6Srgb = 132,
    Astc8x8Srgb = 133,
    Astc10x5Srgb = 134,
    Astc10x6Srgb = 135,
    Astc10x8Srgb = 136,
    Astc10x10Srgb = 137,
    Astc12x10Srgb = 138,
    Astc12x12Srgb = 139,
    B5G6R5Unorm = 140,
    B5G5R5A1Unorm = 141,
    A1B5G5R5Unorm = 142,
    B8G8R8A8Unorm = 143,
    B8G8R8A8Srgb = 144,
    B10G10R10A2Unorm = 145,
    X8UintD24Unorm = 146,
    A8B8G8R8Uint = 147,
}

/// Maximum scalar size usable for buffer formats.
pub const MAX_BUFFER_FORMAT_SCALAR_SIZE: i32 = 4;

impl Format {
    /// Byte size per scalar component (or packed unit).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub const fn scalar_size(self) -> i32 {
        match self {
            // 1-byte components
            Self::R8Unorm
            | Self::R8Snorm
            | Self::R8Uint
            | Self::R8Sint
            | Self::R8Uscaled
            | Self::R8Sscaled
            | Self::R8G8Unorm
            | Self::R8G8Snorm
            | Self::R8G8Uint
            | Self::R8G8Sint
            | Self::R8G8Uscaled
            | Self::R8G8Sscaled
            | Self::R8G8B8Unorm
            | Self::R8G8B8Snorm
            | Self::R8G8B8Uint
            | Self::R8G8B8Sint
            | Self::R8G8B8Uscaled
            | Self::R8G8B8Sscaled
            | Self::R8G8B8A8Unorm
            | Self::R8G8B8A8Snorm
            | Self::R8G8B8A8Uint
            | Self::R8G8B8A8Sint
            | Self::R8G8B8A8Srgb
            | Self::R8G8B8A8Uscaled
            | Self::R8G8B8A8Sscaled
            | Self::R4G4Unorm
            | Self::B8G8R8A8Unorm
            | Self::B8G8R8A8Srgb
            | Self::S8Uint
            | Self::A8B8G8R8Uint => 1,

            // 2-byte components / packed
            Self::R16Float
            | Self::R16Unorm
            | Self::R16Snorm
            | Self::R16Uint
            | Self::R16Sint
            | Self::R16Uscaled
            | Self::R16Sscaled
            | Self::R16G16Float
            | Self::R16G16Unorm
            | Self::R16G16Snorm
            | Self::R16G16Uint
            | Self::R16G16Sint
            | Self::R16G16Uscaled
            | Self::R16G16Sscaled
            | Self::R16G16B16Float
            | Self::R16G16B16Unorm
            | Self::R16G16B16Snorm
            | Self::R16G16B16Uint
            | Self::R16G16B16Sint
            | Self::R16G16B16Uscaled
            | Self::R16G16B16Sscaled
            | Self::R16G16B16A16Float
            | Self::R16G16B16A16Unorm
            | Self::R16G16B16A16Snorm
            | Self::R16G16B16A16Uint
            | Self::R16G16B16A16Sint
            | Self::R16G16B16A16Uscaled
            | Self::R16G16B16A16Sscaled
            | Self::R4G4B4A4Unorm
            | Self::R5G5B5X1Unorm
            | Self::R5G5B5A1Unorm
            | Self::R5G6B5Unorm
            | Self::B5G6R5Unorm
            | Self::B5G5R5A1Unorm
            | Self::A1B5G5R5Unorm
            | Self::D16Unorm => 2,

            // 4-byte components / packed
            Self::R32Float
            | Self::R32Uint
            | Self::R32Sint
            | Self::R32Uscaled
            | Self::R32Sscaled
            | Self::R32G32Float
            | Self::R32G32Uint
            | Self::R32G32Sint
            | Self::R32G32Uscaled
            | Self::R32G32Sscaled
            | Self::R32G32B32Float
            | Self::R32G32B32Uint
            | Self::R32G32B32Sint
            | Self::R32G32B32Uscaled
            | Self::R32G32B32Sscaled
            | Self::R32G32B32A32Float
            | Self::R32G32B32A32Uint
            | Self::R32G32B32A32Sint
            | Self::R32G32B32A32Uscaled
            | Self::R32G32B32A32Sscaled
            | Self::R10G10B10A2Unorm
            | Self::R10G10B10A2Uint
            | Self::R10G10B10A2Snorm
            | Self::R10G10B10A2Sint
            | Self::R10G10B10A2Uscaled
            | Self::R10G10B10A2Sscaled
            | Self::R11G11B10Float
            | Self::R9G9B9E5Float
            | Self::B10G10R10A2Unorm
            | Self::S8UintD24Unorm
            | Self::X8UintD24Unorm
            | Self::D32Float
            | Self::D24UnormS8Uint => 4,

            // 8-byte block
            Self::D32FloatS8Uint
            | Self::Bc1RgbaUnorm
            | Self::Bc1RgbaSrgb
            | Self::Bc4Unorm
            | Self::Bc4Snorm
            | Self::Etc2RgbUnorm
            | Self::Etc2RgbPtaUnorm
            | Self::Etc2RgbSrgb
            | Self::Etc2RgbPtaSrgb => 8,

            // 16-byte block
            Self::Bc2Unorm
            | Self::Bc2Srgb
            | Self::Bc3Unorm
            | Self::Bc3Srgb
            | Self::Bc5Unorm
            | Self::Bc5Snorm
            | Self::Bc7Unorm
            | Self::Bc7Srgb
            | Self::Bc6HSfloat
            | Self::Bc6HUfloat
            | Self::Etc2RgbaUnorm
            | Self::Etc2RgbaSrgb
            | Self::Astc4x4Unorm
            | Self::Astc5x4Unorm
            | Self::Astc5x5Unorm
            | Self::Astc6x5Unorm
            | Self::Astc6x6Unorm
            | Self::Astc8x5Unorm
            | Self::Astc8x6Unorm
            | Self::Astc8x8Unorm
            | Self::Astc10x5Unorm
            | Self::Astc10x6Unorm
            | Self::Astc10x8Unorm
            | Self::Astc10x10Unorm
            | Self::Astc12x10Unorm
            | Self::Astc12x12Unorm
            | Self::Astc4x4Srgb
            | Self::Astc5x4Srgb
            | Self::Astc5x5Srgb
            | Self::Astc6x5Srgb
            | Self::Astc6x6Srgb
            | Self::Astc8x5Srgb
            | Self::Astc8x6Srgb
            | Self::Astc8x8Srgb
            | Self::Astc10x5Srgb
            | Self::Astc10x6Srgb
            | Self::Astc10x8Srgb
            | Self::Astc10x10Srgb
            | Self::Astc12x10Srgb
            | Self::Astc12x12Srgb => 16,
        }
    }

    /// Returns `true` if the format has a depth component.
    #[must_use]
    pub const fn has_depth(self) -> bool {
        matches!(
            self,
            Self::D16Unorm
                | Self::D24UnormS8Uint
                | Self::S8UintD24Unorm
                | Self::X8UintD24Unorm
                | Self::D32Float
                | Self::D32FloatS8Uint
        )
    }

    /// Returns `true` if the format has a stencil component.
    #[must_use]
    pub const fn has_stencil(self) -> bool {
        matches!(
            self,
            Self::D24UnormS8Uint | Self::S8UintD24Unorm | Self::D32FloatS8Uint | Self::S8Uint
        )
    }

    /// Returns `true` if the format is a depth or stencil format.
    #[must_use]
    pub const fn is_depth_or_stencil(self) -> bool {
        self.has_depth() || self.has_stencil()
    }

    /// Returns `true` if the format is an ETC2 compressed format.
    #[must_use]
    pub const fn is_etc2(self) -> bool {
        matches!(
            self,
            Self::Etc2RgbUnorm
                | Self::Etc2RgbaUnorm
                | Self::Etc2RgbPtaUnorm
                | Self::Etc2RgbSrgb
                | Self::Etc2RgbaSrgb
                | Self::Etc2RgbPtaSrgb
        )
    }

    /// Returns `true` for BGR-ordered formats.
    #[must_use]
    pub const fn is_bgr(self) -> bool {
        matches!(
            self,
            Self::B5G6R5Unorm
                | Self::B5G5R5A1Unorm
                | Self::B8G8R8A8Unorm
                | Self::B8G8R8A8Srgb
                | Self::B10G10R10A2Unorm
        )
    }

    /// Returns `true` for ASTC Unorm variants.
    #[must_use]
    pub const fn is_astc_unorm(self) -> bool {
        matches!(
            self,
            Self::Astc4x4Unorm
                | Self::Astc5x4Unorm
                | Self::Astc5x5Unorm
                | Self::Astc6x5Unorm
                | Self::Astc6x6Unorm
                | Self::Astc8x5Unorm
                | Self::Astc8x6Unorm
                | Self::Astc8x8Unorm
                | Self::Astc10x5Unorm
                | Self::Astc10x6Unorm
                | Self::Astc10x8Unorm
                | Self::Astc10x10Unorm
                | Self::Astc12x10Unorm
                | Self::Astc12x12Unorm
        )
    }

    /// Returns `true` for ASTC Srgb variants.
    #[must_use]
    pub const fn is_astc_srgb(self) -> bool {
        matches!(
            self,
            Self::Astc4x4Srgb
                | Self::Astc5x4Srgb
                | Self::Astc5x5Srgb
                | Self::Astc6x5Srgb
                | Self::Astc6x6Srgb
                | Self::Astc8x5Srgb
                | Self::Astc8x6Srgb
                | Self::Astc8x8Srgb
                | Self::Astc10x5Srgb
                | Self::Astc10x6Srgb
                | Self::Astc10x8Srgb
                | Self::Astc10x10Srgb
                | Self::Astc12x10Srgb
                | Self::Astc12x12Srgb
        )
    }

    /// Returns `true` for any ASTC format (Unorm or Srgb).
    #[must_use]
    pub const fn is_astc(self) -> bool {
        self.is_astc_unorm() || self.is_astc_srgb()
    }

    /// Returns `true` for unsigned integer formats.
    #[must_use]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(
            self,
            Self::R8Uint
                | Self::R16Uint
                | Self::R32Uint
                | Self::R8G8Uint
                | Self::R16G16Uint
                | Self::R32G32Uint
                | Self::R8G8B8Uint
                | Self::R16G16B16Uint
                | Self::R32G32B32Uint
                | Self::R8G8B8A8Uint
                | Self::R16G16B16A16Uint
                | Self::R32G32B32A32Uint
                | Self::R10G10B10A2Uint
                | Self::A8B8G8R8Uint
        )
    }

    /// Returns `true` for signed integer formats.
    #[must_use]
    pub const fn is_signed_int(self) -> bool {
        matches!(
            self,
            Self::R8Sint
                | Self::R16Sint
                | Self::R32Sint
                | Self::R8G8Sint
                | Self::R16G16Sint
                | Self::R32G32Sint
                | Self::R8G8B8Sint
                | Self::R16G16B16Sint
                | Self::R32G32B32Sint
                | Self::R8G8B8A8Sint
                | Self::R16G16B16A16Sint
                | Self::R32G32B32A32Sint
                | Self::R10G10B10A2Sint
        )
    }

    /// Returns `true` for any integer (unsigned or signed) format.
    #[must_use]
    pub const fn is_int(self) -> bool {
        self.is_unsigned_int() || self.is_signed_int()
    }

    /// Returns `true` for 16-bit packed formats.
    #[must_use]
    pub const fn is_16_bit_packed(self) -> bool {
        matches!(
            self,
            Self::B5G6R5Unorm
                | Self::B5G5R5A1Unorm
                | Self::R5G5B5X1Unorm
                | Self::R5G5B5A1Unorm
                | Self::R5G6B5Unorm
                | Self::R4G4B4A4Unorm
        )
    }

    /// Returns `true` if `other` is this format, or only differs from it in the
    /// sRGB encoding of the color channels.
    #[must_use]
    pub const fn is_same_or_srgb_twin(self, other: Self) -> bool {
        self as u32 == other as u32
            || matches!(
                (self, other),
                (Self::R8G8B8A8Unorm, Self::R8G8B8A8Srgb)
                    | (Self::R8G8B8A8Srgb, Self::R8G8B8A8Unorm)
                    | (Self::B8G8R8A8Unorm, Self::B8G8R8A8Srgb)
                    | (Self::B8G8R8A8Srgb, Self::B8G8R8A8Unorm)
            )
    }

    /// Returns `true` for formats compatible with image load/store.
    #[must_use]
    pub const fn is_image_compatible(self) -> bool {
        matches!(
            self,
            Self::R8Unorm
                | Self::R8Snorm
                | Self::R8Uint
                | Self::R8Sint
                | Self::R16Float
                | Self::R16Unorm
                | Self::R16Snorm
                | Self::R16Uint
                | Self::R16Sint
                | Self::R32Float
                | Self::R32Uint
                | Self::R32Sint
                | Self::R8G8Unorm
                | Self::R8G8Snorm
                | Self::R8G8Uint
                | Self::R8G8Sint
                | Self::R16G16Float
                | Self::R16G16Unorm
                | Self::R16G16Snorm
                | Self::R16G16Uint
                | Self::R16G16Sint
                | Self::R32G32Float
                | Self::R32G32Uint
                | Self::R32G32Sint
                | Self::R8G8B8A8Unorm
                | Self::R8G8B8A8Snorm
                | Self::R8G8B8A8Uint
                | Self::R8G8B8A8Sint
                | Self::R16G16B16A16Float
                | Self::R16G16B16A16Unorm
                | Self::R16G16B16A16Snorm
                | Self::R16G16B16A16Uint
                | Self::R16G16B16A16Sint
                | Self::R32G32B32A32Float
                | Self::R32G32B32A32Uint
                | Self::R32G32B32A32Sint
                | Self::R10G10B10A2Unorm
                | Self::R10G10B10A2Uint
                | Self::R11G11B10Float
                | Self::B8G8R8A8Unorm
        )
    }
}

#[cfg(test)]
mod tests {
    use super::Format;

    #[test]
    fn only_the_srgb_encoding_makes_a_twin() {
        for (unorm, srgb) in [
            (Format::R8G8B8A8Unorm, Format::R8G8B8A8Srgb),
            (Format::B8G8R8A8Unorm, Format::B8G8R8A8Srgb),
        ] {
            assert!(unorm.is_same_or_srgb_twin(unorm));
            assert!(unorm.is_same_or_srgb_twin(srgb));
            assert!(srgb.is_same_or_srgb_twin(unorm));
            assert!(!unorm.is_same_or_srgb_twin(Format::R32Uint));
            assert!(!srgb.is_same_or_srgb_twin(Format::R8G8B8A8Uint));
        }
        assert!(Format::R16G16B16A16Float.is_same_or_srgb_twin(Format::R16G16B16A16Float));
        assert!(!Format::R8G8B8A8Unorm.is_same_or_srgb_twin(Format::B8G8R8A8Srgb));
        assert!(!Format::R16G16Float.is_same_or_srgb_twin(Format::R32Float));
    }
}
