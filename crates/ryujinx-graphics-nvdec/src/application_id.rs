// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The NVDEC codec selector. Port of C# `Ryujinx.Graphics.Nvdec.ApplicationId`.
//!
//! The guest writes one of these to the NVDEC `SetApplicationId` register; the
//! engine reads it on `Execute` to dispatch to the matching codec decoder.

use ffmpeg_next::codec::Id;

/// The codec an NVDEC decode targets. Port of C# `ApplicationId`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplicationId {
    /// MPEG-1/2.
    Mpeg = 1,
    /// VC-1.
    Vc1 = 2,
    /// H.264 / AVC.
    H264 = 3,
    /// MPEG-4 part 2.
    Mpeg4 = 4,
    /// VP8.
    Vp8 = 5,
    /// H.265 / HEVC.
    Hevc = 7,
    /// VP9.
    Vp9 = 9,
    /// HEVC parser.
    HevcParser = 12,
}

impl ApplicationId {
    /// Maps the register value to an [`ApplicationId`], if recognised.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1 => Some(Self::Mpeg),
            2 => Some(Self::Vc1),
            3 => Some(Self::H264),
            4 => Some(Self::Mpeg4),
            5 => Some(Self::Vp8),
            7 => Some(Self::Hevc),
            9 => Some(Self::Vp9),
            12 => Some(Self::HevcParser),
            _ => None,
        }
    }

    /// The libavcodec decoder id for this codec, if one is available.
    #[must_use]
    pub const fn ffmpeg_codec_id(self) -> Option<Id> {
        match self {
            Self::Mpeg => Some(Id::MPEG2VIDEO),
            Self::Vc1 => Some(Id::VC1),
            Self::H264 => Some(Id::H264),
            Self::Mpeg4 => Some(Id::MPEG4),
            Self::Vp8 => Some(Id::VP8),
            Self::Hevc => Some(Id::HEVC),
            Self::Vp9 => Some(Id::VP9),
            Self::HevcParser => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ApplicationId;
    use ffmpeg_next::codec::Id;

    #[test]
    fn register_values_map_to_codecs() {
        assert_eq!(ApplicationId::from_u32(3), Some(ApplicationId::H264));
        assert_eq!(ApplicationId::from_u32(9), Some(ApplicationId::Vp9));
        assert_eq!(ApplicationId::from_u32(0), None);
        assert_eq!(ApplicationId::H264.ffmpeg_codec_id(), Some(Id::H264));
        assert_eq!(ApplicationId::Vp9.ffmpeg_codec_id(), Some(Id::VP9));
        assert_eq!(ApplicationId::HevcParser.ffmpeg_codec_id(), None);
    }
}
