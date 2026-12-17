// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The NVDEC-layout VP8 picture-setup struct. Port of C#
//! `Ryujinx.Graphics.Nvdec.Types.Vp8.PictureInfo`.
//!
//! The byte-exact struct the guest writes to the `SetDrvPicSetupOffset` address;
//! [`PictureInfo::convert`] extracts the few fields the VP8 frame-header
//! reconstruction needs into the codec-independent [`Vp8PictureInfo`].

use ryujinx_graphics_video::vp8::Vp8PictureInfo;

/// Size in bytes of the NVDEC VP8 picture-setup struct (`0xBC`).
pub const PICTURE_INFO_SIZE: usize = 0xBC;

/// Byte offsets of the fields parsed from the picture-setup struct.
mod field {
    pub const FRAME_WIDTH: usize = 0x38;
    pub const FRAME_HEIGHT: usize = 0x3A;
    pub const KEY_FRAME: usize = 0x3C;
    pub const VERSION: usize = 0x3D;
    pub const FIRST_PART_SIZE: usize = 0x40;
    pub const VLD_BUFFER_SIZE: usize = 0x48;
}

const fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

const fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// The parsed NVDEC VP8 picture-setup struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PictureInfo {
    frame_width: u16,
    frame_height: u16,
    key_frame: u8,
    version: u8,
    first_part_size: u32,
    vld_buffer_size: u32,
}

impl PictureInfo {
    /// Parses a VP8 picture-setup struct from `buf`. Returns `None` if `buf` is
    /// shorter than [`PICTURE_INFO_SIZE`].
    #[must_use]
    pub const fn parse(buf: &[u8]) -> Option<Self> {
        if buf.len() < PICTURE_INFO_SIZE {
            return None;
        }
        Some(Self {
            frame_width: read_u16(buf, field::FRAME_WIDTH),
            frame_height: read_u16(buf, field::FRAME_HEIGHT),
            key_frame: buf[field::KEY_FRAME],
            version: buf[field::VERSION],
            first_part_size: read_u32(buf, field::FIRST_PART_SIZE),
            vld_buffer_size: read_u32(buf, field::VLD_BUFFER_SIZE),
        })
    }

    /// Frame width in pixels.
    #[must_use]
    pub const fn frame_width(&self) -> u16 {
        self.frame_width
    }

    /// Frame height in pixels.
    #[must_use]
    pub const fn frame_height(&self) -> u16 {
        self.frame_height
    }

    /// The compressed bitstream size in bytes (`VLDBufferSize`).
    #[must_use]
    pub const fn bitstream_size(&self) -> u32 {
        self.vld_buffer_size
    }

    /// Extracts the codec-independent [`Vp8PictureInfo`]. Port of
    /// `PictureInfo.Convert`.
    #[must_use]
    pub fn convert(&self) -> Vp8PictureInfo {
        Vp8PictureInfo {
            key_frame: self.key_frame != 0,
            first_part_size: self.first_part_size,
            version: u32::from(self.version),
            frame_width: self.frame_width,
            frame_height: self.frame_height,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PICTURE_INFO_SIZE, PictureInfo};

    fn write_u16(buf: &mut [u8], off: usize, value: u16) {
        buf[off..off + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn write_u32(buf: &mut [u8], off: usize, value: u32) {
        buf[off..off + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn parse_rejects_short_buffers() {
        assert!(PictureInfo::parse(&[0u8; PICTURE_INFO_SIZE - 1]).is_none());
        assert!(PictureInfo::parse(&[0u8; PICTURE_INFO_SIZE]).is_some());
    }

    #[test]
    fn parses_and_converts_fields() {
        let mut buf = vec![0u8; PICTURE_INFO_SIZE];
        write_u16(&mut buf, 0x38, 64); // FrameWidth
        write_u16(&mut buf, 0x3A, 48); // FrameHeight
        buf[0x3C] = 1; // KeyFrame
        buf[0x3D] = 2; // Version
        write_u32(&mut buf, 0x40, 30); // FirstPartSize
        write_u32(&mut buf, 0x48, 54); // VLDBufferSize

        let info = PictureInfo::parse(&buf).unwrap();
        assert_eq!((info.frame_width(), info.frame_height()), (64, 48));
        assert_eq!(info.bitstream_size(), 54);

        let vp8 = info.convert();
        assert!(vp8.key_frame);
        assert_eq!(vp8.version, 2);
        assert_eq!(vp8.first_part_size, 30);
        assert_eq!((vp8.frame_width, vp8.frame_height), (64, 48));
    }
}
