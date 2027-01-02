// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The libavcodec-backed VP8 decoder. Port of C#
//! `Ryujinx.Graphics.Nvdec.FFmpeg.Vp8.Decoder`.
//!
//! NVDEC delivers VP8 frames without their uncompressed frame header (3 bytes
//! for an inter frame, 10 for a key frame). [`Vp8Decoder::decode`] reconstructs
//! that header from the [`Vp8PictureInfo`] and prepends it to the compressed
//! data before handing the frame to libavcodec via the shared [`FfmpegDecoder`].

use crate::application_id::ApplicationId;
use crate::ffmpeg_decoder::{FfmpegDecoder, FfmpegError};
use ryujinx_graphics_video::decoder::Decoder;
use ryujinx_graphics_video::surface::FrameBuffer;
use ryujinx_graphics_video::vp8::{Vp8Decoder, Vp8PictureInfo};

/// Size of a key frame's uncompressed header.
const KEY_FRAME_HEADER_SIZE: usize = 10;
/// Size of an inter frame's uncompressed header.
const INTER_FRAME_HEADER_SIZE: usize = 3;

/// A libavcodec-backed VP8 decoder.
pub struct FfmpegVp8Decoder {
    inner: FfmpegDecoder,
    last_width: u16,
    last_height: u16,
}

impl FfmpegVp8Decoder {
    /// Opens a libavcodec VP8 decoder.
    ///
    /// # Errors
    ///
    /// Returns [`FfmpegError`] if libavcodec cannot initialise or the VP8 decoder
    /// is unavailable.
    pub fn new() -> Result<Self, FfmpegError> {
        let codec_id = ApplicationId::Vp8
            .ffmpeg_codec_id()
            .ok_or_else(|| FfmpegError::Unavailable("VP8: no codec id".to_owned()))?;
        Ok(Self {
            inner: FfmpegDecoder::new(codec_id, "VP8")?,
            last_width: 0,
            last_height: 0,
        })
    }

    /// Flushes the decoder and copies any remaining buffered frame into `output`.
    pub fn flush(&mut self, output: &mut FrameBuffer) -> bool {
        self.inner.flush(output)
    }
}

impl Decoder for FfmpegVp8Decoder {
    fn is_hardware_accelerated(&self) -> bool {
        false
    }
}

impl Vp8Decoder for FfmpegVp8Decoder {
    fn decode(
        &mut self,
        picture_info: &Vp8PictureInfo,
        output: &mut FrameBuffer,
        bitstream: &[u8],
    ) -> bool {
        if picture_info.key_frame
            && (picture_info.frame_width != self.last_width
                || picture_info.frame_height != self.last_height)
        {
            if self.last_width != 0 || self.last_height != 0 {
                self.inner.reset();
            }
            self.last_width = picture_info.frame_width;
            self.last_height = picture_info.frame_height;
        }
        let mut header = [0u8; KEY_FRAME_HEADER_SIZE];
        let header = reconstruct_frame_header(picture_info, &mut header);
        self.inner.decode_into(output, &[header, bitstream])
    }
}

/// Reconstructs the VP8 uncompressed frame header (3 bytes for an inter frame,
/// 10 for a key frame) from `info` in `frame`, returning the bytes it takes up.
/// Port of the header-building code in C# `Vp8.Decoder.Decode`.
fn reconstruct_frame_header<'a>(
    info: &Vp8PictureInfo,
    frame: &'a mut [u8; KEY_FRAME_HEADER_SIZE],
) -> &'a [u8] {
    let first_part_size_shifted = info.first_part_size << 5;

    // frame_tag: key_frame(1) | version(3) | show_frame(1) | first_part_size(19),
    // little-endian across the first 3 bytes.
    let byte0 = u32::from(!info.key_frame)
        | ((info.version & 7) << 1)
        | (1 << 4)
        | (first_part_size_shifted & 0xff);
    frame[0] = u8::try_from(byte0).expect("frame tag byte 0 fits u8");
    frame[1] = u8::try_from((first_part_size_shifted >> 8) & 0xff).expect("byte fits u8");
    frame[2] = u8::try_from((first_part_size_shifted >> 16) & 0xff).expect("byte fits u8");

    if info.key_frame {
        frame[3] = 0x9d; // key-frame start code
        frame[4] = 0x01;
        frame[5] = 0x2a;
        frame[6] = u8::try_from(info.frame_width & 0xff).expect("byte fits u8");
        frame[7] = u8::try_from((info.frame_width >> 8) & 0x3f).expect("6-bit field fits u8");
        frame[8] = u8::try_from(info.frame_height & 0xff).expect("byte fits u8");
        frame[9] = u8::try_from((info.frame_height >> 8) & 0x3f).expect("6-bit field fits u8");
        frame
    } else {
        &frame[..INTER_FRAME_HEADER_SIZE]
    }
}

#[cfg(test)]
mod tests {
    use super::reconstruct_frame_header;
    use ryujinx_graphics_video::vp8::Vp8PictureInfo;

    #[test]
    fn reconstructs_the_real_keyframe_header() {
        // The 64x64 red VP8 keyframe header that libvpx produced (and that NVDEC
        // strips): d0 03 00 9d 01 2a 40 00 40 00, for first_part_size = 30.
        let info = Vp8PictureInfo {
            key_frame: true,
            first_part_size: 30,
            version: 0,
            frame_width: 64,
            frame_height: 64,
        };
        assert_eq!(
            reconstruct_frame_header(&info, &mut [0; 10]),
            [0xd0, 0x03, 0x00, 0x9d, 0x01, 0x2a, 0x40, 0x00, 0x40, 0x00]
        );
    }

    #[test]
    fn inter_frame_header_is_three_bytes() {
        let info = Vp8PictureInfo {
            key_frame: false,
            first_part_size: 1,
            ..Vp8PictureInfo::default()
        };
        let mut header = [0; 10];
        let header = reconstruct_frame_header(&info, &mut header);
        assert_eq!(header.len(), 3);
        assert_eq!(header[0] & 1, 1, "inter frame sets bit 0");
    }
}
