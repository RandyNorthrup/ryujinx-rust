//! The libavcodec-backed H.264 decoder. Port of C#
//! `Ryujinx.Graphics.Nvdec.FFmpeg.H264.Decoder`.
//!
//! NVDEC delivers header-less H.264 slices, so [`H264Decoder::decode`]
//! reconstructs the SPS/PPS from the [`H264PictureInfo`] (see
//! [`crate::sps_pps`]) and prepends them before handing the slice to libavcodec
//! via the shared [`FfmpegDecoder`]. The inherent [`FfmpegH264Decoder::decode_into`]
//! decodes an already-framed (Annex-B) stream directly.

use crate::application_id::ApplicationId;
use crate::ffmpeg_decoder::{FfmpegDecoder, FfmpegError};
use ryujinx_graphics_video::decoder::Decoder;
use ryujinx_graphics_video::h264::{H264Decoder, H264PictureInfo};
use ryujinx_graphics_video::surface::FrameBuffer;

/// A libavcodec-backed H.264 decoder.
pub struct FfmpegH264Decoder {
    inner: FfmpegDecoder,
}

impl FfmpegH264Decoder {
    /// Opens a libavcodec H.264 decoder.
    ///
    /// # Errors
    ///
    /// Returns [`FfmpegError`] if libavcodec cannot initialise or the H.264
    /// decoder is unavailable.
    pub fn new() -> Result<Self, FfmpegError> {
        let codec_id = ApplicationId::H264
            .ffmpeg_codec_id()
            .ok_or_else(|| FfmpegError::Unavailable("H.264: no codec id".to_owned()))?;
        Ok(Self {
            inner: FfmpegDecoder::new(codec_id, "H.264")?,
        })
    }

    /// Sends an already-framed (Annex-B) `bitstream` to the decoder, then copies
    /// the next available frame into `output`. Returns whether a frame was made.
    pub fn decode_into(&mut self, output: &mut FrameBuffer, bitstream: &[u8]) -> bool {
        self.inner.decode_into(output, bitstream)
    }

    /// Flushes the decoder and copies any remaining buffered frame into `output`.
    pub fn flush(&mut self, output: &mut FrameBuffer) -> bool {
        self.inner.flush(output)
    }
}

impl Decoder for FfmpegH264Decoder {
    fn is_hardware_accelerated(&self) -> bool {
        false
    }
}

impl H264Decoder for FfmpegH264Decoder {
    fn decode(
        &mut self,
        picture_info: &H264PictureInfo,
        output: &mut FrameBuffer,
        bitstream: &[u8],
    ) -> bool {
        // NVDEC slices are header-less: rebuild the SPS/PPS from the picture info
        // and prepend them so libavcodec can decode the slice.
        let mut data = crate::sps_pps::reconstruct(picture_info);
        data.extend_from_slice(bitstream);
        self.inner.decode_into(output, &data)
    }
}
