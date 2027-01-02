// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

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
    old_width: usize,
    old_height: usize,
    /// The SPS and PPS rebuilt for the current picture.
    headers: Vec<u8>,
    /// Dimension changes for which no new decoder could be opened.
    recreate_failures: u64,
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
            old_width: 0,
            old_height: 0,
            headers: Vec::new(),
            recreate_failures: 0,
        })
    }

    /// Sends an already-framed (Annex-B) `bitstream` to the decoder, then copies
    /// the next available frame into `output`. Returns whether a frame was made.
    pub fn decode_into(&mut self, output: &mut FrameBuffer, bitstream: &[u8]) -> bool {
        self.inner.decode_into(output, &[bitstream])
    }

    /// Flushes the decoder and copies any remaining buffered frame into `output`.
    pub fn flush(&mut self, output: &mut FrameBuffer) -> bool {
        self.inner.flush(output)
    }

    /// Replaces the libavcodec context with the one `open` returns, or failing
    /// that empties the current one.
    fn recreate(&mut self, open: impl FnOnce() -> Result<FfmpegDecoder, FfmpegError>) {
        match open() {
            Ok(fresh) => self.inner = fresh,
            Err(error) => {
                self.recreate_failures += 1;
                if self.recreate_failures.is_power_of_two() {
                    tracing::warn!(
                        %error,
                        failures = self.recreate_failures,
                        "NVDEC H.264: no new decoder for the changed dimensions, reusing the old one"
                    );
                }
                self.inner.reset();
            }
        }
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
        use ryujinx_graphics_video::surface::Surface;

        // Recreate the decoder context when the coded dimensions change
        // (matching C# `Ryujinx.Graphics.Nvdec.FFmpeg.H264.Decoder.Decode`) so
        // stale DPB references from a prior video stream never collide.
        let (w, h) = (output.width(), output.height());
        if (w != self.old_width || h != self.old_height) && self.old_width != 0 {
            self.recreate(|| Self::new().map(|decoder| decoder.inner));
        }
        self.old_width = w;
        self.old_height = h;

        // NVDEC slices are header-less: rebuild the SPS/PPS from the picture info
        // and prepend them so libavcodec can decode the slice.
        crate::sps_pps::reconstruct_into(picture_info, &mut self.headers);
        self.inner.decode_into(output, &[&self.headers, bitstream])
    }
}

#[cfg(test)]
mod tests {
    use super::FfmpegH264Decoder;
    use crate::ffmpeg_decoder::{FfmpegDecoder, FfmpegError};
    use ryujinx_graphics_video::surface::{FrameBuffer, Surface};

    /// 24 pictures with B-frames and four slices each, from `ffmpeg -f lavfi
    /// -i testsrc2=s=320x192 -frames:v 24 -pix_fmt yuv420p -c:v libx264 -crf 38
    /// -x264-params threads=1:slices=4:keyint=12 -f h264`.
    const SLICES_320X192: &[u8] = include_bytes!("../tests/fixtures/slices_320x192.264");

    /// Splits an Annex-B stream into its pictures, each along with the headers in
    /// front of it.
    fn pictures(stream: &[u8]) -> Vec<&[u8]> {
        let mut pictures = Vec::new();
        let mut start = 0;
        let mut has_slice = false;
        for i in 0..stream.len() - 4 {
            if stream[i..i + 3] != [0, 0, 1] {
                continue;
            }
            let is_slice = matches!(stream[i + 3] & 0x1F, 1 | 5);
            // `first_mb_in_slice` is 0 if its exp-Golomb code is a lone 1 bit.
            let starts_picture = is_slice && stream[i + 4] & 0x80 != 0;
            if has_slice && (starts_picture || !is_slice) {
                pictures.push(&stream[start..i]);
                start = i;
                has_slice = false;
            }
            has_slice |= is_slice;
        }
        pictures.push(&stream[start..]);
        pictures
    }

    #[test]
    fn slice_threads_do_not_change_the_output() {
        let pictures = pictures(SLICES_320X192);
        assert_eq!(pictures.len(), 24);
        let decode = |threads| {
            let mut decoder =
                FfmpegDecoder::with_slice_threads(ffmpeg_next::codec::Id::H264, "H.264", threads)
                    .expect("open H.264 decoder");
            let mut output = FrameBuffer::new(320, 192);
            pictures
                .iter()
                .map(|picture| {
                    assert!(decoder.decode_into(&mut output, &[picture]));
                    [output.y_plane(), output.u_plane(), output.v_plane()].concat()
                })
                .collect::<Vec<_>>()
        };
        let expected = decode(1);
        assert!(expected.windows(2).all(|pair| pair[0] != pair[1]));
        for threads in [2, 4] {
            assert!(decode(threads) == expected, "{threads} threads");
        }
    }

    #[test]
    fn failing_to_recreate_the_decoder_drops_its_references() {
        let pictures = pictures(SLICES_320X192);
        let mut decoder = FfmpegH264Decoder::new().expect("open H.264 decoder");
        let mut output = FrameBuffer::new(320, 192);
        assert!(decoder.decode_into(&mut output, pictures[0]));

        decoder.recreate(|| Err(FfmpegError::Unavailable("test".into())));
        assert_eq!(decoder.recreate_failures, 1);
        assert!(
            !decoder.decode_into(&mut output, pictures[1]),
            "a P-frame must not find the old key frame"
        );
        assert!(decoder.decode_into(&mut output, pictures[0]));

        decoder.recreate(|| FfmpegH264Decoder::new().map(|fresh| fresh.inner));
        assert_eq!(decoder.recreate_failures, 1);
        assert!(decoder.decode_into(&mut output, pictures[0]));
    }
}
