// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Adapter bridging `ryujinx-graphics-nvdec`'s `FFmpeg` [`StreamDecoder`] to
//! Switch 2 (`Ounce`) `GSV` `VideoDecoderSession`.

use std::sync::Arc;

use ryujinx_graphics_nvdec::{Nv12Frame, StreamCodec, StreamDecoder};
use ryujinx_horizon::services::gsv::{
    GsvDecodedFrame, GsvVideoCodec, GsvVideoDecoderBackend, GsvVideoDecoderFactory,
};

struct FfmpegGsvVideoDecoder(StreamDecoder);

impl FfmpegGsvVideoDecoder {
    fn convert_frames(frames: Vec<Nv12Frame>) -> Vec<GsvDecodedFrame> {
        frames
            .into_iter()
            .map(|f| GsvDecodedFrame {
                width: f.width,
                height: f.height,
                nv12: f.data,
                pts_us: u64::try_from(f.pts).unwrap_or(0),
                is_keyframe: f.is_keyframe,
            })
            .collect()
    }
}

impl GsvVideoDecoderBackend for FfmpegGsvVideoDecoder {
    fn decode(&mut self, data: &[u8], pts_us: u64) -> Vec<GsvDecodedFrame> {
        let pts = i64::try_from(pts_us).unwrap_or(i64::MAX);
        Self::convert_frames(self.0.decode_packet(data, pts))
    }

    fn flush(&mut self) -> Vec<GsvDecodedFrame> {
        Self::convert_frames(self.0.flush())
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}

const fn map_codec(codec: GsvVideoCodec) -> StreamCodec {
    match codec {
        GsvVideoCodec::H264 => StreamCodec::H264,
        GsvVideoCodec::Vp8 => StreamCodec::Vp8,
        GsvVideoCodec::Hevc => StreamCodec::Hevc,
        GsvVideoCodec::Vp9 => StreamCodec::Vp9,
        GsvVideoCodec::Av1 => StreamCodec::Av1,
    }
}

/// Build the `FFmpeg`-backed [`GsvVideoDecoderFactory`] injected into
/// `BootConfig::gsv_video_decoder`.
#[must_use]
pub fn ffmpeg_gsv_video_decoder_factory() -> GsvVideoDecoderFactory {
    Arc::new(|codec| match StreamDecoder::new(map_codec(codec)) {
        Ok(dec) => Some(Box::new(FfmpegGsvVideoDecoder(dec)) as Box<dyn GsvVideoDecoderBackend>),
        Err(err) => {
            tracing::warn!(?codec, error = %err, "failed to open GSV FFmpeg video decoder");
            None
        }
    })
}
