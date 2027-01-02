// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Elementary-stream `FFmpeg` video decoder for Switch 2 (`Ounce`) `GSV`
//! `VideoDecoderSession` (`H.264`, `VP8`, `HEVC`, `VP9`, `AV1`).
//!
//! Unlike Switch 1 `NVDEC` (which receives hardware register parameter blocks
//! and reconstructs SPS/PPS/uncompressed headers), Switch 2 `GSV` passes
//! standard container-demuxed elementary-stream packets with microsecond
//! timestamps directly to `VideoDecoderSession::Decode` and reads back
//! pitch-linear NV12 planes (`Y` followed by page-aligned interleaved `UV`).

use std::ffi::CStr;
use std::ptr;
use std::sync::Mutex;

use ffmpeg::codec::packet::packet::Packet;
use ffmpeg::ffi;
use ffmpeg::format::Pixel;
use ffmpeg::util::frame::video::Video as VideoFrame;
use ffmpeg_next as ffmpeg;

use crate::ffmpeg_decoder::FfmpegError;

/// Video codec supported by Switch 2 `GSV` `VideoDecoderSession`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamCodec {
    /// H.264 / AVC (`GSV` codec id `0`).
    H264,
    /// VP8 (`GSV` codec id `4`).
    Vp8,
    /// H.265 / HEVC (`GSV` codec id `2`).
    Hevc,
    /// VP9 (`GSV` codec id `1`).
    Vp9,
    /// AV1 (`GSV` codec id `3`).
    Av1,
}

impl StreamCodec {
    const fn av_codec_id(self) -> ffi::AVCodecID {
        match self {
            Self::H264 => ffi::AVCodecID::AV_CODEC_ID_H264,
            Self::Vp8 => ffi::AVCodecID::AV_CODEC_ID_VP8,
            Self::Hevc => ffi::AVCodecID::AV_CODEC_ID_HEVC,
            Self::Vp9 => ffi::AVCodecID::AV_CODEC_ID_VP9,
            Self::Av1 => ffi::AVCodecID::AV_CODEC_ID_AV1,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::Vp8 => "VP8",
            Self::Hevc => "HEVC",
            Self::Vp9 => "VP9",
            Self::Av1 => "AV1",
        }
    }

    /// Canonical libavcodec decoder name(s) tried before numeric `AVCodecID`,
    /// preventing ABI enum-drift mismatches across `FFmpeg` major releases (e.g.
    /// `FFmpeg` 8.1 `AV_CODEC_ID_VP9 == 167` opening `aic` on `FFmpeg` 9.1).
    const fn decoder_names(self) -> &'static [&'static CStr] {
        match self {
            Self::H264 => &[c"h264"],
            Self::Vp8 => &[c"vp8"],
            Self::Hevc => &[c"hevc"],
            Self::Vp9 => &[c"vp9"],
            Self::Av1 => &[c"libdav1d", c"libaom-av1"],
        }
    }

    /// Finds the libavcodec decoder for this codec, or null if this `FFmpeg`
    /// build has none that decodes in software.
    fn find_decoder(self) -> *const ffi::AVCodec {
        for decoder_name in self.decoder_names() {
            // SAFETY: `decoder_name` is NUL-terminated; the result is a static
            // immutable `AVCodec` descriptor or null if unsupported.
            let found = unsafe { ffi::avcodec_find_decoder_by_name(decoder_name.as_ptr()) };
            if !found.is_null() {
                return found;
            }
        }
        if self == Self::Av1 {
            // Looking AV1 up by id can yield the native `av1` decoder, which opens
            // without a hardware device but then fails every packet.
            return ptr::null();
        }
        // SAFETY: as above, for a lookup by codec id.
        unsafe { ffi::avcodec_find_decoder(self.av_codec_id()) }
    }
}

/// Decoded video frame packed into Switch 2 `GSV` pitch-linear NV12 layout
/// (`User::961` format `0x0a`: `y_stride = align64(width)`,
/// `uv_offset = align4096(y_stride * height)`, `uv_stride = y_stride`).
#[derive(Debug, Clone)]
pub struct Nv12Frame {
    /// Visible frame width in pixels.
    pub width: u32,
    /// Visible frame height in pixels.
    pub height: u32,
    /// Row stride in bytes for both the Y and interleaved UV planes.
    pub y_stride: u32,
    /// Byte offset of the interleaved UV plane within [`Self::data`].
    pub uv_offset: u32,
    /// Backing pitch-linear NV12 byte buffer (`uv_offset + y_stride * ceil(height / 2)`).
    pub data: Vec<u8>,
    /// Presentation timestamp propagated from the input packet (microseconds).
    pub pts: i64,
    /// Whether libavcodec flagged this picture as a keyframe.
    pub is_keyframe: bool,
}

/// Compute `(y_stride, uv_offset, total_size)` matching Switch 2 `GSV`
/// `User::961` pitch-linear NV12 (`0x0a`) layout.
#[must_use]
pub const fn nv12_layout(width: u32, height: u32) -> (u32, u32, usize) {
    let w = if width == 0 { 1 } else { width };
    let h = if height == 0 { 1 } else { height };
    let y_stride = (w + 63) & !63;
    let y_bytes = y_stride.saturating_mul(h);
    let uv_offset = (y_bytes.saturating_add(0xfff)) & !0xfff;
    let uv_height = h.div_ceil(2);
    let total =
        (uv_offset as usize).saturating_add((y_stride as usize).saturating_mul(uv_height as usize));
    (y_stride, uv_offset, total)
}

/// Owned `AVCodecContext` freed via `avcodec_free_context`.
struct StreamContextPtr(*mut ffi::AVCodecContext);

// SAFETY: `StreamContextPtr` uniquely owns an `AVCodecContext` created via
// `avcodec_alloc_context3` and is accessed exclusively under the enclosing
// `Mutex` in `StreamDecoder`.
unsafe impl Send for StreamContextPtr {}

impl Drop for StreamContextPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by `avcodec_alloc_context3` and is
            // uniquely owned by this guard.
            unsafe {
                ffi::avcodec_free_context(&raw mut self.0);
            }
        }
    }
}

/// Stateful elementary-stream libavcodec decoder producing pitch-linear NV12
/// frames with preserved timestamps.
pub struct StreamDecoder {
    ctx: Mutex<StreamContextPtr>,
    codec: StreamCodec,
}

impl StreamDecoder {
    /// Opens a libavcodec decoder for `codec`.
    ///
    /// # Errors
    ///
    /// Returns [`FfmpegError::Unavailable`] if libavcodec initialization fails
    /// or no decoder exists for `codec`.
    pub fn new(codec: StreamCodec) -> Result<Self, FfmpegError> {
        let name = codec.name();
        ffmpeg::init().map_err(|e| FfmpegError::Unavailable(format!("{name}: {e}")))?;

        let av_codec = codec.find_decoder();
        if av_codec.is_null() {
            return Err(FfmpegError::Unavailable(format!(
                "{name}: no software decoder found (tried {:?})",
                codec.decoder_names()
            )));
        }

        // SAFETY: `av_codec` is a valid non-null `AVCodec` pointer.
        let raw_ctx = unsafe { ffi::avcodec_alloc_context3(av_codec) };
        if raw_ctx.is_null() {
            return Err(FfmpegError::Unavailable(format!(
                "{name}: avcodec_alloc_context3 failed"
            )));
        }
        let guard = StreamContextPtr(raw_ctx);

        // Use low-latency multi-threaded decoding (slice/tile threading for
        // H.264/VP9/HEVC; dav1d internal tile+frame pool with `max_frame_delay=1`
        // for AV1) so 1080p60/4K60 cutscenes decode at >120 FPS with zero extra
        // buffering lag.
        // SAFETY: `guard.0` is freshly allocated and exclusively owned prior to
        // `avcodec_open2`.
        unsafe {
            (*guard.0).thread_type = ffi::FF_THREAD_SLICE;
            (*guard.0).thread_count = 4;
            if codec == StreamCodec::Av1 && !(*guard.0).priv_data.is_null() {
                let _ = ffi::av_opt_set(
                    (*guard.0).priv_data,
                    c"max_frame_delay".as_ptr(),
                    c"1".as_ptr(),
                    0,
                );
            }
            let ret = ffi::avcodec_open2(guard.0, av_codec, ptr::null_mut());
            if ret < 0 {
                return Err(FfmpegError::Unavailable(format!(
                    "{name}: avcodec_open2 failed ({ret})"
                )));
            }
        }

        Ok(Self {
            ctx: Mutex::new(guard),
            codec,
        })
    }

    /// Returns the codec this decoder was opened for.
    #[must_use]
    pub const fn codec(&self) -> StreamCodec {
        self.codec
    }

    /// Feeds one compressed elementary-stream packet with presentation
    /// timestamp `pts` (microseconds) and returns all newly decoded NV12 frames.
    pub fn decode_packet(&mut self, data: &[u8], pts: i64) -> Vec<Nv12Frame> {
        let mut out = Vec::new();
        if data.is_empty() {
            return out;
        }
        let Ok(guard) = self.ctx.get_mut() else {
            return out;
        };
        let ctx = guard.0;
        let mut packet = Packet::copy(data);
        packet.set_pts(Some(pts));
        // Leave DTS unset (`AV_NOPTS_VALUE`) so H.264/HEVC/AV1 streams with
        // B-frames (non-monotonic presentation order) are never rejected or
        // stuttered by FFmpeg's DTS monotonicity checks.
        packet.set_dts(None);

        // SAFETY: `ctx` is an opened `AVCodecContext` exclusively accessed via
        // `&mut self`, and `packet.as_ptr()` points to a valid `AVPacket`.
        let mut send_ret = unsafe {
            use ffmpeg::packet::Ref;
            ffi::avcodec_send_packet(ctx, packet.as_ptr())
        };
        if send_ret == ffi::AVERROR(ffi::EAGAIN) {
            Self::drain_frames(ctx, pts, &mut out);
            // SAFETY: Retry sending the same valid packet after draining output.
            send_ret = unsafe {
                use ffmpeg::packet::Ref;
                ffi::avcodec_send_packet(ctx, packet.as_ptr())
            };
        }
        if send_ret < 0 && send_ret != ffi::AVERROR_EOF {
            tracing::debug!(
                codec = self.codec.name(),
                send_ret,
                len = data.len(),
                pts,
                "StreamDecoder avcodec_send_packet error"
            );
            return out;
        }
        Self::drain_frames(ctx, pts, &mut out);
        out
    }

    /// Enters drain mode at end-of-stream, collects all remaining buffered
    /// frames, and resets internal buffers so the context can accept a new stream.
    pub fn flush(&mut self) -> Vec<Nv12Frame> {
        let mut out = Vec::new();
        let Ok(guard) = self.ctx.get_mut() else {
            return out;
        };
        let ctx = guard.0;
        // SAFETY: Passing null to `avcodec_send_packet` enters drain mode per
        // libavcodec contract; `avcodec_flush_buffers` clears EOF afterwards.
        unsafe {
            let ret = ffi::avcodec_send_packet(ctx, ptr::null());
            if ret == 0 || ret == ffi::AVERROR_EOF {
                Self::drain_frames(ctx, 0, &mut out);
            }
            ffi::avcodec_flush_buffers(ctx);
        }
        out
    }

    /// Discards all buffered decoder state and resets the stream.
    pub fn reset(&mut self) {
        if let Ok(guard) = self.ctx.get_mut() {
            // SAFETY: `guard.0` is an opened `AVCodecContext` exclusively
            // accessed via `&mut self`.
            unsafe {
                ffi::avcodec_flush_buffers(guard.0);
            }
        }
    }

    fn drain_frames(ctx: *mut ffi::AVCodecContext, fallback_pts: i64, out: &mut Vec<Nv12Frame>) {
        loop {
            let mut frame = VideoFrame::empty();
            // SAFETY: `ctx` is an opened `AVCodecContext` and `frame.as_mut_ptr()`
            // is a valid freshly allocated `AVFrame`.
            let ret = unsafe { ffi::avcodec_receive_frame(ctx, frame.as_mut_ptr()) };
            if ret < 0 {
                break;
            }
            if let Some(nv12) = pack_avframe_to_nv12(&frame, fallback_pts) {
                out.push(nv12);
            }
        }
    }
}

/// Converts a decoded `AVFrame` into Switch 2 `GSV` pitch-linear NV12 layout.
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn pack_avframe_to_nv12(frame: &VideoFrame, fallback_pts: i64) -> Option<Nv12Frame> {
    let width = frame.width();
    let height = frame.height();
    if width == 0 || height == 0 {
        return None;
    }

    // SAFETY: `frame.as_ptr()` is a valid populated `AVFrame` returned by
    // `avcodec_receive_frame`.
    let (pts, is_keyframe) = unsafe {
        let raw = frame.as_ptr();
        let raw_pts = (*raw).pts;
        let best_pts = (*raw).best_effort_timestamp;
        let resolved_pts = if raw_pts != ffi::AV_NOPTS_VALUE {
            raw_pts
        } else if best_pts != ffi::AV_NOPTS_VALUE {
            best_pts
        } else {
            fallback_pts
        };
        let key = ((*raw).flags & ffi::AV_FRAME_FLAG_KEY) != 0;
        (resolved_pts, key)
    };

    let (y_stride, uv_offset, total) = nv12_layout(width, height);
    let mut data = vec![0u8; total];
    let w = width as usize;
    let h = height as usize;
    let y_s = y_stride as usize;
    let uv_off = uv_offset as usize;
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);

    match frame.format() {
        Pixel::YUV420P | Pixel::YUVJ420P => {
            copy_planar_y(frame.data(0), frame.stride(0), &mut data, y_s, w, h);
            interleave_uv_8bit(
                frame.data(1),
                frame.stride(1),
                frame.data(2),
                frame.stride(2),
                &mut data[uv_off..],
                y_s,
                uv_w,
                uv_h,
            );
        }
        Pixel::NV12 => {
            copy_planar_y(frame.data(0), frame.stride(0), &mut data, y_s, w, h);
            copy_planar_y(
                frame.data(1),
                frame.stride(1),
                &mut data[uv_off..],
                y_s,
                uv_w * 2,
                uv_h,
            );
        }
        Pixel::GRAY8 => {
            copy_planar_y(frame.data(0), frame.stride(0), &mut data, y_s, w, h);
            data[uv_off..].fill(128);
        }
        Pixel::YUV420P10LE => {
            copy_planar_y_10le(frame.data(0), frame.stride(0), &mut data, y_s, w, h);
            interleave_uv_10le(
                frame.data(1),
                frame.stride(1),
                frame.data(2),
                frame.stride(2),
                &mut data[uv_off..],
                y_s,
                uv_w,
                uv_h,
            );
        }
        Pixel::YUV422P | Pixel::YUVJ422P => {
            copy_planar_y(frame.data(0), frame.stride(0), &mut data, y_s, w, h);
            let u_src = frame.data(1);
            let u_stride = frame.stride(1);
            let v_src = frame.data(2);
            let v_stride = frame.stride(2);
            let uv_dst = &mut data[uv_off..];
            for row in 0..uv_h {
                let r0 = (row * 2).min(h.saturating_sub(1));
                let r1 = (r0 + 1).min(h.saturating_sub(1));
                let drow = &mut uv_dst[row * y_s..row * y_s + uv_w * 2];
                for x in 0..uv_w {
                    let u0 = u16::from(u_src.get(r0 * u_stride + x).copied().unwrap_or(128));
                    let u1 = u16::from(u_src.get(r1 * u_stride + x).copied().unwrap_or(128));
                    let v0 = u16::from(v_src.get(r0 * v_stride + x).copied().unwrap_or(128));
                    let v1 = u16::from(v_src.get(r1 * v_stride + x).copied().unwrap_or(128));
                    drow[x * 2] = ((u0 + u1 + 1) >> 1) as u8;
                    drow[x * 2 + 1] = ((v0 + v1 + 1) >> 1) as u8;
                }
            }
        }
        Pixel::YUV444P | Pixel::YUVJ444P => {
            copy_planar_y(frame.data(0), frame.stride(0), &mut data, y_s, w, h);
            let u_src = frame.data(1);
            let u_stride = frame.stride(1);
            let v_src = frame.data(2);
            let v_stride = frame.stride(2);
            let uv_dst = &mut data[uv_off..];
            for row in 0..uv_h {
                let r0 = (row * 2).min(h.saturating_sub(1));
                let r1 = (r0 + 1).min(h.saturating_sub(1));
                let drow = &mut uv_dst[row * y_s..row * y_s + uv_w * 2];
                for x in 0..uv_w {
                    let c0 = (x * 2).min(w.saturating_sub(1));
                    let c1 = (c0 + 1).min(w.saturating_sub(1));
                    let u = u16::from(u_src.get(r0 * u_stride + c0).copied().unwrap_or(128))
                        + u16::from(u_src.get(r0 * u_stride + c1).copied().unwrap_or(128))
                        + u16::from(u_src.get(r1 * u_stride + c0).copied().unwrap_or(128))
                        + u16::from(u_src.get(r1 * u_stride + c1).copied().unwrap_or(128));
                    let v = u16::from(v_src.get(r0 * v_stride + c0).copied().unwrap_or(128))
                        + u16::from(v_src.get(r0 * v_stride + c1).copied().unwrap_or(128))
                        + u16::from(v_src.get(r1 * v_stride + c0).copied().unwrap_or(128))
                        + u16::from(v_src.get(r1 * v_stride + c1).copied().unwrap_or(128));
                    drow[x * 2] = ((u + 2) >> 2) as u8;
                    drow[x * 2 + 1] = ((v + 2) >> 2) as u8;
                }
            }
        }
        other => {
            tracing::warn!(
                ?other,
                width,
                height,
                "unsupported StreamDecoder pixel format"
            );
            return None;
        }
    }

    Some(Nv12Frame {
        width,
        height,
        y_stride,
        uv_offset,
        data,
        pts,
        is_keyframe,
    })
}

fn copy_planar_y(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) {
    for row in 0..height {
        let s = row * src_stride;
        let d = row * dst_stride;
        let (Some(src_row), Some(dst_row)) = (src.get(s..s + width), dst.get_mut(d..d + width))
        else {
            break;
        };
        dst_row.copy_from_slice(src_row);
    }
}

#[allow(clippy::too_many_arguments)]
fn interleave_uv_8bit(
    u_src: &[u8],
    u_stride: usize,
    v_src: &[u8],
    v_stride: usize,
    uv_dst: &mut [u8],
    dst_stride: usize,
    uv_width: usize,
    uv_height: usize,
) {
    for row in 0..uv_height {
        let us = row * u_stride;
        let vs = row * v_stride;
        let ds = row * dst_stride;
        let (Some(u_row), Some(v_row), Some(dst_row)) = (
            u_src.get(us..us + uv_width),
            v_src.get(vs..vs + uv_width),
            uv_dst.get_mut(ds..ds + uv_width * 2),
        ) else {
            break;
        };
        for ((&u, &v), pair) in u_row
            .iter()
            .zip(v_row.iter())
            .zip(dst_row.chunks_exact_mut(2))
        {
            pair[0] = u;
            pair[1] = v;
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn copy_planar_y_10le(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) {
    for row in 0..height {
        let s = row * src_stride;
        let d = row * dst_stride;
        let (Some(src_row), Some(dst_row)) = (src.get(s..s + width * 2), dst.get_mut(d..d + width))
        else {
            break;
        };
        for (px, out) in src_row.chunks_exact(2).zip(dst_row.iter_mut()) {
            let sample = u16::from_le_bytes([px[0], px[1]]);
            *out = ((sample >> 2) & 0xFF) as u8;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn interleave_uv_10le(
    u_src: &[u8],
    u_stride: usize,
    v_src: &[u8],
    v_stride: usize,
    uv_dst: &mut [u8],
    dst_stride: usize,
    uv_width: usize,
    uv_height: usize,
) {
    for row in 0..uv_height {
        let us = row * u_stride;
        let vs = row * v_stride;
        let ds = row * dst_stride;
        let (Some(u_row), Some(v_row), Some(dst_row)) = (
            u_src.get(us..us + uv_width * 2),
            v_src.get(vs..vs + uv_width * 2),
            uv_dst.get_mut(ds..ds + uv_width * 2),
        ) else {
            break;
        };
        for ((u_bytes, v_bytes), pair) in u_row
            .chunks_exact(2)
            .zip(v_row.chunks_exact(2))
            .zip(dst_row.chunks_exact_mut(2))
        {
            let u = u16::from_le_bytes([u_bytes[0], u_bytes[1]]);
            let v = u16::from_le_bytes([v_bytes[0], v_bytes[1]]);
            pair[0] = ((u >> 2) & 0xFF) as u8;
            pair[1] = ((v >> 2) & 0xFF) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nv12_layout_matches_gsv_user_961() {
        let (y_stride, uv_offset, total) = nv12_layout(1920, 1080);
        assert_eq!(y_stride, 1920);
        assert_eq!(uv_offset, 0x001f_b000);
        assert_eq!(total, 0x001f_b000 + 1920 * 540);

        let (y_stride_odd, uv_offset_odd, _) = nv12_layout(1280, 720);
        assert_eq!(y_stride_odd, 1280);
        assert_eq!(uv_offset_odd, ((1280 * 720) + 0xfff) & !0xfff);
    }

    #[test]
    fn opens_all_gsv_stream_codecs() {
        for codec in [
            StreamCodec::H264,
            StreamCodec::Vp8,
            StreamCodec::Hevc,
            StreamCodec::Vp9,
            StreamCodec::Av1,
        ] {
            let mut dec = StreamDecoder::new(codec)
                .unwrap_or_else(|e| panic!("failed to open {codec:?} decoder: {e}"));
            assert_eq!(dec.codec(), codec);
            assert!(dec.flush().is_empty());
            dec.reset();
        }
    }

    #[test]
    fn av1_never_falls_back_to_the_hwaccel_only_decoder() {
        assert!(!StreamCodec::Av1.decoder_names().contains(&c"av1"));
        let found = StreamCodec::Av1.find_decoder();
        if found.is_null() {
            assert!(StreamDecoder::new(StreamCodec::Av1).is_err());
        } else {
            // SAFETY: a non-null `AVCodec` is a static descriptor with a
            // NUL-terminated name.
            let name = unsafe { CStr::from_ptr((*found).name) };
            assert!(
                StreamCodec::Av1.decoder_names().contains(&name),
                "picked {name:?}"
            );
        }
    }

    #[test]
    fn interleaves_planar_uv_to_nv12() {
        let u = [10u8, 20, 30, 40];
        let v = [110u8, 120, 130, 140];
        let mut dst = vec![0u8; 16];
        interleave_uv_8bit(&u, 2, &v, 2, &mut dst, 8, 2, 2);
        assert_eq!(&dst[0..4], &[10, 110, 20, 120]);
        assert_eq!(&dst[8..12], &[30, 130, 40, 140]);
    }
}
