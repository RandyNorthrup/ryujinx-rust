//! A shared libavcodec video-decode wrapper used by the per-codec NVDEC
//! decoders (H.264, VP8, VP9). Port of the codec-agnostic part of C#
//! `Ryujinx.Graphics.Nvdec.FFmpeg.FFmpegContext`.
//!
//! Sends an (already framed) bitstream to libavcodec and copies the decoded
//! YUV 4:2:0 frame into a [`FrameBuffer`]. The per-codec framing (SPS/PPS
//! reconstruction for H.264, uncompressed/compressed frame headers for VP8/VP9)
//! lives in the codec modules; this drives `AVCodecContext` directly via
//! `ffmpeg_next::ffi` so teardown always uses `avcodec_free_context` (`FFmpeg`
//! 5/6/7/8 compatible, avoiding the removed `avcodec_close` symbol in `FFmpeg` 8).

use std::ptr;
use std::sync::Mutex;

use ffmpeg::codec::packet::packet::Packet;
use ffmpeg::ffi;
use ffmpeg::format::Pixel;
use ffmpeg::util::frame::video::Video as VideoFrame;
use ffmpeg_next as ffmpeg;

use ryujinx_graphics_video::surface::{FrameBuffer, Surface};

/// An error from a libavcodec decoder.
#[derive(Debug, thiserror::Error)]
pub enum FfmpegError {
    /// The decoder could not be found or opened.
    #[error("a libavcodec decoder is unavailable: {0}")]
    Unavailable(String),
}

/// Owned `AVCodecContext` pointer closed and freed via `avcodec_free_context`.
struct CodecContextPtr(*mut ffi::AVCodecContext);

// SAFETY: `CodecContextPtr` owns a uniquely allocated `AVCodecContext` created
// by `avcodec_alloc_context3` and is only ever accessed while holding the
// enclosing `Mutex` in `FfmpegDecoder`, satisfying libavcodec's single-caller
// contract for an `AVCodecContext`.
unsafe impl Send for CodecContextPtr {}

impl Drop for CodecContextPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by `avcodec_alloc_context3` and
            // uniquely owned by this guard; `avcodec_free_context` closes the
            // codec (if open), frees the context, and nulls the pointer.
            unsafe {
                ffi::avcodec_free_context(&raw mut self.0);
            }
        }
    }
}

/// A libavcodec video decoder for a single codec.
pub struct FfmpegDecoder {
    ctx: Mutex<CodecContextPtr>,
}

impl FfmpegDecoder {
    /// Opens a libavcodec decoder for `codec_id`. `codec_name` is used only for
    /// error messages.
    ///
    /// # Errors
    ///
    /// Returns [`FfmpegError`] if libavcodec cannot initialise or the decoder is
    /// unavailable.
    pub fn new(codec_id: ffmpeg::codec::Id, codec_name: &str) -> Result<Self, FfmpegError> {
        ffmpeg::init().map_err(|e| FfmpegError::Unavailable(format!("{codec_name}: {e}")))?;

        let raw_id: ffi::AVCodecID = codec_id.into();
        // SAFETY: `avcodec_find_decoder` returns a static immutable `AVCodec`
        // descriptor or null when unsupported.
        let codec = unsafe { ffi::avcodec_find_decoder(raw_id) };
        if codec.is_null() {
            return Err(FfmpegError::Unavailable(format!(
                "{codec_name}: decoder not found"
            )));
        }

        // SAFETY: `codec` is a valid non-null `AVCodec` pointer.
        let raw_ctx = unsafe { ffi::avcodec_alloc_context3(codec) };
        if raw_ctx.is_null() {
            return Err(FfmpegError::Unavailable(format!(
                "{codec_name}: avcodec_alloc_context3 failed"
            )));
        }
        let guard = CodecContextPtr(raw_ctx);

        // Configure synchronous low-delay single-threaded decode so libavcodec
        // outputs frames immediately without multi-frame thread buffering
        // (matching C# FFmpegContext's zero-delay frame-at-a-time model without
        // ever poisoning the context with `send_eof()`).
        // SAFETY: `guard.0` is freshly allocated and exclusively owned before
        // `avcodec_open2` initializes the codec instance.
        unsafe {
            (*guard.0).thread_type = ffi::FF_THREAD_SLICE;
            (*guard.0).thread_count = 1;
            (*guard.0).flags |= i32::from_ne_bytes(ffi::AV_CODEC_FLAG_LOW_DELAY.to_ne_bytes());
            let ret = ffi::avcodec_open2(guard.0, codec, ptr::null_mut());
            if ret < 0 {
                return Err(FfmpegError::Unavailable(format!(
                    "{codec_name}: avcodec_open2 failed ({ret})"
                )));
            }
        }

        Ok(Self {
            ctx: Mutex::new(guard),
        })
    }

    /// Sends a framed `bitstream` to the decoder without expecting a visible
    /// output frame (used for VP9 invisible `show_frame == 0` packets).
    pub fn send_packet_only(&mut self, bitstream: &[u8]) -> bool {
        let packet = Packet::copy(bitstream);
        let Ok(guard) = self.ctx.get_mut() else {
            return false;
        };
        // SAFETY: `guard.0` is an opened `AVCodecContext` exclusively accessed
        // via `&mut self`, and `packet.as_ptr()` points to a valid `AVPacket`.
        let send_ret = unsafe {
            use ffmpeg::packet::Ref;
            ffi::avcodec_send_packet(guard.0, packet.as_ptr())
        };
        if send_ret < 0 {
            tracing::debug!(
                send_ret,
                len = bitstream.len(),
                "libavcodec send_packet_only failed"
            );
            return false;
        }
        true
    }

    /// Sends a framed `bitstream` to the decoder, then copies the next available
    /// frame into `output`. Returns whether a frame was produced.
    pub fn decode_into(&mut self, output: &mut FrameBuffer, bitstream: &[u8]) -> bool {
        let packet = Packet::copy(bitstream);
        let Ok(guard) = self.ctx.get_mut() else {
            return false;
        };
        // SAFETY: `guard.0` is an opened `AVCodecContext` exclusively accessed
        // via `&mut self`, and `packet.as_ptr()` points to a valid `AVPacket`.
        let send_ret = unsafe {
            use ffmpeg::packet::Ref;
            ffi::avcodec_send_packet(guard.0, packet.as_ptr())
        };
        if send_ret < 0 {
            tracing::debug!(
                send_ret,
                len = bitstream.len(),
                "libavcodec send_packet failed"
            );
            return false;
        }
        Self::receive_from(guard.0, output)
    }

    /// Flushes the decoder at end-of-stream and copies any remaining buffered
    /// frame into `output`. Call [`Self::reset`] before reusing this decoder for
    /// a new stream after flushing.
    pub fn flush(&mut self, output: &mut FrameBuffer) -> bool {
        let Ok(guard) = self.ctx.get_mut() else {
            return false;
        };
        // SAFETY: passing null to `avcodec_send_packet` enters drain mode per
        // libavcodec API specification.
        let send_ret = unsafe { ffi::avcodec_send_packet(guard.0, ptr::null()) };
        if send_ret < 0 {
            return false;
        }
        Self::receive_from(guard.0, output)
    }

    /// Resets the decoder's internal buffers and clears any EOF state so new
    /// packets can be sent.
    pub fn reset(&mut self) {
        if let Ok(guard) = self.ctx.get_mut() {
            // SAFETY: `guard.0` is an opened `AVCodecContext` exclusively
            // accessed via `&mut self`.
            unsafe {
                ffi::avcodec_flush_buffers(guard.0);
            }
        }
    }

    /// Receives one decoded frame into `output`, if available.
    fn receive_from(ctx: *mut ffi::AVCodecContext, output: &mut FrameBuffer) -> bool {
        let mut frame = VideoFrame::empty();
        // SAFETY: `ctx` is an opened `AVCodecContext` and `frame.as_mut_ptr()`
        // points to a valid allocated `AVFrame`.
        let ret = unsafe { ffi::avcodec_receive_frame(ctx, frame.as_mut_ptr()) };
        if ret < 0 {
            tracing::debug!(ret, "libavcodec receive_frame failed");
            return false;
        }
        if !matches!(frame.format(), Pixel::YUV420P | Pixel::YUVJ420P) {
            return false; // only planar 4:2:0 (limited or full range) is supported here
        }
        copy_frame(&frame, output);
        true
    }
}

/// Copies a decoded YUV 4:2:0 frame's planes (which carry per-row stride) into a
/// tightly-packed [`FrameBuffer`], clamped to the output's dimensions.
fn copy_frame(frame: &VideoFrame, output: &mut FrameBuffer) {
    let frame_height = frame.height() as usize;
    let frame_width = frame.width() as usize;
    let y_height = frame_height.min(output.height());
    let y_width = frame_width.min(output.width());
    let uv_height = frame_height.div_ceil(2).min(output.uv_height());
    let uv_width = frame_width.div_ceil(2).min(output.uv_width());
    let out_width = output.width();
    let out_uv_width = output.uv_width();

    let (y_src, y_stride) = (frame.data(0), frame.stride(0));
    let (u_src, u_stride) = (frame.data(1), frame.stride(1));
    let (v_src, v_stride) = (frame.data(2), frame.stride(2));

    copy_plane(
        y_src,
        y_stride,
        output.y_plane_mut(),
        out_width,
        y_width,
        y_height,
    );
    copy_plane(
        u_src,
        u_stride,
        output.u_plane_mut(),
        out_uv_width,
        uv_width,
        uv_height,
    );
    copy_plane(
        v_src,
        v_stride,
        output.v_plane_mut(),
        out_uv_width,
        uv_width,
        uv_height,
    );
}

/// Copies `height` rows of `width` bytes from a strided source plane into a
/// tightly-packed destination plane (`dst_stride` per row).
fn copy_plane(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) {
    for row in 0..height {
        let src_row = row * src_stride;
        let dst_row = row * dst_stride;
        let (Some(src_slice), Some(dst_slice)) = (
            src.get(src_row..src_row + width),
            dst.get_mut(dst_row..dst_row + width),
        ) else {
            break;
        };
        dst_slice.copy_from_slice(src_slice);
    }
}
