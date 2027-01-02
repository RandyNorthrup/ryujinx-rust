// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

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

use std::ffi::{CStr, c_int, c_void};
use std::ptr;
use std::sync::Mutex;

use ffmpeg::codec::packet::packet::Packet;
use ffmpeg::ffi;
use ffmpeg::format::Pixel;
use ffmpeg::util::frame::video::Video as VideoFrame;
use ffmpeg_next as ffmpeg;

use ryujinx_graphics_video::surface::{FrameBuffer, Surface};

/// Signature of libavcodec's internal `FFCodec::cb.decode` callback
/// (`FF_CODEC_CB_TYPE_DECODE`).
type AvCodecDecodeFn = unsafe extern "C" fn(
    *mut ffi::AVCodecContext,
    *mut ffi::AVFrame,
    *mut c_int,
    *mut ffi::AVPacket,
) -> c_int;

/// `FFCodec` callback discriminator for simple frame decoders (`cb.decode`)
/// in `libavcodec` 62+ (`FFmpeg` 8.x), where `struct FFCodec` packs
/// `unsigned caps_internal:29` in bits `0..28` and `enum FFCodecType cb_type:3`
/// in bits `29..31` with `FF_CODEC_CB_TYPE_DECODE = 0` (`DECODE_SUB = 1`,
/// `RECEIVE_FRAME = 2`, `ENCODE = 3`, `ENCODE_SUB = 4`).
const FF_CODEC_CB_TYPE_DECODE_V62: u32 = 0;

/// Prefix of libavcodec's internal `struct FFCodec` in libavcodec 62+ (`FFmpeg` 8.x),
/// where `init_static_data` has been removed.
#[repr(C)]
struct FFCodecV62 {
    base: ffi::AVCodec,
    caps_internal_and_cb_type: u32,
    priv_data_size: c_int,
    update_thread_context: *const c_void,
    update_thread_context_for_user: *const c_void,
    defaults: *const c_void,
    init: *const c_void,
    cb_decode: Option<AvCodecDecodeFn>,
}

/// Prefix of libavcodec's internal `struct FFCodec` in libavcodec 59.25..=61
/// (`FFmpeg` 5.1 / 6.x / 7.x), which carries `init_static_data` before `init`.
#[repr(C)]
struct FFCodecV60 {
    base: ffi::AVCodec,
    caps_internal_and_cb_type: u32,
    priv_data_size: c_int,
    update_thread_context: *const c_void,
    update_thread_context_for_user: *const c_void,
    defaults: *const c_void,
    init_static_data: *const c_void,
    init: *const c_void,
    cb_decode: Option<AvCodecDecodeFn>,
}

/// Resolves `FFCodec::cb.decode` for codecs that need immediate decode-order
/// output (H.264 with B-frames), matching C# `FFmpegContext` and libavcodec's
/// internal decode callback interface. Returns `None` if the loaded libavcodec
/// version or callback type is unrecognized so callers fall back to the public API.
///
/// # Safety
///
/// `codec` must be a valid non-null pointer returned by `avcodec_find_decoder`.
unsafe fn resolve_direct_decode_cb(codec: ptr::NonNull<ffi::AVCodec>) -> Option<AvCodecDecodeFn> {
    // SAFETY: `avcodec_version` is a pure library version query.
    let raw_version = unsafe { ffi::avcodec_version() };
    let major = raw_version >> 16;
    let minor = (raw_version >> 8) & 0xFF;

    if major == 62 {
        // SAFETY: In libavcodec 62 (FFmpeg 8.x), every static `AVCodec` returned
        // by `avcodec_find_decoder` is the first field `p` of an `FFCodec`.
        let ff = unsafe { codec.cast::<FFCodecV62>().as_ref() };
        // In libavcodec 62 (`FFmpeg` 8.0 / 8.1), `struct FFCodec` packs
        // `caps_internal:29` in bits `0..28` and `cb_type:3` in bits `29..31`.
        let cb_type = ff.caps_internal_and_cb_type >> 29;
        if cb_type == FF_CODEC_CB_TYPE_DECODE_V62 && ff.priv_data_size > 0 {
            return ff.cb_decode;
        }
        tracing::warn!(
            major,
            minor,
            cb_type,
            "unexpected FFCodec v62 callback type; falling back to public decode API"
        );
    } else if major == 60 || major == 61 || (major == 59 && minor > 24) {
        // SAFETY: In libavcodec 59.25..=61, `FFCodec` embeds `AVCodec` as its
        // first field followed by `FFCodecV60`'s internal header.
        let ff = unsafe { codec.cast::<FFCodecV60>().as_ref() };
        if ff.priv_data_size > 0 {
            return ff.cb_decode;
        }
    }
    None
}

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

/// The packet every bitstream is sent to libavcodec in. Its buffer is reused, and
/// grows to fit the largest of them.
struct InputPacket(Packet);

impl InputPacket {
    /// Replaces the packet's contents with `parts`, one after the other. Returns
    /// whether there was memory for them.
    fn fill(&mut self, parts: &[&[u8]]) -> bool {
        use ffmpeg::packet::{Mut, Ref};

        let len: usize = parts.iter().map(|part| part.len()).sum();
        let Ok(len) = c_int::try_from(len) else {
            return false;
        };
        // SAFETY: `buf` is null or the packet's own reference to a live buffer.
        let is_writable = unsafe {
            let buf = (*self.0.as_ptr()).buf;
            !buf.is_null() && ffi::av_buffer_is_writable(buf) == 1
        };
        if is_writable {
            self.0.shrink(0);
        } else {
            // There is no buffer yet, or libavcodec still refers to it.
            self.0 = Packet::empty();
        }
        // libavcodec's bitstream readers run past the end of their input, into
        // padding that `av_grow_packet` zeroes again each time.
        // SAFETY: the packet is valid and its buffer, if any, is not shared.
        if unsafe { ffi::av_grow_packet(self.0.as_mut_ptr(), len) } < 0 {
            return false;
        }
        let Some(mut rest) = self.0.data_mut() else {
            return false;
        };
        for part in parts {
            let (dst, tail) = rest.split_at_mut(part.len());
            dst.copy_from_slice(part);
            rest = tail;
        }
        true
    }
}

/// A libavcodec video decoder for a single codec.
pub struct FfmpegDecoder {
    ctx: Mutex<CodecContextPtr>,
    input: InputPacket,
    /// Direct `FFCodec::cb.decode` callback for decode-order H.264 delivery
    /// (allowing delayed B-frames to be popped immediately with a 0-byte packet
    /// without poisoning `avcodec_send_packet` with EOF or wiping the DPB).
    direct_decode: Option<AvCodecDecodeFn>,
}

/// Canonical libavcodec decoder name for `codec_id`, avoiding numeric
/// `AVCodecID` enum-drift mismatches when runtime `libavcodec` is a newer
/// major/minor release than the build-time headers.
const fn canonical_decoder_name(codec_id: ffmpeg::codec::Id) -> Option<&'static CStr> {
    match codec_id {
        ffmpeg::codec::Id::H264 => Some(c"h264"),
        ffmpeg::codec::Id::VP8 => Some(c"vp8"),
        ffmpeg::codec::Id::VP9 => Some(c"vp9"),
        ffmpeg::codec::Id::HEVC => Some(c"hevc"),
        _ => None,
    }
}

/// How many slice threads `codec_id` is decoded with.
///
/// H.264's `cb.decode` callback can be called directly all the same, which is what
/// libavcodec does unless it uses frame threads: the callback hands out the slices
/// of one picture and returns once all are decoded. The output is that of a single
/// thread, except that libavcodec does not conceal lost slices. Pictures of only
/// one slice are decoded no faster.
///
/// The others are better off with one thread. VP8's rows race against each other,
/// so that a few pixels vary from run to run, and VP9 no longer reports tiles that
/// fail to decode, so that corrupt pictures would count as good ones.
const fn slice_threads(codec_id: ffmpeg::codec::Id) -> c_int {
    match codec_id {
        ffmpeg::codec::Id::H264 => 4,
        _ => 1,
    }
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
        Self::with_slice_threads(codec_id, codec_name, slice_threads(codec_id))
    }

    /// [`Self::new`] with `thread_count` slice threads.
    pub(crate) fn with_slice_threads(
        codec_id: ffmpeg::codec::Id,
        codec_name: &str,
        thread_count: c_int,
    ) -> Result<Self, FfmpegError> {
        ffmpeg::init().map_err(|e| FfmpegError::Unavailable(format!("{codec_name}: {e}")))?;

        // Prefer lookup by canonical decoder name so numeric `AVCodecID` enum
        // shifts across libavcodec versions never open the wrong codec (e.g.
        // `aic` instead of `vp9`).
        let codec_nn = canonical_decoder_name(codec_id)
            .and_then(|name| {
                // SAFETY: `name.as_ptr()` is a static NUL-terminated ASCII string;
                // `avcodec_find_decoder_by_name` returns a static immutable
                // `AVCodec` descriptor or null.
                let raw = unsafe { ffi::avcodec_find_decoder_by_name(name.as_ptr()) };
                ptr::NonNull::new(raw.cast_mut())
            })
            .or_else(|| {
                let raw_id: ffi::AVCodecID = codec_id.into();
                // SAFETY: `avcodec_find_decoder` returns a static immutable `AVCodec`
                // descriptor or null when unsupported.
                let raw = unsafe { ffi::avcodec_find_decoder(raw_id) };
                ptr::NonNull::new(raw.cast_mut())
            })
            .ok_or_else(|| FfmpegError::Unavailable(format!("{codec_name}: decoder not found")))?;
        let codec: *const ffi::AVCodec = codec_nn.as_ptr().cast_const();

        // Only H.264 uses direct decode-order callback dispatch; VP8/VP9 have
        // no B-frame POC reordering and VP9 relies on `send_packet_only` for
        // invisible alt-ref frames.
        // SAFETY: `codec_nn` is non-null and points to libavcodec's static `FFCodec`.
        let direct_decode = if codec_id == ffmpeg::codec::Id::H264 {
            unsafe { resolve_direct_decode_cb(codec_nn) }
        } else {
            None
        };

        // SAFETY: `codec` is a valid non-null `AVCodec` pointer.
        let raw_ctx = unsafe { ffi::avcodec_alloc_context3(codec) };
        if raw_ctx.is_null() {
            return Err(FfmpegError::Unavailable(format!(
                "{codec_name}: avcodec_alloc_context3 failed"
            )));
        }
        let guard = CodecContextPtr(raw_ctx);

        // Configure slice-only threading so frame-level threading never buffers
        // frames out of decode order. For H.264 using
        // `direct_decode`, do NOT set `AV_CODEC_FLAG_LOW_DELAY` so libavcodec
        // maintains a spec-compliant DPB for B-frame reference pictures; delayed
        // output is popped immediately by the 0-length `direct_decode` call.
        // SAFETY: `guard.0` is freshly allocated and exclusively owned before
        // `avcodec_open2` initializes the codec instance.
        unsafe {
            (*guard.0).thread_type = ffi::FF_THREAD_SLICE;
            (*guard.0).thread_count = thread_count;
            if direct_decode.is_none() {
                (*guard.0).flags |= i32::from_ne_bytes(ffi::AV_CODEC_FLAG_LOW_DELAY.to_ne_bytes());
            }
            let ret = ffi::avcodec_open2(guard.0, codec, ptr::null_mut());
            if ret < 0 {
                return Err(FfmpegError::Unavailable(format!(
                    "{codec_name}: avcodec_open2 failed ({ret})"
                )));
            }
        }

        Ok(Self {
            ctx: Mutex::new(guard),
            input: InputPacket(Packet::empty()),
            direct_decode,
        })
    }

    /// Returns whether this decoder uses direct `FFCodec::cb.decode` dispatch
    /// for decode-order delivery (H.264 B-frame support).
    #[must_use]
    pub const fn uses_direct_decode(&self) -> bool {
        self.direct_decode.is_some()
    }

    /// Sends a framed bitstream, the concatenation of `parts`, to the decoder
    /// without expecting a visible output frame (used for VP9 invisible
    /// `show_frame == 0` packets).
    pub fn send_packet_only(&mut self, parts: &[&[u8]]) -> bool {
        if !self.input.fill(parts) {
            return false;
        }
        let packet = &self.input.0;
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
                len = packet.size(),
                "libavcodec send_packet failed"
            );
            return false;
        }
        true
    }

    /// Sends a framed bitstream, the concatenation of `parts`, to the decoder, then
    /// copies the next available frame into `output`. Returns whether a frame was
    /// produced.
    pub fn decode_into(&mut self, output: &mut FrameBuffer, parts: &[&[u8]]) -> bool {
        if let Some(decode_fn) = self.direct_decode {
            return self.decode_direct(decode_fn, output, parts);
        }
        if !self.send_packet_only(parts) {
            return false;
        }
        let Ok(guard) = self.ctx.get_mut() else {
            return false;
        };
        Self::receive_from(guard.0, output)
    }

    /// Decodes one frame in decode order using `FFCodec::cb.decode`.
    ///
    /// Matches C# `FFmpegContext.DecodeFrame`:
    /// if libavcodec holds the newly decoded picture in `delayed_pic` (B-frame
    /// reorder delay, `got_frame == 0`), a 0-length packet immediately pops that
    /// delayed picture without flushing the DPB or entering permanent EOF, and
    /// `has_b_frames` is reset to `0`.
    fn decode_direct(
        &mut self,
        decode_fn: AvCodecDecodeFn,
        output: &mut FrameBuffer,
        parts: &[&[u8]],
    ) -> bool {
        if !self.input.fill(parts) {
            return false;
        }
        let packet = &mut self.input.0;
        let Ok(guard) = self.ctx.get_mut() else {
            return false;
        };
        let ctx = guard.0;
        let mut frame = VideoFrame::empty();
        let mut got_frame: c_int = 0;

        // SAFETY: `ctx` is an opened `AVCodecContext` without frame threads,
        // `frame.as_mut_ptr()` is a freshly allocated `AVFrame`, and
        // `packet.as_mut_ptr()` is a valid `AVPacket` owning the bitstream.
        let mut ret = unsafe {
            use ffmpeg::packet::Mut;
            decode_fn(
                ctx,
                frame.as_mut_ptr(),
                &raw mut got_frame,
                packet.as_mut_ptr(),
            )
        };

        if got_frame == 0 {
            let mut empty_pkt = Packet::empty();
            // SAFETY: Unref any partial output frame, pop the delayed frame via
            // a zero-length packet (preserving H.264 DPB references), and clear
            // `has_b_frames` so the next decoded picture is delivered immediately.
            unsafe {
                use ffmpeg::packet::Mut;
                ffi::av_frame_unref(frame.as_mut_ptr());
                ret = decode_fn(
                    ctx,
                    frame.as_mut_ptr(),
                    &raw mut got_frame,
                    empty_pkt.as_mut_ptr(),
                );
                (*ctx).has_b_frames = 0;
            }
        }

        if got_frame == 0 || ret < 0 {
            tracing::debug!(
                ret,
                got_frame,
                len = packet.size(),
                "libavcodec direct decode produced no frame"
            );
            return false;
        }

        copy_frame(&frame, output)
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
        copy_frame(&frame, output)
    }
}

/// Copies a decoded video frame into a tightly-packed 8-bit YUV 4:2:0
/// [`FrameBuffer`], supporting `YUV420P`, `YUVJ420P`, `GRAY8`, `YUV420P10LE`,
/// `YUV422P`/`YUVJ422P`, and `YUV444P`/`YUVJ444P`, and propagating interlaced
/// frame field flags. Returns `false` if the pixel format is unsupported.
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn copy_frame(frame: &VideoFrame, output: &mut FrameBuffer) -> bool {
    let field = if frame.is_interlaced() {
        ryujinx_graphics_video::surface::FrameField::Interlaced
    } else {
        ryujinx_graphics_video::surface::FrameField::Progressive
    };
    output.set_field(field);

    let frame_height = frame.height() as usize;
    let frame_width = frame.width() as usize;
    let y_height = frame_height.min(output.height());
    let y_width = frame_width.min(output.width());
    let uv_height = frame_height.div_ceil(2).min(output.uv_height());
    let uv_width = frame_width.div_ceil(2).min(output.uv_width());
    let out_width = output.width();
    let out_uv_width = output.uv_width();

    match frame.format() {
        Pixel::YUV420P | Pixel::YUVJ420P => {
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
            true
        }
        Pixel::GRAY8 => {
            let (y_src, y_stride) = (frame.data(0), frame.stride(0));
            copy_plane(
                y_src,
                y_stride,
                output.y_plane_mut(),
                out_width,
                y_width,
                y_height,
            );
            output.u_plane_mut().fill(128);
            output.v_plane_mut().fill(128);
            true
        }
        Pixel::YUV420P10LE => {
            let copy_10bit = |src: &[u8],
                              src_stride: usize,
                              dst: &mut [u8],
                              dst_stride: usize,
                              w: usize,
                              h: usize| {
                for row in 0..h {
                    let srow = &src[row * src_stride..];
                    let drow = &mut dst[row * dst_stride..row * dst_stride + w];
                    for (x, out_px) in drow.iter_mut().enumerate() {
                        let lo = srow.get(x * 2).copied().unwrap_or(0);
                        let hi = srow.get(x * 2 + 1).copied().unwrap_or(0);
                        let sample10 = u16::from_le_bytes([lo, hi]);
                        *out_px = ((sample10 >> 2) & 0xFF) as u8;
                    }
                }
            };
            copy_10bit(
                frame.data(0),
                frame.stride(0),
                output.y_plane_mut(),
                out_width,
                y_width,
                y_height,
            );
            copy_10bit(
                frame.data(1),
                frame.stride(1),
                output.u_plane_mut(),
                out_uv_width,
                uv_width,
                uv_height,
            );
            copy_10bit(
                frame.data(2),
                frame.stride(2),
                output.v_plane_mut(),
                out_uv_width,
                uv_width,
                uv_height,
            );
            true
        }
        Pixel::YUV422P | Pixel::YUVJ422P => {
            copy_plane(
                frame.data(0),
                frame.stride(0),
                output.y_plane_mut(),
                out_width,
                y_width,
                y_height,
            );
            let downsample_v = |src: &[u8], src_stride: usize, dst: &mut [u8]| {
                for y in 0..uv_height {
                    let r0 = (y * 2).min(y_height.saturating_sub(1));
                    let r1 = (r0 + 1).min(y_height.saturating_sub(1));
                    for x in 0..uv_width {
                        let a = u16::from(src.get(r0 * src_stride + x).copied().unwrap_or(128));
                        let b = u16::from(src.get(r1 * src_stride + x).copied().unwrap_or(128));
                        dst[y * out_uv_width + x] = ((a + b + 1) >> 1) as u8;
                    }
                }
            };
            downsample_v(frame.data(1), frame.stride(1), output.u_plane_mut());
            downsample_v(frame.data(2), frame.stride(2), output.v_plane_mut());
            true
        }
        Pixel::YUV444P | Pixel::YUVJ444P => {
            copy_plane(
                frame.data(0),
                frame.stride(0),
                output.y_plane_mut(),
                out_width,
                y_width,
                y_height,
            );
            let downsample_2x2 = |src: &[u8], src_stride: usize, dst: &mut [u8]| {
                for y in 0..uv_height {
                    let r0 = (y * 2).min(y_height.saturating_sub(1));
                    let r1 = (r0 + 1).min(y_height.saturating_sub(1));
                    for x in 0..uv_width {
                        let c0 = (x * 2).min(y_width.saturating_sub(1));
                        let c1 = (c0 + 1).min(y_width.saturating_sub(1));
                        let s00 = u16::from(src.get(r0 * src_stride + c0).copied().unwrap_or(128));
                        let s10 = u16::from(src.get(r0 * src_stride + c1).copied().unwrap_or(128));
                        let s01 = u16::from(src.get(r1 * src_stride + c0).copied().unwrap_or(128));
                        let s11 = u16::from(src.get(r1 * src_stride + c1).copied().unwrap_or(128));
                        dst[y * out_uv_width + x] = ((s00 + s10 + s01 + s11 + 2) >> 2) as u8;
                    }
                }
            };
            downsample_2x2(frame.data(1), frame.stride(1), output.u_plane_mut());
            downsample_2x2(frame.data(2), frame.stride(2), output.v_plane_mut());
            true
        }
        _ => false,
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h264_resolves_direct_decode_cb_on_supported_libavcodec() {
        let dec = FfmpegDecoder::new(ffmpeg::codec::Id::H264, "h264")
            .expect("libavcodec h264 decoder must open");
        // SAFETY: `avcodec_version` is a pure library version query.
        let major = unsafe { ffi::avcodec_version() } >> 16;
        if (60..=62).contains(&major) {
            assert!(
                dec.uses_direct_decode(),
                "H.264 must resolve FFCodec::cb.decode on libavcodec {major}.x"
            );
        }
    }

    /// The bytes past the end of `packet` that libavcodec may read.
    fn padding(packet: &Packet) -> &[u8] {
        let data = packet.data().expect("the packet has a buffer");
        // SAFETY: `av_grow_packet` allocates the padding along with the data.
        unsafe {
            std::slice::from_raw_parts(
                data.as_ptr_range().end,
                ffi::AV_INPUT_BUFFER_PADDING_SIZE as usize,
            )
        }
    }

    #[test]
    fn input_packet_reuses_its_buffer_and_clears_the_padding() {
        let mut input = InputPacket(Packet::empty());
        assert!(input.fill(&[&[0xFF; 1000]]));
        assert!(padding(&input.0).iter().all(|&b| b == 0));
        let buffer = input.0.data().unwrap().as_ptr();

        // The padding now lies where the last bitstream was.
        for len in [10, 500, 0, 998] {
            assert!(input.fill(&[&[1, 2], &[], &vec![0xFF; len]]));
            let data = input.0.data().unwrap();
            assert_eq!(data.as_ptr(), buffer);
            assert_eq!(data[..2], [1, 2]);
            assert_eq!(data[2..], vec![0xFF; len]);
            assert!(padding(&input.0).iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn input_packet_leaves_a_buffer_in_use_alone() {
        use ffmpeg::packet::{Mut, Ref};

        let mut input = InputPacket(Packet::empty());
        assert!(input.fill(&[&[1; 100]]));
        let mut held = Packet::empty();
        // SAFETY: both packets are valid, and `held` is empty.
        let ret = unsafe { ffi::av_packet_ref(held.as_mut_ptr(), input.0.as_ptr()) };
        assert_eq!(ret, 0);

        assert!(input.fill(&[&[2; 50]]));
        assert_eq!(input.0.data().unwrap(), [2; 50]);
        assert_eq!(held.data().unwrap(), [1; 100]);
    }
}
