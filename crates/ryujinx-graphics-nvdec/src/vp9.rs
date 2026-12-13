//! The libavcodec-backed VP9 decoder with NVDEC uncompressed + compressed header
//! reconstruction.
//!
//! Tegra NVDEC strips both the VP9 uncompressed header and the boolean-coded
//! compressed header, delivering parsed [`Vp9PictureSetup`] parameters and raw
//! tile data. [`FfmpegVp9Decoder`] reconstructs a spec-compliant VP9 frame
//! (uncompressed header + compressed header + tile payload) and decodes it via
//! `libavcodec`'s native VP9 decoder.

use crate::application_id::ApplicationId;
use crate::ffmpeg_decoder::{FfmpegDecoder, FfmpegError};
use crate::vp9_picture_info::Vp9PictureSetup;
use ryujinx_graphics_video::decoder::Decoder;
use ryujinx_graphics_video::surface::FrameBuffer;

/// A libavcodec-backed VP9 decoder.
pub struct FfmpegVp9Decoder {
    inner: FfmpegDecoder,
}

impl FfmpegVp9Decoder {
    /// Opens a libavcodec VP9 decoder.
    ///
    /// # Errors
    ///
    /// Returns [`FfmpegError`] if libavcodec cannot initialise or the VP9
    /// decoder is unavailable.
    pub fn new() -> Result<Self, FfmpegError> {
        let codec_id = ApplicationId::Vp9
            .ffmpeg_codec_id()
            .ok_or_else(|| FfmpegError::Unavailable("VP9: no codec id".to_owned()))?;
        Ok(Self {
            inner: FfmpegDecoder::new(codec_id, "VP9")?,
        })
    }

    /// Reconstructs the VP9 uncompressed + compressed headers from `info` and
    /// decodes `tile_bitstream` into `output`.
    pub fn decode(
        &mut self,
        info: &Vp9PictureSetup,
        output: &mut FrameBuffer,
        tile_bitstream: &[u8],
    ) -> bool {
        let frame = reconstruct_vp9_frame(info, tile_bitstream);
        self.inner.decode_into(output, &frame)
    }
}

impl Decoder for FfmpegVp9Decoder {
    fn is_hardware_accelerated(&self) -> bool {
        false
    }
}

/// MSB-first bit writer for VP9 uncompressed headers.
struct BitWriter {
    bytes: Vec<u8>,
    current: u8,
    bit_count: u8,
}

impl BitWriter {
    const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            current: 0,
            bit_count: 0,
        }
    }

    fn write_bit(&mut self, bit: bool) {
        self.current = (self.current << 1) | u8::from(bit);
        self.bit_count += 1;
        if self.bit_count == 8 {
            self.bytes.push(self.current);
            self.current = 0;
            self.bit_count = 0;
        }
    }

    fn write_bits(&mut self, value: u32, count: u8) {
        for shift in (0..count).rev() {
            self.write_bit(((value >> shift) & 1) != 0);
        }
    }

    fn write_signed_delta(&mut self, value: i8, magnitude_bits: u8) {
        if value == 0 {
            self.write_bit(false);
        } else {
            self.write_bit(true);
            let mag = u32::from(value.unsigned_abs());
            self.write_bits(mag, magnitude_bits);
            self.write_bit(value < 0);
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        if self.bit_count > 0 {
            self.current <<= 8 - self.bit_count;
            self.bytes.push(self.current);
        }
        self.bytes
    }
}

/// VP9 boolean arithmetic encoder (VP9 Spec Section 9.2) used to emit the
/// compressed header.
struct BoolEncoder {
    output: Vec<u8>,
    lowvalue: u32,
    range: u32,
    count: i32,
}

impl BoolEncoder {
    fn new() -> Self {
        let mut enc = Self {
            output: Vec::new(),
            lowvalue: 0,
            range: 255,
            count: -24,
        };
        // VP9 `vpx_start_encode` always emits a leading 0 marker bit verified
        // by the range decoder (`libavcodec` checks "Marker bit was set").
        enc.write_bool(false, 128);
        enc
    }

    fn write_bool(&mut self, bit: bool, prob: u8) {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        if bit {
            self.lowvalue += split;
            self.range -= split;
        } else {
            self.range = split;
        }

        let shift = self.range.leading_zeros().saturating_sub(24);
        self.range <<= shift;
        self.count += i32::try_from(shift).unwrap_or(0);

        if self.count >= 0 {
            let offset = shift - u32::try_from(self.count).unwrap_or(0);
            if (self.lowvalue << (offset.saturating_sub(1))) & 0x8000_0000 != 0 {
                // Propagate carry backwards into already-emitted bytes.
                for byte in self.output.iter_mut().rev() {
                    if *byte == 0xFF {
                        *byte = 0;
                    } else {
                        *byte += 1;
                        break;
                    }
                }
            }
            let out_byte = ((self.lowvalue >> (24 - offset)) & 0xFF) as u8;
            self.output.push(out_byte);
            self.lowvalue <<= offset;
            let remaining = u32::try_from(self.count).unwrap_or(0);
            self.lowvalue &= 0x00FF_FFFF;
            self.count -= 8;
            if remaining > 0 {
                self.lowvalue <<= remaining;
            }
        } else {
            self.lowvalue <<= shift;
        }
    }

    fn write_literal(&mut self, value: u32, bits: u8) {
        for shift in (0..bits).rev() {
            self.write_bool(((value >> shift) & 1) != 0, 128);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.write_bool(false, 128);
        }
        self.output
    }
}

/// Computes `(min_log2_tile_cols, max_log2_tile_cols)` per VP9 Spec 6.2.15.
fn tile_col_log2_bounds(width: u16) -> (u8, u8) {
    let mi_cols = u32::from(width).div_ceil(8);
    let sb64_cols = mi_cols.div_ceil(8).max(1);
    let mut min_log2 = 0u8;
    while (64u32 << min_log2) < sb64_cols {
        min_log2 += 1;
    }
    let mut max_log2 = 0u8;
    while (sb64_cols >> (max_log2 + 1)) >= 4 {
        max_log2 += 1;
    }
    (min_log2, max_log2)
}

/// Builds the VP9 boolean-coded compressed header (VP9 Spec Section 6.3).
fn build_compressed_header(info: &Vp9PictureSetup) -> Vec<u8> {
    let mut enc = BoolEncoder::new();
    let tx_mode = if info.lossless {
        0
    } else {
        info.tx_mode.min(4)
    };
    if !info.lossless {
        enc.write_literal(u32::from(tx_mode.min(3)), 2);
        if tx_mode >= 3 {
            enc.write_bool(tx_mode == 4, 128);
        }
        if tx_mode == 4 {
            // No tx_probs overrides (keep frame context probabilities).
            for _ in 0..2 {
                enc.write_bool(false, 252); // 8x8
            }
            for _ in 0..(2 * 2) {
                enc.write_bool(false, 252); // 16x16
            }
            for _ in 0..(2 * 3) {
                enc.write_bool(false, 252); // 32x32
            }
        }
    }

    // coef_probs: one `update_probs` flag per transform size up to max_tx_size.
    let max_tx_size = tx_mode.min(3);
    for _ in 0..=max_tx_size {
        enc.write_bool(false, 128);
    }

    // skip_probs (3 entries) -- present on all frames.
    for _ in 0..3 {
        enc.write_bool(false, 252);
    }

    // Inter-frame probability updates (omitted on keyframes / intra-only).
    if !info.is_key_frame() && !info.is_intra_only() {
        for _ in 0..(7 * 3) {
            enc.write_bool(false, 252); // inter_mode_probs
        }
        if info.interp_filter == 4 {
            for _ in 0..(4 * 2) {
                enc.write_bool(false, 252); // switchable_interp_prob
            }
        }
        for _ in 0..4 {
            enc.write_bool(false, 252); // intra_inter_prob
        }
        // comp_mode (reference_mode: 0=SINGLE, 1=COMPOUND, 2=HYBRID).
        let ref_mode = info.reference_mode.min(2);
        enc.write_bool(ref_mode != 0, 128);
        if ref_mode != 0 {
            enc.write_bool(ref_mode == 2, 128);
        }
        if ref_mode == 2 {
            for _ in 0..5 {
                enc.write_bool(false, 252); // comp_inter_prob
            }
        }
        if ref_mode != 1 {
            for _ in 0..(5 * 2) {
                enc.write_bool(false, 252); // single_ref_prob
            }
        }
        if ref_mode != 0 {
            for _ in 0..5 {
                enc.write_bool(false, 252); // comp_ref_prob
            }
        }
        for _ in 0..(4 * 9) {
            enc.write_bool(false, 252); // y_mode_prob
        }
        for _ in 0..(16 * 3) {
            enc.write_bool(false, 252); // partition_prob
        }
        // mv_probs: joints(3), then per component (sign, classes, class0, bits, class0_fp, fp, hp).
        for _ in 0..3 {
            enc.write_bool(false, 252);
        }
        for _ in 0..2 {
            enc.write_bool(false, 252); // sign
            for _ in 0..10 {
                enc.write_bool(false, 252); // classes
            }
            enc.write_bool(false, 252); // class0
            for _ in 0..10 {
                enc.write_bool(false, 252); // bits
            }
            for _ in 0..(2 * 3) {
                enc.write_bool(false, 252); // class0_fp
            }
            for _ in 0..3 {
                enc.write_bool(false, 252); // fp
            }
            if info.allow_high_precision_mv {
                enc.write_bool(false, 252); // class0_hp
                enc.write_bool(false, 252); // hp
            }
        }
    }

    enc.finish()
}

/// Writes VP9 `segmentation_params` into the uncompressed header bitstream.
fn write_segmentation_params(bw: &mut BitWriter, seg: &crate::vp9_picture_info::Vp9Segmentation) {
    bw.write_bit(seg.enabled);
    if !seg.enabled {
        return;
    }
    bw.write_bit(seg.update_map);
    if seg.update_map {
        for _ in 0..7 {
            bw.write_bit(false);
        }
        bw.write_bit(seg.temporal_update);
        if seg.temporal_update {
            for _ in 0..3 {
                bw.write_bit(false);
            }
        }
    }
    bw.write_bit(true); // segmentation_update_data
    bw.write_bit(seg.abs_delta != 0);
    for idx in 0..8 {
        let mask = seg.feature_mask[idx];
        for (feat, bits, signed) in [
            (0usize, 8u8, true),
            (1, 6, true),
            (2, 2, false),
            (3, 0, false),
        ] {
            let enabled = (mask & (1 << feat)) != 0;
            bw.write_bit(enabled);
            if enabled && bits > 0 {
                let val = seg.feature_data[idx][feat];
                bw.write_bits(u32::from(val.unsigned_abs()), bits);
                if signed {
                    bw.write_bit(val < 0);
                }
            }
        }
    }
}

/// Writes VP9 `tile_info` into the uncompressed header bitstream.
fn write_tile_info(bw: &mut BitWriter, info: &Vp9PictureSetup) {
    let (min_cols, max_cols) = tile_col_log2_bounds(info.width);
    let cols = info.log2_tile_cols.clamp(min_cols, max_cols);
    let mut c = min_cols;
    while c < cols {
        bw.write_bit(true);
        c += 1;
    }
    if cols < max_cols {
        bw.write_bit(false);
    }
    let rows = info.log2_tile_rows.min(2);
    if rows == 0 {
        bw.write_bit(false);
    } else {
        bw.write_bit(true);
        bw.write_bit(rows > 1);
    }
}

/// Reconstructs a full VP9 frame (uncompressed header + compressed header +
/// tile payload) from NVDEC [`Vp9PictureSetup`] and raw `tile_bitstream`.
#[must_use]
pub fn reconstruct_vp9_frame(info: &Vp9PictureSetup, tile_bitstream: &[u8]) -> Vec<u8> {
    let compressed = build_compressed_header(info);
    let mut bw = BitWriter::new();

    let is_key = info.is_key_frame();
    let intra_only = info.is_intra_only();
    let error_resilient = info.is_error_resilient();

    // Uncompressed header prefix (VP9 Spec Section 6.2).
    bw.write_bits(0b10, 2); // frame_marker
    bw.write_bit(false); // profile_low_bit (Profile 0)
    bw.write_bit(false); // profile_high_bit
    bw.write_bit(false); // show_existing_frame
    bw.write_bit(!is_key); // frame_type: 0 = KEY_FRAME, 1 = NON_KEY_FRAME
    bw.write_bit(true); // show_frame
    bw.write_bit(error_resilient);

    if is_key {
        bw.write_bits(0x49_8342, 24);
        bw.write_bits(0, 3);
        bw.write_bit(false);
        bw.write_bits(u32::from(info.width.saturating_sub(1)), 16);
        bw.write_bits(u32::from(info.height.saturating_sub(1)), 16);
        bw.write_bit(false);
    } else {
        if intra_only {
            bw.write_bits(0x49_8342, 24);
            bw.write_bits(0, 3);
            bw.write_bit(false);
        }
        if !error_resilient {
            bw.write_bits(0, 2);
        }
        if intra_only {
            bw.write_bits(0xFF, 8);
            bw.write_bits(u32::from(info.width.saturating_sub(1)), 16);
            bw.write_bits(u32::from(info.height.saturating_sub(1)), 16);
            bw.write_bit(false);
        } else {
            bw.write_bits(0x01, 8);
            for ref_idx in 0..3usize {
                bw.write_bits(u32::try_from(ref_idx).unwrap_or(0), 3);
                bw.write_bit(info.ref_frame_sign_bias[ref_idx + 1] != 0);
            }
            bw.write_bit(false);
            bw.write_bit(false);
            bw.write_bit(false);
            bw.write_bits(u32::from(info.width.saturating_sub(1)), 16);
            bw.write_bits(u32::from(info.height.saturating_sub(1)), 16);
            bw.write_bit(false);
            bw.write_bit(info.allow_high_precision_mv);
            if info.interp_filter == 4 {
                bw.write_bit(true);
            } else {
                bw.write_bit(false);
                bw.write_bits(u32::from(info.interp_filter & 3), 2);
            }
        }
    }

    if !error_resilient {
        bw.write_bit(true); // refresh_frame_context
        bw.write_bit(true); // frame_parallel_decoding_mode
    }
    bw.write_bits(0, 2); // frame_context_idx

    // loop_filter_params
    bw.write_bits(u32::from(info.loop_filter_level & 0x3F), 6);
    bw.write_bits(u32::from(info.sharpness_level & 0x7), 3);
    bw.write_bit(info.mode_ref_delta_enabled);
    if info.mode_ref_delta_enabled {
        bw.write_bit(true);
        for &delta in &info.ref_deltas {
            bw.write_signed_delta(delta, 6);
        }
        for &delta in &info.mode_deltas {
            bw.write_signed_delta(delta, 6);
        }
    }

    // quantization_params
    bw.write_bits(u32::from(info.base_q_index), 8);
    bw.write_signed_delta(info.y_dc_delta_q, 4);
    bw.write_signed_delta(info.uv_dc_delta_q, 4);
    bw.write_signed_delta(info.uv_ac_delta_q, 4);

    write_segmentation_params(&mut bw, &info.segmentation);
    write_tile_info(&mut bw, info);

    let hdr_size = u32::try_from(compressed.len()).unwrap_or(0);
    bw.write_bits(hdr_size, 16);

    let mut frame = bw.into_bytes();
    frame.extend_from_slice(&compressed);
    frame.extend_from_slice(tile_bitstream);
    frame
}

#[cfg(test)]
mod tests {
    use super::FfmpegVp9Decoder;
    use crate::vp9_picture_info::{Vp9PictureSetup, Vp9Segmentation, frame_flags};
    use ryujinx_graphics_video::surface::{FrameBuffer, Surface};

    /// Real 64x64 red VP9 keyframe generated by libvpx-vp9 (18B uncompressed +
    /// 3B compressed header + 22B raw tile payload).
    const RED_VP9: &[u8] = include_bytes!("../tests/fixtures/red_64x64.vp9");

    #[test]
    fn reconstructs_and_decodes_real_vp9_keyframe() {
        let tiles = &RED_VP9[21..];
        let info = Vp9PictureSetup {
            bitstream_size: u32::try_from(tiles.len()).unwrap(),
            width: 64,
            height: 64,
            flags: frame_flags::IS_KEY_FRAME,
            ref_frame_sign_bias: [0; 4],
            loop_filter_level: 0,
            sharpness_level: 0,
            base_q_index: 33,
            y_dc_delta_q: 0,
            uv_ac_delta_q: 0,
            uv_dc_delta_q: 0,
            lossless: false,
            tx_mode: 3, // ALLOW_32X32 (matches fixture compressed header 0x60 = 0b0_110_0000)
            allow_high_precision_mv: false,
            interp_filter: 0,
            reference_mode: 0,
            log2_tile_cols: 0,
            log2_tile_rows: 0,
            segmentation: Vp9Segmentation::default(),
            mode_ref_delta_enabled: true,
            ref_deltas: [1, 0, -1, -1],
            mode_deltas: [0, 0],
        };

        let mut decoder = FfmpegVp9Decoder::new().expect("open VP9 decoder");
        let mut out = FrameBuffer::new(64, 64);
        for frame_idx in 0..3 {
            assert!(
                decoder.decode(&info, &mut out, tiles),
                "VP9 keyframe {frame_idx} must decode cleanly"
            );
            let luma = out.y_plane()[0];
            assert_ne!(
                luma, 0,
                "decoded VP9 luma should be non-zero for a red frame"
            );
            assert!(out.y_plane().iter().all(|&p| p.abs_diff(luma) <= 2));
        }
    }
}
