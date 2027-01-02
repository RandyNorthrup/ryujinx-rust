// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The libavcodec-backed VP9 decoder with NVDEC uncompressed + compressed header
//! reconstruction.
//!
//! Tegra NVDEC strips both the VP9 uncompressed header and the boolean-coded
//! compressed header, delivering parsed [`Vp9PictureSetup`] parameters, the
//! guest's updated [`Vp9EntropyProbs`] table (`Vp9SetProbTabBufOffset`), and
//! raw tile data. [`FfmpegVp9Decoder`] tracks the 8-slot VP9 reference-frame
//! pool (keyed by guest luma surface address) and frame-context probabilities,
//! reconstructs a spec-compliant VP9 frame (uncompressed header + compressed
//! header with probability diffs + tile payload), and decodes it via
//! `libavcodec`'s native VP9 decoder.

use crate::application_id::ApplicationId;
use crate::ffmpeg_decoder::{FfmpegDecoder, FfmpegError};
use crate::vp9_picture_info::{Vp9EntropyProbs, Vp9PictureSetup, Vp9Segmentation};
use ryujinx_graphics_video::decoder::Decoder;
use ryujinx_graphics_video::surface::FrameBuffer;

/// Probability used for differential probability-update flags in VP9
/// compressed headers (`DIFF_UPDATE_PROB`).
const DIFF_UPDATE_PROB: u8 = 252;

/// VP9 probability remapping lookup table (VP9 Bitstream Specification
/// Section 6.3.5 / BSD-3-Clause `libvpx` `vp9_prob_diff_update_savings_search`).
const MAP_LUT: [u8; 254] = [
    20, 21, 22, 23, 24, 25, 0, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 1, 38, 39, 40, 41,
    42, 43, 44, 45, 46, 47, 48, 49, 2, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 3, 62, 63,
    64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 4, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 5,
    86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 6, 98, 99, 100, 101, 102, 103, 104, 105, 106,
    107, 108, 109, 7, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 8, 122, 123, 124,
    125, 126, 127, 128, 129, 130, 131, 132, 133, 9, 134, 135, 136, 137, 138, 139, 140, 141, 142,
    143, 144, 145, 10, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 11, 158, 159,
    160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 12, 170, 171, 172, 173, 174, 175, 176, 177,
    178, 179, 180, 181, 13, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 14, 194,
    195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 15, 206, 207, 208, 209, 210, 211, 212,
    213, 214, 215, 216, 217, 16, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 17,
    230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 18, 242, 243, 244, 245, 246, 247,
    248, 249, 250, 251, 252, 253, 19,
];

/// Minimal valid 64x64 VP9 invisible (`show_frame = 0`) `intra_only` packet
/// with `refresh_frame_flags = 0x00`, `reset_frame_context = 0`,
/// `refresh_frame_context = 0`, and `frame_context_idx = 3`.
///
/// Emitting this barrier before an inter frame whose Tegra NVDEC flags report
/// `use_prev_frame_mvs() == false` (for example `LastShowFrame == 0` right
/// after a hidden `AltRef` frame) forces `libavcodec` to set
/// `last_frame_invisible = true` so `use_last_frame_mvs` evaluates to `false`
/// — without disturbing any of the 8 DPB slots, `frame_contexts[0]`, or the
/// upcoming frame's `ref_frame_sign_bias`.
const INVISIBLE_MV_BARRIER_FRAME: [u8; 40] = [
    0x84, 0x89, 0x30, 0x68, 0x40, 0x00, 0x07, 0xE0, 0x07, 0xE7, 0x00, 0x08, 0x40, 0x00, 0x06, 0x60,
    0x00, 0x00, 0x67, 0x3F, 0xFF, 0xFE, 0x69, 0x95, 0xFF, 0xFF, 0xFF, 0xFE, 0x99, 0x6B, 0xFF, 0xFF,
    0xFF, 0xFF, 0x62, 0x98, 0x1D, 0x44, 0xC0, 0x00,
];

/// The headers rebuilt for a VP9 frame, whose buffers are reused for the next.
#[derive(Default)]
struct FrameHeaders {
    uncompressed: Vec<u8>,
    compressed: Vec<u8>,
}

/// A libavcodec-backed VP9 decoder with stateful DPB slot tracking and
/// frame-context probability synchronization.
pub struct FfmpegVp9Decoder {
    inner: FfmpegDecoder,
    lf_ref_deltas: [i8; 4],
    lf_mode_deltas: [i8; 2],
    /// Guest luma surface address currently stored in each of `libavcodec`'s 8
    /// VP9 reference-frame slots (`0..8`). Only a keyframe leaves an address in
    /// more than one slot; those copies are dropped once it is written again.
    slot_luma_addr: [u64; 8],
    /// Monotonic frame stamp when each DPB slot was last written or referenced.
    slot_last_used: [u64; 8],
    /// Whether each DPB slot holds a decoded frame in `libavcodec`.
    slot_valid: [bool; 8],
    /// Whether the most recently decoded frame in `libavcodec` was a visible,
    /// non-key, non-intra-only frame that `libavcodec` would consider eligible
    /// for `use_last_frame_mvs` on the next same-sized inter frame.
    last_frame_can_supply_mvs: bool,
    /// Dimensions `(width, height)` of the most recently decoded frame.
    last_frame_dims: (u16, u16),
    frame_counter: u64,
    /// References whose guest surface was in no DPB slot.
    reference_misses: u64,
    headers: FrameHeaders,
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
            lf_ref_deltas: [1, 0, -1, -1],
            lf_mode_deltas: [0, 0],
            slot_luma_addr: [0; 8],
            slot_last_used: [0; 8],
            slot_valid: [false; 8],
            last_frame_can_supply_mvs: false,
            last_frame_dims: (0, 0),
            frame_counter: 0,
            reference_misses: 0,
            headers: FrameHeaders::default(),
        })
    }

    /// Returns the number of VP9 frames submitted so far.
    #[must_use]
    pub const fn frame_counter(&self) -> u64 {
        self.frame_counter
    }

    /// Reconstructs the VP9 uncompressed + compressed headers from `info`
    /// (with default entropy probabilities) and decodes `tile_bitstream` into
    /// `output`.
    pub fn decode(
        &mut self,
        info: &Vp9PictureSetup,
        output: &mut FrameBuffer,
        tile_bitstream: &[u8],
    ) -> bool {
        self.decode_with_state(info, None, [0; 4], output, tile_bitstream)
    }

    /// Reconstructs the VP9 uncompressed + compressed headers using the guest's
    /// NVDEC `entropy` table (when provided) and `[last, golden, alt, current]`
    /// guest luma surface addresses, then decodes `tile_bitstream` into `output`.
    pub fn decode_with_state(
        &mut self,
        info: &Vp9PictureSetup,
        entropy: Option<&Vp9EntropyProbs>,
        luma_addrs: [u64; 4],
        output: &mut FrameBuffer,
        tile_bitstream: &[u8],
    ) -> bool {
        self.frame_counter += 1;
        let stamp = self.frame_counter;
        let is_key = info.is_key_frame();
        let intra_only = !is_key && info.is_intra_only();
        let effective_error_resilient = info.is_error_resilient();

        // If `libavcodec` would enable `use_last_frame_mvs` for this inter
        // frame (because we decoded the previous frame synchronously with
        // `show_frame = 1`), yet Tegra NVDEC flags report
        // `use_prev_frame_mvs() == false` (e.g. `LastShowFrame == 0` after a
        // hidden AltRef frame), emit a 40-byte invisible `intra_only` barrier
        // so `libavcodec` disables `use_last_frame_mvs` without touching any
        // DPB reference slot, `frame_contexts[0]`, or `ref_frame_sign_bias`.
        let libav_would_use_prev_mvs = !is_key
            && !intra_only
            && !effective_error_resilient
            && self.last_frame_can_supply_mvs
            && self.last_frame_dims == (info.width, info.height);
        if libav_would_use_prev_mvs
            && !info.use_prev_frame_mvs()
            && self.inner.send_packet_only(&[&INVISIBLE_MV_BARRIER_FRAME])
        {
            // `intra_only` runs `setup_past_independence()`, resetting
            // loop-filter deltas in `libavcodec` while leaving `frame_contexts[0]`
            // and all 8 DPB slots intact.
            self.lf_ref_deltas = [1, 0, -1, -1];
            self.lf_mode_deltas = [0, 0];
            self.last_frame_can_supply_mvs = false;
            self.last_frame_dims = (64, 64);
        }

        // Because we emit `refresh_frame_context = 0` on every frame,
        // `libavcodec`'s `frame_contexts[0]` always stays at `vp9_default()`.
        // Diffing directly against `vp9_default()` ensures every frame gets its
        // exact guest entropy table — including even default MV probabilities
        // that cannot be restored via 7-bit odd `(v << 1) | 1` MV updates when
        // switching between multiple VP9 frame-context slots (e.g. AltRef vs
        // visible frames).
        let mut working_probs = Vp9EntropyProbs::vp9_default();
        let working_ref_deltas = if is_key || intra_only || effective_error_resilient {
            [1i8, 0, -1, -1]
        } else {
            self.lf_ref_deltas
        };
        let working_mode_deltas = if is_key || intra_only || effective_error_resilient {
            [0i8, 0]
        } else {
            self.lf_mode_deltas
        };

        let target_probs = entropy.cloned().unwrap_or_else(|| working_probs.clone());

        // Map [Last, Golden, AltRef] guest luma addresses to `libavcodec`'s 8
        // VP9 reference slots, and choose a write slot that does not clobber
        // any active reference of the current frame.
        let (ref_slots, write_slot) = if is_key {
            ([0u8, 1, 2], 0u8)
        } else {
            let mut refs = [0u8; 3];
            let fallback = self
                .slot_valid
                .iter()
                .position(|&v| v)
                .map_or(0u8, |i| u8::try_from(i).unwrap_or(0));
            for (r, slot_out) in refs.iter_mut().enumerate() {
                let addr = luma_addrs[r];
                let found = self.find_slot(addr);
                if found.is_none() && addr != 0 {
                    self.reference_misses += 1;
                    if self.reference_misses.is_power_of_two() {
                        tracing::warn!(
                            reference = r,
                            addr = format_args!("{addr:#x}"),
                            fallback,
                            misses = self.reference_misses,
                            "NVDEC VP9: reference surface was never decoded"
                        );
                    }
                }
                let chosen = found.map_or(fallback, |s| u8::try_from(s).unwrap_or(fallback));
                *slot_out = chosen;
                self.slot_last_used[usize::from(chosen)] = stamp;
            }
            let curr = luma_addrs[3];
            let write = self.choose_write_slot(curr, refs);
            (refs, write)
        };

        let show_frame = !intra_only;
        reconstruct_vp9_headers(
            info,
            &target_probs,
            &mut working_probs,
            working_ref_deltas,
            working_mode_deltas,
            show_frame,
            effective_error_resilient,
            1u8 << write_slot,
            ref_slots,
            &mut self.headers,
        );
        let frame = [
            &self.headers.uncompressed,
            &self.headers.compressed,
            tile_bitstream,
        ];

        let produced = if intra_only {
            // VP9 spec mandates `show_frame == 0` for `intra_only` frames, so
            // decode into `write_slot` and immediately emit it via a 1-byte
            // `show_existing_frame` packet without disturbing other slots.
            let _ = self.inner.send_packet_only(&frame);
            let show_existing = [0x88u8 | (write_slot & 7)];
            self.inner.decode_into(output, &[&show_existing])
        } else {
            self.inner.decode_into(output, &frame)
        };

        if produced {
            if info.mode_ref_delta_enabled {
                self.lf_ref_deltas = info.ref_deltas;
                self.lf_mode_deltas = info.mode_deltas;
            } else if is_key || intra_only || effective_error_resilient {
                self.lf_ref_deltas = working_ref_deltas;
                self.lf_mode_deltas = working_mode_deltas;
            }
            self.last_frame_can_supply_mvs = !is_key && !intra_only;
            self.last_frame_dims = (info.width, info.height);
            let curr = luma_addrs[3];
            if is_key {
                self.slot_luma_addr = [curr; 8];
                self.slot_last_used = [stamp; 8];
                self.slot_valid = [true; 8];
            } else {
                self.record_refresh(usize::from(write_slot), curr, stamp);
            }
        }

        produced
    }

    /// The DPB slot holding the frame decoded into guest surface `addr`, if any.
    fn find_slot(&self, addr: u64) -> Option<usize> {
        (0..8).find(|&s| addr != 0 && self.slot_valid[s] && self.slot_luma_addr[s] == addr)
    }

    /// Records that DPB slot `slot` now holds the frame in guest surface `addr`.
    /// Any other slot claiming that surface holds a frame it no longer contains.
    fn record_refresh(&mut self, slot: usize, addr: u64, stamp: u64) {
        for s in 0..8 {
            if s != slot && addr != 0 && self.slot_luma_addr[s] == addr {
                self.slot_luma_addr[s] = 0;
                self.slot_valid[s] = false;
            }
        }
        self.slot_luma_addr[slot] = addr;
        self.slot_last_used[slot] = stamp;
        self.slot_valid[slot] = true;
    }

    /// Selects a DPB slot (`0..8`) to refresh with the newly decoded frame,
    /// avoiding any slot referenced by the current frame (`refs`).
    fn choose_write_slot(&self, curr_luma: u64, refs: [u8; 3]) -> u8 {
        let is_active_ref = |s: usize| {
            let su = u8::try_from(s).unwrap_or(0);
            refs.contains(&su)
        };
        // If `curr_luma` already sits in a non-active slot, overwrite it in place.
        if curr_luma != 0 {
            if let Some(s) =
                (0..8).find(|&s| !is_active_ref(s) && self.slot_luma_addr[s] == curr_luma)
            {
                return u8::try_from(s).unwrap_or(0);
            }
        }
        // Prefer an unused slot first.
        if let Some(s) = (0..8).find(|&s| !is_active_ref(s) && !self.slot_valid[s]) {
            return u8::try_from(s).unwrap_or(0);
        }
        // Otherwise evict the least-recently-used non-active slot.
        let mut best_slot = 0usize;
        let mut best_stamp = u64::MAX;
        for (s, &last_used) in self.slot_last_used.iter().enumerate() {
            if !is_active_ref(s) && last_used < best_stamp {
                best_stamp = last_used;
                best_slot = s;
            }
        }
        u8::try_from(best_slot).unwrap_or(0)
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
    /// Creates a writer that replaces the contents of `bytes`.
    fn new(mut bytes: Vec<u8>) -> Self {
        bytes.clear();
        Self {
            bytes,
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

    /// Writes a VP9 signed value as `magnitude (magnitude_bits)` followed by
    /// `sign (1 bit)` (`1` = negative).
    fn write_signed_mag_sign(&mut self, value: i8, magnitude_bits: u8) {
        let mag = u32::from(value.unsigned_abs());
        self.write_bits(mag, magnitude_bits);
        self.write_bit(value < 0);
    }

    /// Writes a VP9 `delta_q`: `0` if zero, else `1` + magnitude + sign bit.
    fn write_delta_q(&mut self, value: i8) {
        if value == 0 {
            self.write_bit(false);
        } else {
            self.write_bit(true);
            self.write_signed_mag_sign(value, 4);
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
    /// Creates an encoder that replaces the contents of `output`.
    fn new(mut output: Vec<u8>) -> Self {
        output.clear();
        let mut enc = Self {
            output,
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

    fn write_less_than(&mut self, value: u32, test: u32) -> bool {
        let is_lt = value < test;
        self.write_bool(!is_lt, 128);
        is_lt
    }

    fn encode_term_sub_exp(&mut self, mut value: u32) {
        const SIZE: u8 = 8;
        const MASK: u32 = (1u32 << SIZE) - 191;
        if self.write_less_than(value, 16) {
            self.write_literal(value, 4);
        } else if self.write_less_than(value, 32) {
            self.write_literal(value - 16, 4);
        } else if self.write_less_than(value, 64) {
            self.write_literal(value - 32, 5);
        } else {
            value -= 64;
            if value < MASK {
                self.write_literal(value, SIZE - 1);
            } else {
                let delta = value - MASK;
                self.write_literal((delta >> 1) + MASK, SIZE - 1);
                self.write_literal(delta & 1, 1);
            }
        }
    }

    fn write_prob_update(&mut self, new_prob: u8, old_prob: &mut u8) {
        let update = new_prob != *old_prob && new_prob != 0;
        self.write_bool(update, DIFF_UPDATE_PROB);
        if update {
            let delta = remap_probability(new_prob, *old_prob);
            self.encode_term_sub_exp(delta);
            *old_prob = new_prob;
        }
    }

    fn write_prob_slice(&mut self, new_probs: &[u8], old_probs: &mut [u8]) {
        for (&new_p, old_p) in new_probs.iter().zip(old_probs.iter_mut()) {
            self.write_prob_update(new_p, old_p);
        }
    }

    fn write_prob_aligned4(&mut self, new_probs: &[u8], old_probs: &mut [u8]) {
        for (new_c, old_c) in new_probs.chunks_exact(4).zip(old_probs.chunks_exact_mut(4)) {
            self.write_prob_update(new_c[0], &mut old_c[0]);
            self.write_prob_update(new_c[1], &mut old_c[1]);
            self.write_prob_update(new_c[2], &mut old_c[2]);
        }
    }

    fn write_mv_prob_update(&mut self, new_prob: u8, old_prob: &mut u8) {
        // VP9 Spec 6.3.13 decodes the 7-bit literal as `(v << 1) | 1` (always odd).
        // Default MV probabilities are even (e.g. joints=[32, 64, 96]), so we
        // MUST compare `new_prob != *old_prob` first to avoid spuriously
        // updating unchanged even defaults to `default | 1`.
        let coded = new_prob | 1;
        let update = new_prob != *old_prob && coded != *old_prob && new_prob != 0;
        self.write_bool(update, DIFF_UPDATE_PROB);
        if update {
            self.write_literal(u32::from(new_prob >> 1), 7);
            *old_prob = coded;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.write_bool(false, 128);
        }
        self.output
    }
}

/// VP9 Spec Section 6.3.6 probability recentering.
const fn recenter_non_neg(new_prob: i32, old_prob: i32) -> i32 {
    if new_prob > old_prob * 2 {
        new_prob
    } else if new_prob >= old_prob {
        (new_prob - old_prob) * 2
    } else {
        (old_prob - new_prob) * 2 - 1
    }
}

/// VP9 Spec Section 6.3.5 inverse probability remap for differential coding.
fn remap_probability(new_prob: u8, old_prob: u8) -> u32 {
    let n = i32::from(new_prob.max(1)) - 1;
    let o = i32::from(old_prob.max(1)) - 1;
    let recentered = if o * 2 <= 0xFF {
        recenter_non_neg(n, o) - 1
    } else {
        recenter_non_neg(0xFE - n, 0xFE - o) - 1
    };
    let idx = usize::try_from(recentered.clamp(0, 253)).unwrap_or(0);
    u32::from(MAP_LUT[idx])
}

/// Writes VP9 `coef_probs` differential updates (`tx_size = 0..=max_tx_size`).
fn write_coef_prob_updates(
    enc: &mut BoolEncoder,
    max_tx_size: u8,
    new_probs: &[u8; 1728],
    old_probs: &mut [u8; 1728],
) {
    const BLOCK_BYTES: usize = 2 * 2 * 6 * 6 * 3;
    let max_idx = usize::from(max_tx_size.min(3));
    for block_idx in 0..=max_idx {
        let base = block_idx * BLOCK_BYTES;
        let mut update = false;
        let mut check_idx = base;
        'scan: for _plane in 0..2 {
            for _ref_type in 0..2 {
                for band in 0..6 {
                    for ctx in 0..6 {
                        if band != 0 || ctx < 3 {
                            for k in 0..3 {
                                let np = new_probs[check_idx + k];
                                if np != old_probs[check_idx + k] && np != 0 {
                                    update = true;
                                    break 'scan;
                                }
                            }
                        }
                        check_idx += 3;
                    }
                }
            }
        }
        enc.write_bool(update, 128);
        if update {
            let mut idx = base;
            for _plane in 0..2 {
                for _ref_type in 0..2 {
                    for band in 0..6 {
                        for ctx in 0..6 {
                            if band != 0 || ctx < 3 {
                                enc.write_prob_update(new_probs[idx], &mut old_probs[idx]);
                                enc.write_prob_update(new_probs[idx + 1], &mut old_probs[idx + 1]);
                                enc.write_prob_update(new_probs[idx + 2], &mut old_probs[idx + 2]);
                            }
                            idx += 3;
                        }
                    }
                }
            }
        }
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

/// Builds the VP9 boolean-coded compressed header (VP9 Spec Section 6.3) in
/// `output`, mutating `old_probs` in-place to reflect the exact probability values
/// that `libavcodec` will hold after parsing this compressed header.
fn build_compressed_header(
    info: &Vp9PictureSetup,
    new_probs: &Vp9EntropyProbs,
    old_probs: &mut Vp9EntropyProbs,
    output: Vec<u8>,
) -> Vec<u8> {
    let mut enc = BoolEncoder::new(output);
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
            enc.write_prob_slice(&new_probs.tx_8x8_prob, &mut old_probs.tx_8x8_prob);
            enc.write_prob_slice(&new_probs.tx_16x16_prob, &mut old_probs.tx_16x16_prob);
            enc.write_prob_slice(&new_probs.tx_32x32_prob, &mut old_probs.tx_32x32_prob);
        }
    }

    write_coef_prob_updates(
        &mut enc,
        tx_mode.min(3),
        &new_probs.coef_probs,
        &mut old_probs.coef_probs,
    );
    enc.write_prob_slice(&new_probs.skip_probs, &mut old_probs.skip_probs);

    // Inter-frame probability updates (omitted on keyframes / intra-only).
    if !info.is_key_frame() && !info.is_intra_only() {
        enc.write_prob_aligned4(&new_probs.inter_mode_prob, &mut old_probs.inter_mode_prob);
        if info.interp_filter == 4 {
            enc.write_prob_slice(
                &new_probs.switchable_interp_prob,
                &mut old_probs.switchable_interp_prob,
            );
        }
        enc.write_prob_slice(&new_probs.intra_inter_prob, &mut old_probs.intra_inter_prob);

        // `frame_reference_mode` (VP9 Spec 6.3.1): only coded when reference
        // sign biases allow compound inter prediction.
        let allow_comp_inter = (info.ref_frame_sign_bias[1] & 1)
            != (info.ref_frame_sign_bias[2] & 1)
            || (info.ref_frame_sign_bias[1] & 1) != (info.ref_frame_sign_bias[3] & 1);
        let ref_mode = if allow_comp_inter {
            let mode = info.reference_mode.min(2);
            enc.write_bool(mode != 0, 128);
            if mode != 0 {
                enc.write_bool(mode == 2, 128);
            }
            mode
        } else {
            0
        };

        if ref_mode == 2 {
            enc.write_prob_slice(&new_probs.comp_inter_prob, &mut old_probs.comp_inter_prob);
        }
        if ref_mode != 1 {
            enc.write_prob_slice(&new_probs.single_ref_prob, &mut old_probs.single_ref_prob);
        }
        if ref_mode != 0 {
            enc.write_prob_slice(&new_probs.comp_ref_prob, &mut old_probs.comp_ref_prob);
        }

        enc.write_prob_slice(&new_probs.y_mode_prob, &mut old_probs.y_mode_prob);
        enc.write_prob_aligned4(&new_probs.partition_prob, &mut old_probs.partition_prob);

        // `mv_probs` (VP9 Spec 6.3.13): joints, then per-component
        // (sign, classes, class0, bits), then per-component (class0_fr, fr),
        // then (if high-precision) per-component (class0_hp, hp).
        for i in 0..3 {
            enc.write_mv_prob_update(new_probs.joints[i], &mut old_probs.joints[i]);
        }
        for comp in 0..2 {
            enc.write_mv_prob_update(new_probs.sign[comp], &mut old_probs.sign[comp]);
            for j in 0..10 {
                let idx = comp * 10 + j;
                enc.write_mv_prob_update(new_probs.classes[idx], &mut old_probs.classes[idx]);
            }
            enc.write_mv_prob_update(new_probs.class_0[comp], &mut old_probs.class_0[comp]);
            for j in 0..10 {
                let idx = comp * 10 + j;
                enc.write_mv_prob_update(new_probs.prob_bits[idx], &mut old_probs.prob_bits[idx]);
            }
        }
        for comp in 0..2 {
            for j in 0..6 {
                let idx = comp * 6 + j;
                enc.write_mv_prob_update(new_probs.class_0_fr[idx], &mut old_probs.class_0_fr[idx]);
            }
            for j in 0..3 {
                let idx = comp * 3 + j;
                enc.write_mv_prob_update(new_probs.fr[idx], &mut old_probs.fr[idx]);
            }
        }
        if info.allow_high_precision_mv {
            for comp in 0..2 {
                enc.write_mv_prob_update(
                    new_probs.class_0_hp[comp],
                    &mut old_probs.class_0_hp[comp],
                );
                enc.write_mv_prob_update(
                    new_probs.high_precision[comp],
                    &mut old_probs.high_precision[comp],
                );
            }
        }
    }

    enc.finish()
}

/// Writes VP9 `segmentation_params` into the uncompressed header bitstream.
fn write_segmentation_params(bw: &mut BitWriter, seg: &Vp9Segmentation, probs: &Vp9EntropyProbs) {
    bw.write_bit(seg.enabled);
    if !seg.enabled {
        return;
    }
    bw.write_bit(seg.update_map);
    if seg.update_map {
        for &prob in &probs.mb_segment_tree_probs {
            let coded = prob != 255;
            bw.write_bit(coded);
            if coded {
                bw.write_bits(u32::from(prob), 8);
            }
        }
        bw.write_bit(seg.temporal_update);
        if seg.temporal_update {
            for &prob in &probs.segment_pred_probs {
                let coded = prob != 255;
                bw.write_bit(coded);
                if coded {
                    bw.write_bits(u32::from(prob), 8);
                }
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
/// tile payload) from NVDEC [`Vp9PictureSetup`] and raw `tile_bitstream`,
/// assuming default frame-context probabilities.
#[must_use]
pub fn reconstruct_vp9_frame(info: &Vp9PictureSetup, tile_bitstream: &[u8]) -> Vec<u8> {
    let defaults = Vp9EntropyProbs::vp9_default();
    let mut working = defaults.clone();
    let mut headers = FrameHeaders::default();
    reconstruct_vp9_headers(
        info,
        &defaults,
        &mut working,
        [1, 0, -1, -1],
        [0, 0],
        info.is_key_frame() || !info.is_intra_only(),
        info.is_error_resilient(),
        0x01,
        [0, 1, 2],
        &mut headers,
    );
    [&headers.uncompressed, &headers.compressed, tile_bitstream].concat()
}

/// Maps NVDEC's (libvpx's) interpolation filter enum to the `raw_interpolation_filter`
/// literal (VP9 Spec Section 7.2.7), which has regular (`0`) and smooth (`1`) swapped.
const fn interp_filter_literal(interp_filter: u8) -> u8 {
    let filter = interp_filter & 3;
    filter ^ (filter <= 1) as u8
}

/// Stateful VP9 header reconstructor used by [`FfmpegVp9Decoder`].
#[allow(clippy::too_many_arguments)]
fn reconstruct_vp9_headers(
    info: &Vp9PictureSetup,
    new_probs: &Vp9EntropyProbs,
    old_probs: &mut Vp9EntropyProbs,
    old_ref_deltas: [i8; 4],
    old_mode_deltas: [i8; 2],
    show_frame: bool,
    error_resilient: bool,
    refresh_frame_flags: u8,
    ref_frame_idx: [u8; 3],
    headers: &mut FrameHeaders,
) {
    let compressed = std::mem::take(&mut headers.compressed);
    headers.compressed = build_compressed_header(info, new_probs, old_probs, compressed);
    let mut bw = BitWriter::new(std::mem::take(&mut headers.uncompressed));

    let is_key = info.is_key_frame();
    let intra_only = !is_key && info.is_intra_only();

    // Uncompressed header prefix (VP9 Spec Section 6.2).
    bw.write_bits(0b10, 2); // frame_marker
    bw.write_bit(false); // profile_low_bit (Profile 0)
    bw.write_bit(false); // profile_high_bit
    bw.write_bit(false); // show_existing_frame
    bw.write_bit(!is_key); // frame_type: 0 = KEY_FRAME, 1 = NON_KEY_FRAME
    bw.write_bit(show_frame);
    bw.write_bit(error_resilient);

    if is_key {
        bw.write_bits(0x49_8342, 24);
        bw.write_bits(0, 3); // color_space
        bw.write_bit(false); // color_range
        bw.write_bits(u32::from(info.width.saturating_sub(1)), 16);
        bw.write_bits(u32::from(info.height.saturating_sub(1)), 16);
        bw.write_bit(false); // render_and_frame_size_different
    } else {
        if !show_frame {
            bw.write_bit(intra_only);
        }
        if !error_resilient {
            bw.write_bits(0, 2); // reset_frame_context
        }
        if intra_only {
            bw.write_bits(0x49_8342, 24);
            // Profile 0 intra-only frames omit color_config per VP9 Spec 6.2.2.
            bw.write_bits(u32::from(refresh_frame_flags), 8);
            bw.write_bits(u32::from(info.width.saturating_sub(1)), 16);
            bw.write_bits(u32::from(info.height.saturating_sub(1)), 16);
            bw.write_bit(false);
        } else {
            bw.write_bits(u32::from(refresh_frame_flags), 8);
            for ref_i in 0..3usize {
                bw.write_bits(u32::from(ref_frame_idx[ref_i] & 7), 3);
                bw.write_bit(info.ref_frame_sign_bias[ref_i + 1] != 0);
            }
            // frame_size_with_refs: explicitly write dimensions so reference
            // resolution changes never mismatch.
            bw.write_bit(false);
            bw.write_bit(false);
            bw.write_bit(false);
            bw.write_bits(u32::from(info.width.saturating_sub(1)), 16);
            bw.write_bits(u32::from(info.height.saturating_sub(1)), 16);
            bw.write_bit(false); // render_and_frame_size_different
            bw.write_bit(info.allow_high_precision_mv);
            if info.interp_filter == 4 {
                bw.write_bit(true);
            } else {
                bw.write_bit(false);
                bw.write_bits(u32::from(interp_filter_literal(info.interp_filter)), 2);
            }
        }
    }

    if !error_resilient {
        bw.write_bit(false); // refresh_frame_context: keep slot 0 at vp9_default()
        bw.write_bit(true); // frame_parallel_decoding_mode
    }
    bw.write_bits(0, 2); // frame_context_idx

    // loop_filter_params (VP9 Spec Section 6.2.8).
    bw.write_bits(u32::from(info.loop_filter_level & 0x3F), 6);
    bw.write_bits(u32::from(info.sharpness_level & 0x7), 3);
    bw.write_bit(info.mode_ref_delta_enabled);
    if info.mode_ref_delta_enabled {
        let needs_update = info.ref_deltas != old_ref_deltas || info.mode_deltas != old_mode_deltas;
        bw.write_bit(needs_update);
        if needs_update {
            for (&delta, &old) in info.ref_deltas.iter().zip(old_ref_deltas.iter()) {
                let changed = delta != old;
                bw.write_bit(changed);
                if changed {
                    bw.write_signed_mag_sign(delta, 6);
                }
            }
            for (&delta, &old) in info.mode_deltas.iter().zip(old_mode_deltas.iter()) {
                let changed = delta != old;
                bw.write_bit(changed);
                if changed {
                    bw.write_signed_mag_sign(delta, 6);
                }
            }
        }
    }

    // quantization_params (VP9 Spec Section 6.2.9).
    bw.write_bits(u32::from(info.base_q_index), 8);
    bw.write_delta_q(info.y_dc_delta_q);
    bw.write_delta_q(info.uv_dc_delta_q);
    bw.write_delta_q(info.uv_ac_delta_q);

    write_segmentation_params(&mut bw, &info.segmentation, new_probs);
    write_tile_info(&mut bw, info);

    let hdr_size = u32::try_from(headers.compressed.len()).unwrap_or(0);
    bw.write_bits(hdr_size, 16);

    headers.uncompressed = bw.into_bytes();
}

#[cfg(test)]
mod tests {
    use super::{FfmpegVp9Decoder, reconstruct_vp9_frame};
    use crate::vp9_picture_info::{Vp9EntropyProbs, Vp9PictureSetup, Vp9Segmentation, frame_flags};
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

    #[test]
    fn compressed_header_encodes_entropy_prob_deltas_for_keyframe() {
        let tiles = &RED_VP9[21..];
        let mut custom_probs = Vp9EntropyProbs::vp9_default();
        // Mutate skip_probs (not used by the single red superblock or still
        // decodable) -- verify libavcodec parses the probability delta cleanly.
        custom_probs.skip_probs = [200, 120, 60];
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
            tx_mode: 3,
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
        assert!(decoder.decode_with_state(
            &info,
            Some(&custom_probs),
            [0x1000, 0x1000, 0x1000, 0x2000],
            &mut out,
            tiles,
        ));
        assert_ne!(out.y_plane()[0], 0);
    }

    #[test]
    fn dpb_write_slot_reuses_matching_surface_and_preserves_active_refs() {
        let mut decoder = FfmpegVp9Decoder::new().expect("open VP9 decoder");
        // Populate all 8 DPB slots with distinct luma addresses and ages.
        for s in 0..8usize {
            decoder.slot_luma_addr[s] = 0x1000 * (s as u64 + 1);
            decoder.slot_last_used[s] = (s as u64) + 1;
            decoder.slot_valid[s] = true;
        }
        // Existing surface address reuses its exact slot.
        assert_eq!(decoder.choose_write_slot(0x5000, [0, 1, 2]), 4);
        // New surface skips referenced slots [0, 1, 2] and picks oldest unreferenced slot (3).
        assert_eq!(decoder.choose_write_slot(0x9000, [0, 1, 2]), 3);
    }

    #[test]
    fn rewriting_a_surface_drops_its_stale_keyframe_copies() {
        let tiles = &RED_VP9[21..];
        let info = Vp9PictureSetup {
            bitstream_size: u32::try_from(tiles.len()).unwrap(),
            ..inter_picture()
        };
        let key = Vp9PictureSetup {
            flags: frame_flags::IS_KEY_FRAME,
            ..info
        };
        let mut decoder = FfmpegVp9Decoder::new().expect("open VP9 decoder");
        let mut out = FrameBuffer::new(64, 64);
        assert!(decoder.decode_with_state(&key, None, [0, 0, 0, 0xA000], &mut out, tiles));
        // The keyframe refreshes every slot.
        assert_eq!(decoder.slot_luma_addr, [0xA000; 8]);
        assert_eq!(decoder.find_slot(0xA000), Some(0));

        // A later frame reuses the keyframe's surface while slot 0 is referenced.
        let write = decoder.choose_write_slot(0xA000, [0, 0, 0]);
        assert_ne!(write, 0);
        decoder.record_refresh(usize::from(write), 0xA000, 2);
        assert_eq!(
            decoder.find_slot(0xA000),
            Some(usize::from(write)),
            "lookups must find the rewritten frame, not the keyframe"
        );
        assert_eq!(decoder.slot_valid.iter().filter(|&&v| v).count(), 1);
    }

    #[test]
    fn unknown_references_are_counted() {
        let tiles = &RED_VP9[21..];
        let mut decoder = FfmpegVp9Decoder::new().expect("open VP9 decoder");
        let mut out = FrameBuffer::new(64, 64);
        let key = Vp9PictureSetup {
            flags: frame_flags::IS_KEY_FRAME,
            ..inter_picture()
        };
        assert!(decoder.decode_with_state(&key, None, [0, 0, 0, 0xA000], &mut out, tiles));
        assert_eq!(decoder.reference_misses, 0);

        // Last is known, golden was never decoded, and altref is unset.
        let refs = [0xA000, 0xB000, 0, 0xC000];
        decoder.decode_with_state(&inter_picture(), None, refs, &mut out, tiles);
        assert_eq!(decoder.reference_misses, 1);
    }

    /// A 64x64 inter picture with every coding tool at its default.
    fn inter_picture() -> Vp9PictureSetup {
        Vp9PictureSetup {
            bitstream_size: 16,
            width: 64,
            height: 64,
            flags: 0,
            ref_frame_sign_bias: [0; 4],
            loop_filter_level: 0,
            sharpness_level: 0,
            base_q_index: 33,
            y_dc_delta_q: 0,
            uv_ac_delta_q: 0,
            uv_dc_delta_q: 0,
            lossless: false,
            tx_mode: 3,
            allow_high_precision_mv: false,
            interp_filter: 0,
            reference_mode: 0,
            log2_tile_cols: 0,
            log2_tile_rows: 0,
            segmentation: Vp9Segmentation::default(),
            mode_ref_delta_enabled: true,
            ref_deltas: [1, 0, -1, -1],
            mode_deltas: [0, 0],
        }
    }

    #[test]
    fn inter_header_codes_the_interp_filter_literal() {
        // Inter header bits ahead of `is_filter_switchable`: 8 prefix, 2
        // reset_frame_context, 8 refresh flags, 3x4 references, 3 found_ref,
        // 2x16 dimensions, 1 render size, 1 high-precision MV.
        const SWITCHABLE_BIT: usize = 8 + 2 + 8 + 12 + 3 + 32 + 1 + 1;
        let bit = |frame: &[u8], pos: usize| (frame[pos / 8] >> (7 - pos % 8)) & 1;

        // libvpx enum order is regular, smooth, sharp, bilinear.
        for (interp_filter, literal) in [(0, 1), (1, 0), (2, 2), (3, 3)] {
            let info = Vp9PictureSetup {
                interp_filter,
                ..inter_picture()
            };
            let frame = reconstruct_vp9_frame(&info, &[]);
            assert_eq!(bit(&frame, SWITCHABLE_BIT), 0);
            let coded = (bit(&frame, SWITCHABLE_BIT + 1) << 1) | bit(&frame, SWITCHABLE_BIT + 2);
            assert_eq!(coded, literal, "interp_filter {interp_filter}");
        }

        let switchable = Vp9PictureSetup {
            interp_filter: 4,
            ..inter_picture()
        };
        let frame = reconstruct_vp9_frame(&switchable, &[]);
        assert_eq!(bit(&frame, SWITCHABLE_BIT), 1);
    }

    #[test]
    fn vp9_default_comp_inter_prob_matches_spec() {
        let defaults = Vp9EntropyProbs::vp9_default();
        assert_eq!(defaults.comp_inter_prob, [239, 183, 119, 96, 41]);
    }

    #[test]
    fn use_prev_frame_mvs_reflects_nvdec_flags() {
        let base = Vp9PictureSetup {
            bitstream_size: 16,
            width: 1280,
            height: 720,
            flags: frame_flags::LAST_SHOW_FRAME,
            ref_frame_sign_bias: [0; 4],
            loop_filter_level: 0,
            sharpness_level: 0,
            base_q_index: 12,
            y_dc_delta_q: 0,
            uv_ac_delta_q: 0,
            uv_dc_delta_q: 0,
            lossless: false,
            tx_mode: 3,
            allow_high_precision_mv: true,
            interp_filter: 0,
            reference_mode: 0,
            log2_tile_cols: 0,
            log2_tile_rows: 0,
            segmentation: Vp9Segmentation::default(),
            mode_ref_delta_enabled: false,
            ref_deltas: [1, 0, -1, -1],
            mode_deltas: [0, 0],
        };
        assert!(base.use_prev_frame_mvs());

        let mut hidden_prev = base.clone();
        hidden_prev.flags = 0; // LAST_SHOW_FRAME == 0 (right after a hidden AltRef)
        assert!(!hidden_prev.use_prev_frame_mvs());

        for disallowed in [
            frame_flags::IS_KEY_FRAME,
            frame_flags::LAST_FRAME_IS_KEY_FRAME,
            frame_flags::FRAME_SIZE_CHANGED,
            frame_flags::ERROR_RESILIENT_MODE,
            frame_flags::INTRA_ONLY,
        ] {
            let mut f = base.clone();
            f.flags |= disallowed;
            assert!(
                !f.use_prev_frame_mvs(),
                "flag {disallowed:#x} must disable use_prev_frame_mvs"
            );
        }
    }

    #[test]
    fn mv_prob_update_preserves_even_defaults_and_encodes_odd_updates() {
        use super::BoolEncoder;

        // Unchanged even default (e.g. joints[0] == 32) must NOT emit an update
        // or corrupt `old_prob` to 33.
        let mut enc_same = BoolEncoder::new(Vec::new());
        let mut old = 32u8;
        enc_same.write_mv_prob_update(32, &mut old);
        assert_eq!(old, 32);

        // Changing from even default 32 -> odd updated probability 65 must emit
        // the 7-bit literal and update `old_prob` to 65.
        let mut enc_diff = BoolEncoder::new(Vec::new());
        let mut old_diff = 32u8;
        enc_diff.write_mv_prob_update(65, &mut old_diff);
        assert_eq!(old_diff, 65);
        assert!(enc_diff.finish().len() >= enc_same.finish().len());
    }

    #[test]
    fn invisible_mv_barrier_decodes_without_disturbing_subsequent_frames() {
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
            tx_mode: 3,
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
        assert!(decoder.decode(&info, &mut out, tiles));
        assert!(
            decoder
                .inner
                .send_packet_only(&[&super::INVISIBLE_MV_BARRIER_FRAME]),
            "invisible MV barrier packet must be accepted cleanly by libavcodec"
        );
        assert!(
            decoder.decode(&info, &mut out, tiles),
            "subsequent frames must continue decoding cleanly after barrier"
        );
        assert_ne!(out.y_plane()[0], 0);
    }
}
