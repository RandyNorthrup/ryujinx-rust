// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The NVDEC-layout VP9 picture-setup struct. Port of C#
//! `Ryujinx.Graphics.Nvdec.Types.Vp9.PictureInfo`.
//!
//! The byte-exact `0x100`-byte struct the guest writes to `SetDrvPicSetupOffset`
//! when `SetApplicationId == ApplicationId::Vp9`.

/// Size in bytes of the NVDEC VP9 picture-setup struct (`0x100`).
pub const PICTURE_INFO_SIZE: usize = 0x100;

/// Size in bytes of the NVDEC VP9 entropy-probabilities table (`0xEA0`) pointed
/// to by `Vp9SetProbTabBufOffset` (`0x5C0`).
pub const ENTROPY_PROBS_SIZE: usize = 0xEA0;

/// Byte offsets inside the NVDEC `EntropyProbs` buffer (`0xEA0` bytes), matching
/// Tegra T210 NVDEC hardware layout (verified against C# `EntropyProbs.cs` and
/// Yuzu `vp9_types.h`).
mod entropy_field {
    pub const MB_SEGMENT_TREE_PROBS: usize = 0x0387;
    pub const SEGMENT_PRED_PROBS: usize = 0x038E;
    pub const INTER_MODE_PROB: usize = 0x0400;
    pub const INTRA_INTER_PROB: usize = 0x041C;
    pub const TX_8X8_PROB: usize = 0x0470;
    pub const TX_16X16_PROB: usize = 0x0472;
    pub const TX_32X32_PROB: usize = 0x0476;
    pub const Y_MODE_PROB_E8: usize = 0x047C;
    pub const Y_MODE_PROB_E0E7: usize = 0x0480;
    pub const PARTITION_PROB: usize = 0x04E0;
    pub const SWITCHABLE_INTERP_PROB: usize = 0x052A;
    pub const COMP_INTER_PROB: usize = 0x0532;
    pub const SKIP_PROBS: usize = 0x0537;
    pub const JOINTS: usize = 0x053B;
    pub const SIGN: usize = 0x053E;
    pub const CLASS_0: usize = 0x0540;
    pub const FR: usize = 0x0542;
    pub const CLASS_0_HP: usize = 0x0548;
    pub const HIGH_PRECISION: usize = 0x054A;
    pub const CLASSES: usize = 0x054C;
    pub const CLASS_0_FR: usize = 0x0560;
    pub const PRED_BITS: usize = 0x056C;
    pub const SINGLE_REF_PROB: usize = 0x0580;
    pub const COMP_REF_PROB: usize = 0x058A;
    pub const COEF_PROBS: usize = 0x05A0;
    pub const COEF_PROBS_RAW_LEN: usize = 2304;
}

/// Byte offsets of the parsed fields inside `PictureInfo` (verified against
/// C# `Ryujinx.Graphics.Nvdec.Types.Vp9.PictureInfo`, where `PaddingEB` lands
/// at `0xEB`).
mod field {
    pub const BITSTREAM_SIZE: usize = 0x30;
    pub const CURRENT_WIDTH: usize = 0x60;
    pub const CURRENT_HEIGHT: usize = 0x62;
    pub const FLAGS: usize = 0x68;
    pub const REF_FRAME_SIGN_BIAS: usize = 0x6C;
    pub const FIRST_LEVEL: usize = 0x70;
    pub const SHARPNESS_LEVEL: usize = 0x71;
    pub const BASE_Q_INDEX: usize = 0x72;
    pub const Y_DC_DELTA_Q: usize = 0x73;
    pub const UV_AC_DELTA_Q: usize = 0x74;
    pub const UV_DC_DELTA_Q: usize = 0x75;
    pub const LOSSLESS: usize = 0x76;
    pub const TX_MODE: usize = 0x77;
    pub const ALLOW_HIGH_PRECISION_MV: usize = 0x78;
    pub const INTERP_FILTER: usize = 0x79;
    pub const REFERENCE_MODE: usize = 0x7A;
    pub const LOG2_TILE_COLS: usize = 0x7E;
    pub const LOG2_TILE_ROWS: usize = 0x7F;
    pub const SEG_ENABLED: usize = 0x80;
    pub const SEG_UPDATE_MAP: usize = 0x81;
    pub const SEG_TEMPORAL_UPDATE: usize = 0x82;
    pub const SEG_ABS_DELTA: usize = 0x83;
    pub const SEG_FEATURE_MASK: usize = 0x84;
    pub const SEG_FEATURE_DATA: usize = 0xA4;
    pub const LF_MODE_REF_DELTA_ENABLED: usize = 0xE4;
    pub const LF_REF_DELTAS: usize = 0xE5;
    pub const LF_MODE_DELTAS: usize = 0xE9;
}

/// Frame flag bits inside `Vp9PictureInfo::flags`.
pub mod frame_flags {
    /// Keyframe (`FrameType::KeyFrame`).
    pub const IS_KEY_FRAME: u32 = 1 << 0;
    /// Previous decoded frame was a keyframe.
    pub const LAST_FRAME_IS_KEY_FRAME: u32 = 1 << 1;
    /// Current frame dimensions differ from previous frame.
    pub const FRAME_SIZE_CHANGED: u32 = 1 << 2;
    /// Error-resilient mode enabled.
    pub const ERROR_RESILIENT_MODE: u32 = 1 << 3;
    /// Previous decoded frame was visible (`show_frame == 1`).
    pub const LAST_SHOW_FRAME: u32 = 1 << 4;
    /// Intra-only inter frame.
    pub const INTRA_ONLY: u32 = 1 << 5;
}

const fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

const fn read_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

const fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

const fn read_i8(buf: &[u8], off: usize) -> i8 {
    i8::from_ne_bytes([buf[off]])
}

/// Parsed VP9 segmentation parameters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Vp9Segmentation {
    /// Whether segmentation is enabled.
    pub enabled: bool,
    /// Whether the segmentation map is updated.
    pub update_map: bool,
    /// Whether temporal prediction is used for segment IDs.
    pub temporal_update: bool,
    /// Absolute (`1`) vs delta (`0`) quantization/loop-filter mode.
    pub abs_delta: u8,
    /// Per-segment enabled feature bitmask (`[ALT_Q, ALT_L, REF_FRAME, SKIP]`).
    pub feature_mask: [u32; 8],
    /// Per-segment feature values (`[8][4]`).
    pub feature_data: [[i16; 4]; 8],
}

/// Parsed NVDEC VP9 picture-setup struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vp9PictureSetup {
    /// Compressed tile bitstream size in bytes.
    pub bitstream_size: u32,
    /// Current frame width in pixels.
    pub width: u16,
    /// Current frame height in pixels.
    pub height: u16,
    /// Raw [`frame_flags`] bitmask.
    pub flags: u32,
    /// Sign bias for `[NONE, LAST, GOLDEN, ALTREF]`.
    pub ref_frame_sign_bias: [i8; 4],
    /// Base loop-filter level (`0..=63`).
    pub loop_filter_level: u8,
    /// Loop-filter sharpness (`0..=7`).
    pub sharpness_level: u8,
    /// Base quantizer index (`0..=255`).
    pub base_q_index: u8,
    /// Luma DC quantizer delta.
    pub y_dc_delta_q: i8,
    /// Chroma AC quantizer delta.
    pub uv_ac_delta_q: i8,
    /// Chroma DC quantizer delta.
    pub uv_dc_delta_q: i8,
    /// Lossless coding flag.
    pub lossless: bool,
    /// Transform mode (`0=ONLY_4X4, 1=ALLOW_8X8, 2=ALLOW_16X16, 3=ALLOW_32X32, 4=TX_MODE_SELECT`).
    pub tx_mode: u8,
    /// High-precision motion vectors enabled.
    pub allow_high_precision_mv: bool,
    /// Interpolation filter (`0..=4`; `4` = switchable).
    pub interp_filter: u8,
    /// Reference prediction mode (`0=SINGLE, 1=COMPOUND, 2=SELECT`).
    pub reference_mode: u8,
    /// Log2 tile columns.
    pub log2_tile_cols: u8,
    /// Log2 tile rows.
    pub log2_tile_rows: u8,
    /// Segmentation configuration.
    pub segmentation: Vp9Segmentation,
    /// Loop-filter mode/ref deltas enabled.
    pub mode_ref_delta_enabled: bool,
    /// Loop-filter reference deltas.
    pub ref_deltas: [i8; 4],
    /// Loop-filter mode deltas.
    pub mode_deltas: [i8; 2],
}

impl Vp9PictureSetup {
    /// Parses a VP9 picture-setup struct from `buf`. Returns `None` if shorter
    /// than [`PICTURE_INFO_SIZE`].
    #[must_use]
    pub fn parse(buf: &[u8]) -> Option<Self> {
        if buf.len() < PICTURE_INFO_SIZE {
            return None;
        }
        let mut feature_mask = [0u32; 8];
        for (i, slot) in feature_mask.iter_mut().enumerate() {
            *slot = read_u32(buf, field::SEG_FEATURE_MASK + i * 4);
        }
        let mut feature_data = [[0i16; 4]; 8];
        for (seg, row) in feature_data.iter_mut().enumerate() {
            for (feat, cell) in row.iter_mut().enumerate() {
                *cell = read_i16(buf, field::SEG_FEATURE_DATA + (seg * 4 + feat) * 2);
            }
        }
        Some(Self {
            bitstream_size: read_u32(buf, field::BITSTREAM_SIZE),
            width: read_u16(buf, field::CURRENT_WIDTH),
            height: read_u16(buf, field::CURRENT_HEIGHT),
            flags: read_u32(buf, field::FLAGS),
            ref_frame_sign_bias: core::array::from_fn(|i| {
                read_i8(buf, field::REF_FRAME_SIGN_BIAS + i)
            }),
            loop_filter_level: buf[field::FIRST_LEVEL],
            sharpness_level: buf[field::SHARPNESS_LEVEL],
            base_q_index: buf[field::BASE_Q_INDEX],
            y_dc_delta_q: read_i8(buf, field::Y_DC_DELTA_Q),
            uv_ac_delta_q: read_i8(buf, field::UV_AC_DELTA_Q),
            uv_dc_delta_q: read_i8(buf, field::UV_DC_DELTA_Q),
            lossless: buf[field::LOSSLESS] != 0,
            tx_mode: buf[field::TX_MODE],
            allow_high_precision_mv: buf[field::ALLOW_HIGH_PRECISION_MV] != 0,
            interp_filter: buf[field::INTERP_FILTER],
            reference_mode: buf[field::REFERENCE_MODE],
            log2_tile_cols: buf[field::LOG2_TILE_COLS],
            log2_tile_rows: buf[field::LOG2_TILE_ROWS],
            segmentation: Vp9Segmentation {
                enabled: buf[field::SEG_ENABLED] != 0,
                update_map: buf[field::SEG_UPDATE_MAP] != 0,
                temporal_update: buf[field::SEG_TEMPORAL_UPDATE] != 0,
                abs_delta: buf[field::SEG_ABS_DELTA],
                feature_mask,
                feature_data,
            },
            mode_ref_delta_enabled: buf[field::LF_MODE_REF_DELTA_ENABLED] != 0,
            ref_deltas: core::array::from_fn(|i| read_i8(buf, field::LF_REF_DELTAS + i)),
            mode_deltas: core::array::from_fn(|i| read_i8(buf, field::LF_MODE_DELTAS + i)),
        })
    }

    /// Whether this frame is a VP9 keyframe.
    #[must_use]
    pub const fn is_key_frame(&self) -> bool {
        (self.flags & frame_flags::IS_KEY_FRAME) != 0
    }

    /// Whether this frame is intra-only.
    #[must_use]
    pub const fn is_intra_only(&self) -> bool {
        (self.flags & frame_flags::INTRA_ONLY) != 0
    }

    /// Whether error-resilient mode is active.
    #[must_use]
    pub const fn is_error_resilient(&self) -> bool {
        (self.flags & frame_flags::ERROR_RESILIENT_MODE) != 0
    }

    /// Whether the previous decoded frame may be used for co-located MV
    /// reference prediction (`UsePrevInFindMvRefs` in Tegra NVDEC / VP9 spec).
    #[must_use]
    pub const fn use_prev_frame_mvs(&self) -> bool {
        !self.is_key_frame()
            && !self.is_error_resilient()
            && (self.flags & frame_flags::FRAME_SIZE_CHANGED) == 0
            && !self.is_intra_only()
            && (self.flags & frame_flags::LAST_SHOW_FRAME) != 0
            && (self.flags & frame_flags::LAST_FRAME_IS_KEY_FRAME) == 0
    }
}

/// Decoded VP9 entropy probability context parsed from the NVDEC
/// `Vp9SetProbTabBufOffset` table (`0xEA0` bytes) and used to reconstruct
/// spec-compliant compressed-header probability updates for `libavcodec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vp9EntropyProbs {
    /// Intra Y mode probabilities (`4 x 9`).
    pub y_mode_prob: [u8; 36],
    /// Block partition probabilities (`16 x 4`, 4th byte per group is padding).
    pub partition_prob: [u8; 64],
    /// Transform coefficient probabilities (`4 x 2 x 2 x 6 x 6 x 3 = 1728`).
    pub coef_probs: [u8; 1728],
    /// Switchable interpolation filter probabilities (`4 x 2`).
    pub switchable_interp_prob: [u8; 8],
    /// Inter prediction mode probabilities (`7 x 4`, 4th byte per group is padding).
    pub inter_mode_prob: [u8; 28],
    /// Intra vs inter block probabilities (`4`).
    pub intra_inter_prob: [u8; 4],
    /// Compound vs single inter prediction probabilities (`5`).
    pub comp_inter_prob: [u8; 5],
    /// Single reference frame probabilities (`5 x 2`).
    pub single_ref_prob: [u8; 10],
    /// Compound reference frame probabilities (`5`).
    pub comp_ref_prob: [u8; 5],
    /// 32x32 transform size probabilities (`2 x 3`).
    pub tx_32x32_prob: [u8; 6],
    /// 16x16 transform size probabilities (`2 x 2`).
    pub tx_16x16_prob: [u8; 4],
    /// 8x8 transform size probabilities (`2`).
    pub tx_8x8_prob: [u8; 2],
    /// Block skip probabilities (`3`).
    pub skip_probs: [u8; 3],
    /// Motion vector joint probabilities (`3`).
    pub joints: [u8; 3],
    /// Motion vector sign probabilities (`2`).
    pub sign: [u8; 2],
    /// Motion vector class probabilities (`2 x 10`).
    pub classes: [u8; 20],
    /// Motion vector class-0 probabilities (`2`).
    pub class_0: [u8; 2],
    /// Motion vector class-N bit probabilities (`2 x 10`).
    pub prob_bits: [u8; 20],
    /// Motion vector class-0 fractional probabilities (`2 x 2 x 3`).
    pub class_0_fr: [u8; 12],
    /// Motion vector fractional probabilities (`2 x 3`).
    pub fr: [u8; 6],
    /// Motion vector class-0 high-precision probabilities (`2`).
    pub class_0_hp: [u8; 2],
    /// Motion vector high-precision probabilities (`2`).
    pub high_precision: [u8; 2],
    /// Segmentation tree probabilities (`7`; `255` = default/uncoded).
    pub mb_segment_tree_probs: [u8; 7],
    /// Segmentation temporal prediction probabilities (`3`; `255` = default/uncoded).
    pub segment_pred_probs: [u8; 3],
}

impl Vp9EntropyProbs {
    /// VP9 specification default frame-context probabilities (used after a
    /// keyframe or frame-context reset).
    #[must_use]
    pub const fn vp9_default() -> Self {
        Self {
            y_mode_prob: [
                65, 32, 18, 144, 162, 194, 41, 51, 98, 132, 68, 18, 165, 217, 196, 45, 40, 78, 173,
                80, 19, 176, 240, 193, 64, 35, 46, 221, 135, 38, 194, 248, 121, 96, 85, 29,
            ],
            partition_prob: [
                199, 122, 141, 0, 147, 63, 159, 0, 148, 133, 118, 0, 121, 104, 114, 0, 174, 73, 87,
                0, 92, 41, 83, 0, 82, 99, 50, 0, 53, 39, 39, 0, 177, 58, 59, 0, 68, 26, 63, 0, 52,
                79, 25, 0, 17, 14, 12, 0, 222, 34, 30, 0, 72, 16, 44, 0, 58, 32, 12, 0, 10, 7, 6,
                0,
            ],
            coef_probs: DEFAULT_COEF_PROBS,
            switchable_interp_prob: [235, 162, 36, 255, 34, 3, 149, 144],
            inter_mode_prob: [
                2, 173, 34, 0, 7, 145, 85, 0, 7, 166, 63, 0, 7, 94, 66, 0, 8, 64, 46, 0, 17, 81,
                31, 0, 25, 29, 30, 0,
            ],
            intra_inter_prob: [9, 102, 187, 225],
            comp_inter_prob: [239, 183, 119, 96, 41],
            single_ref_prob: [33, 16, 77, 74, 142, 142, 172, 170, 238, 247],
            comp_ref_prob: [50, 126, 123, 221, 226],
            tx_32x32_prob: [3, 136, 37, 5, 52, 13],
            tx_16x16_prob: [20, 152, 15, 101],
            tx_8x8_prob: [100, 66],
            skip_probs: [192, 128, 64],
            joints: [32, 64, 96],
            sign: [128, 128],
            classes: [
                224, 144, 192, 168, 192, 176, 192, 198, 198, 245, 216, 128, 176, 160, 176, 176,
                192, 198, 198, 208,
            ],
            class_0: [216, 208],
            prob_bits: [
                136, 140, 148, 160, 176, 192, 224, 234, 234, 240, 136, 140, 148, 160, 176, 192,
                224, 234, 234, 240,
            ],
            class_0_fr: [128, 128, 64, 96, 112, 64, 128, 128, 64, 96, 112, 64],
            fr: [64, 96, 64, 64, 96, 64],
            class_0_hp: [160, 160],
            high_precision: [128, 128],
            mb_segment_tree_probs: [255; 7],
            segment_pred_probs: [255; 3],
        }
    }

    /// Parses an NVDEC `EntropyProbs` buffer (`0xEA0` bytes) into a
    /// [`Vp9EntropyProbs`]. Returns `None` if `buf` is shorter than
    /// [`ENTROPY_PROBS_SIZE`].
    #[must_use]
    pub fn parse_nvdec(buf: &[u8]) -> Option<Self> {
        if buf.len() < ENTROPY_PROBS_SIZE {
            return None;
        }
        let copy_arr = |off: usize, dst: &mut [u8]| {
            dst.copy_from_slice(&buf[off..off + dst.len()]);
        };

        let mut out = Self::vp9_default();
        copy_arr(
            entropy_field::MB_SEGMENT_TREE_PROBS,
            &mut out.mb_segment_tree_probs,
        );
        copy_arr(
            entropy_field::SEGMENT_PRED_PROBS,
            &mut out.segment_pred_probs,
        );
        copy_arr(entropy_field::INTER_MODE_PROB, &mut out.inter_mode_prob);
        copy_arr(entropy_field::INTRA_INTER_PROB, &mut out.intra_inter_prob);
        copy_arr(entropy_field::TX_8X8_PROB, &mut out.tx_8x8_prob);
        copy_arr(entropy_field::TX_16X16_PROB, &mut out.tx_16x16_prob);
        copy_arr(entropy_field::TX_32X32_PROB, &mut out.tx_32x32_prob);

        for i in 0..4 {
            for j in 0..8 {
                out.y_mode_prob[i * 9 + j] = buf[entropy_field::Y_MODE_PROB_E0E7 + i * 8 + j];
            }
            out.y_mode_prob[i * 9 + 8] = buf[entropy_field::Y_MODE_PROB_E8 + i];
        }

        copy_arr(entropy_field::PARTITION_PROB, &mut out.partition_prob);
        copy_arr(
            entropy_field::SWITCHABLE_INTERP_PROB,
            &mut out.switchable_interp_prob,
        );
        copy_arr(entropy_field::COMP_INTER_PROB, &mut out.comp_inter_prob);
        copy_arr(entropy_field::SKIP_PROBS, &mut out.skip_probs);
        copy_arr(entropy_field::JOINTS, &mut out.joints);
        copy_arr(entropy_field::SIGN, &mut out.sign);
        copy_arr(entropy_field::CLASS_0, &mut out.class_0);
        copy_arr(entropy_field::FR, &mut out.fr);
        copy_arr(entropy_field::CLASS_0_HP, &mut out.class_0_hp);
        copy_arr(entropy_field::HIGH_PRECISION, &mut out.high_precision);
        copy_arr(entropy_field::CLASSES, &mut out.classes);
        copy_arr(entropy_field::CLASS_0_FR, &mut out.class_0_fr);
        copy_arr(entropy_field::PRED_BITS, &mut out.prob_bits);
        copy_arr(entropy_field::SINGLE_REF_PROB, &mut out.single_ref_prob);
        copy_arr(entropy_field::COMP_REF_PROB, &mut out.comp_ref_prob);

        // NVDEC pads every 3 coefficient probabilities with a 4th unused byte.
        let raw_coef = &buf[entropy_field::COEF_PROBS
            ..entropy_field::COEF_PROBS + entropy_field::COEF_PROBS_RAW_LEN];
        for (chunk_idx, chunk) in raw_coef.chunks_exact(4).enumerate() {
            let dst = chunk_idx * 3;
            out.coef_probs[dst] = chunk[0];
            out.coef_probs[dst + 1] = chunk[1];
            out.coef_probs[dst + 2] = chunk[2];
        }

        Some(out)
    }
}

/// Default VP9 coefficient probabilities (`4 x 2 x 2 x 6 x 6 x 3 = 1728` bytes),
/// from VP9 Spec Section 10.5.
const DEFAULT_COEF_PROBS: [u8; 1728] = [
    195, 29, 183, 84, 49, 136, 8, 42, 71, 0, 0, 0, 0, 0, 0, 0, 0, 0, 31, 107, 169, 35, 99, 159, 17,
    82, 140, 8, 66, 114, 2, 44, 76, 1, 19, 32, 40, 132, 201, 29, 114, 187, 13, 91, 157, 7, 75, 127,
    3, 58, 95, 1, 28, 47, 69, 142, 221, 42, 122, 201, 15, 91, 159, 6, 67, 121, 1, 42, 77, 1, 17,
    31, 102, 148, 228, 67, 117, 204, 17, 82, 154, 6, 59, 114, 2, 39, 75, 1, 15, 29, 156, 57, 233,
    119, 57, 212, 58, 48, 163, 29, 40, 124, 12, 30, 81, 3, 12, 31, 191, 107, 226, 124, 117, 204,
    25, 99, 155, 0, 0, 0, 0, 0, 0, 0, 0, 0, 29, 148, 210, 37, 126, 194, 8, 93, 157, 2, 68, 118, 1,
    39, 69, 1, 17, 33, 41, 151, 213, 27, 123, 193, 3, 82, 144, 1, 58, 105, 1, 32, 60, 1, 13, 26,
    59, 159, 220, 23, 126, 198, 4, 88, 151, 1, 66, 114, 1, 38, 71, 1, 18, 34, 114, 136, 232, 51,
    114, 207, 11, 83, 155, 3, 56, 105, 1, 33, 65, 1, 17, 34, 149, 65, 234, 121, 57, 215, 61, 49,
    166, 28, 36, 114, 12, 25, 76, 3, 16, 42, 214, 49, 220, 132, 63, 188, 42, 65, 137, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 85, 137, 221, 104, 131, 216, 49, 111, 192, 21, 87, 155, 2, 49, 87, 1, 16, 28,
    89, 163, 230, 90, 137, 220, 29, 100, 183, 10, 70, 135, 2, 42, 81, 1, 17, 33, 108, 167, 237, 55,
    133, 222, 15, 97, 179, 4, 72, 135, 1, 45, 85, 1, 19, 38, 124, 146, 240, 66, 124, 224, 17, 88,
    175, 4, 58, 122, 1, 36, 75, 1, 18, 37, 141, 79, 241, 126, 70, 227, 66, 58, 182, 30, 44, 136,
    12, 34, 96, 2, 20, 47, 229, 99, 249, 143, 111, 235, 46, 109, 192, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    82, 158, 236, 94, 146, 224, 25, 117, 191, 9, 87, 149, 3, 56, 99, 1, 33, 57, 83, 167, 237, 68,
    145, 222, 10, 103, 177, 2, 72, 131, 1, 41, 79, 1, 20, 39, 99, 167, 239, 47, 141, 224, 10, 104,
    178, 2, 73, 133, 1, 44, 85, 1, 22, 47, 127, 145, 243, 71, 129, 228, 17, 93, 177, 3, 61, 124, 1,
    41, 84, 1, 21, 52, 157, 78, 244, 140, 72, 231, 69, 58, 184, 31, 44, 137, 14, 38, 105, 8, 23,
    61, 125, 34, 187, 52, 41, 133, 6, 31, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 37, 109, 153, 51, 102,
    147, 23, 87, 128, 8, 67, 101, 1, 41, 63, 1, 19, 29, 31, 154, 185, 17, 127, 175, 6, 96, 145, 2,
    73, 114, 1, 51, 82, 1, 28, 45, 23, 163, 200, 10, 131, 185, 2, 93, 148, 1, 67, 111, 1, 41, 69,
    1, 14, 24, 29, 176, 217, 12, 145, 201, 3, 101, 156, 1, 69, 111, 1, 39, 63, 1, 14, 23, 57, 192,
    233, 25, 154, 215, 6, 109, 167, 3, 78, 118, 1, 48, 69, 1, 21, 29, 202, 105, 245, 108, 106, 216,
    18, 90, 144, 0, 0, 0, 0, 0, 0, 0, 0, 0, 33, 172, 219, 64, 149, 206, 14, 117, 177, 5, 90, 141,
    2, 61, 95, 1, 37, 57, 33, 179, 220, 11, 140, 198, 1, 89, 148, 1, 60, 104, 1, 33, 57, 1, 12, 21,
    30, 181, 221, 8, 141, 198, 1, 87, 145, 1, 58, 100, 1, 31, 55, 1, 12, 20, 32, 186, 224, 7, 142,
    198, 1, 86, 143, 1, 58, 100, 1, 31, 55, 1, 12, 22, 57, 192, 227, 20, 143, 204, 3, 96, 154, 1,
    68, 112, 1, 42, 69, 1, 19, 32, 212, 35, 215, 113, 47, 169, 29, 48, 105, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 74, 129, 203, 106, 120, 203, 49, 107, 178, 19, 84, 144, 4, 50, 84, 1, 15, 25, 71, 172, 217,
    44, 141, 209, 15, 102, 173, 6, 76, 133, 2, 51, 89, 1, 24, 42, 64, 185, 231, 31, 148, 216, 8,
    103, 175, 3, 74, 131, 1, 46, 81, 1, 18, 30, 65, 196, 235, 25, 157, 221, 5, 105, 174, 1, 67,
    120, 1, 38, 69, 1, 15, 30, 65, 204, 238, 30, 156, 224, 7, 107, 177, 2, 70, 124, 1, 42, 73, 1,
    18, 34, 225, 86, 251, 144, 104, 235, 42, 99, 181, 0, 0, 0, 0, 0, 0, 0, 0, 0, 85, 175, 239, 112,
    165, 229, 29, 136, 200, 12, 103, 162, 6, 77, 123, 2, 53, 84, 75, 183, 239, 30, 155, 221, 3,
    106, 171, 1, 74, 128, 1, 44, 76, 1, 17, 28, 73, 185, 240, 27, 159, 222, 2, 107, 172, 1, 75,
    127, 1, 42, 73, 1, 17, 29, 62, 190, 238, 21, 159, 222, 2, 107, 172, 1, 72, 122, 1, 40, 71, 1,
    18, 32, 61, 199, 240, 27, 161, 226, 4, 113, 180, 1, 76, 129, 1, 46, 80, 1, 23, 41, 7, 27, 153,
    5, 30, 95, 1, 16, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 50, 75, 127, 57, 75, 124, 27, 67, 108, 10, 54,
    86, 1, 33, 52, 1, 12, 18, 43, 125, 151, 26, 108, 148, 7, 83, 122, 2, 59, 89, 1, 38, 60, 1, 17,
    27, 23, 144, 163, 13, 112, 154, 2, 75, 117, 1, 50, 81, 1, 31, 51, 1, 14, 23, 18, 162, 185, 6,
    123, 171, 1, 78, 125, 1, 51, 86, 1, 31, 54, 1, 14, 23, 15, 199, 227, 3, 150, 204, 1, 91, 146,
    1, 55, 95, 1, 30, 53, 1, 11, 20, 19, 55, 240, 19, 59, 196, 3, 52, 105, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 41, 166, 207, 104, 153, 199, 31, 123, 181, 14, 101, 152, 5, 72, 106, 1, 36, 52, 35, 176,
    211, 12, 131, 190, 2, 88, 144, 1, 60, 101, 1, 36, 60, 1, 16, 28, 28, 183, 213, 8, 134, 191, 1,
    86, 142, 1, 56, 96, 1, 30, 53, 1, 12, 20, 20, 190, 215, 4, 135, 192, 1, 84, 139, 1, 53, 91, 1,
    28, 49, 1, 11, 20, 13, 196, 216, 2, 137, 192, 1, 86, 143, 1, 57, 99, 1, 32, 56, 1, 13, 24, 211,
    29, 217, 96, 47, 156, 22, 43, 87, 0, 0, 0, 0, 0, 0, 0, 0, 0, 78, 120, 193, 111, 116, 186, 46,
    102, 164, 15, 80, 128, 2, 49, 76, 1, 18, 28, 71, 161, 203, 42, 132, 192, 10, 98, 150, 3, 69,
    109, 1, 44, 70, 1, 18, 29, 57, 186, 211, 30, 140, 196, 4, 93, 146, 1, 62, 102, 1, 38, 65, 1,
    16, 27, 47, 199, 217, 14, 145, 196, 1, 88, 142, 1, 57, 98, 1, 36, 62, 1, 15, 26, 26, 219, 229,
    5, 155, 207, 1, 94, 151, 1, 60, 104, 1, 36, 62, 1, 16, 28, 233, 29, 248, 146, 47, 220, 43, 52,
    140, 0, 0, 0, 0, 0, 0, 0, 0, 0, 100, 163, 232, 179, 161, 222, 63, 142, 204, 37, 113, 174, 26,
    89, 137, 18, 68, 97, 85, 181, 230, 32, 146, 209, 7, 100, 164, 3, 71, 121, 1, 45, 77, 1, 18, 30,
    65, 187, 230, 20, 148, 207, 2, 97, 159, 1, 68, 116, 1, 40, 70, 1, 14, 29, 40, 194, 227, 8, 147,
    204, 1, 94, 155, 1, 65, 112, 1, 39, 66, 1, 14, 26, 16, 208, 228, 3, 151, 207, 1, 98, 160, 1,
    67, 117, 1, 41, 74, 1, 17, 31, 17, 38, 140, 7, 34, 80, 1, 17, 29, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    37, 75, 128, 41, 76, 128, 26, 66, 116, 12, 52, 94, 2, 32, 55, 1, 10, 16, 50, 127, 154, 37, 109,
    152, 16, 82, 121, 5, 59, 85, 1, 35, 54, 1, 13, 20, 40, 142, 167, 17, 110, 157, 2, 71, 112, 1,
    44, 72, 1, 27, 45, 1, 11, 17, 30, 175, 188, 9, 124, 169, 1, 74, 116, 1, 48, 78, 1, 30, 49, 1,
    11, 18, 10, 222, 223, 2, 150, 194, 1, 83, 128, 1, 48, 79, 1, 27, 45, 1, 11, 17, 36, 41, 235,
    29, 36, 193, 10, 27, 111, 0, 0, 0, 0, 0, 0, 0, 0, 0, 85, 165, 222, 177, 162, 215, 110, 135,
    195, 57, 113, 168, 23, 83, 120, 10, 49, 61, 85, 190, 223, 36, 139, 200, 5, 90, 146, 1, 60, 103,
    1, 38, 65, 1, 18, 30, 72, 202, 223, 23, 141, 199, 2, 86, 140, 1, 56, 97, 1, 36, 61, 1, 16, 27,
    55, 218, 225, 13, 145, 200, 1, 86, 141, 1, 57, 99, 1, 35, 61, 1, 13, 22, 15, 235, 212, 1, 132,
    184, 1, 84, 139, 1, 57, 97, 1, 34, 56, 1, 14, 23, 181, 21, 201, 61, 37, 123, 10, 38, 71, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 47, 106, 172, 95, 104, 173, 42, 93, 159, 18, 77, 131, 4, 50, 81, 1, 17,
    23, 62, 147, 199, 44, 130, 189, 28, 102, 154, 18, 75, 115, 2, 44, 65, 1, 12, 19, 55, 153, 210,
    24, 130, 194, 3, 93, 146, 1, 61, 97, 1, 31, 50, 1, 10, 16, 49, 186, 223, 17, 148, 204, 1, 96,
    142, 1, 53, 83, 1, 26, 44, 1, 11, 17, 13, 217, 212, 2, 136, 180, 1, 78, 124, 1, 50, 83, 1, 29,
    49, 1, 14, 23, 197, 13, 247, 82, 17, 222, 25, 17, 162, 0, 0, 0, 0, 0, 0, 0, 0, 0, 126, 186,
    247, 234, 191, 243, 176, 177, 234, 104, 158, 220, 66, 128, 186, 55, 90, 137, 111, 197, 242, 46,
    158, 219, 9, 104, 171, 2, 65, 125, 1, 44, 80, 1, 17, 91, 104, 208, 245, 39, 168, 224, 3, 109,
    162, 1, 79, 124, 1, 50, 102, 1, 43, 102, 84, 220, 246, 31, 177, 231, 2, 115, 180, 1, 79, 134,
    1, 55, 77, 1, 60, 79, 43, 243, 240, 8, 180, 217, 1, 115, 166, 1, 84, 121, 1, 51, 67, 1, 16, 6,
];

#[cfg(test)]
mod tests {
    use super::{PICTURE_INFO_SIZE, Vp9PictureSetup, frame_flags};

    #[test]
    fn parse_rejects_short_and_reads_fields() {
        assert!(Vp9PictureSetup::parse(&[0u8; PICTURE_INFO_SIZE - 1]).is_none());
        let mut buf = vec![0u8; PICTURE_INFO_SIZE];
        buf[0x30..0x34].copy_from_slice(&22u32.to_le_bytes());
        buf[0x60..0x62].copy_from_slice(&64u16.to_le_bytes());
        buf[0x62..0x64].copy_from_slice(&64u16.to_le_bytes());
        buf[0x68..0x6C].copy_from_slice(&frame_flags::IS_KEY_FRAME.to_le_bytes());
        buf[0x72] = 33; // base_q_index
        buf[0x77] = 4; // tx_mode = TX_MODE_SELECT
        buf[0xE4] = 1; // mode_ref_delta_enabled
        buf[0xE5] = 1; // ref_deltas[0] = +1
        buf[0xE7] = 0xFF; // ref_deltas[2] = -1

        let info = Vp9PictureSetup::parse(&buf).unwrap();
        assert_eq!(info.bitstream_size, 22);
        assert_eq!((info.width, info.height), (64, 64));
        assert!(info.is_key_frame());
        assert_eq!(info.base_q_index, 33);
        assert_eq!(info.tx_mode, 4);
        assert!(info.mode_ref_delta_enabled);
        assert_eq!(info.ref_deltas[0], 1);
        assert_eq!(info.ref_deltas[2], -1);
    }

    #[test]
    fn parse_nvdec_entropy_probs_reads_tegra_layout() {
        use super::{ENTROPY_PROBS_SIZE, Vp9EntropyProbs, entropy_field};

        assert!(Vp9EntropyProbs::parse_nvdec(&[0u8; ENTROPY_PROBS_SIZE - 1]).is_none());

        let mut buf = vec![0u8; ENTROPY_PROBS_SIZE];
        buf[entropy_field::SKIP_PROBS..entropy_field::SKIP_PROBS + 3]
            .copy_from_slice(&[11, 22, 33]);
        buf[entropy_field::Y_MODE_PROB_E8..entropy_field::Y_MODE_PROB_E8 + 4]
            .copy_from_slice(&[41, 42, 43, 44]);
        buf[entropy_field::Y_MODE_PROB_E0E7..entropy_field::Y_MODE_PROB_E0E7 + 8]
            .copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        // Coef probs: Tegra stores stride-4 rows; first 3 bytes map to compact 3-byte probs.
        buf[entropy_field::COEF_PROBS] = 101;
        buf[entropy_field::COEF_PROBS + 1] = 102;
        buf[entropy_field::COEF_PROBS + 2] = 103;
        buf[entropy_field::COEF_PROBS + 3] = 0xFF; // padding byte ignored

        let parsed = Vp9EntropyProbs::parse_nvdec(&buf).expect("valid 0xEA0 entropy table");
        assert_eq!(parsed.skip_probs, [11, 22, 33]);
        assert_eq!(parsed.y_mode_prob[..8], [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(parsed.y_mode_prob[8], 41);
        assert_eq!(parsed.y_mode_prob[3 * 9 + 8], 44);
        assert_eq!(parsed.coef_probs[0..3], [101, 102, 103]);
    }
}
