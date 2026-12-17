// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! H.264 codec types. Port of C# `Ryujinx.Graphics.Video` `H264PictureInfo` +
//! `IH264Decoder`.
//!
//! NVDEC reads an [`H264PictureInfo`] (the parsed SPS/PPS + slice parameters)
//! from guest memory and hands it, with the slice bitstream, to an
//! [`H264Decoder`]; the decoder reconstructs the stream and fills the output
//! surface.
//!
//! The C# struct's many `bool` SPS/PPS flags are collected into the
//! [`H264Flags`] bitset (the NVDEC layout stores each as a byte; the engine's
//! deserializer sets the matching bit per byte).

use bitflags::bitflags;

use crate::decoder::Decoder;
use crate::surface::FrameBuffer;

bitflags! {
    /// The boolean SPS/PPS/slice flags of an [`H264PictureInfo`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct H264Flags: u32 {
        /// The picture is used as a reference.
        const IS_REFERENCE = 1 << 0;
        /// This is a single field (vs. a full frame).
        const FIELD_PIC = 1 << 1;
        /// The field is the bottom field.
        const BOTTOM_FIELD = 1 << 2;
        /// `mb_adaptive_frame_field_flag`.
        const MB_ADAPTIVE_FRAME_FIELD = 1 << 3;
        /// `constrained_intra_pred_flag`.
        const CONSTRAINED_INTRA_PRED = 1 << 4;
        /// `weighted_pred_flag`.
        const WEIGHTED_PRED = 1 << 5;
        /// `frame_mbs_only_flag`.
        const FRAME_MBS_ONLY = 1 << 6;
        /// `transform_8x8_mode_flag`.
        const TRANSFORM_8X8_MODE = 1 << 7;
        /// `delta_pic_order_always_zero_flag`.
        const DELTA_PIC_ORDER_ALWAYS_ZERO = 1 << 8;
        /// `direct_8x8_inference_flag`.
        const DIRECT_8X8_INFERENCE = 1 << 9;
        /// `entropy_coding_mode_flag` (CABAC vs CAVLC).
        const ENTROPY_CODING_MODE = 1 << 10;
        /// `pic_order_present_flag`.
        const PIC_ORDER_PRESENT = 1 << 11;
        /// `deblocking_filter_control_present_flag`.
        const DEBLOCKING_FILTER_CONTROL_PRESENT = 1 << 12;
        /// `redundant_pic_cnt_present_flag`.
        const REDUNDANT_PIC_CNT_PRESENT = 1 << 13;
        /// Flexible macroblock ordering / arbitrary slice order is enabled.
        const FMO_ASO_ENABLE = 1 << 14;
        /// Scaling matrices are present.
        const SCALING_MATRIX_PRESENT = 1 << 15;
        /// `qpprime_y_zero_transform_bypass_flag`.
        const QPPRIME_Y_ZERO_TRANSFORM_BYPASS = 1 << 16;
    }
}

/// The H.264 picture parameters NVDEC passes to the decoder. Port of C#
/// `H264PictureInfo` (the boolean flags collected into [`H264Flags`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H264PictureInfo {
    /// Top/bottom field order counts.
    pub field_order_cnt: [i32; 2],
    /// The boolean SPS/PPS/slice flags.
    pub flags: H264Flags,
    /// `chroma_format_idc` (1 = 4:2:0).
    pub chroma_format_idc: u16,
    /// `frame_num`.
    pub frame_num: u16,
    /// Number of reference frames.
    pub num_ref_frames: u32,
    /// `weighted_bipred_idc`.
    pub weighted_bipred_idc: u32,
    /// `chroma_qp_index_offset`.
    pub chroma_qp_index_offset: i32,
    /// `second_chroma_qp_index_offset`.
    pub second_chroma_qp_index_offset: i32,
    /// `pic_init_qp_minus26`.
    pub pic_init_qp_minus26: i32,
    /// `num_ref_idx_l0_active_minus1`.
    pub num_ref_idx_l0_active_minus1: u32,
    /// `num_ref_idx_l1_active_minus1`.
    pub num_ref_idx_l1_active_minus1: u32,
    /// `log2_max_frame_num_minus4`.
    pub log2_max_frame_num_minus4: u32,
    /// `pic_order_cnt_type`.
    pub pic_order_cnt_type: u32,
    /// `log2_max_pic_order_cnt_lsb_minus4`.
    pub log2_max_pic_order_cnt_lsb_minus4: u32,
    /// `num_slice_groups_minus1`.
    pub num_slice_groups_minus1: u32,
    /// `slice_group_map_type`.
    pub slice_group_map_type: u32,
    /// `slice_group_change_rate_minus1`.
    pub slice_group_change_rate_minus1: u32,
    /// The six 4x4 scaling lists.
    pub scaling_lists_4x4: [[u8; 16]; 6],
    /// The two 8x8 scaling lists.
    pub scaling_lists_8x8: [[u8; 64]; 2],
    /// Frame type.
    pub frame_type: u32,
    /// `pic_width_in_mbs_minus1`.
    pub pic_width_in_mbs_minus1: u32,
    /// `pic_height_in_map_units_minus1`.
    pub pic_height_in_map_units_minus1: u32,
}

impl Default for H264PictureInfo {
    fn default() -> Self {
        Self {
            field_order_cnt: [0; 2],
            flags: H264Flags::empty(),
            chroma_format_idc: 0,
            frame_num: 0,
            num_ref_frames: 0,
            weighted_bipred_idc: 0,
            chroma_qp_index_offset: 0,
            second_chroma_qp_index_offset: 0,
            pic_init_qp_minus26: 0,
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            num_slice_groups_minus1: 0,
            slice_group_map_type: 0,
            slice_group_change_rate_minus1: 0,
            scaling_lists_4x4: [[0; 16]; 6],
            scaling_lists_8x8: [[0; 64]; 2],
            frame_type: 0,
            pic_width_in_mbs_minus1: 0,
            pic_height_in_map_units_minus1: 0,
        }
    }
}

impl H264PictureInfo {
    /// The coded luma width in pixels (`(pic_width_in_mbs_minus1 + 1) * 16`).
    #[must_use]
    pub const fn width(&self) -> u32 {
        (self.pic_width_in_mbs_minus1 + 1) * 16
    }

    /// The coded luma height in pixels. For frames (`FRAME_MBS_ONLY`) the
    /// map-unit count is the macroblock-row count; for fields it is doubled.
    #[must_use]
    pub const fn height(&self) -> u32 {
        let map_units = self.pic_height_in_map_units_minus1 + 1;
        let mbs = if self.flags.contains(H264Flags::FRAME_MBS_ONLY) {
            map_units
        } else {
            map_units * 2
        };
        mbs * 16
    }
}

/// An H.264 decoder. Port of C# `IH264Decoder`.
pub trait H264Decoder: Decoder {
    /// Decodes one H.264 picture (`picture_info` + the slice `bitstream`) into
    /// `output`. Returns whether decoding succeeded.
    fn decode(
        &mut self,
        picture_info: &H264PictureInfo,
        output: &mut FrameBuffer,
        bitstream: &[u8],
    ) -> bool;
}

#[cfg(test)]
mod tests {
    use super::{H264Flags, H264PictureInfo};

    #[test]
    fn coded_dimensions_from_macroblocks() {
        // 1280x720: 80 MBs wide (minus1 = 79), 45 MB rows (minus1 = 44).
        let info = H264PictureInfo {
            pic_width_in_mbs_minus1: 79,
            pic_height_in_map_units_minus1: 44,
            flags: H264Flags::FRAME_MBS_ONLY,
            ..H264PictureInfo::default()
        };
        assert_eq!(info.width(), 1280);
        assert_eq!(info.height(), 720);
    }

    #[test]
    fn field_height_is_doubled() {
        let info = H264PictureInfo {
            pic_height_in_map_units_minus1: 21, // 22 map units, not frame-mbs-only
            ..H264PictureInfo::default()
        };
        assert!(!info.flags.contains(H264Flags::FRAME_MBS_ONLY));
        assert_eq!(info.height(), 22 * 2 * 16);
    }
}
