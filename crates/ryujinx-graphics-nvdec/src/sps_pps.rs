//! Reconstructs H.264 SPS and PPS NAL units from an [`H264PictureInfo`]. Port of
//! C# `Ryujinx.Graphics.Nvdec.FFmpeg.H264.SpsAndPpsReconstruction`.
//!
//! NVDEC delivers header-less slices (the SPS/PPS the stream was coded against
//! are not in the bitstream -- they were parsed by the guest driver and handed
//! to NVDEC as the picture-setup struct). libavcodec needs them, so we rebuild a
//! Sequence- and Picture-Parameter-Set from the picture info and prepend them to
//! the slice before decoding.

use ryujinx_graphics_video::h264::{H264Flags, H264PictureInfo};

use crate::bitstream_writer::H264BitStreamWriter;

/// libavcodec's zig-zag scan for an 8x8 scaling list (`ZigZagDirect`).
const ZIG_ZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, //
    17, 24, 32, 25, 18, 11, 4, 5, //
    12, 19, 26, 33, 40, 48, 41, 34, //
    27, 20, 13, 6, 7, 14, 21, 28, //
    35, 42, 49, 56, 57, 50, 43, 36, //
    29, 22, 15, 23, 30, 37, 44, 51, //
    58, 59, 52, 45, 38, 31, 39, 46, //
    53, 60, 61, 54, 47, 55, 62, 63, //
];

/// libavcodec's zig-zag scan for a 4x4 scaling list (`ZigZagScan`); each entry
/// is `col + row * 4` (i.e. raster index of the zig-zag position).
const ZIG_ZAG_SCAN: [u8; 16] = [
    0, 1, 4, 8, //
    5, 2, 3, 6, //
    9, 12, 13, 10, //
    7, 11, 14, 15, //
];

/// Builds the SPS + PPS NAL units (Annex-B, `00 00 01` start codes) for
/// `picture_info`, ready to be prepended to a header-less slice.
#[must_use]
pub fn reconstruct(picture_info: &H264PictureInfo) -> Vec<u8> {
    let flags = picture_info.flags;
    let frame_mbs_only = flags.contains(H264Flags::FRAME_MBS_ONLY);
    let mut writer = H264BitStreamWriter::new();

    // Sequence Parameter Set.
    writer.write_u(1, 24); // start code
    writer.write_u(0, 1); // forbidden_zero_bit
    writer.write_u(3, 2); // nal_ref_idc
    writer.write_u(7, 5); // nal_unit_type (SPS)
    writer.write_u(100, 8); // profile_idc
    writer.write_u(0, 8); // constraint flags + reserved
    writer.write_u(31, 8); // level_idc
    writer.write_ue(0); // seq_parameter_set_id
    writer.write_ue(u32::from(picture_info.chroma_format_idc));

    if picture_info.chroma_format_idc == 3 {
        writer.write_bit(false); // separate_colour_plane_flag
    }

    writer.write_ue(0); // bit_depth_luma_minus8
    writer.write_ue(0); // bit_depth_chroma_minus8
    writer.write_bit(flags.contains(H264Flags::QPPRIME_Y_ZERO_TRANSFORM_BYPASS));
    writer.write_bit(false); // seq_scaling_matrix_present_flag

    writer.write_ue(picture_info.log2_max_frame_num_minus4);
    writer.write_ue(picture_info.pic_order_cnt_type);

    if picture_info.pic_order_cnt_type == 0 {
        writer.write_ue(picture_info.log2_max_pic_order_cnt_lsb_minus4);
    } else if picture_info.pic_order_cnt_type == 1 {
        writer.write_bit(flags.contains(H264Flags::DELTA_PIC_ORDER_ALWAYS_ZERO));
        writer.write_se(0); // offset_for_non_ref_pic
        writer.write_se(0); // offset_for_top_to_bottom_field
        writer.write_ue(0); // num_ref_frames_in_pic_order_cnt_cycle
    }

    writer.write_ue(16); // max_num_ref_frames
    writer.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    writer.write_ue(picture_info.pic_width_in_mbs_minus1);
    writer.write_ue(picture_info.pic_height_in_map_units_minus1);
    writer.write_bit(frame_mbs_only);

    if !frame_mbs_only {
        writer.write_bit(flags.contains(H264Flags::MB_ADAPTIVE_FRAME_FIELD));
    }

    writer.write_bit(flags.contains(H264Flags::DIRECT_8X8_INFERENCE));
    writer.write_bit(false); // frame_cropping_flag
    // Emit minimal VUI with `max_num_reorder_frames = 0` so libavcodec outputs
    // each decoded NVDEC frame immediately in decode order without DPB
    // reordering delay (NVDEC delivers frames one-by-one in decode order).
    writer.write_bit(true); // vui_parameters_present_flag
    writer.write_bit(false); // aspect_ratio_info_present_flag
    writer.write_bit(false); // overscan_info_present_flag
    writer.write_bit(false); // video_signal_type_present_flag
    writer.write_bit(false); // chroma_loc_info_present_flag
    writer.write_bit(false); // timing_info_present_flag
    writer.write_bit(false); // nal_hrd_parameters_present_flag
    writer.write_bit(false); // vcl_hrd_parameters_present_flag
    writer.write_bit(false); // pic_struct_present_flag
    writer.write_bit(true); // bitstream_restriction_flag
    writer.write_bit(true); // motion_vectors_over_pic_boundaries_flag
    writer.write_ue(0); // max_bytes_per_pic_denom
    writer.write_ue(0); // max_bits_per_mb_denom
    writer.write_ue(16); // log2_max_mv_length_horizontal
    writer.write_ue(16); // log2_max_mv_length_vertical
    writer.write_ue(0); // max_num_reorder_frames
    writer.write_ue(16); // max_dec_frame_buffering

    writer.end();

    // Picture Parameter Set.
    writer.write_u(1, 24); // start code
    writer.write_u(0, 1); // forbidden_zero_bit
    writer.write_u(3, 2); // nal_ref_idc
    writer.write_u(8, 5); // nal_unit_type (PPS)

    writer.write_ue(0); // pic_parameter_set_id
    writer.write_ue(0); // seq_parameter_set_id

    writer.write_bit(flags.contains(H264Flags::ENTROPY_CODING_MODE));
    writer.write_bit(flags.contains(H264Flags::PIC_ORDER_PRESENT));
    writer.write_ue(0); // num_slice_groups_minus1
    writer.write_ue(picture_info.num_ref_idx_l0_active_minus1);
    writer.write_ue(picture_info.num_ref_idx_l1_active_minus1);
    writer.write_bit(flags.contains(H264Flags::WEIGHTED_PRED));
    writer.write_u(picture_info.weighted_bipred_idc, 2);
    writer.write_se(picture_info.pic_init_qp_minus26);
    writer.write_se(0); // pic_init_qs_minus26
    writer.write_se(picture_info.chroma_qp_index_offset);
    writer.write_bit(flags.contains(H264Flags::DEBLOCKING_FILTER_CONTROL_PRESENT));
    writer.write_bit(flags.contains(H264Flags::CONSTRAINED_INTRA_PRED));
    writer.write_bit(flags.contains(H264Flags::REDUNDANT_PIC_CNT_PRESENT));
    let transform_8x8 = flags.contains(H264Flags::TRANSFORM_8X8_MODE);
    writer.write_bit(transform_8x8);

    let scaling_matrix_present = flags.contains(H264Flags::SCALING_MATRIX_PRESENT);
    writer.write_bit(scaling_matrix_present);

    if scaling_matrix_present {
        for list in &picture_info.scaling_lists_4x4 {
            writer.write_bit(true); // seq_scaling_list_present_flag
            write_scaling_list(&mut writer, list);
        }

        if transform_8x8 {
            for list in &picture_info.scaling_lists_8x8 {
                writer.write_bit(true);
                write_scaling_list(&mut writer, list);
            }
        }
    }

    writer.write_se(picture_info.second_chroma_qp_index_offset);

    writer.end();

    writer.into_bytes()
}

/// Writes a 4x4 (16-entry) or 8x8 (64-entry) scaling list as `se(v)` deltas, in
/// the libavcodec zig-zag scan order.
fn write_scaling_list(writer: &mut H264BitStreamWriter, list: &[u8]) {
    let scan: &[u8] = if list.len() == 16 {
        &ZIG_ZAG_SCAN
    } else {
        &ZIG_ZAG_DIRECT
    };

    let mut last_scale = 8i32;
    for &scan_index in scan {
        let value = i32::from(list[usize::from(scan_index)]);
        writer.write_se(value - last_scale);
        last_scale = value;
    }
}

#[cfg(test)]
mod tests {
    use super::reconstruct;
    use ryujinx_graphics_video::h264::{H264Flags, H264PictureInfo};

    /// Finds the byte index of each `00 00 01` start code in `data`.
    fn nal_offsets(data: &[u8]) -> Vec<usize> {
        let mut offsets = Vec::new();
        let mut i = 0;
        while i + 3 <= data.len() {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                offsets.push(i);
                i += 3;
            } else {
                i += 1;
            }
        }
        offsets
    }

    /// A minimal RBSP bit reader (no emulation-prevention handling needed for
    /// these small reconstructed headers).
    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl BitReader<'_> {
        fn bits(&mut self, n: usize) -> u32 {
            let mut v = 0u32;
            for _ in 0..n {
                let bit = (self.data[self.pos / 8] >> (7 - self.pos % 8)) & 1;
                v = (v << 1) | u32::from(bit);
                self.pos += 1;
            }
            v
        }
        fn ue(&mut self) -> u32 {
            let mut zeros = 0;
            while self.bits(1) == 0 {
                zeros += 1;
            }
            if zeros == 0 {
                0
            } else {
                (1u32 << zeros) - 1 + self.bits(zeros)
            }
        }
    }

    #[test]
    fn produces_two_nals_with_sps_and_pps_headers() {
        let info = H264PictureInfo {
            pic_width_in_mbs_minus1: 7,
            pic_height_in_map_units_minus1: 3,
            chroma_format_idc: 1,
            flags: H264Flags::FRAME_MBS_ONLY | H264Flags::SCALING_MATRIX_PRESENT,
            ..H264PictureInfo::default()
        };
        let data = reconstruct(&info);
        let offsets = nal_offsets(&data);
        assert_eq!(offsets.len(), 2, "an SPS and a PPS NAL");

        // NAL header byte follows each 3-byte start code.
        let sps_header = data[offsets[0] + 3];
        let pps_header = data[offsets[1] + 3];
        assert_eq!(sps_header, 0x67, "forbidden 0, ref_idc 3, type 7 (SPS)");
        assert_eq!(pps_header, 0x68, "forbidden 0, ref_idc 3, type 8 (PPS)");
    }

    #[test]
    fn sps_fields_round_trip() {
        let info = H264PictureInfo {
            pic_width_in_mbs_minus1: 7,        // 128px
            pic_height_in_map_units_minus1: 3, // 64px (frame-mbs-only)
            chroma_format_idc: 1,
            log2_max_frame_num_minus4: 5,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 6,
            flags: H264Flags::FRAME_MBS_ONLY,
            ..H264PictureInfo::default()
        };
        let data = reconstruct(&info);
        let sps_start = nal_offsets(&data)[0];
        // Read the SPS RBSP after the 3-byte start code + 1-byte NAL header.
        let mut r = BitReader {
            data: &data,
            pos: (sps_start + 4) * 8,
        };

        assert_eq!(r.bits(8), 100); // profile_idc
        assert_eq!(r.bits(8), 0); // constraint/reserved
        assert_eq!(r.bits(8), 31); // level_idc
        assert_eq!(r.ue(), 0); // seq_parameter_set_id
        assert_eq!(r.ue(), 1); // chroma_format_idc
        assert_eq!(r.ue(), 0); // bit_depth_luma_minus8
        assert_eq!(r.ue(), 0); // bit_depth_chroma_minus8
        assert_eq!(r.bits(1), 0); // qpprime_y_zero_transform_bypass_flag
        assert_eq!(r.bits(1), 0); // seq_scaling_matrix_present_flag
        assert_eq!(r.ue(), 5); // log2_max_frame_num_minus4
        assert_eq!(r.ue(), 0); // pic_order_cnt_type
        assert_eq!(r.ue(), 6); // log2_max_pic_order_cnt_lsb_minus4
        assert_eq!(r.ue(), 16); // max_num_ref_frames
        assert_eq!(r.bits(1), 0); // gaps_in_frame_num_value_allowed_flag
        assert_eq!(r.ue(), 7); // pic_width_in_mbs_minus1
        assert_eq!(r.ue(), 3); // pic_height_in_map_units_minus1
        assert_eq!(r.bits(1), 1); // frame_mbs_only_flag
    }
}
