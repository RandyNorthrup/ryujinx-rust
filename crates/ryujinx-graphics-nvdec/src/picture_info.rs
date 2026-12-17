// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The NVDEC-layout H.264 picture-setup struct. Port of C#
//! `Ryujinx.Graphics.Nvdec.Types.H264.PictureInfo`.
//!
//! This is the byte-exact struct the guest writes to the address in
//! `SetDrvPicSetupOffset`; it differs from the codec-independent
//! [`H264PictureInfo`] the decoder consumes. Most of the SPS/PPS flags are
//! packed into a single 64-bit `flags` word (plus a second `flags2` word);
//! [`PictureInfo::convert`] unpacks them into an [`H264PictureInfo`].
//!
//! The layout is the natural-aligned sequential C# struct: the `ulong Flags`
//! field forces 8-byte alignment, so every field lands at the offset its C#
//! name encodes (`Unknown50` at `0x50`, `Padding2A2` at `0x2A2`, ...). The
//! total size is [`PICTURE_INFO_SIZE`].

use ryujinx_graphics_video::h264::{H264Flags, H264PictureInfo};

/// Size in bytes of the NVDEC H.264 picture-setup struct (`0x2FC`).
pub const PICTURE_INFO_SIZE: usize = 0x2FC;

/// Byte offsets of the fields parsed from the picture-setup struct.
mod field {
    pub const BITSTREAM_SIZE: usize = 0x48;
    pub const LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4: usize = 0x58;
    pub const DELTA_PIC_ORDER_ALWAYS_ZERO_FLAG: usize = 0x5C;
    pub const FRAME_MBS_ONLY_FLAG: usize = 0x60;
    pub const PIC_WIDTH_IN_MBS: usize = 0x64;
    pub const PIC_HEIGHT_IN_MBS: usize = 0x68;
    pub const ENTROPY_CODING_MODE_FLAG: usize = 0x70;
    pub const PIC_ORDER_PRESENT_FLAG: usize = 0x74;
    pub const NUM_REF_IDX_L0_ACTIVE_MINUS1: usize = 0x78;
    pub const NUM_REF_IDX_L1_ACTIVE_MINUS1: usize = 0x7C;
    pub const DEBLOCKING_FILTER_CONTROL_PRESENT_FLAG: usize = 0x80;
    pub const REDUNDANT_PIC_CNT_PRESENT_FLAG: usize = 0x84;
    pub const TRANSFORM_8X8_MODE_FLAG: usize = 0x88;
    pub const LUMA_TOP_FIELD_OFFSET: usize = 0x94;
    pub const LUMA_BOTTOM_FIELD_OFFSET: usize = 0x98;
    pub const LUMA_FRAME_OFFSET: usize = 0x9C;
    pub const CHROMA_TOP_FIELD_OFFSET: usize = 0xA0;
    pub const CHROMA_BOTTOM_FIELD_OFFSET: usize = 0xA4;
    pub const CHROMA_FRAME_OFFSET: usize = 0xA8;
    pub const FLAGS: usize = 0xB0;
    pub const FIELD_ORDER_CNT: usize = 0xB8;
    pub const SCALING_LISTS_4X4: usize = 0x1C0;
    pub const SCALING_LISTS_8X8: usize = 0x220;
    pub const FLAGS2: usize = 0x2D0;
}

/// Pixels per macroblock side.
const MB_SIZE_IN_PIXELS: u32 = 16;

const fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

const fn read_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

const fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Sign-extends the `length`-bit two's-complement field at bit `lsb` of
/// `packed`. Port of C# `PictureInfo.ExtractSx` (`length` is small, <= 6).
fn extract_sx(packed: u64, lsb: u32, length: u32) -> i32 {
    let mask = (1u64 << length) - 1;
    let field = u32::try_from((packed >> lsb) & mask).expect("a <=6-bit field fits in u32");
    let shift = 32 - length;
    // Move the field's sign bit to bit 31, reinterpret as i32 (no value change),
    // then arithmetic-shift back to sign-extend.
    i32::from_ne_bytes((field << shift).to_ne_bytes()) >> shift
}

/// The parsed NVDEC H.264 picture-setup struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PictureInfo {
    bitstream_size: u32,
    log2_max_pic_order_cnt_lsb_minus4: u32,
    delta_pic_order_always_zero_flag: u32,
    frame_mbs_only_flag: u32,
    pic_width_in_mbs: u32,
    pic_height_in_mbs: u32,
    entropy_coding_mode_flag: u32,
    pic_order_present_flag: u32,
    num_ref_idx_l0_active_minus1: u32,
    num_ref_idx_l1_active_minus1: u32,
    deblocking_filter_control_present_flag: u32,
    redundant_pic_cnt_present_flag: u32,
    transform_8x8_mode_flag: u32,
    luma_top_field_offset: u32,
    luma_bottom_field_offset: u32,
    luma_frame_offset: u32,
    chroma_top_field_offset: u32,
    chroma_bottom_field_offset: u32,
    chroma_frame_offset: u32,
    flags: u64,
    field_order_cnt: [i32; 2],
    scaling_lists_4x4: [[u8; 16]; 6],
    scaling_lists_8x8: [[u8; 64]; 2],
    flags2: u32,
}

impl PictureInfo {
    /// Parses a picture-setup struct from `buf`. Returns `None` if `buf` is
    /// shorter than [`PICTURE_INFO_SIZE`].
    #[must_use]
    pub fn parse(buf: &[u8]) -> Option<Self> {
        if buf.len() < PICTURE_INFO_SIZE {
            return None;
        }

        let mut field_order_cnt = [0i32; 2];
        for (i, slot) in field_order_cnt.iter_mut().enumerate() {
            *slot = read_i32(buf, field::FIELD_ORDER_CNT + i * 4);
        }

        let mut scaling_lists_4x4 = [[0u8; 16]; 6];
        for (i, list) in scaling_lists_4x4.iter_mut().enumerate() {
            let base = field::SCALING_LISTS_4X4 + i * 16;
            list.copy_from_slice(&buf[base..base + 16]);
        }

        let mut scaling_lists_8x8 = [[0u8; 64]; 2];
        for (i, list) in scaling_lists_8x8.iter_mut().enumerate() {
            let base = field::SCALING_LISTS_8X8 + i * 64;
            list.copy_from_slice(&buf[base..base + 64]);
        }

        Some(Self {
            bitstream_size: read_u32(buf, field::BITSTREAM_SIZE),
            log2_max_pic_order_cnt_lsb_minus4: read_u32(
                buf,
                field::LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4,
            ),
            delta_pic_order_always_zero_flag: read_u32(
                buf,
                field::DELTA_PIC_ORDER_ALWAYS_ZERO_FLAG,
            ),
            frame_mbs_only_flag: read_u32(buf, field::FRAME_MBS_ONLY_FLAG),
            pic_width_in_mbs: read_u32(buf, field::PIC_WIDTH_IN_MBS),
            pic_height_in_mbs: read_u32(buf, field::PIC_HEIGHT_IN_MBS),
            entropy_coding_mode_flag: read_u32(buf, field::ENTROPY_CODING_MODE_FLAG),
            pic_order_present_flag: read_u32(buf, field::PIC_ORDER_PRESENT_FLAG),
            num_ref_idx_l0_active_minus1: read_u32(buf, field::NUM_REF_IDX_L0_ACTIVE_MINUS1),
            num_ref_idx_l1_active_minus1: read_u32(buf, field::NUM_REF_IDX_L1_ACTIVE_MINUS1),
            deblocking_filter_control_present_flag: read_u32(
                buf,
                field::DEBLOCKING_FILTER_CONTROL_PRESENT_FLAG,
            ),
            redundant_pic_cnt_present_flag: read_u32(buf, field::REDUNDANT_PIC_CNT_PRESENT_FLAG),
            transform_8x8_mode_flag: read_u32(buf, field::TRANSFORM_8X8_MODE_FLAG),
            luma_top_field_offset: read_u32(buf, field::LUMA_TOP_FIELD_OFFSET),
            luma_bottom_field_offset: read_u32(buf, field::LUMA_BOTTOM_FIELD_OFFSET),
            luma_frame_offset: read_u32(buf, field::LUMA_FRAME_OFFSET),
            chroma_top_field_offset: read_u32(buf, field::CHROMA_TOP_FIELD_OFFSET),
            chroma_bottom_field_offset: read_u32(buf, field::CHROMA_BOTTOM_FIELD_OFFSET),
            chroma_frame_offset: read_u32(buf, field::CHROMA_FRAME_OFFSET),
            flags: read_u64(buf, field::FLAGS),
            field_order_cnt,
            scaling_lists_4x4,
            scaling_lists_8x8,
            flags2: read_u32(buf, field::FLAGS2),
        })
    }

    /// The slice bitstream size in bytes.
    #[must_use]
    pub const fn bitstream_size(&self) -> u32 {
        self.bitstream_size
    }

    /// The coded luma width in pixels (`pic_width_in_mbs * 16`).
    #[must_use]
    pub const fn coded_width(&self) -> u32 {
        self.pic_width_in_mbs * MB_SIZE_IN_PIXELS
    }

    /// The coded luma height in pixels (`pic_height_in_mbs * 16`).
    #[must_use]
    pub const fn coded_height(&self) -> u32 {
        self.pic_height_in_mbs * MB_SIZE_IN_PIXELS
    }

    /// The output-surface slot index (`flags` bits 34..40).
    ///
    /// # Panics
    ///
    /// Never in practice: the value is masked to 7 bits before the conversion.
    #[must_use]
    pub fn output_surface_index(&self) -> u32 {
        u32::try_from((self.flags >> 34) & 0x7f).expect("a 7-bit field fits in u32")
    }

    /// Whether this picture is a single field (vs. a full progressive frame).
    #[must_use]
    pub const fn is_field_pic(&self) -> bool {
        self.flags & (1 << 5) != 0
    }

    /// Output-surface luma plane offset for a whole frame (256-byte units).
    #[must_use]
    pub const fn luma_frame_offset(&self) -> u32 {
        self.luma_frame_offset
    }

    /// Output-surface chroma plane offset for a whole frame (256-byte units).
    #[must_use]
    pub const fn chroma_frame_offset(&self) -> u32 {
        self.chroma_frame_offset
    }

    /// Output-surface luma plane offset for the top field (256-byte units).
    #[must_use]
    pub const fn luma_top_field_offset(&self) -> u32 {
        self.luma_top_field_offset
    }

    /// Output-surface luma plane offset for the bottom field (256-byte units).
    #[must_use]
    pub const fn luma_bottom_field_offset(&self) -> u32 {
        self.luma_bottom_field_offset
    }

    /// Output-surface chroma plane offset for the top field (256-byte units).
    #[must_use]
    pub const fn chroma_top_field_offset(&self) -> u32 {
        self.chroma_top_field_offset
    }

    /// Output-surface chroma plane offset for the bottom field (256-byte units).
    #[must_use]
    pub const fn chroma_bottom_field_offset(&self) -> u32 {
        self.chroma_bottom_field_offset
    }

    /// Unpacks this NVDEC picture-setup into the codec-independent
    /// [`H264PictureInfo`] the decoder consumes. Port of `PictureInfo.Convert`.
    ///
    /// # Panics
    ///
    /// Never in practice: each narrowed field is masked to fewer bits than its
    /// destination type before conversion.
    #[must_use]
    pub fn convert(&self) -> H264PictureInfo {
        // C# computes these as unchecked `uint` subtractions (they wrap at 0); a
        // valid stream always has at least one macroblock, so the wrap is inert.
        let pic_height_in_map_units_minus1 =
            (self.pic_height_in_mbs >> u32::from(self.frame_mbs_only_flag == 0)).wrapping_sub(1);

        let mut flags = H264Flags::SCALING_MATRIX_PRESENT;
        flags.set(H264Flags::IS_REFERENCE, self.flags & (1 << 4) != 0);
        flags.set(H264Flags::FIELD_PIC, self.is_field_pic());
        flags.set(H264Flags::BOTTOM_FIELD, self.flags & (1 << 6) != 0);
        flags.set(
            H264Flags::MB_ADAPTIVE_FRAME_FIELD,
            self.flags & (1 << 0) != 0,
        );
        flags.set(
            H264Flags::CONSTRAINED_INTRA_PRED,
            self.flags & (1 << 3) != 0,
        );
        flags.set(H264Flags::WEIGHTED_PRED, self.flags & (1 << 2) != 0);
        flags.set(H264Flags::FRAME_MBS_ONLY, self.frame_mbs_only_flag != 0);
        flags.set(
            H264Flags::TRANSFORM_8X8_MODE,
            self.transform_8x8_mode_flag != 0,
        );
        flags.set(
            H264Flags::DELTA_PIC_ORDER_ALWAYS_ZERO,
            self.delta_pic_order_always_zero_flag != 0,
        );
        flags.set(H264Flags::DIRECT_8X8_INFERENCE, self.flags & (1 << 1) != 0);
        flags.set(
            H264Flags::ENTROPY_CODING_MODE,
            self.entropy_coding_mode_flag != 0,
        );
        flags.set(
            H264Flags::PIC_ORDER_PRESENT,
            self.pic_order_present_flag != 0,
        );
        flags.set(
            H264Flags::DEBLOCKING_FILTER_CONTROL_PRESENT,
            self.deblocking_filter_control_present_flag != 0,
        );
        flags.set(
            H264Flags::REDUNDANT_PIC_CNT_PRESENT,
            self.redundant_pic_cnt_present_flag != 0,
        );
        flags.set(
            H264Flags::QPPRIME_Y_ZERO_TRANSFORM_BYPASS,
            self.flags2 & (1 << 1) != 0,
        );

        H264PictureInfo {
            field_order_cnt: self.field_order_cnt,
            flags,
            chroma_format_idc: u16::try_from((self.flags >> 12) & 3).expect("2-bit field"),
            // `frame_num` is the low 16 bits of an up-to-18-bit value (C# `(ushort)`).
            frame_num: u16::try_from((self.flags >> 46) & 0xffff).expect("masked to 16 bits"),
            num_ref_frames: 0,
            weighted_bipred_idc: u32::try_from((self.flags >> 32) & 3).expect("2-bit field"),
            chroma_qp_index_offset: extract_sx(self.flags, 22, 5),
            second_chroma_qp_index_offset: extract_sx(self.flags, 27, 5),
            pic_init_qp_minus26: extract_sx(self.flags, 16, 6),
            num_ref_idx_l0_active_minus1: self.num_ref_idx_l0_active_minus1,
            num_ref_idx_l1_active_minus1: self.num_ref_idx_l1_active_minus1,
            log2_max_frame_num_minus4: u32::try_from((self.flags >> 8) & 0xf).expect("4-bit field"),
            pic_order_cnt_type: u32::try_from((self.flags >> 14) & 3).expect("2-bit field"),
            log2_max_pic_order_cnt_lsb_minus4: self.log2_max_pic_order_cnt_lsb_minus4,
            num_slice_groups_minus1: 0,
            slice_group_map_type: 0,
            slice_group_change_rate_minus1: 0,
            scaling_lists_4x4: self.scaling_lists_4x4,
            scaling_lists_8x8: self.scaling_lists_8x8,
            frame_type: 0,
            pic_width_in_mbs_minus1: self.pic_width_in_mbs.wrapping_sub(1),
            pic_height_in_map_units_minus1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PICTURE_INFO_SIZE, PictureInfo, extract_sx};
    use ryujinx_graphics_video::h264::H264Flags;

    fn write_u32(buf: &mut [u8], off: usize, value: u32) {
        buf[off..off + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn write_u64(buf: &mut [u8], off: usize, value: u64) {
        buf[off..off + 8].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn parse_rejects_short_buffers() {
        assert!(PictureInfo::parse(&[0u8; PICTURE_INFO_SIZE - 1]).is_none());
        assert!(PictureInfo::parse(&[0u8; PICTURE_INFO_SIZE]).is_some());
    }

    #[test]
    fn parses_dimensions_offsets_and_scaling_lists() {
        let mut buf = vec![0u8; PICTURE_INFO_SIZE];
        write_u32(&mut buf, 0x48, 1234); // BitstreamSize
        write_u32(&mut buf, 0x64, 4); // PicWidthInMbs -> 64px
        write_u32(&mut buf, 0x68, 5); // PicHeightInMbs -> 80px
        write_u32(&mut buf, 0x9C, 0x40); // LumaFrameOffset
        write_u32(&mut buf, 0xA8, 0x50); // ChromaFrameOffset
        buf[0x1C0] = 0xAB; // ScalingLists4x4[0][0]
        buf[0x220 + 64] = 0xCD; // ScalingLists8x8[1][0]

        let info = PictureInfo::parse(&buf).unwrap();
        assert_eq!(info.bitstream_size(), 1234);
        assert_eq!(info.coded_width(), 64);
        assert_eq!(info.coded_height(), 80);
        assert_eq!(info.luma_frame_offset(), 0x40);
        assert_eq!(info.chroma_frame_offset(), 0x50);

        let h264 = info.convert();
        assert_eq!(h264.pic_width_in_mbs_minus1, 3);
        assert_eq!(h264.scaling_lists_4x4[0][0], 0xAB);
        assert_eq!(h264.scaling_lists_8x8[1][0], 0xCD);
        // ScalingMatrixPresent is always set by Convert.
        assert!(h264.flags.contains(H264Flags::SCALING_MATRIX_PRESENT));
    }

    #[test]
    fn unpacks_flag_bitfield() {
        let mut buf = vec![0u8; PICTURE_INFO_SIZE];
        write_u32(&mut buf, 0x60, 1); // FrameMbsOnlyFlag
        write_u32(&mut buf, 0x68, 3); // PicHeightInMbs (frame-mbs-only -> map units = 3)
        // Flags: IsReference(4), ChromaFormatIdc=1 (bits 12-13), OutputSurfaceIndex=2 (bits 34-40).
        let flags = (1u64 << 4) | (1u64 << 12) | (2u64 << 34);
        write_u64(&mut buf, 0xB0, flags);

        let info = PictureInfo::parse(&buf).unwrap();
        assert_eq!(info.output_surface_index(), 2);
        assert!(!info.is_field_pic());

        let h264 = info.convert();
        assert!(h264.flags.contains(H264Flags::IS_REFERENCE));
        assert!(h264.flags.contains(H264Flags::FRAME_MBS_ONLY));
        assert_eq!(h264.chroma_format_idc, 1);
        // frame-mbs-only: map units == macroblock rows, so minus1 == 3 - 1.
        assert_eq!(h264.pic_height_in_map_units_minus1, 2);
    }

    #[test]
    fn interlaced_halves_the_map_unit_count() {
        let mut buf = vec![0u8; PICTURE_INFO_SIZE];
        write_u32(&mut buf, 0x60, 0); // FrameMbsOnlyFlag = 0
        write_u32(&mut buf, 0x68, 8); // PicHeightInMbs
        write_u64(&mut buf, 0xB0, 1u64 << 5); // FieldPicFlag
        let info = PictureInfo::parse(&buf).unwrap();
        assert!(info.is_field_pic());
        let h264 = info.convert();
        // not frame-mbs-only: map units = mbs >> 1 = 4, minus1 = 3.
        assert_eq!(h264.pic_height_in_map_units_minus1, 3);
        assert!(h264.flags.contains(H264Flags::FIELD_PIC));
    }

    #[test]
    fn extract_sx_sign_extends() {
        // 0x26 is the 6-bit two's-complement encoding of -26; place it at bit 16.
        let v = 0x26u64 << 16;
        assert_eq!(extract_sx(v, 16, 6), -26);
        // A positive value round-trips.
        let v = 13u64 << 22;
        assert_eq!(extract_sx(v, 22, 5), 13);
    }
}
