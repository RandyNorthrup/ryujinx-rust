// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Decodes a *header-less* H.264 slice -- the real NVDEC scenario, where the
//! SPS/PPS are not in the bitstream and must be reconstructed from the picture
//! info. Strips the SPS/PPS/SEI from the red 64x64 fixture, keeps only the IDR
//! slice, builds the picture info matching the fixture's SPS/PPS, and decodes
//! through `H264Decoder::decode` (which reconstructs + prepends the SPS/PPS).

use ryujinx_graphics_nvdec::FfmpegH264Decoder;
use ryujinx_graphics_video::h264::{H264Decoder, H264Flags, H264PictureInfo};
use ryujinx_graphics_video::surface::{FrameBuffer, Surface};

const RED_64X64: &[u8] = include_bytes!("fixtures/red_64x64.264");

/// Returns the Annex-B NAL (start code + payload) whose `nal_unit_type` is
/// `wanted`, scanning for `00 00 01` start codes.
fn extract_nal(data: &[u8], wanted: u8) -> Vec<u8> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i..i + 3] == [0, 0, 1] {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    for (idx, &payload) in starts.iter().enumerate() {
        if data[payload] & 0x1f == wanted {
            let end = starts.get(idx + 1).map_or(data.len(), |&next| next - 3);
            let mut nal = vec![0, 0, 0, 1];
            nal.extend_from_slice(&data[payload..end]);
            return nal;
        }
    }
    panic!("no NAL of type {wanted} found");
}

/// The picture info matching the fixture's SPS/PPS (dumped via
/// `ffmpeg -bsf:v trace_headers`): 64x64, 4:2:0, CABAC, transform-8x8, etc.
fn fixture_picture_info() -> H264PictureInfo {
    H264PictureInfo {
        chroma_format_idc: 1,
        log2_max_frame_num_minus4: 0,
        pic_order_cnt_type: 0,
        log2_max_pic_order_cnt_lsb_minus4: 2,
        pic_width_in_mbs_minus1: 3,
        pic_height_in_map_units_minus1: 3,
        num_ref_idx_l0_active_minus1: 2,
        num_ref_idx_l1_active_minus1: 0,
        weighted_bipred_idc: 2,
        pic_init_qp_minus26: -3,
        chroma_qp_index_offset: -2,
        second_chroma_qp_index_offset: -2,
        flags: H264Flags::FRAME_MBS_ONLY
            | H264Flags::DIRECT_8X8_INFERENCE
            | H264Flags::ENTROPY_CODING_MODE
            | H264Flags::WEIGHTED_PRED
            | H264Flags::DEBLOCKING_FILTER_CONTROL_PRESENT
            | H264Flags::TRANSFORM_8X8_MODE,
        ..H264PictureInfo::default()
    }
}

#[test]
fn decodes_a_headerless_slice_via_reconstructed_sps_pps() {
    // The IDR slice (nal_unit_type 5) with its SPS/PPS/SEI stripped.
    let slice = extract_nal(RED_64X64, 5);
    assert!(
        slice.len() < RED_64X64.len(),
        "the slice should be smaller than the full stream"
    );

    let info = fixture_picture_info();
    let mut decoder = FfmpegH264Decoder::new().expect("open H.264 decoder");
    let mut output = FrameBuffer::new(64, 64);

    // `decode` reconstructs the SPS/PPS (with VUI `max_num_reorder_frames = 0`)
    // and prepends them to the header-less slice. Every frame must decode
    // immediately without ever calling `flush()` / `send_eof()`.
    for frame_idx in 0..3 {
        let got = decoder.decode(&info, &mut output, &slice);
        assert!(
            got,
            "frame {frame_idx}: header-less slice must decode immediately without flush()"
        );
        assert_eq!((output.width(), output.height()), (64, 64));
        let luma = output.y_plane()[0];
        assert_ne!(
            luma, 0,
            "frame {frame_idx}: luma should be non-zero for a red frame"
        );
        assert!(
            output.y_plane().iter().all(|&p| p.abs_diff(luma) <= 2),
            "luma should be uniform"
        );
    }
}
