// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Decodes a real H.264 Annex-B keyframe (a 64x64 red frame, generated with
//! libx264) through the FFmpeg decoder and checks the output surface.

use ryujinx_graphics_nvdec::FfmpegH264Decoder;
use ryujinx_graphics_video::surface::{FrameBuffer, Surface};

/// A single 64x64 red I-frame, Annex-B (SPS + PPS + IDR), from
/// `ffmpeg -f lavfi -i color=c=red:s=64x64 -frames:v 1 -c:v libx264 -f h264`.
const RED_64X64: &[u8] = include_bytes!("fixtures/red_64x64.264");

#[test]
fn decodes_a_real_h264_keyframe() {
    let mut decoder = FfmpegH264Decoder::new().expect("open H.264 decoder");
    let mut output = FrameBuffer::new(64, 64);

    // Send the keyframe, then flush to drain the single buffered frame.
    let mut got_frame = decoder.decode_into(&mut output, RED_64X64);
    if !got_frame {
        got_frame = decoder.flush(&mut output);
    }

    assert!(got_frame, "the keyframe should decode to a frame");
    assert_eq!((output.width(), output.height()), (64, 64));

    // A solid red frame has a roughly uniform, non-zero luma plane.
    let luma = output.y_plane()[0];
    assert_ne!(luma, 0, "luma should be non-zero for a red frame");
    assert!(
        output.y_plane().iter().all(|&p| p.abs_diff(luma) <= 2),
        "luma should be uniform"
    );
}
