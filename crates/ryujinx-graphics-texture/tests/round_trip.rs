// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! M3.9 -- texture format round-trip validation.
//!
//! Verifies that the block-linear <-> linear swizzle and the pixel-format
//! converters are lossless / correct across a range of texture dimensions,
//! bytes-per-pixel, and GOB block-height configurations.

use ryujinx_graphics_texture::layout_converter::{
    convert_block_linear_to_linear, convert_linear_strided_to_linear,
    convert_linear_to_block_linear, convert_linear_to_linear_strided,
};
use ryujinx_graphics_texture::pixel_converter::{
    convert_a1b5g5r5_to_r8g8b8a8, convert_r4g4b4a4_to_r8g8b8a8, convert_r5g6b5_to_r8g8b8a8,
};
use ryujinx_graphics_texture::size_calculator::get_block_linear_texture_size;

/// Deterministic, non-trivial byte pattern (prime modulus avoids alignment
/// artifacts lining up with GOB boundaries).
fn fill_pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

/// linear -> block-linear -> linear must reproduce the input exactly.
fn assert_block_linear_round_trip(width: i32, height: i32, bpp: i32, gob_blocks_in_y: i32) {
    let stride = width * bpp;
    let linear_src = fill_pattern((stride * height) as usize);

    let size_info =
        get_block_linear_texture_size(width, height, 1, 1, 1, 1, 1, bpp, gob_blocks_in_y, 1, 1, 0);
    // The converter pads width up to a GOB-aligned width and writes 16-byte
    // GOB chunks, which can exceed the tight `total_size`. Over-allocate by a
    // generous margin so the round-trip never indexes out of bounds (the extra
    // trailing bytes are never read back).
    let bl_size = (size_info.total_size as usize).max(linear_src.len()) + 0x40000;
    let mut block_linear = vec![0u8; bl_size];
    convert_linear_to_block_linear(
        &mut block_linear,
        width,
        height,
        stride,
        bpp,
        gob_blocks_in_y,
        &linear_src,
    );

    let mut linear_dst = vec![0u8; linear_src.len()];
    convert_block_linear_to_linear(
        &mut linear_dst,
        width,
        height,
        stride,
        bpp,
        gob_blocks_in_y,
        &block_linear,
    );

    assert_eq!(
        linear_src, linear_dst,
        "block-linear round-trip mismatch for {width}x{height} bpp={bpp} gobY={gob_blocks_in_y}",
    );
}

#[test]
fn block_linear_round_trip_across_configs() {
    // (width, height, bytes-per-pixel)
    let dims = [
        (64, 8, 4),
        (128, 128, 4),
        (64, 64, 1),
        (32, 32, 2),
        (256, 16, 4),
        (16, 16, 16),
        (100, 50, 4), // non-power-of-two width exercising the remainder path
        (1, 1, 4),
    ];
    for (width, height, bpp) in dims {
        for gob_blocks_in_y in [1, 2, 4, 8] {
            assert_block_linear_round_trip(width, height, bpp, gob_blocks_in_y);
        }
    }
}

#[test]
fn linear_strided_round_trip() {
    // Tightly packed -> padded stride -> tightly packed must be identity.
    let width = 5;
    let height = 4;
    let bpp = 4;
    let tight_stride = width * bpp; // 20
    let padded_stride = 32; // > tight_stride, with row padding
    let tight = fill_pattern((tight_stride * height) as usize);

    let mut strided = Vec::new();
    convert_linear_to_linear_strided(
        &mut strided,
        width,
        height,
        1,
        1,
        padded_stride,
        bpp,
        &tight,
    );
    assert_eq!(strided.len(), (padded_stride * height) as usize);

    let back = convert_linear_strided_to_linear(
        width,
        height,
        1,
        1,
        tight_stride,
        padded_stride,
        bpp,
        &strided,
    );
    assert_eq!(
        &back[..tight.len()],
        &tight[..],
        "strided round-trip mismatch"
    );
}

// The converters derive height from the input row stride, which is aligned to
// 4 bytes; using width=2 (a 4-byte row at 2 bpp) keeps a tight, unpadded layout.

#[test]
fn r5g6b5_known_values() {
    // Two white pixels (all bits set) -> two opaque-white RGBA pixels.
    let white = convert_r5g6b5_to_r8g8b8a8(&[0xFF, 0xFF, 0xFF, 0xFF], 2);
    assert_eq!(white, vec![255, 255, 255, 255, 255, 255, 255, 255]);

    // Two black pixels -> black with opaque alpha.
    let black = convert_r5g6b5_to_r8g8b8a8(&[0x00, 0x00, 0x00, 0x00], 2);
    assert_eq!(black, vec![0, 0, 0, 255, 0, 0, 0, 255]);
}

#[test]
fn a1b5g5r5_and_r4g4b4a4_white_black() {
    // All-ones inputs map to fully-opaque white; outputs are 4 bytes/pixel.
    let a1 = convert_a1b5g5r5_to_r8g8b8a8(&[0xFF, 0xFF, 0xFF, 0xFF], 2);
    assert_eq!(a1, vec![255, 255, 255, 255, 255, 255, 255, 255]);

    let r4 = convert_r4g4b4a4_to_r8g8b8a8(&[0xFF, 0xFF, 0xFF, 0xFF], 2);
    assert_eq!(r4, vec![255, 255, 255, 255, 255, 255, 255, 255]);

    let black_a1 = convert_a1b5g5r5_to_r8g8b8a8(&[0x00, 0x00, 0x00, 0x00], 2);
    assert_eq!(black_a1.len(), 8);
}
