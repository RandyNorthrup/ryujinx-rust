// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The VIC pixel pipeline end to end: an NV12 surface is read into RGBA16, run
//! through the colour-conversion matrix by the blender, and encoded to an output
//! format -- the exact path the engine drives, minus the guest-memory plumbing.

use ryujinx_graphics_vic::{ColorMatrix, Rectangle, Surface, blend_one, read_nv12, write_a8b8g8r8};

/// An enabled diagonal colour matrix (`diag` on the diagonal, `rshift = 0`): each
/// output component is `(diag * input) >> 8`.
fn diagonal_matrix(diag: i32) -> ColorMatrix {
    let mut words = [0u64; 4];
    let bits = |v: i32| u64::from(u32::from_ne_bytes(v.to_ne_bytes())) & 0xf_ffff;
    words[0] |= bits(diag); // c00 (R from X)
    words[1] |= bits(diag) << 20; // c11 (G from Y)
    words[2] |= bits(diag) << 40; // c22 (B from Z)
    words[1] |= 1 << 63; // enable
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ColorMatrix::parse(&bytes).unwrap()
}

/// A uniform 4x4 NV12 surface (Y = 0x40, U = 0x80, V = 0xC0).
fn uniform_nv12() -> (Vec<u8>, Vec<u8>) {
    (vec![0x40u8; 4 * 4], [0x80u8, 0xC0].repeat(4))
}

#[test]
fn nv12_identity_matrix_round_trips_to_rgba() {
    let (y, uv) = uniform_nv12();
    let mut src = Surface::default();
    read_nv12(&mut src, &y, 4, &uv, 4, (4, 4));

    let mut dst = Surface::new(4, 4);
    blend_one(
        &mut dst,
        &src,
        &diagonal_matrix(256),
        0,
        1023,
        Rectangle::new(0, 0, 4, 4),
    );

    // Identity matrix: Y/U/V pass through and downsample back to the input bytes.
    let mut out = Vec::new();
    write_a8b8g8r8(&dst, &mut out);
    assert_eq!(&out[0..4], &[0x40, 0x80, 0xC0, 0xFF]); // R, G, B, A
}

#[test]
fn nv12_scaling_matrix_is_applied_in_pipeline() {
    let (y, uv) = uniform_nv12();
    let mut src = Surface::default();
    read_nv12(&mut src, &y, 4, &uv, 4, (4, 4));

    let mut dst = Surface::new(4, 4);
    // 512 on the diagonal doubles each component: out = (512 * (v << 2)) >> 8 = 2v << 2.
    blend_one(
        &mut dst,
        &src,
        &diagonal_matrix(512),
        0,
        1023,
        Rectangle::new(0, 0, 4, 4),
    );

    let mut out = Vec::new();
    write_a8b8g8r8(&dst, &mut out);
    // Downsample(2 * (v << 2)) = 2v: R = 0x80, G = 0x100->clamped? 2*0x80=0x100=256, <1023 ok -> 0x100>>2... wait recompute.
    // R: (512 * (0x40<<2)) >> 8 = (512 * 0x100) >> 8 = 0x200; downsample(0x200) = 0x80.
    // G: (512 * (0x80<<2)) >> 8 = (512 * 0x200) >> 8 = 0x400 = 1024 -> clamped to 1023; downsample = 0xFF.
    // B: (512 * (0xC0<<2)) >> 8 = 0x600 = 1536 -> clamped 1023; downsample = 0xFF.
    assert_eq!(&out[0..4], &[0x80, 0xFF, 0xFF, 0xFF]);
}
