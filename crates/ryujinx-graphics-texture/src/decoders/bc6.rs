// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Software decoder for the BC6H (BPTC float) block-compressed HDR format.
//!
//! Faithful port of C# `Ryujinx.Graphics.Texture.BC6Decoder` (+ the
//! `BCnDecoder.DecodeBC6` mip/layer wrapper). BC6H packs each 4x4 texel block into
//! 128 bits and decodes to `RGBA16F` (three IEEE half-float colour channels plus a
//! constant `1.0` alpha); it is used for hosts whose GPU cannot sample the format
//! natively. There are signed (`Bc6HSfloat`) and unsigned (`Bc6HUfloat`) variants.
//!
//! It reuses the already-ported shared BC6/BC7 primitives in [`crate::utils`]: the
//! 128-bit [`Block`] bit reader, the [`PARTITION_TABLE`] / [`FIX_UP_INDICES`]
//! lookups, and the [`interpolate`] endpoint blend. Everything else (the 14-mode
//! endpoint bit-unpacking switch, the delta/transform endpoint scheme, the integer
//! `unquantize`/`finish_unquantize` half-float derivation and `sign_extend`) is
//! specific to BC6 and lives here. This port is differential-tested byte-for-byte
//! against the C# decoder (see `bc6_test_vectors.txt`).

use crate::utils::{Block, FIX_UP_INDICES, PARTITION_TABLE, RgbaColor32, interpolate};

const BLOCK_WIDTH: usize = 4;
const BLOCK_HEIGHT: usize = 4;

/// The half-float bit pattern for `1.0`, used for the constant alpha channel and
/// the invalid-mode opaque-black fill.
const HALF_ONE: i32 = 0x3C00;

/// Sign-extend the low `bits` of `value` to a full `i32`.
fn sign_extend(value: i32, bits: i32) -> i32 {
    let shift = 32 - bits;
    (value << shift) >> shift
}

/// Dequantize an integer endpoint component to the signed/unsigned 16-bit
/// intermediate used before [`finish_unquantize`] (C# `BC6Decoder.Unquantize`).
fn unquantize(mut value: i32, bits: i32, signed: bool) -> i32 {
    if signed {
        if bits >= 16 {
            return value;
        }

        let sign = value < 0;
        if sign {
            value = -value;
        }

        if value == 0 {
            return value;
        } else if value >= (1 << (bits - 1)) - 1 {
            value = 0x7FFF;
        } else {
            value = ((value << 15) + 0x4000) >> (bits - 1);
        }

        if sign {
            value = -value;
        }

        value
    } else if bits >= 15 || value == 0 {
        value
    } else if value == (1 << bits) - 1 {
        0xFFFF
    } else {
        ((value << 16) + 0x8000) >> bits
    }
}

/// Convert the dequantized intermediate to the final half-float bit pattern
/// (C# `BC6Decoder.FinishUnquantize`).
fn finish_unquantize(value: i32, signed: bool) -> u16 {
    if signed {
        let mut value = if value < 0 {
            -((-value * 31) >> 5)
        } else {
            (value * 31) >> 5
        };

        let mut sign = 0;
        if value < 0 {
            sign = 0x8000;
            value = -value;
        }

        (sign | value) as u16
    } else {
        ((value * 31) >> 6) as u16
    }
}

/// Reverse the low 6 bits of `value` (C# `BC6Decoder.BitReverse6`).
fn bit_reverse6(value: i32) -> i32 {
    let mut value = ((value >> 1) & 0x55) | ((value << 1) & 0xaa);
    value = ((value >> 2) & 0x33) | ((value << 2) & 0xcc);
    value = ((value >> 4) & 0x0f) | ((value << 4) & 0xf0);
    value >> 2
}

/// Unpack the block's endpoint colours for `mode` into `endpoints`, returning the
/// subset count (`1` or `2`), or `0` if the mode is invalid (opaque-black fill).
///
/// This is a direct transcription of C# `BC6Decoder.DecodeEndPoints`: each mode has
/// its own hand-coded bit layout (base endpoints, then either directly-coded or
/// delta-coded/transformed companion endpoints), sign extension for the signed
/// variant, and per-component [`unquantize`]. (The `too_many_lines` pedantic lint
/// that the reference switch would trip is relaxed crate-wide.)
fn decode_endpoints(
    block: &Block,
    endpoints: &mut [RgbaColor32; 4],
    mode: i32,
    signed: bool,
) -> usize {
    let low = block.low;
    let high = block.high;

    // Base endpoints (`*0`/`*1`) are assigned by every valid mode; the companion
    // endpoints (`*2`/`*3`) default to 0 and are only read for two-subset modes.
    let (mut r0, mut g0, mut b0): (i32, i32, i32);
    let (mut r1, mut g1, mut b1): (i32, i32, i32);
    let (mut r2, mut g2, mut b2) = (0i32, 0i32, 0i32);
    let (mut r3, mut g3, mut b3) = (0i32, 0i32, 0i32);
    let subset_count: usize;

    match mode {
        0 => {
            r0 = (low >> 5) as i32 & 0x3FF;
            g0 = (low >> 15) as i32 & 0x3FF;
            b0 = (low >> 25) as i32 & 0x3FF;

            if signed {
                r0 = sign_extend(r0, 10);
                g0 = sign_extend(g0, 10);
                b0 = sign_extend(b0, 10);
            }

            r1 = r0 + sign_extend((low >> 35) as i32, 5);
            g1 = g0 + sign_extend((low >> 45) as i32, 5);
            b1 = b0 + sign_extend((low >> 55) as i32, 5);

            r2 = r0 + sign_extend((high >> 1) as i32, 5);
            g2 = g0 + sign_extend((((low << 2) & 0x10) | ((low >> 41) & 0xF)) as i32, 5);
            b2 = b0
                + sign_extend(
                    (((low << 1) & 0x10) | ((high << 3) & 0x08) | (low >> 61)) as i32,
                    5,
                );

            r3 = r0 + sign_extend((high >> 7) as i32, 5);
            g3 = g0 + sign_extend((((low >> 36) & 0x10) | ((low >> 51) & 0xF)) as i32, 5);
            b3 = b0
                + sign_extend(
                    ((low & 0x10)
                        | ((high >> 9) & 0x08)
                        | ((high >> 4) & 0x04)
                        | ((low >> 59) & 0x02)
                        | ((low >> 50) & 0x01)) as i32,
                    5,
                );

            r0 = unquantize(r0, 10, signed);
            g0 = unquantize(g0, 10, signed);
            b0 = unquantize(b0, 10, signed);

            r1 = unquantize(r1 & 0x3FF, 10, signed);
            g1 = unquantize(g1 & 0x3FF, 10, signed);
            b1 = unquantize(b1 & 0x3FF, 10, signed);

            r2 = unquantize(r2 & 0x3FF, 10, signed);
            g2 = unquantize(g2 & 0x3FF, 10, signed);
            b2 = unquantize(b2 & 0x3FF, 10, signed);

            r3 = unquantize(r3 & 0x3FF, 10, signed);
            g3 = unquantize(g3 & 0x3FF, 10, signed);
            b3 = unquantize(b3 & 0x3FF, 10, signed);

            subset_count = 2;
        }
        1 => {
            r0 = (low >> 5) as i32 & 0x7F;
            g0 = (low >> 15) as i32 & 0x7F;
            b0 = (low >> 25) as i32 & 0x7F;

            if signed {
                r0 = sign_extend(r0, 7);
                g0 = sign_extend(g0, 7);
                b0 = sign_extend(b0, 7);
            }

            r1 = r0 + sign_extend((low >> 35) as i32, 6);
            g1 = g0 + sign_extend((low >> 45) as i32, 6);
            b1 = b0 + sign_extend((low >> 55) as i32, 6);

            r2 = r0 + sign_extend((high >> 1) as i32, 6);
            g2 = g0
                + sign_extend(
                    (((low << 3) & 0x20) | ((low >> 20) & 0x10) | ((low >> 41) & 0x0F)) as i32,
                    6,
                );
            b2 = b0
                + sign_extend(
                    (((low >> 17) & 0x20)
                        | ((low >> 10) & 0x10)
                        | ((high << 3) & 0x08)
                        | (low >> 61)) as i32,
                    6,
                );

            r3 = r0 + sign_extend((high >> 7) as i32, 6);
            g3 = g0 + sign_extend((((low << 1) & 0x30) | ((low >> 51) & 0xF)) as i32, 6);
            b3 = b0
                + sign_extend(
                    (((low >> 28) & 0x20)
                        | ((low >> 30) & 0x10)
                        | ((low >> 29) & 0x08)
                        | ((low >> 21) & 0x04)
                        | ((low >> 12) & 0x03)) as i32,
                    6,
                );

            r0 = unquantize(r0, 7, signed);
            g0 = unquantize(g0, 7, signed);
            b0 = unquantize(b0, 7, signed);

            r1 = unquantize(r1 & 0x7F, 7, signed);
            g1 = unquantize(g1 & 0x7F, 7, signed);
            b1 = unquantize(b1 & 0x7F, 7, signed);

            r2 = unquantize(r2 & 0x7F, 7, signed);
            g2 = unquantize(g2 & 0x7F, 7, signed);
            b2 = unquantize(b2 & 0x7F, 7, signed);

            r3 = unquantize(r3 & 0x7F, 7, signed);
            g3 = unquantize(g3 & 0x7F, 7, signed);
            b3 = unquantize(b3 & 0x7F, 7, signed);

            subset_count = 2;
        }
        2 => {
            r0 = (((low >> 30) & 0x400) | ((low >> 5) & 0x3FF)) as i32;
            g0 = (((low >> 39) & 0x400) | ((low >> 15) & 0x3FF)) as i32;
            b0 = (((low >> 49) & 0x400) | ((low >> 25) & 0x3FF)) as i32;

            if signed {
                r0 = sign_extend(r0, 11);
                g0 = sign_extend(g0, 11);
                b0 = sign_extend(b0, 11);
            }

            r1 = r0 + sign_extend((low >> 35) as i32, 5);
            g1 = g0 + sign_extend((low >> 45) as i32, 4);
            b1 = b0 + sign_extend((low >> 55) as i32, 4);

            r2 = r0 + sign_extend((high >> 1) as i32, 5);
            g2 = g0 + sign_extend((low >> 41) as i32, 4);
            b2 = b0 + sign_extend((((high << 3) & 8) | (low >> 61)) as i32, 4);

            r3 = r0 + sign_extend((high >> 7) as i32, 5);
            g3 = g0 + sign_extend((low >> 51) as i32, 4);
            b3 = b0
                + sign_extend(
                    (((high >> 9) & 8) | ((high >> 4) & 4) | ((low >> 59) & 2) | ((low >> 50) & 1))
                        as i32,
                    4,
                );

            r0 = unquantize(r0, 11, signed);
            g0 = unquantize(g0, 11, signed);
            b0 = unquantize(b0, 11, signed);

            r1 = unquantize(r1 & 0x7FF, 11, signed);
            g1 = unquantize(g1 & 0x7FF, 11, signed);
            b1 = unquantize(b1 & 0x7FF, 11, signed);

            r2 = unquantize(r2 & 0x7FF, 11, signed);
            g2 = unquantize(g2 & 0x7FF, 11, signed);
            b2 = unquantize(b2 & 0x7FF, 11, signed);

            r3 = unquantize(r3 & 0x7FF, 11, signed);
            g3 = unquantize(g3 & 0x7FF, 11, signed);
            b3 = unquantize(b3 & 0x7FF, 11, signed);

            subset_count = 2;
        }
        3 => {
            r0 = (low >> 5) as i32 & 0x3FF;
            g0 = (low >> 15) as i32 & 0x3FF;
            b0 = (low >> 25) as i32 & 0x3FF;

            r1 = (low >> 35) as i32 & 0x3FF;
            g1 = (low >> 45) as i32 & 0x3FF;
            b1 = (((high << 9) & 0x200) | (low >> 55)) as i32;

            if signed {
                r0 = sign_extend(r0, 10);
                g0 = sign_extend(g0, 10);
                b0 = sign_extend(b0, 10);

                r1 = sign_extend(r1, 10);
                g1 = sign_extend(g1, 10);
                b1 = sign_extend(b1, 10);
            }

            r0 = unquantize(r0, 10, signed);
            g0 = unquantize(g0, 10, signed);
            b0 = unquantize(b0, 10, signed);

            r1 = unquantize(r1, 10, signed);
            g1 = unquantize(g1, 10, signed);
            b1 = unquantize(b1, 10, signed);

            subset_count = 1;
        }
        6 => {
            r0 = (((low >> 29) & 0x400) | ((low >> 5) & 0x3FF)) as i32;
            g0 = (((low >> 40) & 0x400) | ((low >> 15) & 0x3FF)) as i32;
            b0 = (((low >> 49) & 0x400) | ((low >> 25) & 0x3FF)) as i32;

            if signed {
                r0 = sign_extend(r0, 11);
                g0 = sign_extend(g0, 11);
                b0 = sign_extend(b0, 11);
            }

            r1 = r0 + sign_extend((low >> 35) as i32, 4);
            g1 = g0 + sign_extend((low >> 45) as i32, 5);
            b1 = b0 + sign_extend((low >> 55) as i32, 4);

            r2 = r0 + sign_extend((high >> 1) as i32, 4);
            g2 = g0 + sign_extend((((high >> 7) & 0x10) | ((low >> 41) & 0x0F)) as i32, 5);
            b2 = b0 + sign_extend((((high << 3) & 0x08) | (low >> 61)) as i32, 4);

            r3 = r0 + sign_extend((high >> 7) as i32, 4);
            g3 = g0 + sign_extend((((low >> 36) & 0x10) | ((low >> 51) & 0x0F)) as i32, 5);
            b3 = b0
                + sign_extend(
                    (((high >> 9) & 8) | ((high >> 4) & 4) | ((low >> 59) & 2) | ((high >> 5) & 1))
                        as i32,
                    4,
                );

            r0 = unquantize(r0, 11, signed);
            g0 = unquantize(g0, 11, signed);
            b0 = unquantize(b0, 11, signed);

            r1 = unquantize(r1 & 0x7FF, 11, signed);
            g1 = unquantize(g1 & 0x7FF, 11, signed);
            b1 = unquantize(b1 & 0x7FF, 11, signed);

            r2 = unquantize(r2 & 0x7FF, 11, signed);
            g2 = unquantize(g2 & 0x7FF, 11, signed);
            b2 = unquantize(b2 & 0x7FF, 11, signed);

            r3 = unquantize(r3 & 0x7FF, 11, signed);
            g3 = unquantize(g3 & 0x7FF, 11, signed);
            b3 = unquantize(b3 & 0x7FF, 11, signed);

            subset_count = 2;
        }
        7 => {
            r0 = (((low >> 34) & 0x400) | ((low >> 5) & 0x3FF)) as i32;
            g0 = (((low >> 44) & 0x400) | ((low >> 15) & 0x3FF)) as i32;
            b0 = (((high << 10) & 0x400) | ((low >> 25) & 0x3FF)) as i32;

            if signed {
                r0 = sign_extend(r0, 11);
                g0 = sign_extend(g0, 11);
                b0 = sign_extend(b0, 11);
            }

            r1 = (r0 + sign_extend((low >> 35) as i32, 9)) & 0x7FF;
            g1 = (g0 + sign_extend((low >> 45) as i32, 9)) & 0x7FF;
            b1 = (b0 + sign_extend((low >> 55) as i32, 9)) & 0x7FF;

            r0 = unquantize(r0, 11, signed);
            g0 = unquantize(g0, 11, signed);
            b0 = unquantize(b0, 11, signed);

            r1 = unquantize(r1, 11, signed);
            g1 = unquantize(g1, 11, signed);
            b1 = unquantize(b1, 11, signed);

            subset_count = 1;
        }
        10 => {
            r0 = (((low >> 29) & 0x400) | ((low >> 5) & 0x3FF)) as i32;
            g0 = (((low >> 39) & 0x400) | ((low >> 15) & 0x3FF)) as i32;
            b0 = (((low >> 50) & 0x400) | ((low >> 25) & 0x3FF)) as i32;

            if signed {
                r0 = sign_extend(r0, 11);
                g0 = sign_extend(g0, 11);
                b0 = sign_extend(b0, 11);
            }

            r1 = r0 + sign_extend((low >> 35) as i32, 4);
            g1 = g0 + sign_extend((low >> 45) as i32, 4);
            b1 = b0 + sign_extend((low >> 55) as i32, 5);

            r2 = r0 + sign_extend((high >> 1) as i32, 4);
            g2 = g0 + sign_extend((low >> 41) as i32, 4);
            b2 = b0
                + sign_extend(
                    (((low >> 36) & 0x10) | ((high << 3) & 8) | (low >> 61)) as i32,
                    5,
                );

            r3 = r0 + sign_extend((high >> 7) as i32, 4);
            g3 = g0 + sign_extend((low >> 51) as i32, 4);
            b3 = b0
                + sign_extend(
                    (((high >> 7) & 0x10)
                        | ((high >> 9) & 0x08)
                        | ((high >> 4) & 0x06)
                        | ((low >> 50) & 0x01)) as i32,
                    5,
                );

            r0 = unquantize(r0, 11, signed);
            g0 = unquantize(g0, 11, signed);
            b0 = unquantize(b0, 11, signed);

            r1 = unquantize(r1 & 0x7FF, 11, signed);
            g1 = unquantize(g1 & 0x7FF, 11, signed);
            b1 = unquantize(b1 & 0x7FF, 11, signed);

            r2 = unquantize(r2 & 0x7FF, 11, signed);
            g2 = unquantize(g2 & 0x7FF, 11, signed);
            b2 = unquantize(b2 & 0x7FF, 11, signed);

            r3 = unquantize(r3 & 0x7FF, 11, signed);
            g3 = unquantize(g3 & 0x7FF, 11, signed);
            b3 = unquantize(b3 & 0x7FF, 11, signed);

            subset_count = 2;
        }
        11 => {
            r0 = (((low >> 32) & 0x800) | ((low >> 34) & 0x400) | ((low >> 5) & 0x3FF)) as i32;
            g0 = (((low >> 42) & 0x800) | ((low >> 44) & 0x400) | ((low >> 15) & 0x3FF)) as i32;
            b0 = (((low >> 52) & 0x800) | ((high << 10) & 0x400) | ((low >> 25) & 0x3FF)) as i32;

            if signed {
                r0 = sign_extend(r0, 12);
                g0 = sign_extend(g0, 12);
                b0 = sign_extend(b0, 12);
            }

            r1 = (r0 + sign_extend((low >> 35) as i32, 8)) & 0xFFF;
            g1 = (g0 + sign_extend((low >> 45) as i32, 8)) & 0xFFF;
            b1 = (b0 + sign_extend((low >> 55) as i32, 8)) & 0xFFF;

            r0 = unquantize(r0, 12, signed);
            g0 = unquantize(g0, 12, signed);
            b0 = unquantize(b0, 12, signed);

            r1 = unquantize(r1, 12, signed);
            g1 = unquantize(g1, 12, signed);
            b1 = unquantize(b1, 12, signed);

            subset_count = 1;
        }
        14 => {
            r0 = (low >> 5) as i32 & 0x1FF;
            g0 = (low >> 15) as i32 & 0x1FF;
            b0 = (low >> 25) as i32 & 0x1FF;

            if signed {
                r0 = sign_extend(r0, 9);
                g0 = sign_extend(g0, 9);
                b0 = sign_extend(b0, 9);
            }

            r1 = r0 + sign_extend((low >> 35) as i32, 5);
            g1 = g0 + sign_extend((low >> 45) as i32, 5);
            b1 = b0 + sign_extend((low >> 55) as i32, 5);

            r2 = r0 + sign_extend((high >> 1) as i32, 5);
            g2 = g0 + sign_extend((((low >> 20) & 0x10) | ((low >> 41) & 0xF)) as i32, 5);
            b2 = b0
                + sign_extend(
                    (((low >> 10) & 0x10) | ((high << 3) & 8) | (low >> 61)) as i32,
                    5,
                );

            r3 = r0 + sign_extend((high >> 7) as i32, 5);
            g3 = g0 + sign_extend((((low >> 36) & 0x10) | ((low >> 51) & 0xF)) as i32, 5);
            b3 = b0
                + sign_extend(
                    (((low >> 30) & 0x10)
                        | ((high >> 9) & 0x08)
                        | ((high >> 4) & 0x04)
                        | ((low >> 59) & 0x02)
                        | ((low >> 50) & 0x01)) as i32,
                    5,
                );

            r0 = unquantize(r0, 9, signed);
            g0 = unquantize(g0, 9, signed);
            b0 = unquantize(b0, 9, signed);

            r1 = unquantize(r1 & 0x1FF, 9, signed);
            g1 = unquantize(g1 & 0x1FF, 9, signed);
            b1 = unquantize(b1 & 0x1FF, 9, signed);

            r2 = unquantize(r2 & 0x1FF, 9, signed);
            g2 = unquantize(g2 & 0x1FF, 9, signed);
            b2 = unquantize(b2 & 0x1FF, 9, signed);

            r3 = unquantize(r3 & 0x1FF, 9, signed);
            g3 = unquantize(g3 & 0x1FF, 9, signed);
            b3 = unquantize(b3 & 0x1FF, 9, signed);

            subset_count = 2;
        }
        15 => {
            r0 = (bit_reverse6((low >> 39) as i32 & 0x3F) << 10) | ((low >> 5) as i32 & 0x3FF);
            g0 = (bit_reverse6((low >> 49) as i32 & 0x3F) << 10) | ((low >> 15) as i32 & 0x3FF);
            b0 = ((bit_reverse6((low >> 59) as i32) | (high & 1) as i32) << 10)
                | ((low >> 25) as i32 & 0x3FF);

            if signed {
                r0 = sign_extend(r0, 16);
                g0 = sign_extend(g0, 16);
                b0 = sign_extend(b0, 16);
            }

            r1 = (r0 + sign_extend((low >> 35) as i32, 4)) & 0xFFFF;
            g1 = (g0 + sign_extend((low >> 45) as i32, 4)) & 0xFFFF;
            b1 = (b0 + sign_extend((low >> 55) as i32, 4)) & 0xFFFF;

            r0 = unquantize(r0, 16, signed);
            g0 = unquantize(g0, 16, signed);
            b0 = unquantize(b0, 16, signed);

            r1 = unquantize(r1, 16, signed);
            g1 = unquantize(g1, 16, signed);
            b1 = unquantize(b1, 16, signed);

            subset_count = 1;
        }
        18 => {
            r0 = (low >> 5) as i32 & 0xFF;
            g0 = (low >> 15) as i32 & 0xFF;
            b0 = (low >> 25) as i32 & 0xFF;

            if signed {
                r0 = sign_extend(r0, 8);
                g0 = sign_extend(g0, 8);
                b0 = sign_extend(b0, 8);
            }

            r1 = r0 + sign_extend((low >> 35) as i32, 6);
            g1 = g0 + sign_extend((low >> 45) as i32, 5);
            b1 = b0 + sign_extend((low >> 55) as i32, 5);

            r2 = r0 + sign_extend((high >> 1) as i32, 6);
            g2 = g0 + sign_extend((((low >> 20) & 0x10) | ((low >> 41) & 0xF)) as i32, 5);
            b2 = b0
                + sign_extend(
                    (((low >> 10) & 0x10) | ((high << 3) & 8) | (low >> 61)) as i32,
                    5,
                );

            r3 = r0 + sign_extend((high >> 7) as i32, 6);
            g3 = g0 + sign_extend((((low >> 9) & 0x10) | ((low >> 51) & 0xF)) as i32, 5);
            b3 = b0
                + sign_extend(
                    (((low >> 30) & 0x18)
                        | ((low >> 21) & 0x04)
                        | ((low >> 59) & 0x02)
                        | ((low >> 50) & 0x01)) as i32,
                    5,
                );

            r0 = unquantize(r0, 8, signed);
            g0 = unquantize(g0, 8, signed);
            b0 = unquantize(b0, 8, signed);

            r1 = unquantize(r1 & 0xFF, 8, signed);
            g1 = unquantize(g1 & 0xFF, 8, signed);
            b1 = unquantize(b1 & 0xFF, 8, signed);

            r2 = unquantize(r2 & 0xFF, 8, signed);
            g2 = unquantize(g2 & 0xFF, 8, signed);
            b2 = unquantize(b2 & 0xFF, 8, signed);

            r3 = unquantize(r3 & 0xFF, 8, signed);
            g3 = unquantize(g3 & 0xFF, 8, signed);
            b3 = unquantize(b3 & 0xFF, 8, signed);

            subset_count = 2;
        }
        22 => {
            r0 = (low >> 5) as i32 & 0xFF;
            g0 = (low >> 15) as i32 & 0xFF;
            b0 = (low >> 25) as i32 & 0xFF;

            if signed {
                r0 = sign_extend(r0, 8);
                g0 = sign_extend(g0, 8);
                b0 = sign_extend(b0, 8);
            }

            r1 = r0 + sign_extend((low >> 35) as i32, 5);
            g1 = g0 + sign_extend((low >> 45) as i32, 6);
            b1 = b0 + sign_extend((low >> 55) as i32, 5);

            r2 = r0 + sign_extend((high >> 1) as i32, 5);
            g2 = g0
                + sign_extend(
                    (((low >> 18) & 0x20) | ((low >> 20) & 0x10) | ((low >> 41) & 0xF)) as i32,
                    6,
                );
            b2 = b0
                + sign_extend(
                    (((low >> 10) & 0x10) | ((high << 3) & 0x08) | (low >> 61)) as i32,
                    5,
                );

            r3 = r0 + sign_extend((high >> 7) as i32, 5);
            g3 = g0
                + sign_extend(
                    (((low >> 28) & 0x20) | ((low >> 36) & 0x10) | ((low >> 51) & 0x0F)) as i32,
                    6,
                );
            b3 = b0
                + sign_extend(
                    (((low >> 30) & 0x10)
                        | ((high >> 9) & 0x08)
                        | ((high >> 4) & 0x04)
                        | ((low >> 59) & 0x02)
                        | ((low >> 13) & 0x01)) as i32,
                    5,
                );

            r0 = unquantize(r0, 8, signed);
            g0 = unquantize(g0, 8, signed);
            b0 = unquantize(b0, 8, signed);

            r1 = unquantize(r1 & 0xFF, 8, signed);
            g1 = unquantize(g1 & 0xFF, 8, signed);
            b1 = unquantize(b1 & 0xFF, 8, signed);

            r2 = unquantize(r2 & 0xFF, 8, signed);
            g2 = unquantize(g2 & 0xFF, 8, signed);
            b2 = unquantize(b2 & 0xFF, 8, signed);

            r3 = unquantize(r3 & 0xFF, 8, signed);
            g3 = unquantize(g3 & 0xFF, 8, signed);
            b3 = unquantize(b3 & 0xFF, 8, signed);

            subset_count = 2;
        }
        26 => {
            r0 = (low >> 5) as i32 & 0xFF;
            g0 = (low >> 15) as i32 & 0xFF;
            b0 = (low >> 25) as i32 & 0xFF;

            if signed {
                r0 = sign_extend(r0, 8);
                g0 = sign_extend(g0, 8);
                b0 = sign_extend(b0, 8);
            }

            r1 = r0 + sign_extend((low >> 35) as i32, 5);
            g1 = g0 + sign_extend((low >> 45) as i32, 5);
            b1 = b0 + sign_extend((low >> 55) as i32, 6);

            r2 = r0 + sign_extend((high >> 1) as i32, 5);
            g2 = g0 + sign_extend((((low >> 20) & 0x10) | ((low >> 41) & 0xF)) as i32, 5);
            b2 = b0
                + sign_extend(
                    (((low >> 18) & 0x20)
                        | ((low >> 10) & 0x10)
                        | ((high << 3) & 0x08)
                        | (low >> 61)) as i32,
                    6,
                );

            r3 = r0 + sign_extend((high >> 7) as i32, 5);
            g3 = g0 + sign_extend((((low >> 36) & 0x10) | ((low >> 51) & 0xF)) as i32, 5);
            b3 = b0
                + sign_extend(
                    (((low >> 28) & 0x20)
                        | ((low >> 30) & 0x10)
                        | ((high >> 9) & 0x08)
                        | ((high >> 4) & 0x04)
                        | ((low >> 12) & 0x02)
                        | ((low >> 50) & 0x01)) as i32,
                    6,
                );

            r0 = unquantize(r0, 8, signed);
            g0 = unquantize(g0, 8, signed);
            b0 = unquantize(b0, 8, signed);

            r1 = unquantize(r1 & 0xFF, 8, signed);
            g1 = unquantize(g1 & 0xFF, 8, signed);
            b1 = unquantize(b1 & 0xFF, 8, signed);

            r2 = unquantize(r2 & 0xFF, 8, signed);
            g2 = unquantize(g2 & 0xFF, 8, signed);
            b2 = unquantize(b2 & 0xFF, 8, signed);

            r3 = unquantize(r3 & 0xFF, 8, signed);
            g3 = unquantize(g3 & 0xFF, 8, signed);
            b3 = unquantize(b3 & 0xFF, 8, signed);

            subset_count = 2;
        }
        30 => {
            r0 = (low >> 5) as i32 & 0x3F;
            g0 = (low >> 15) as i32 & 0x3F;
            b0 = (low >> 25) as i32 & 0x3F;

            r1 = (low >> 35) as i32 & 0x3F;
            g1 = (low >> 45) as i32 & 0x3F;
            b1 = (low >> 55) as i32 & 0x3F;

            r2 = (high >> 1) as i32 & 0x3F;
            g2 = (((low >> 16) & 0x20) | ((low >> 20) & 0x10) | ((low >> 41) & 0xF)) as i32;
            b2 = (((low >> 17) & 0x20) | ((low >> 10) & 0x10) | ((high << 3) & 0x08) | (low >> 61))
                as i32;

            r3 = (high >> 7) as i32 & 0x3F;
            g3 = (((low >> 26) & 0x20) | ((low >> 7) & 0x10) | ((low >> 51) & 0xF)) as i32;
            b3 = (((low >> 28) & 0x20)
                | ((low >> 30) & 0x10)
                | ((low >> 29) & 0x08)
                | ((low >> 21) & 0x04)
                | ((low >> 12) & 0x03)) as i32;

            if signed {
                r0 = sign_extend(r0, 6);
                g0 = sign_extend(g0, 6);
                b0 = sign_extend(b0, 6);

                r1 = sign_extend(r1, 6);
                g1 = sign_extend(g1, 6);
                b1 = sign_extend(b1, 6);

                r2 = sign_extend(r2, 6);
                g2 = sign_extend(g2, 6);
                b2 = sign_extend(b2, 6);

                r3 = sign_extend(r3, 6);
                g3 = sign_extend(g3, 6);
                b3 = sign_extend(b3, 6);
            }

            r0 = unquantize(r0, 6, signed);
            g0 = unquantize(g0, 6, signed);
            b0 = unquantize(b0, 6, signed);

            r1 = unquantize(r1, 6, signed);
            g1 = unquantize(g1, 6, signed);
            b1 = unquantize(b1, 6, signed);

            r2 = unquantize(r2, 6, signed);
            g2 = unquantize(g2, 6, signed);
            b2 = unquantize(b2, 6, signed);

            r3 = unquantize(r3, 6, signed);
            g3 = unquantize(g3, 6, signed);
            b3 = unquantize(b3, 6, signed);

            subset_count = 2;
        }
        _ => {
            return 0;
        }
    }

    endpoints[0] = RgbaColor32::new(r0, g0, b0, HALF_ONE);
    endpoints[1] = RgbaColor32::new(r1, g1, b1, HALF_ONE);

    if subset_count > 1 {
        endpoints[2] = RgbaColor32::new(r2, g2, b2, HALF_ONE);
        endpoints[3] = RgbaColor32::new(r3, g3, b3, HALF_ONE);
    }

    subset_count
}

/// Decode one 128-bit BC6 block into the `w`x`h` texel region whose top-left texel
/// is at pixel `origin` in `output` (row stride `width` pixels, `RGBA16F`).
fn decode_block(
    block: &Block,
    output: &mut [u8],
    origin: usize,
    w: usize,
    h: usize,
    width: usize,
    signed: bool,
) {
    let mut mode = (block.low & 3) as i32;
    if mode & 2 != 0 {
        mode = (block.low & 0x1f) as i32;
    }

    let mut endpoints = [RgbaColor32::new(0, 0, 0, HALF_ONE); 4];
    let subset_count = decode_endpoints(block, &mut endpoints, mode, signed);

    if subset_count == 0 {
        // Invalid mode: the spec mandates hardware fills the block with opaque black.
        let texel = (HALF_ONE as u64) << 48;
        for ty in 0..h {
            for tx in 0..w {
                let base = (origin + ty * width + tx) * 8;
                output[base..base + 8].copy_from_slice(&texel.to_le_bytes());
            }
        }
        return;
    }

    let partition;
    let index_bit_count: i32;
    let mut indices: u64;

    if subset_count > 1 {
        partition = ((block.high >> 13) & 0x1F) as usize;
        index_bit_count = 3;

        let fix_up_index = i32::from(FIX_UP_INDICES[subset_count - 1][partition][1]) * 3;
        let low_mask = (u64::MAX >> (65 - fix_up_index)) << 3;
        let high_mask = u64::MAX << (fix_up_index + 3);

        indices = ((block.high >> 16) & high_mask)
            | ((block.high >> 17) & low_mask)
            | ((block.high >> 18) & 3);
    } else {
        partition = 0;
        index_bit_count = 4;
        indices = (block.high & !0xF) | ((block.high >> 1) & 7);
    }

    let index_mask = (1u64 << index_bit_count) - 1;
    let partition_table = &PARTITION_TABLE[subset_count - 1][partition];

    for ty in 0..h {
        for tx in 0..w {
            let index = (indices & index_mask) as usize;
            let endpoint_base = (partition_table[ty * 4 + tx] as usize) << 1;

            let color1 = endpoints[endpoint_base];
            let color2 = endpoints[endpoint_base + 1];

            let color = interpolate(color1, color2, index, index_bit_count as usize);

            let texel = u64::from(finish_unquantize(color.r, signed))
                | (u64::from(finish_unquantize(color.g, signed)) << 16)
                | (u64::from(finish_unquantize(color.b, signed)) << 32)
                | ((HALF_ONE as u64) << 48);

            let base = (origin + ty * width + tx) * 8;
            output[base..base + 8].copy_from_slice(&texel.to_le_bytes());

            indices >>= index_bit_count;
        }
    }
}

/// Decode a single BC6 surface (`width`x`height`) from blocks starting at byte
/// `base` in `data`, writing `RGBA16F` into `output` with row stride `width`.
fn decode_surface(
    output: &mut [u8],
    data: &[u8],
    base: usize,
    width: usize,
    height: usize,
    signed: bool,
) {
    let w_in_blocks = width.div_ceil(BLOCK_WIDTH);
    let h_in_blocks = height.div_ceil(BLOCK_HEIGHT);

    for by in 0..h_in_blocks {
        let y2 = by * BLOCK_HEIGHT;
        let bh = BLOCK_HEIGHT.min(height - y2);

        for bx in 0..w_in_blocks {
            let x2 = bx * BLOCK_WIDTH;
            let bw = BLOCK_WIDTH.min(width - x2);

            let block = Block::read_bytes(data, base + (by * w_in_blocks + bx) * 16);
            decode_block(&block, output, y2 * width + x2, bw, bh, width, signed);
        }
    }
}

/// Decode BC6H (BPTC float) into `RGBA16F`, iterating all mip levels, array layers
/// and depth slices (C# `BCnDecoder.DecodeBC6`). `signed` selects the `Sfloat`
/// (vs `Ufloat`) variant.
#[must_use]
pub fn decode_bc6(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
    signed: bool,
) -> Vec<u8> {
    let mut size = 0;
    for l in 0..levels {
        size += (width >> l).max(1) * (height >> l).max(1) * (depth >> l).max(1) * layers * 8;
    }

    let mut output = vec![0u8; size];

    let (mut w, mut h, mut d) = (width, height, depth);
    let mut in_off = 0;
    let mut out_off = 0;

    for _ in 0..levels {
        let bw = w.div_ceil(BLOCK_WIDTH);
        let bh = h.div_ceil(BLOCK_HEIGHT);

        for _ in 0..layers {
            for _ in 0..d {
                decode_surface(&mut output[out_off..], data, in_off, w, h, signed);
                in_off += bw * bh * 16;
                out_off += w * h * 8;
            }
        }

        w = (w >> 1).max(1);
        h = (h >> 1).max(1);
        d = (d >> 1).max(1);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::{HALF_ONE, bit_reverse6, decode_bc6, finish_unquantize, sign_extend, unquantize};

    #[test]
    fn sign_extend_low_bits() {
        assert_eq!(sign_extend(0b0111, 4), 7);
        assert_eq!(sign_extend(0b1000, 4), -8);
        assert_eq!(sign_extend(0b1111, 4), -1);
        assert_eq!(sign_extend(0x1F, 5), -1);
    }

    #[test]
    fn bit_reverse6_reverses_low_six() {
        assert_eq!(bit_reverse6(0b000001), 0b100000);
        assert_eq!(bit_reverse6(0b100000), 0b000001);
        assert_eq!(bit_reverse6(0b111111), 0b111111);
        assert_eq!(bit_reverse6(0b000000), 0);
    }

    #[test]
    fn unquantize_unsigned_endpoints() {
        // bits >= 15 or value 0 pass through.
        assert_eq!(unquantize(0, 10, false), 0);
        assert_eq!(unquantize(1234, 16, false), 1234);
        // Max value maps to 0xFFFF.
        assert_eq!(unquantize((1 << 10) - 1, 10, false), 0xFFFF);
        // Otherwise ((v << 16) + 0x8000) >> bits.
        assert_eq!(unquantize(512, 10, false), ((512 << 16) + 0x8000) >> 10);
    }

    #[test]
    fn unquantize_signed_endpoints() {
        assert_eq!(unquantize(0, 10, true), 0);
        assert_eq!(unquantize(1234, 16, true), 1234);
        // A negative value is processed by magnitude then re-signed.
        let pos = unquantize(200, 10, true);
        assert_eq!(unquantize(-200, 10, true), -pos);
    }

    #[test]
    fn finish_unquantize_scales() {
        assert_eq!(finish_unquantize(0, false), 0);
        assert_eq!(finish_unquantize(64, false), (64 * 31) >> 6);
        // Signed sets the sign bit for negatives.
        assert_eq!(finish_unquantize(-64, true), 0x8000 | ((64 * 31) >> 5));
    }

    #[test]
    fn invalid_mode_is_opaque_black() {
        // Mode 31 (low 5 bits = 0b11111) is not a valid BC6 mode. (A low 2-bit field
        // of 0/1 always selects the 2-bit modes 0/1, so the smallest reachable
        // *invalid* 5-bit mode has its low two bits set.) The spec fills it with
        // opaque black: R=G=B=0, A=1.0 (HALF_ONE) in the high 16 bits of the texel.
        let mut block = [0u8; 16];
        block[0] = 0b0001_1111; // mode field = 31
        let out = decode_bc6(&block, 4, 4, 1, 1, 1, false);
        assert_eq!(out.len(), 4 * 4 * 8);
        for texel in out.chunks_exact(8) {
            assert_eq!(texel, &[0, 0, 0, 0, 0, 0, 0x00, 0x3C]);
        }
        assert_eq!(HALF_ONE, 0x3C00);
    }

    /// Differential test: decode every golden block generated by the C# oracle
    /// (`bc6_test_vectors.txt`) and assert byte-for-byte equality. Covers all 14
    /// modes (+ invalid), signed and unsigned, single/multi-block and partial-edge
    /// surfaces.
    #[test]
    fn matches_reference_decoder() {
        let vectors = include_str!("bc6_test_vectors.txt");
        let mut count = 0;
        for (line_no, line) in vectors.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut fields = line.split_whitespace();
            let w: usize = fields.next().unwrap().parse().unwrap();
            let h: usize = fields.next().unwrap().parse().unwrap();
            let signed = fields.next().unwrap() == "1";
            let input = decode_hex(fields.next().unwrap());
            let expected = decode_hex(fields.next().unwrap());

            let got = decode_bc6(&input, w, h, 1, 1, 1, signed);
            assert_eq!(
                got,
                expected,
                "mismatch on line {} (w={w} h={h} signed={signed})",
                line_no + 1
            );
            count += 1;
        }
        assert!(count >= 100, "expected the full vector set, got {count}");
    }

    fn decode_hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }
}
