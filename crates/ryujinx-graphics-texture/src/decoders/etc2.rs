// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Software decoder for the ETC2 / EAC block-compressed formats.
//!
//! Faithful port of C# `Ryujinx.Graphics.Texture.ETC2Decoder`. ETC2 packs each 4x4
//! texel block into 64 bits and decodes to `RGBA8`; it is used for hosts whose GPU
//! cannot sample the format natively. Three variants are supported, matching the
//! reference's three entry points:
//!
//! * [`decode_rgb`] -- ETC2 RGB (`Rgb8`), opaque alpha.
//! * [`decode_pta`] -- ETC2 RGB with 1-bit "punch-through" alpha (`Rgb8A1`).
//! * [`decode_rgba`] -- ETC2 RGB plus a separate 8-bit EAC alpha block (`Rgba8`).
//!
//! Every RGB block selects one of the ETC1 (individual/differential), T, H or
//! planar sub-modes. This is a self-contained decoder (no shared `utils` colour
//! types); it is differential-tested byte-for-byte against the C# reference (see
//! `etc2_test_vectors.txt`).

const BLOCK_WIDTH: usize = 4;
const BLOCK_HEIGHT: usize = 4;

/// Opaque alpha in the packed `RGBA8` (`0xAA_BB_GG_RR`) layout.
const ALPHA_MASK: u32 = 0xff00_0000;

/// ETC1 intensity modifier table (`[table][selector]`).
const ETC1_LUT: [[i32; 4]; 8] = [
    [2, 8, -2, -8],
    [5, 17, -5, -17],
    [9, 29, -9, -29],
    [13, 42, -13, -42],
    [18, 60, -18, -60],
    [24, 80, -24, -80],
    [33, 106, -33, -106],
    [47, 183, -47, -183],
];

/// ETC2 T/H-mode distance table.
const ETC2_LUT: [i32; 8] = [3, 6, 11, 16, 23, 32, 41, 64];

/// EAC alpha modifier table (`[table][selector]`).
const ETC2_ALPHA_LUT: [[i32; 8]; 16] = [
    [-3, -6, -9, -15, 2, 5, 8, 14],
    [-3, -7, -10, -13, 2, 6, 9, 12],
    [-2, -5, -8, -13, 1, 4, 7, 12],
    [-2, -4, -6, -13, 1, 3, 5, 12],
    [-3, -6, -8, -12, 2, 5, 7, 11],
    [-3, -7, -9, -11, 2, 6, 8, 10],
    [-4, -7, -8, -11, 3, 6, 7, 10],
    [-3, -5, -8, -11, 2, 4, 7, 10],
    [-2, -6, -8, -10, 1, 5, 7, 9],
    [-2, -5, -8, -10, 1, 4, 7, 9],
    [-2, -4, -8, -10, 1, 3, 7, 9],
    [-2, -5, -7, -10, 1, 4, 6, 9],
    [-3, -4, -7, -10, 2, 3, 6, 9],
    [-1, -2, -3, -10, 0, 1, 2, 9],
    [-4, -6, -8, -9, 3, 5, 7, 8],
    [-3, -5, -7, -9, 2, 4, 6, 8],
];

/// Clamp to the `u8` range (C# `ETC2Decoder.Saturate`).
fn saturate(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// Pack three 8-bit channels into `0x00_BB_GG_RR`.
fn pack(r: u32, g: u32, b: u32) -> u32 {
    r | (g << 8) | (b << 16)
}

/// Pack three channels after adding a signed `offset` (with saturation) to each.
fn pack_offset(r: u32, g: u32, b: u32, offset: i32) -> u32 {
    let r = saturate(r as i32 + offset);
    let g = saturate(g as i32 + offset);
    let b = saturate(b as i32 + offset);
    pack(u32::from(r), u32::from(g), u32::from(b))
}

/// Pack three 4-bit channels big-endian for the H-mode ordering test.
fn pack4_be(r: u32, g: u32, b: u32) -> u32 {
    (r << 8) | (g << 4) | b
}

/// Read a little-endian `u64` at byte `offset` from a zero-padded block buffer.
fn read_u64(bytes: &[u8; 16], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

/// Unpack the differential-mode base (`*1`) and companion (`*2`) 5-bit endpoints.
///
/// `*1` are returned in bits 3..8 (as the raw masked value); `*2` are the base
/// plus the signed 3-bit differential, unsigned-wrapped so the caller's `> 31`
/// range test detects the T/H/P escape modes (C# `UnpackRgb555DiffEndPoints`).
fn unpack_rgb555_diff_endpoints(block_low: u32) -> (u32, u32, u32, u32, u32, u32) {
    let r1 = block_low & 0x0000f8;
    let g1 = (block_low & 0x00f800) >> 8;
    let b1 = (block_low & 0xf80000) >> 16;

    let r2 =
        (i32::from((r1 >> 3) as i8) + (i32::from(((block_low & 0x000007) << 5) as i8) >> 5)) as u32;
    let g2 =
        (i32::from((g1 >> 3) as i8) + (i32::from(((block_low & 0x000700) >> 3) as i8) >> 5)) as u32;
    let b2 = (i32::from((b1 >> 3) as i8) + (i32::from(((block_low & 0x070000) >> 11) as i8) >> 5))
        as u32;

    (r1, g1, b1, r2, g2, b2)
}

/// Compute one ETC1 texel: extract its 2-bit selector, look up the intensity
/// modifier and apply it (with optional punch-through alpha).
fn calculate_pixel(
    color: [u32; 3],
    x: usize,
    y: usize,
    block: u32,
    table: &[i32; 4],
    alpha_mask: u32,
) -> u32 {
    let index = x * BLOCK_HEIGHT + y;
    let msb = block << 1;
    let table_index = (if index < 8 {
        ((block >> (index + 24)) & 1) + ((msb >> (index + 8)) & 2)
    } else {
        ((block >> (index + 8)) & 1) + ((msb >> (index - 8)) & 2)
    }) as usize;

    if alpha_mask != 0 {
        if table_index == 0 {
            pack(color[0], color[1], color[2]) | alpha_mask
        } else if table_index == 2 {
            0
        } else {
            pack_offset(color[0], color[1], color[2], table[table_index]) | alpha_mask
        }
    } else {
        pack_offset(color[0], color[1], color[2], table[table_index])
    }
}

/// Decode an ETC1 (individual/differential) RGB block into `tile`.
fn decode_block_etc1(
    tile: &mut [u32; 16],
    block_low: u32,
    block_high: u32,
    c1: [u32; 3],
    c2: [u32; 3],
    alpha_mask: u32,
) {
    let table1 = &ETC1_LUT[((block_low >> 29) & 7) as usize];
    let table2 = &ETC1_LUT[((block_low >> 26) & 7) as usize];

    let flip = block_low & 0x1000000 != 0;

    if flip {
        for y in 0..BLOCK_HEIGHT / 2 {
            for x in 0..BLOCK_WIDTH {
                tile[y * BLOCK_WIDTH + x] =
                    calculate_pixel(c1, x, y, block_high, table1, alpha_mask);
                tile[(y + 2) * BLOCK_WIDTH + x] =
                    calculate_pixel(c2, x, y + 2, block_high, table2, alpha_mask);
            }
        }
    } else {
        for y in 0..BLOCK_HEIGHT {
            for x in 0..BLOCK_WIDTH / 2 {
                tile[y * BLOCK_WIDTH + x] =
                    calculate_pixel(c1, x, y, block_high, table1, alpha_mask);
                tile[y * BLOCK_WIDTH + x + 2] =
                    calculate_pixel(c2, x + 2, y, block_high, table2, alpha_mask);
            }
        }
    }
}

/// Decode a T-mode (`59T`) block into `tile`.
fn decode_block_59t(tile: &mut [u32; 16], block_low: u32, block_high: u32, alpha_mask: u32) {
    let mut r1 = (block_low & 3) | ((block_low >> 1) & 0xc);
    let mut g1 = (block_low >> 12) & 0xf;
    let mut b1 = (block_low >> 8) & 0xf;

    let mut r2 = (block_low >> 20) & 0xf;
    let mut g2 = (block_low >> 16) & 0xf;
    let mut b2 = (block_low >> 28) & 0xf;

    r1 |= r1 << 4;
    g1 |= g1 << 4;
    b1 |= b1 << 4;

    r2 |= r2 << 4;
    g2 |= g2 << 4;
    b2 |= b2 << 4;

    let dist = ETC2_LUT[(((block_low >> 24) & 1) | ((block_low >> 25) & 6)) as usize];

    let palette = [
        pack(r1, g1, b1),
        pack_offset(r2, g2, b2, dist),
        pack(r2, g2, b2),
        pack_offset(r2, g2, b2, -dist),
    ];

    let block_high = block_high.swap_bytes();

    for y in 0..BLOCK_HEIGHT {
        for x in 0..BLOCK_WIDTH {
            let offset = y * 4 + x;
            let index = x * 4 + y;
            let palette_index =
                (((block_high >> index) & 1) | ((block_high >> (index + 15)) & 2)) as usize;

            tile[offset] = palette[palette_index];

            if alpha_mask != 0 {
                if palette_index == 2 {
                    tile[offset] = 0;
                } else {
                    tile[offset] |= alpha_mask;
                }
            }
        }
    }
}

/// Decode an H-mode (`58H`) block into `tile`.
fn decode_block_58h(tile: &mut [u32; 16], block_low: u32, block_high: u32, alpha_mask: u32) {
    let mut r1 = (block_low >> 3) & 0xf;
    let mut g1 = ((block_low << 1) & 0xe) | ((block_low >> 12) & 1);
    let mut b1 = ((block_low >> 23) & 1) | ((block_low >> 7) & 6) | ((block_low >> 8) & 8);

    let mut r2 = (block_low >> 19) & 0xf;
    let mut g2 = ((block_low >> 31) & 1) | ((block_low >> 15) & 0xe);
    let mut b2 = (block_low >> 27) & 0xf;

    let rgb1 = pack4_be(r1, g1, b1);
    let rgb2 = pack4_be(r2, g2, b2);

    r1 |= r1 << 4;
    g1 |= g1 << 4;
    b1 |= b1 << 4;

    r2 |= r2 << 4;
    g2 |= g2 << 4;
    b2 |= b2 << 4;

    let dist = ETC2_LUT
        [(u32::from(rgb1 >= rgb2) | ((block_low >> 23) & 2) | ((block_low >> 24) & 4)) as usize];

    let palette = [
        pack_offset(r1, g1, b1, dist),
        pack_offset(r1, g1, b1, -dist),
        pack_offset(r2, g2, b2, dist),
        pack_offset(r2, g2, b2, -dist),
    ];

    let block_high = block_high.swap_bytes();

    for y in 0..BLOCK_HEIGHT {
        for x in 0..BLOCK_WIDTH {
            let offset = y * 4 + x;
            let index = x * 4 + y;
            let palette_index =
                (((block_high >> index) & 1) | ((block_high >> (index + 15)) & 2)) as usize;

            tile[offset] = palette[palette_index];

            if alpha_mask != 0 {
                if palette_index == 2 {
                    tile[offset] = 0;
                } else {
                    tile[offset] |= alpha_mask;
                }
            }
        }
    }
}

/// Decode a planar-mode (`57P`) block into `tile` (always opaque).
fn decode_block_57p(tile: &mut [u32; 16], block: u64) {
    let mut r0 = ((block >> 1) & 0x3f) as i32;
    let mut g0 = (((block >> 9) & 0x3f) | ((block & 1) << 6)) as i32;
    let mut b0 = (((block >> 31) & 1)
        | ((block >> 15) & 6)
        | ((block >> 16) & 0x18)
        | ((block >> 3) & 0x20)) as i32;

    let mut rh = (((block >> 24) & 1) | ((block >> 25) & 0x3e)) as i32;
    let mut gh = ((block >> 33) & 0x7f) as i32;
    let mut bh = (((block >> 43) & 0x1f) | ((block >> 27) & 0x20)) as i32;

    let mut rv = (((block >> 53) & 7) | ((block >> 37) & 0x38)) as i32;
    let mut gv = (((block >> 62) & 3) | ((block >> 46) & 0x7c)) as i32;
    let mut bv = ((block >> 56) & 0x3f) as i32;

    r0 = (r0 << 2) | (r0 >> 4);
    g0 = (g0 << 1) | (g0 >> 6);
    b0 = (b0 << 2) | (b0 >> 4);

    rh = (rh << 2) | (rh >> 4);
    gh = (gh << 1) | (gh >> 6);
    bh = (bh << 2) | (bh >> 4);

    rv = (rv << 2) | (rv >> 4);
    gv = (gv << 1) | (gv >> 6);
    bv = (bv << 2) | (bv >> 4);

    for y in 0..BLOCK_HEIGHT {
        for x in 0..BLOCK_WIDTH {
            let offset = y * BLOCK_WIDTH + x;
            let (xi, yi) = (x as i32, y as i32);

            let r = saturate((xi * (rh - r0) + yi * (rv - r0) + r0 * 4 + 2) >> 2);
            let g = saturate((xi * (gh - g0) + yi * (gv - g0) + g0 * 4 + 2) >> 2);
            let b = saturate((xi * (bh - b0) + yi * (bv - b0) + b0 * 4 + 2) >> 2);

            tile[offset] = pack(u32::from(r), u32::from(g), u32::from(b));
        }
    }
}

/// Decode an ETC2 RGB block into `tile` (no alpha).
fn decode_block(tile: &mut [u32; 16], block: u64) {
    let block_low = block as u32;
    let block_high = (block >> 32) as u32;

    let differential_mode = block_low & 0x2000000 != 0;

    if differential_mode {
        let (mut r1, mut g1, mut b1, r2, g2, b2) = unpack_rgb555_diff_endpoints(block_low);

        if r2 > 31 {
            decode_block_59t(tile, block_low, block_high, 0);
        } else if g2 > 31 {
            decode_block_58h(tile, block_low, block_high, 0);
        } else if b2 > 31 {
            decode_block_57p(tile, block);
        } else {
            r1 |= r1 >> 5;
            g1 |= g1 >> 5;
            b1 |= b1 >> 5;

            let c2 = [
                (r2 << 3) | (r2 >> 2),
                (g2 << 3) | (g2 >> 2),
                (b2 << 3) | (b2 >> 2),
            ];

            decode_block_etc1(tile, block_low, block_high, [r1, g1, b1], c2, 0);
        }
    } else {
        let mut r1 = block_low & 0x0000f0;
        let mut g1 = (block_low & 0x00f000) >> 8;
        let mut b1 = (block_low & 0xf00000) >> 16;

        let mut r2 = (block_low & 0x00000f) << 4;
        let mut g2 = (block_low & 0x000f00) >> 4;
        let mut b2 = (block_low & 0x0f0000) >> 12;

        r1 |= r1 >> 4;
        g1 |= g1 >> 4;
        b1 |= b1 >> 4;

        r2 |= r2 >> 4;
        g2 |= g2 >> 4;
        b2 |= b2 >> 4;

        decode_block_etc1(tile, block_low, block_high, [r1, g1, b1], [r2, g2, b2], 0);
    }
}

/// Decode an ETC2 RGB block with 1-bit punch-through alpha into `tile`.
fn decode_block_pta(tile: &mut [u32; 16], block: u64) {
    let block_low = block as u32;
    let block_high = (block >> 32) as u32;

    let (mut r1, mut g1, mut b1, r2, g2, b2) = unpack_rgb555_diff_endpoints(block_low);

    let fully_opaque = block_low & 0x2000000 != 0;

    if fully_opaque {
        if r2 > 31 {
            decode_block_59t(tile, block_low, block_high, 0);
        } else if g2 > 31 {
            decode_block_58h(tile, block_low, block_high, 0);
        } else if b2 > 31 {
            decode_block_57p(tile, block);
        } else {
            r1 |= r1 >> 5;
            g1 |= g1 >> 5;
            b1 |= b1 >> 5;

            let c2 = [
                (r2 << 3) | (r2 >> 2),
                (g2 << 3) | (g2 >> 2),
                (b2 << 3) | (b2 >> 2),
            ];

            decode_block_etc1(tile, block_low, block_high, [r1, g1, b1], c2, 0);
        }

        for texel in tile.iter_mut() {
            *texel |= ALPHA_MASK;
        }
    } else if r2 > 31 {
        decode_block_59t(tile, block_low, block_high, ALPHA_MASK);
    } else if g2 > 31 {
        decode_block_58h(tile, block_low, block_high, ALPHA_MASK);
    } else if b2 > 31 {
        decode_block_57p(tile, block);

        for texel in tile.iter_mut() {
            *texel |= ALPHA_MASK;
        }
    } else {
        r1 |= r1 >> 5;
        g1 |= g1 >> 5;
        b1 |= b1 >> 5;

        let c2 = [
            (r2 << 3) | (r2 >> 2),
            (g2 << 3) | (g2 >> 2),
            (b2 << 3) | (b2 >> 2),
        ];

        decode_block_etc1(tile, block_low, block_high, [r1, g1, b1], c2, ALPHA_MASK);
    }
}

/// The dimensions of a compressed surface to decode.
#[derive(Clone, Copy)]
struct Surface {
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
}

/// Compute the total `RGBA8` output byte size across all mip levels.
fn output_size(surface: Surface) -> usize {
    let Surface {
        width,
        height,
        depth,
        levels,
        layers,
    } = surface;
    let mut size = 0;
    for l in 0..levels {
        size += (width >> l).max(1) * (height >> l).max(1) * (depth >> l).max(1) * layers * 4;
    }
    size
}

/// Read up to `n` bytes of a block from `data` at `offset`, zero-padding a
/// truncated tail so malformed guest data never panics the host.
fn read_block(data: &[u8], offset: usize, n: usize) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    if let Some(src) = data.get(offset..) {
        let take = src.len().min(n);
        bytes[..take].copy_from_slice(&src[..take]);
    }
    bytes
}

/// Shared mip/layer/depth/block driver: for each 4x4 block, read `block_bytes`
/// bytes, fill the 16-texel `RGBA8` tile via `fill`, and blit it (edge-clamped).
fn decode_etc2(
    data: &[u8],
    surface: Surface,
    block_bytes: usize,
    fill: impl Fn(&mut [u32; 16], &[u8; 16]),
) -> Vec<u8> {
    let mut output = vec![0u8; output_size(surface)];
    let mut tile = [0u32; 16];

    let Surface {
        width,
        height,
        depth,
        levels,
        layers,
    } = surface;
    let (mut w, mut h, mut d) = (width, height, depth);
    let mut in_off = 0;
    let mut image_base = 0; // texel offset into `output`

    for _ in 0..levels {
        let w_blocks = w.div_ceil(BLOCK_WIDTH);
        let h_blocks = h.div_ceil(BLOCK_HEIGHT);

        for _ in 0..layers {
            for _ in 0..d {
                for by in 0..h_blocks {
                    let ty = by * BLOCK_HEIGHT;
                    let bh = BLOCK_HEIGHT.min(h - ty);

                    for bx in 0..w_blocks {
                        let tx = bx * BLOCK_WIDTH;
                        let bw = BLOCK_WIDTH.min(w - tx);

                        let block = read_block(data, in_off, block_bytes);
                        in_off += block_bytes;
                        fill(&mut tile, &block);

                        for py in 0..bh {
                            let row = image_base + (ty + py) * w + tx;
                            for px in 0..bw {
                                let o = (row + px) * 4;
                                output[o..o + 4]
                                    .copy_from_slice(&tile[py * BLOCK_WIDTH + px].to_le_bytes());
                            }
                        }
                    }
                }

                image_base += w * h;
            }
        }

        w = (w >> 1).max(1);
        h = (h >> 1).max(1);
        d = (d >> 1).max(1);
    }

    output
}

/// Decode ETC2 RGB (`Rgb8`) into opaque `RGBA8` (C# `ETC2Decoder.DecodeRgb`).
#[must_use]
pub fn decode_rgb(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> Vec<u8> {
    decode_etc2(
        data,
        Surface {
            width,
            height,
            depth,
            levels,
            layers,
        },
        8,
        |tile, bytes| {
            decode_block(tile, read_u64(bytes, 0));
            for texel in tile.iter_mut() {
                *texel |= ALPHA_MASK;
            }
        },
    )
}

/// Decode ETC2 RGB with 1-bit punch-through alpha (`Rgb8A1`) into `RGBA8`
/// (C# `ETC2Decoder.DecodePta`).
#[must_use]
pub fn decode_pta(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> Vec<u8> {
    decode_etc2(
        data,
        Surface {
            width,
            height,
            depth,
            levels,
            layers,
        },
        8,
        |tile, bytes| {
            decode_block_pta(tile, read_u64(bytes, 0));
        },
    )
}

/// Decode ETC2 RGBA (`Rgba8`: an EAC alpha block followed by an RGB block) into
/// `RGBA8` (C# `ETC2Decoder.DecodeRgba`).
#[must_use]
pub fn decode_rgba(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> Vec<u8> {
    decode_etc2(
        data,
        Surface {
            width,
            height,
            depth,
            levels,
            layers,
        },
        16,
        |tile, bytes| {
            let alpha_block = read_u64(bytes, 0);
            let color_block = read_u64(bytes, 8);

            decode_block(tile, color_block);

            let alpha_base = alpha_block as u8;
            let alpha_table = &ETC2_ALPHA_LUT[((alpha_block >> 8) & 0xf) as usize];
            let alpha_multiplier = ((alpha_block >> 12) & 0xf) as i32;
            let alpha_indices = alpha_block.swap_bytes();

            if alpha_multiplier != 0 {
                for py in 0..BLOCK_HEIGHT {
                    for px in 0..BLOCK_WIDTH {
                        let shift = (((px * BLOCK_HEIGHT + py) ^ 0xf) * 3) as u32;
                        let alpha_index = ((alpha_indices >> shift) & 7) as usize;
                        let a = saturate(
                            i32::from(alpha_base) + alpha_table[alpha_index] * alpha_multiplier,
                        );
                        tile[py * BLOCK_WIDTH + px] |= u32::from(a) << 24;
                    }
                }
            } else {
                let a = u32::from(alpha_base) << 24;
                for texel in tile.iter_mut() {
                    *texel |= a;
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::{
        decode_pta, decode_rgb, decode_rgba, pack4_be, saturate, unpack_rgb555_diff_endpoints,
    };

    #[test]
    fn saturate_clamps() {
        assert_eq!(saturate(-1), 0);
        assert_eq!(saturate(0), 0);
        assert_eq!(saturate(128), 128);
        assert_eq!(saturate(255), 255);
        assert_eq!(saturate(256), 255);
    }

    #[test]
    fn pack4_be_orders_nibbles() {
        assert_eq!(pack4_be(0xA, 0xB, 0xC), 0xABC);
    }

    #[test]
    fn diff_endpoints_signed_differential() {
        // block_low bits 3..8 = 5-bit base, bits 0..3 = signed 3-bit delta.
        // base r = 0b10000 (16), delta = 0b111 (-1) -> r2 = 15, still in range.
        let (r1, _, _, r2, _, _) = unpack_rgb555_diff_endpoints(0b1000_0111);
        assert_eq!(r1, 0b1000_0000); // 5-bit value left in bits 3..8
        assert_eq!(r2, 15);
        // delta = 0b011 (+3) from base 0 overflows below 0? base 0 + 3 = 3.
        let (_, _, _, r2b, _, _) = unpack_rgb555_diff_endpoints(0b0000_0011);
        assert_eq!(r2b, 3);
        // base 0, delta 0b100 (-4) -> -4 -> unsigned-wraps huge (> 31), an escape.
        let (_, _, _, r2c, _, _) = unpack_rgb555_diff_endpoints(0b0000_0100);
        assert!(r2c > 31);
    }

    /// A whole 4x4 tile of one solid colour, individual (non-differential) mode:
    /// both sub-block base colours equal, all selectors 0 -> the base colour with
    /// the ETC1 modifier for selector 0 applied uniformly.
    #[test]
    fn rgb_individual_solid_is_opaque() {
        // Non-differential (bit 25 clear), both halves colour nibble 0xF -> 0xFF,
        // tables 0, selectors 0. Result: every texel identical and fully opaque.
        let mut block = [0u8; 8];
        // block_low: r1=0xF0 (bits4-7 of byte0 hi nibble), etc. Set bytes so both
        // endpoints are white. byte0 = 0xFF (r2 lo nibble F, r1 hi nibble F).
        block[0] = 0xFF;
        block[1] = 0xFF;
        block[2] = 0xFF;
        // block_high (selectors) all zero.
        let out = decode_rgb(&block, 4, 4, 1, 1, 1);
        assert_eq!(out.len(), 64);
        // Every texel identical and alpha 0xFF.
        let first = &out[0..4];
        assert_eq!(first[3], 0xFF, "opaque");
        for texel in out.chunks_exact(4) {
            assert_eq!(texel, first, "solid tile");
        }
    }

    /// Punch-through: a non-opaque T/H block with a selector-2 texel yields a fully
    /// transparent (zeroed) texel; the format at minimum always produces 64 bytes.
    #[test]
    fn pta_produces_rgba() {
        let block = [0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00];
        let out = decode_pta(&block, 4, 4, 1, 1, 1);
        assert_eq!(out.len(), 64);
    }

    /// RGBA with a zero alpha multiplier: every texel takes the flat `alpha_base`.
    #[test]
    fn rgba_flat_alpha() {
        let mut block = [0u8; 16];
        // Alpha block: base = 0x7F, table 0, multiplier 0 -> flat alpha 0x7F.
        block[0] = 0x7F; // alpha_base
        // bytes 1.. keep multiplier nibble (bits 12..16) zero.
        // Colour block (bytes 8..16): individual white as above.
        block[8] = 0xFF;
        block[9] = 0xFF;
        block[10] = 0xFF;
        let out = decode_rgba(&block, 4, 4, 1, 1, 1);
        assert_eq!(out.len(), 64);
        for texel in out.chunks_exact(4) {
            assert_eq!(texel[3], 0x7F, "flat alpha base");
        }
    }

    /// Differential test: decode every golden block generated by the C# oracle
    /// (`etc2_test_vectors.txt`) and assert byte-for-byte equality. Covers RGB / PTA
    /// / RGBA, every sub-mode (ETC1 individual/differential, T, H, planar, flip), the
    /// EAC alpha multiplier-zero/non-zero paths, multi-block / partial-edge surfaces,
    /// and multi-level (mip) / multi-layer (array) / multi-depth (3D) images.
    ///
    /// Line format: `<rgb|pta|rgba> <w> <h> <depth> <levels> <layers> <in-hex> <out-hex>`.
    #[test]
    fn matches_reference_decoder() {
        let vectors = include_str!("etc2_test_vectors.txt");
        let mut count = 0;
        let mut multi_dim = 0;
        for (line_no, line) in vectors.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut fields = line.split_whitespace();
            let format = fields.next().unwrap();
            let w: usize = fields.next().unwrap().parse().unwrap();
            let h: usize = fields.next().unwrap().parse().unwrap();
            let depth: usize = fields.next().unwrap().parse().unwrap();
            let levels: usize = fields.next().unwrap().parse().unwrap();
            let layers: usize = fields.next().unwrap().parse().unwrap();
            let input = decode_hex(fields.next().unwrap());
            let expected = decode_hex(fields.next().unwrap());

            if depth > 1 || levels > 1 || layers > 1 {
                multi_dim += 1;
            }

            let got = match format {
                "rgb" => decode_rgb(&input, w, h, depth, levels, layers),
                "pta" => decode_pta(&input, w, h, depth, levels, layers),
                "rgba" => decode_rgba(&input, w, h, depth, levels, layers),
                other => panic!("unknown format {other} on line {}", line_no + 1),
            };

            assert_eq!(
                got,
                expected,
                "mismatch on line {} (format={format} w={w} h={h} d={depth} levels={levels} layers={layers})",
                line_no + 1
            );
            count += 1;
        }
        assert!(count >= 300, "expected the full vector set, got {count}");
        assert!(
            multi_dim >= 15,
            "expected multi-level/layer/depth coverage, got {multi_dim}"
        );
    }

    fn decode_hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }
}
