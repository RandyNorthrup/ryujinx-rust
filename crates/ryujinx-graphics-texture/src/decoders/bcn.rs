// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Software decoders for the BCn (S3TC / RGTC) block-compressed formats.
//!
//! Faithful port of C# `Ryujinx.Graphics.Texture.BCnDecoder` -- the scalar path
//! (the C# code additionally has an AVX2 fast path that produces byte-identical
//! output). Each decoder expands 4x4 compressed blocks into an uncompressed
//! surface, for hosts whose GPU cannot sample the compressed format natively:
//!
//! * [`decode_bc1`] (DXT1) / [`decode_bc2`] (DXT3) / [`decode_bc3`] (DXT5) ->
//!   `RGBA8`.
//! * [`decode_bc4`] (RGTC1, one channel) -> `R8`.
//! * [`decode_bc5`] (RGTC2, two channels) -> `RG8`.
//!
//! The mip-level / array-layer / depth-slice iteration, the partial edge-block
//! handling and the output layout all match the reference exactly.

const BLOCK_WIDTH: usize = 4;
const BLOCK_HEIGHT: usize = 4;

/// The dimensions of a compressed surface to decode.
#[derive(Clone, Copy)]
struct Surface {
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
}

/// Round `value` up to a multiple of the power-of-two `align`.
const fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

/// Copy up to 16 bytes of a compressed block from `data` at `offset`, zero-padding
/// if the input is truncated (a malformed guest texture never panics the host).
fn read_block(data: &[u8], offset: usize) -> [u8; 16] {
    let mut block = [0u8; 16];
    if let Some(src) = data.get(offset..) {
        let n = src.len().min(16);
        block[..n].copy_from_slice(&src[..n]);
    }
    block
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

/// Expand an `RGB565` colour to `0x00BBGGRR` (the low three bytes of an `RGBA8`
/// texel), replicating the high bits into the low bits as the reference does.
fn convert_rgb565_to_rgb888(value: u32) -> u32 {
    let mut b = (value & 0x1f) << 19;
    let mut g = (value << 5) & 0xfc00;
    let mut r = (value >> 8) & 0xf8;

    b |= b >> 5;
    g |= g >> 6;
    r |= r >> 5;

    r | (g & 0xff00) | (b & 0xff_0000)
}

/// The `2/3 : 1/3` colour interpolation shared by all BCn RGB blocks.
fn bc23_lerp_rgb2(color0: u32, color1: u32) -> u32 {
    let (r0, g0, b0) = (color0 & 0xff, color0 & 0xff00, color0 & 0xff_0000);
    let (r1, g1, b1) = (color1 & 0xff, color1 & 0xff00, color1 & 0xff_0000);

    let mix_r = (2 * r0 + r1) / 3;
    let mix_g = (2 * g0 + g1) / 3;
    let mix_b = (2 * b0 + b1) / 3;

    mix_r | (mix_g & 0xff00) | (mix_b & 0xff_0000)
}

/// The `1/3 : 2/3` colour interpolation (the other BCn RGB midpoint).
fn bc23_lerp_rgb3(color0: u32, color1: u32) -> u32 {
    let (r0, g0, b0) = (color0 & 0xff, color0 & 0xff00, color0 & 0xff_0000);
    let (r1, g1, b1) = (color1 & 0xff, color1 & 0xff00, color1 & 0xff_0000);

    let mix_r = (2 * r1 + r0) / 3;
    let mix_g = (2 * g1 + g0) / 3;
    let mix_b = (2 * b1 + b0) / 3;

    mix_r | (mix_g & 0xff00) | (mix_b & 0xff_0000)
}

/// BC1 index-2 colour: the `2/3` mix when `c0 > c1`, else the `1/2` average.
fn bc1_lerp_rgb2(color0: u32, color1: u32, c0: u32, c1: u32) -> u32 {
    if c0 > c1 {
        return bc23_lerp_rgb2(color0, color1) | 0xff00_0000;
    }
    let carry = color0 & color1;
    let add_halve = ((color0 ^ color1) >> 1) & 0x7f_7f7f;
    (add_halve + carry) | 0xff00_0000
}

/// BC1 index-3 colour: the `1/3` mix when `c0 > c1`, else transparent black.
fn bc1_lerp_rgb3(color0: u32, color1: u32, c0: u32, c1: u32) -> u32 {
    if c0 > c1 {
        return bc23_lerp_rgb3(color0, color1) | 0xff00_0000;
    }
    0
}

/// Fill `clut` [4] from the block's two `RGB565` endpoints via `endpoint_rgb`,
/// then write the 16 2-bit-indexed `RGBA8` texels into `tile`.
fn decode_tile_rgb(block: &[u8], clut: [u32; 4], tile: &mut [u8]) {
    let mut indices = read_u32(block, 4);
    for texel in tile.chunks_exact_mut(4) {
        texel.copy_from_slice(&clut[(indices & 3) as usize].to_le_bytes());
        indices >>= 2;
    }
}

/// Decode a BC1 (DXT1) RGB tile into a 64-byte `RGBA8` `tile`.
fn bc1_decode_tile_rgb(block: &[u8], tile: &mut [u8]) {
    let c0c1 = read_u32(block, 0);
    let c0 = c0c1 & 0xffff;
    let c1 = c0c1 >> 16;

    let color0 = convert_rgb565_to_rgb888(c0) | 0xff00_0000;
    let color1 = convert_rgb565_to_rgb888(c1) | 0xff00_0000;
    let clut = [
        color0,
        color1,
        bc1_lerp_rgb2(color0, color1, c0, c1),
        bc1_lerp_rgb3(color0, color1, c0, c1),
    ];
    decode_tile_rgb(block, clut, tile);
}

/// Decode the BC2/BC3 RGB tile (the always-`1/3`-lerped colour block, no BC1
/// punchthrough) from `rgb_block` into a 64-byte `RGBA8` `tile`.
fn bc23_decode_tile_rgb(rgb_block: &[u8], tile: &mut [u8]) {
    let c0c1 = read_u32(rgb_block, 0);
    let c0 = c0c1 & 0xffff;
    let c1 = c0c1 >> 16;

    let color0 = convert_rgb565_to_rgb888(c0);
    let color1 = convert_rgb565_to_rgb888(c1);
    let clut = [
        color0,
        color1,
        bc23_lerp_rgb2(color0, color1),
        bc23_lerp_rgb3(color0, color1),
    ];
    decode_tile_rgb(rgb_block, clut, tile);
}

/// Build the 8-entry unsigned alpha palette from the two endpoints in `pal[0..2]`
/// (BC3/BC4/BC5 `BCnLerpAlphaUnorm`).
fn bcn_lerp_alpha_unorm(pal: &mut [u8; 8]) {
    let a0 = u32::from(pal[0]);
    let a1 = u32::from(pal[1]);

    if a0 > a1 {
        pal[2] = ((6 * a0 + a1) / 7) as u8;
        pal[3] = ((5 * a0 + 2 * a1) / 7) as u8;
        pal[4] = ((4 * a0 + 3 * a1) / 7) as u8;
        pal[5] = ((3 * a0 + 4 * a1) / 7) as u8;
        pal[6] = ((2 * a0 + 5 * a1) / 7) as u8;
        pal[7] = ((a0 + 6 * a1) / 7) as u8;
    } else {
        pal[2] = ((4 * a0 + a1) / 5) as u8;
        pal[3] = ((3 * a0 + 2 * a1) / 5) as u8;
        pal[4] = ((2 * a0 + 3 * a1) / 5) as u8;
        pal[5] = ((a0 + 4 * a1) / 5) as u8;
        pal[6] = 0;
        pal[7] = 0xff;
    }
}

/// Build the 8-entry signed alpha palette from the two endpoints in `pal[0..2]`
/// (BC4/BC5 signed, `BCnLerpAlphaSnorm`).
fn bcn_lerp_alpha_snorm(pal: &mut [u8; 8]) {
    let a0 = i32::from(pal[0] as i8);
    let a1 = i32::from(pal[1] as i8);

    if a0 > a1 {
        pal[2] = ((6 * a0 + a1) / 7) as u8;
        pal[3] = ((5 * a0 + 2 * a1) / 7) as u8;
        pal[4] = ((4 * a0 + 3 * a1) / 7) as u8;
        pal[5] = ((3 * a0 + 4 * a1) / 7) as u8;
        pal[6] = ((2 * a0 + 5 * a1) / 7) as u8;
        pal[7] = ((a0 + 6 * a1) / 7) as u8;
    } else {
        pal[2] = ((4 * a0 + a1) / 5) as u8;
        pal[3] = ((3 * a0 + 2 * a1) / 5) as u8;
        pal[4] = ((2 * a0 + 3 * a1) / 5) as u8;
        pal[5] = ((a0 + 4 * a1) / 5) as u8;
        pal[6] = 0x80;
        pal[7] = 0x7f;
    }
}

/// Decode a BC4-style alpha channel (`pal` palette, 3-bit indices `ri`) into the
/// alpha byte (offset 3) of each `RGBA8` texel in `tile`.
fn decode_tile_alpha_rgba(tile: &mut [u8], pal: &[u8; 8], mut ri: u64) {
    for texel in tile.chunks_exact_mut(4) {
        texel[3] = pal[(ri & 7) as usize];
        ri >>= 3;
    }
}

/// Decode a BC4-style single-channel block (`pal` palette, 3-bit indices `ri`)
/// into the 16 single-byte texels of `tile`.
fn decode_tile_alpha(tile: &mut [u8], pal: &[u8; 8], mut ri: u64) {
    for texel in tile.iter_mut() {
        *texel = pal[(ri & 7) as usize];
        ri >>= 3;
    }
}

/// The shared block-iteration driver.
///
/// Allocates the full multi-level / multi-layer output, then for every 4x4 block
/// calls `decode_tile` (which fills a `bpp * 16`-byte 4x4 tile) and blits it into
/// the output with edge clamping. `align` is the output width alignment (`1` for
/// `RGBA8`, `4` for `R8`, `2` for `RG8`); `block_bytes` is the compressed block
/// size (`8` or `16`).
fn decode_bcn(
    data: &[u8],
    surface: Surface,
    block_bytes: usize,
    bpp: usize,
    align: usize,
    decode_tile: impl Fn(&[u8], &mut [u8]),
) -> Vec<u8> {
    let Surface {
        mut width,
        mut height,
        mut depth,
        levels,
        layers,
    } = surface;

    let mut size = 0;
    for l in 0..levels {
        let w = align_up((width >> l).max(1), align);
        size += w * (height >> l).max(1) * (depth >> l).max(1) * layers * bpp;
    }

    let mut output = vec![0u8; size];
    let mut tile = [0u8; BLOCK_WIDTH * BLOCK_HEIGHT * 4]; // max (RGBA8)
    let tile = &mut tile[..bpp * BLOCK_WIDTH * BLOCK_HEIGHT];

    let mut in_off = 0;
    let mut image_base = 0;

    for _ in 0..levels {
        let bw = width.div_ceil(BLOCK_WIDTH);
        let bh = height.div_ceil(BLOCK_HEIGHT);
        let aligned_width = align_up(width, align);
        let stride = aligned_width * bpp;

        for _ in 0..layers {
            for _ in 0..depth {
                for by in 0..bh {
                    let base_y = by * BLOCK_HEIGHT;
                    let copy_h = BLOCK_HEIGHT.min(height - base_y);

                    for bx in 0..bw {
                        let base_x = bx * BLOCK_WIDTH;
                        let copy_w = BLOCK_WIDTH.min(width - base_x);

                        let block = read_block(data, in_off);
                        decode_tile(&block, tile);
                        in_off += block_bytes;

                        let pixel_base = image_base + base_y * stride + base_x * bpp;
                        for ty in 0..copy_h {
                            let dst = pixel_base + ty * stride;
                            let src = ty * BLOCK_WIDTH * bpp;
                            output[dst..dst + copy_w * bpp]
                                .copy_from_slice(&tile[src..src + copy_w * bpp]);
                        }
                    }
                }

                image_base += stride * height;
            }
        }

        width = (width >> 1).max(1);
        height = (height >> 1).max(1);
        depth = (depth >> 1).max(1);
    }

    output
}

/// Decode BC1 (DXT1) into `RGBA8`.
#[must_use]
pub fn decode_bc1(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> Vec<u8> {
    decode_bcn(
        data,
        Surface {
            width,
            height,
            depth,
            levels,
            layers,
        },
        8,
        4,
        1,
        |block, tile| {
            bc1_decode_tile_rgb(block, tile);
        },
    )
}

/// Decode BC2 (DXT3: explicit 4-bit alpha + BC1-style colour) into `RGBA8`.
#[must_use]
pub fn decode_bc2(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> Vec<u8> {
    decode_bcn(
        data,
        Surface {
            width,
            height,
            depth,
            levels,
            layers,
        },
        16,
        4,
        1,
        |block, tile| {
            bc23_decode_tile_rgb(&block[8..], tile);
            let mut alpha = read_u64(block, 0);
            for texel in tile.chunks_exact_mut(4) {
                texel[3] = ((alpha & 0xf) | (alpha << 4)) as u8;
                alpha >>= 4;
            }
        },
    )
}

/// Decode BC3 (DXT5: BC4-style alpha + BC1-style colour) into `RGBA8`.
#[must_use]
pub fn decode_bc3(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> Vec<u8> {
    decode_bcn(
        data,
        Surface {
            width,
            height,
            depth,
            levels,
            layers,
        },
        16,
        4,
        1,
        |block, tile| {
            bc23_decode_tile_rgb(&block[8..], tile);
            let alpha = read_u64(block, 0);
            let mut pal = [0u8; 8];
            pal[0] = alpha as u8;
            pal[1] = (alpha >> 8) as u8;
            bcn_lerp_alpha_unorm(&mut pal);
            decode_tile_alpha_rgba(tile, &pal, alpha >> 16);
        },
    )
}

/// Decode BC4 (RGTC1, single channel) into `R8`. `signed` selects snorm endpoints.
#[must_use]
pub fn decode_bc4(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
    signed: bool,
) -> Vec<u8> {
    decode_bcn(
        data,
        Surface {
            width,
            height,
            depth,
            levels,
            layers,
        },
        8,
        1,
        4,
        |block, tile| {
            let red = read_u64(block, 0);
            let mut pal = [0u8; 8];
            pal[0] = red as u8;
            pal[1] = (red >> 8) as u8;
            if signed {
                bcn_lerp_alpha_snorm(&mut pal);
            } else {
                bcn_lerp_alpha_unorm(&mut pal);
            }
            decode_tile_alpha(tile, &pal, red >> 16);
        },
    )
}

/// Decode BC5 (RGTC2, two channels) into `RG8`. `signed` selects snorm endpoints.
#[must_use]
pub fn decode_bc5(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
    signed: bool,
) -> Vec<u8> {
    decode_bcn(
        data,
        Surface {
            width,
            height,
            depth,
            levels,
            layers,
        },
        16,
        2,
        2,
        |block, tile| {
            let block_l = read_u64(block, 0);
            let block_h = read_u64(block, 8);

            let mut r_pal = [0u8; 8];
            let mut g_pal = [0u8; 8];
            r_pal[0] = block_l as u8;
            r_pal[1] = (block_l >> 8) as u8;
            g_pal[0] = block_h as u8;
            g_pal[1] = (block_h >> 8) as u8;
            if signed {
                bcn_lerp_alpha_snorm(&mut r_pal);
                bcn_lerp_alpha_snorm(&mut g_pal);
            } else {
                bcn_lerp_alpha_unorm(&mut r_pal);
                bcn_lerp_alpha_unorm(&mut g_pal);
            }

            let (mut ri, mut gi) = (block_l >> 16, block_h >> 16);
            for texel in tile.chunks_exact_mut(2) {
                texel[0] = r_pal[(ri & 7) as usize];
                texel[1] = g_pal[(gi & 7) as usize];
                ri >>= 3;
                gi >>= 3;
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::{
        bcn_lerp_alpha_snorm, bcn_lerp_alpha_unorm, convert_rgb565_to_rgb888, decode_bc1,
        decode_bc3, decode_bc4, decode_bc5,
    };

    /// White and black `RGB565` expand to opaque-less white / black `RGB888`.
    #[test]
    fn rgb565_expands_high_bits() {
        assert_eq!(convert_rgb565_to_rgb888(0xffff), 0x00ff_ffff);
        assert_eq!(convert_rgb565_to_rgb888(0x0000), 0);
        // Pure red 5-bit max (0xf800) -> R=0xff.
        assert_eq!(convert_rgb565_to_rgb888(0xf800) & 0xff, 0xff);
    }

    /// The unorm alpha palette: endpoints 255/0 give the descending 8-value ramp.
    #[test]
    fn alpha_palette_unorm_and_snorm() {
        let mut pal = [255, 0, 0, 0, 0, 0, 0, 0];
        bcn_lerp_alpha_unorm(&mut pal);
        assert_eq!(pal, [255, 0, 218, 182, 145, 109, 72, 36]);

        // a0 <= a1 uses the 6-value ramp with 0 / 255 terminals.
        let mut pal2 = [0, 255, 0, 0, 0, 0, 9, 9];
        bcn_lerp_alpha_unorm(&mut pal2);
        assert_eq!(pal2[6], 0);
        assert_eq!(pal2[7], 0xff);

        // Signed terminals are 0x80 / 0x7f in the a0 <= a1 branch.
        let mut ps = [0, 1, 0, 0, 0, 0, 0, 0];
        bcn_lerp_alpha_snorm(&mut ps);
        assert_eq!(ps[6], 0x80);
        assert_eq!(ps[7], 0x7f);
    }

    /// BC1: an all-index-0 block of an opaque-white endpoint is a solid white tile.
    #[test]
    fn bc1_solid_white_tile() {
        // c0 = 0xFFFF (white), c1 = 0x0000, indices all 0.
        let block = [0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let out = decode_bc1(&block, 4, 4, 1, 1, 1);
        assert_eq!(out.len(), 64);
        assert!(out.iter().all(|&b| b == 0xff), "all texels opaque white");
    }

    /// BC1: index 1 selects the second endpoint (here opaque black = A only).
    #[test]
    fn bc1_index_selects_endpoint() {
        // c0 = white, c1 = black, texel 0 index = 1 -> opaque black (0,0,0,255).
        let block = [0xff, 0xff, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00];
        let out = decode_bc1(&block, 4, 4, 1, 1, 1);
        assert_eq!(&out[0..4], &[0x00, 0x00, 0x00, 0xff]);
        // texel 1 (index 0) is white.
        assert_eq!(&out[4..8], &[0xff, 0xff, 0xff, 0xff]);
    }

    /// BC1: a 3x3 sub-tile clamps to a 3-wide, 3-tall region (edge handling).
    #[test]
    fn bc1_partial_block_edge() {
        let block = [0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let out = decode_bc1(&block, 3, 3, 1, 1, 1);
        assert_eq!(out.len(), 3 * 3 * 4);
        assert!(out.iter().all(|&b| b == 0xff));
    }

    /// BC4 unorm: endpoints 255/0, all-index-0 -> a solid `R8=255` tile.
    #[test]
    fn bc4_solid_channel() {
        let block = [0xff, 0x00, 0, 0, 0, 0, 0, 0];
        let out = decode_bc4(&block, 4, 4, 1, 1, 1, false);
        assert_eq!(out.len(), 16);
        assert!(out.iter().all(|&b| b == 0xff));
    }

    /// BC5: two channels, red endpoints 255/0 and green endpoints 0/0, index 0 ->
    /// every texel `R=255, G=0` interleaved.
    #[test]
    fn bc5_interleaves_two_channels() {
        let mut block = [0u8; 16];
        block[0] = 0xff; // red a0 = 255
        block[1] = 0x00; // red a1 = 0
        // green endpoints both 0, indices all 0.
        let out = decode_bc5(&block, 4, 4, 1, 1, 1, false);
        assert_eq!(out.len(), 32);
        for texel in out.chunks_exact(2) {
            assert_eq!(texel, &[0xff, 0x00]);
        }
    }

    /// BC3: BC1-style colour with a full BC4 alpha channel (endpoints 255/0,
    /// index 0 -> opaque), over a solid white colour block.
    #[test]
    fn bc3_alpha_over_colour() {
        let mut block = [0u8; 16];
        block[0] = 0xff; // alpha a0 = 255
        block[1] = 0x00; // alpha a1 = 0, indices 0 -> alpha 255
        block[8] = 0xff; // colour c0 = 0xFFFF (white)
        block[9] = 0xff;
        let out = decode_bc3(&block, 4, 4, 1, 1, 1);
        assert_eq!(out.len(), 64);
        assert!(out.iter().all(|&b| b == 0xff), "solid opaque white");
    }
}
