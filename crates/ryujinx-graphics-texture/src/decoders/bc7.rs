// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Software decoder for the BC7 (BPTC unorm) block-compressed format.
//!
//! Faithful scalar port of C# `Ryujinx.Graphics.Texture.BC7Decoder` (plus the
//! `BCnDecoder.DecodeBC7` mip/layer wrapper). BC7 packs each 4x4 texel block into
//! 128 bits and decodes to `RGBA8`; it is used for hosts whose GPU cannot sample
//! the format natively. The reference has an SSE-accelerated *encoder*, but the
//! decoder is scalar and this port reproduces it exactly.
//!
//! It reuses the already-ported shared BC6/BC7 primitives in [`crate::utils`]:
//! the 128-bit [`Block`] bit reader, the [`PARTITION_TABLE`] / [`FIX_UP_INDICES`]
//! lookups, the mode descriptors in [`BC7_MODE_INFOS`], and
//! [`interpolate_separate`] / [`unquantize_component`].
//!
//! Each block selects one of eight *modes* (a unary prefix), which fixes the
//! subset count, partition/rotation/index-mode bit widths, endpoint colour/alpha
//! depths, p-bit count and index bit widths. Endpoints are unquantized (with an
//! optional shared "p-bit" low-order bit), then each texel interpolates between
//! its subset's two endpoints, with optional index-mode (colour/alpha index swap)
//! and channel rotation applied last.

use crate::utils::{
    BC7_MODE_INFOS, Block, FIX_UP_INDICES, PARTITION_TABLE, RgbaColor32, interpolate_separate,
    unquantize_component,
};

const BLOCK_WIDTH: usize = 4;
const BLOCK_HEIGHT: usize = 4;

/// Unquantize a full endpoint colour (C# `BC7Decoder.Unquantize`). Reuses the
/// shared component unquantizer; alpha is forced opaque when the mode has no alpha.
fn unquantize(color: RgbaColor32, color_depth: i32, alpha_depth: i32, p_bit: i32) -> RgbaColor32 {
    RgbaColor32::new(
        i32::from(unquantize_component(color.r as u8, color_depth, p_bit)),
        i32::from(unquantize_component(color.g as u8, color_depth, p_bit)),
        i32::from(unquantize_component(color.b as u8, color_depth, p_bit)),
        if alpha_depth != 0 {
            i32::from(unquantize_component(color.a as u8, alpha_depth, p_bit))
        } else {
            255
        },
    )
}

/// Decode one 128-bit BC7 block into the `w`x`h` texel region whose top-left
/// texel is at pixel `origin` in `output` (row stride `width` pixels, `RGBA8`).
fn decode_block(block: &Block, output: &mut [u8], origin: usize, w: usize, h: usize, width: usize) {
    let mode = (u32::from(block.low as u8) | 0x100).trailing_zeros() as usize;

    if mode == 8 {
        // Invalid mode: the spec mandates hardware fills the block with
        // transparent black.
        for ty in 0..h {
            for tx in 0..w {
                let base = (origin + ty * width + tx) * 4;
                output[base..base + 4].copy_from_slice(&[0, 0, 0, 0]);
            }
        }
        return;
    }

    let mode_info = BC7_MODE_INFOS[mode];

    let mut offset = mode as i32 + 1;
    let partition = block.decode(&mut offset, mode_info.partition_bit_count) as usize;
    let rotation = block.decode(&mut offset, mode_info.rotation_bit_count) as i32;
    let index_mode = block.decode(&mut offset, mode_info.index_mode_bit_count) as i32;

    let endpoint_count = (mode_info.subset_count * 2) as usize;

    // Endpoints default to opaque black; modes without alpha keep A = 255.
    let mut endpoints = [RgbaColor32::new(0, 0, 0, 255); 6];

    for ep in endpoints[..endpoint_count].iter_mut() {
        ep.r = block.decode(&mut offset, mode_info.color_depth) as i32;
    }
    for ep in endpoints[..endpoint_count].iter_mut() {
        ep.g = block.decode(&mut offset, mode_info.color_depth) as i32;
    }
    for ep in endpoints[..endpoint_count].iter_mut() {
        ep.b = block.decode(&mut offset, mode_info.color_depth) as i32;
    }
    if mode_info.alpha_depth != 0 {
        for ep in endpoints[..endpoint_count].iter_mut() {
            ep.a = block.decode(&mut offset, mode_info.alpha_depth) as i32;
        }
    }

    let p_bits = mode_info.p_bits as usize;
    let mut p_values = [0u8; 6];
    for pv in p_values[..p_bits].iter_mut() {
        *pv = block.decode(&mut offset, 1) as u8;
    }

    for (i, ep) in endpoints[..endpoint_count].iter_mut().enumerate() {
        let p_bit = if mode_info.p_bits != 0 {
            let p_index = (i * p_bits) / endpoint_count;
            i32::from(p_values[p_index])
        } else {
            -1
        };
        *ep = unquantize(*ep, mode_info.color_depth, mode_info.alpha_depth, p_bit);
    }

    let subset_table = (mode_info.subset_count - 1) as usize;
    let partition_table = &PARTITION_TABLE[subset_table][partition];
    let fix_up_table = &FIX_UP_INDICES[subset_table][partition];

    let mut color_indices = [0u8; 16];
    for (i, ci) in color_indices.iter_mut().enumerate() {
        let subset = partition_table[i] as usize;
        let bit_count = if i == fix_up_table[subset] as usize {
            mode_info.color_index_bit_count - 1
        } else {
            mode_info.color_index_bit_count
        };
        *ci = block.decode(&mut offset, bit_count) as u8;
    }

    let mut alpha_indices = [0u8; 16];
    if mode_info.alpha_index_bit_count != 0 {
        for (i, ai) in alpha_indices.iter_mut().enumerate() {
            let bit_count = if i != 0 {
                mode_info.alpha_index_bit_count
            } else {
                mode_info.alpha_index_bit_count - 1
            };
            *ai = block.decode(&mut offset, bit_count) as u8;
        }
    }

    let color_bits = mode_info.color_index_bit_count as usize;
    let alpha_bits = mode_info.alpha_index_bit_count as usize;

    for ty in 0..h {
        for tx in 0..w {
            let i = ty * BLOCK_WIDTH + tx;
            let subset = partition_table[i] as usize;
            let color1 = endpoints[subset * 2];
            let color2 = endpoints[subset * 2 + 1];

            let mut color = if mode_info.alpha_index_bit_count != 0 {
                if index_mode == 0 {
                    interpolate_separate(
                        color1,
                        color2,
                        color_indices[i] as usize,
                        alpha_indices[i] as usize,
                        color_bits,
                        alpha_bits,
                    )
                } else {
                    interpolate_separate(
                        color1,
                        color2,
                        alpha_indices[i] as usize,
                        color_indices[i] as usize,
                        alpha_bits,
                        color_bits,
                    )
                }
            } else {
                interpolate_separate(
                    color1,
                    color2,
                    color_indices[i] as usize,
                    color_indices[i] as usize,
                    color_bits,
                    color_bits,
                )
            };

            if rotation != 0 {
                let a = color.a;
                match rotation {
                    1 => {
                        color.a = color.r;
                        color.r = a;
                    }
                    2 => {
                        color.a = color.g;
                        color.g = a;
                    }
                    3 => {
                        color.a = color.b;
                        color.b = a;
                    }
                    _ => {}
                }
            }

            let c8 = color.get_color8();
            let base = (origin + ty * width + tx) * 4;
            output[base] = c8.r;
            output[base + 1] = c8.g;
            output[base + 2] = c8.b;
            output[base + 3] = c8.a;
        }
    }
}

/// Decode a single BC7 surface (`width`x`height`) from blocks starting at byte
/// `base` in `data`, writing `RGBA8` into `output` with row stride `width`.
fn decode_surface(output: &mut [u8], data: &[u8], base: usize, width: usize, height: usize) {
    let w_in_blocks = width.div_ceil(BLOCK_WIDTH);
    let h_in_blocks = height.div_ceil(BLOCK_HEIGHT);

    for by in 0..h_in_blocks {
        let y2 = by * BLOCK_HEIGHT;
        let bh = BLOCK_HEIGHT.min(height - y2);

        for bx in 0..w_in_blocks {
            let x2 = bx * BLOCK_WIDTH;
            let bw = BLOCK_WIDTH.min(width - x2);

            let block = Block::read_bytes(data, base + (by * w_in_blocks + bx) * 16);
            decode_block(&block, output, y2 * width + x2, bw, bh, width);
        }
    }
}

/// Decode BC7 (BPTC unorm) into `RGBA8`, iterating all mip levels, array layers
/// and depth slices (C# `BCnDecoder.DecodeBC7`).
#[must_use]
pub fn decode_bc7(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> Vec<u8> {
    let mut size = 0;
    for l in 0..levels {
        size += (width >> l).max(1) * (height >> l).max(1) * (depth >> l).max(1) * layers * 4;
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
                decode_surface(&mut output[out_off..], data, in_off, w, h);
                in_off += bw * bh * 16;
                out_off += w * h * 4;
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
    use super::decode_bc7;

    /// Little-endian bit packer mirroring the inverse of `Block::decode`, used to
    /// hand-assemble known BC7 blocks for the tests.
    struct BitWriter {
        bits: u128,
        offset: u32,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bits: 0, offset: 0 }
        }

        fn put(&mut self, value: u128, n: u32) {
            let mask = if n == 128 {
                u128::MAX
            } else {
                (1u128 << n) - 1
            };
            self.bits |= (value & mask) << self.offset;
            self.offset += n;
        }

        fn bytes(&self) -> [u8; 16] {
            self.bits.to_le_bytes()
        }
    }

    /// A low byte of 0 selects mode 8 (no `1` in the unary prefix), which the spec
    /// fills with transparent black.
    #[test]
    fn invalid_mode_is_transparent_black() {
        let block = [0u8; 16];
        let out = decode_bc7(&block, 4, 4, 1, 1, 1);
        assert_eq!(out.len(), 64);
        assert!(out.iter().all(|&b| b == 0), "all texels transparent black");
    }

    /// Build a mode-6 block: unary prefix `0b100_0000`, then eight 7-bit endpoint
    /// channels, two p-bits, and the 4-bit colour indices.
    fn mode6_block(channel: [u8; 8], p0: u8, p1: u8) -> [u8; 16] {
        let mut w = BitWriter::new();
        w.put(0b100_0000, 7); // mode 6 marker: bit 6 set -> six trailing zeros
        for c in channel {
            w.put(u128::from(c), 7); // R0 R1 G0 G1 B0 B1 A0 A1
        }
        w.put(u128::from(p0), 1);
        w.put(u128::from(p1), 1);
        // Colour indices: texel 0 (the fix-up anchor) is 3 bits, the rest 4 bits.
        w.put(0, 3);
        for _ in 1..16 {
            w.put(0, 4);
        }
        assert_eq!(w.offset, 128);
        w.bytes()
    }

    /// Mode 6, both endpoints = max 7-bit value with p-bit 1, unquantizes every
    /// channel to 255 -> a solid opaque-white tile.
    #[test]
    fn mode6_solid_white() {
        let block = mode6_block([127; 8], 1, 1);
        let out = decode_bc7(&block, 4, 4, 1, 1, 1);
        assert_eq!(out.len(), 64);
        assert!(out.iter().all(|&b| b == 0xff), "solid opaque white");
    }

    /// Mode 6 with only the red endpoints set (p-bit 0) yields `R=254`, all other
    /// channels 0 -- verifying channel order is `[R, G, B, A]` with R in byte 0.
    #[test]
    fn mode6_red_channel_order() {
        // R0 R1 = 127, G/B/A endpoints = 0, p-bits 0.
        let block = mode6_block([127, 127, 0, 0, 0, 0, 0, 0], 0, 0);
        let out = decode_bc7(&block, 4, 4, 1, 1, 1);
        assert_eq!(out.len(), 64);
        for texel in out.chunks_exact(4) {
            assert_eq!(texel, &[254, 0, 0, 0]);
        }
    }

    /// A 3x3 sub-tile of a solid-white block clamps to a tightly packed 3x3 `RGBA8`
    /// region (partial edge-block handling).
    #[test]
    fn partial_block_edge() {
        let block = mode6_block([127; 8], 1, 1);
        let out = decode_bc7(&block, 3, 3, 1, 1, 1);
        assert_eq!(out.len(), 3 * 3 * 4);
        assert!(out.iter().all(|&b| b == 0xff));
    }

    /// Build a mode-5 block (1 subset, no p-bits, 2-bit rotation, 7-bit colour +
    /// 8-bit alpha, separate 2-bit colour and alpha indices, all indices 0).
    fn mode5_block(rotation: u8, r: u8, g: u8, b: u8, a: u8) -> [u8; 16] {
        let mut w = BitWriter::new();
        w.put(0b10_0000, 6); // mode 5 marker: bit 5 set -> five trailing zeros
        w.put(u128::from(rotation), 2);
        for c in [r, r, g, g, b, b] {
            w.put(u128::from(c), 7); // R0 R1 G0 G1 B0 B1
        }
        w.put(u128::from(a), 8); // A0
        w.put(u128::from(a), 8); // A1
        // Colour indices: anchor texel 0 is 1 bit, the rest 2 bits.
        w.put(0, 1);
        for _ in 1..16 {
            w.put(0, 2);
        }
        // Alpha indices: anchor texel 0 is 1 bit, the rest 2 bits.
        w.put(0, 1);
        for _ in 1..16 {
            w.put(0, 2);
        }
        assert_eq!(w.offset, 128);
        w.bytes()
    }

    /// Mode 5 exercises the separate 8-bit alpha channel, its own index set, and
    /// channel rotation. No rotation: red endpoints + opaque alpha -> `(255,0,0,255)`.
    /// Rotation 1 swaps R and A after interpolation, so `(255,0,0,0)` -> `(0,0,0,255)`.
    #[test]
    fn mode5_rotation_and_alpha() {
        let no_rot = mode5_block(0, 127, 0, 0, 255);
        let out = decode_bc7(&no_rot, 4, 4, 1, 1, 1);
        for texel in out.chunks_exact(4) {
            assert_eq!(texel, &[255, 0, 0, 255]);
        }

        let rot1 = mode5_block(1, 127, 0, 0, 0);
        let out = decode_bc7(&rot1, 4, 4, 1, 1, 1);
        for texel in out.chunks_exact(4) {
            assert_eq!(texel, &[0, 0, 0, 255]);
        }
    }

    /// Build a mode-3 block (2 subsets, 6-bit partition, four 7-bit RGB endpoints,
    /// four p-bits, 2-bit colour indices, no alpha). Partition 0's two anchor texels
    /// (0 and 15) take a 1-bit index; the rest take 2 bits. All values are 0.
    fn mode3_block(partition: u8, r: u8, g: u8, b: u8, p: [u8; 4]) -> [u8; 16] {
        let mut w = BitWriter::new();
        w.put(0b1000, 4); // mode 3 marker: bit 3 set -> three trailing zeros
        w.put(u128::from(partition), 6);
        for c in [r; 4] {
            w.put(u128::from(c), 7); // R0 R1 R2 R3
        }
        for c in [g; 4] {
            w.put(u128::from(c), 7); // G0 G1 G2 G3
        }
        for c in [b; 4] {
            w.put(u128::from(c), 7); // B0 B1 B2 B3
        }
        for pb in p {
            w.put(u128::from(pb), 1);
        }
        for i in 0..16 {
            let bits = if i == 0 || i == 15 { 1 } else { 2 };
            w.put(0, bits);
        }
        assert_eq!(w.offset, 128);
        w.bytes()
    }

    /// Mode 3 exercises the 2-subset partition table, four endpoints, per-endpoint
    /// p-bits and opaque-forced alpha. Every endpoint is the same colour (`R=254`
    /// after p-bit-0 unquantization), so every texel decodes to `(254,0,0,255)`
    /// regardless of which subset it belongs to.
    #[test]
    fn mode3_two_subset_solid() {
        let block = mode3_block(0, 127, 0, 0, [0, 0, 0, 0]);
        let out = decode_bc7(&block, 4, 4, 1, 1, 1);
        assert_eq!(out.len(), 64);
        for texel in out.chunks_exact(4) {
            assert_eq!(texel, &[254, 0, 0, 255]);
        }
    }
}
