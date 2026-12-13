// SPDX-License-Identifier: MIT
//! BC6/BC7 utility functions: interpolation, quantization, color distance,
//! and endpoint fitting helpers.
//!
//! Ported from C# `Ryujinx.Graphics.Texture.Utils.BC67Utils`.
//! All implementations are scalar (no SIMD intrinsics).
//!
//! These lints are allowed file-wide to keep the port 1:1 with the reference
//! encoder: the many-argument endpoint/index selection signatures and the
//! table-fill index loops mirror the C# source intentionally.
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::needless_late_init)]

use super::bc67_tables::{PARTITION_TABLE, WEIGHTS};
use super::rgba_color8::RgbaColor8;
use super::rgba_color32::RgbaColor32;

// ---------------------------------------------------------------------------
// Quantization lookup tables (built at program start, lazily)
// ---------------------------------------------------------------------------

use std::sync::LazyLock;

/// Quantization LUT with p-bit. Indexed `[depth - 4][component | (pBit << 8)]`.
/// 5 depths (4..=8), 512 entries each.
static QUANTIZATION_LUT: LazyLock<[[u8; 512]; 5]> = LazyLock::new(|| {
    let mut tables = [[0u8; 512]; 5];
    for depth in 4..=8usize {
        for i in 0..512usize {
            tables[depth - 4][i] =
                quantize_component_for_lut(i as u8, depth as i32, (i >> 8) as i32);
        }
    }
    tables
});

/// Quantization LUT without p-bit. Indexed `[depth - 4][component]`.
/// 5 depths (4..=8), 256 entries each.
static QUANTIZATION_LUT_NO_PBIT: LazyLock<[[u8; 256]; 5]> = LazyLock::new(|| {
    let mut tables = [[0u8; 256]; 5];
    for depth in 4..=8usize {
        for i in 0..256usize {
            tables[depth - 4][i] = quantize_component_for_lut(i as u8, depth as i32, -1);
        }
    }
    tables
});

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Computes the squared Euclidean distance between two colors in RGBA space.
pub fn squared_difference(color1: RgbaColor32, color2: RgbaColor32) -> i32 {
    let delta = color1 - color2;
    RgbaColor32::dot(delta, delta)
}

/// Interpolates between two 8-bit colors using BC7 weight tables.
///
/// `weight_index` selects the interpolation weight; `index_bit_count` (2..=4)
/// selects the weight table.
pub fn interpolate_color8(
    color1: RgbaColor8,
    color2: RgbaColor8,
    weight_index: usize,
    index_bit_count: usize,
) -> RgbaColor8 {
    interpolate(
        color1.get_color32(),
        color2.get_color32(),
        weight_index,
        index_bit_count,
    )
    .get_color8()
}

/// Interpolates between two 32-bit colors using BC7 weight tables.
///
/// `weight_index` selects the interpolation weight; `index_bit_count` (2..=4)
/// selects the weight table.
pub fn interpolate(
    color1: RgbaColor32,
    color2: RgbaColor32,
    weight_index: usize,
    index_bit_count: usize,
) -> RgbaColor32 {
    debug_assert!((2..=4).contains(&index_bit_count));

    let weight = ((((weight_index as i32) << 7) / ((1 << index_bit_count) - 1)) + 1) >> 1;

    let weight_v = RgbaColor32::splat(weight);
    let inv_weight_v = RgbaColor32::splat(64 - weight);

    (color1 * inv_weight_v + color2 * weight_v + RgbaColor32::splat(32)) >> 6i32
}

/// Interpolates with separate color and alpha weight indices (for BC7 modes
/// that use different index sets).
pub fn interpolate_separate(
    color1: RgbaColor32,
    color2: RgbaColor32,
    color_weight_index: usize,
    alpha_weight_index: usize,
    color_index_bit_count: usize,
    alpha_index_bit_count: usize,
) -> RgbaColor32 {
    debug_assert!((2..=4).contains(&color_index_bit_count));
    debug_assert!((2..=4).contains(&alpha_index_bit_count));

    let color_weight = WEIGHTS[color_index_bit_count - 2][color_weight_index] as i32;
    let alpha_weight = WEIGHTS[alpha_index_bit_count - 2][alpha_weight_index] as i32;

    let mut weight_v = RgbaColor32::splat(color_weight);
    weight_v.a = alpha_weight;
    let inv_weight_v = RgbaColor32::splat(64) - weight_v;

    (color1 * inv_weight_v + color2 * weight_v + RgbaColor32::splat(32)) >> 6i32
}

/// Quantizes an 8-bit color to the given bit depths, optionally applying a p-bit.
///
/// When `alpha_bits == 0`, the alpha channel is passed through unchanged.
/// `p_bit` should be -1 when no p-bit is used.
pub fn quantize(color: RgbaColor8, color_bits: i32, alpha_bits: i32, p_bit: i32) -> RgbaColor8 {
    if alpha_bits == 0 {
        let color_shift = 8 - color_bits;

        let c: u32;

        if p_bit >= 0 {
            let lut = &QUANTIZATION_LUT[(color_bits - 4) as usize];

            debug_assert!(p_bit <= 1);
            let high = (p_bit as usize) << 8;
            let mask = (0xFFu32 >> (color_bits + 1)) * 0x10101;

            let mut cv = lut[color.r as usize | high] as u32;
            cv |= (lut[color.g as usize | high] as u32) << 8;
            cv |= (lut[color.b as usize | high] as u32) << 16;

            cv <<= color_shift;
            cv |= (cv >> (color_bits + 1)) & mask;
            cv |= ((p_bit as u32) * 0x10101) << (color_shift - 1);

            c = cv;
        } else {
            let lut = &QUANTIZATION_LUT_NO_PBIT[(color_bits - 4) as usize];

            let mask = (0xFFu32 >> color_bits) * 0x10101;

            let mut cv = lut[color.r as usize] as u32;
            cv |= (lut[color.g as usize] as u32) << 8;
            cv |= (lut[color.b as usize] as u32) << 16;

            cv <<= color_shift;
            cv |= (cv >> color_bits) & mask;

            c = cv;
        }

        let packed = c | ((color.a as u32) << 24);
        return RgbaColor8::from_u32(packed);
    }

    quantize_fallback(color, color_bits, alpha_bits, p_bit)
}

/// Quantizes a single component value.
pub fn quantize_component(component: u8, bits: i32, p_bit: i32) -> u8 {
    if p_bit >= 0 {
        QUANTIZATION_LUT[(bits - 4) as usize][component as usize | ((p_bit as usize) << 8)]
    } else {
        QUANTIZATION_LUT_NO_PBIT[(bits - 4) as usize][component as usize]
    }
}

/// Unquantizes a component value to 8 bits.
pub fn unquantize_component(component: u8, bits: i32, p_bit: i32) -> u8 {
    let shift = 8 - bits;
    let mut value = (component as i32) << shift;

    if p_bit >= 0 {
        debug_assert!(p_bit <= 1);
        value |= value >> (bits + 1);
        value |= p_bit << (shift - 1);
    } else {
        value |= value >> bits;
    }

    value as u8
}

/// Finds per-texel min/max colors across a single-subset tile.
pub fn get_min_max_colors(tile: &[u32], _w: i32, _h: i32) -> (RgbaColor8, RgbaColor8) {
    let mut min_color = RgbaColor8::new(255, 255, 255, 255);
    let mut max_color = RgbaColor8::default();

    for &pixel in tile {
        let color = RgbaColor8::from_u32(pixel);

        min_color.r = min_color.r.min(color.r);
        min_color.g = min_color.g.min(color.g);
        min_color.b = min_color.b.min(color.b);
        min_color.a = min_color.a.min(color.a);

        max_color.r = max_color.r.max(color.r);
        max_color.g = max_color.g.max(color.g);
        max_color.b = max_color.b.max(color.b);
        max_color.a = max_color.a.max(color.a);
    }

    (min_color, max_color)
}

/// Finds per-subset min/max colors for multi-subset partitioning.
pub fn get_min_max_colors_partitioned(
    partition_table: &[u8],
    tile: &[u32],
    w: i32,
    h: i32,
    min_colors: &mut [RgbaColor8],
    max_colors: &mut [RgbaColor8],
    _subset_count: usize,
) {
    for mc in min_colors.iter_mut() {
        *mc = RgbaColor8::new(255, 255, 255, 255);
    }
    for mc in max_colors.iter_mut() {
        *mc = RgbaColor8::default();
    }

    let mut i = 0;
    for ty in 0..h {
        for tx in 0..w {
            let subset = partition_table[(ty * w + tx) as usize] as usize;
            let color = RgbaColor8::from_u32(tile[i]);
            i += 1;

            min_colors[subset].r = min_colors[subset].r.min(color.r);
            min_colors[subset].g = min_colors[subset].g.min(color.g);
            min_colors[subset].b = min_colors[subset].b.min(color.b);
            min_colors[subset].a = min_colors[subset].a.min(color.a);

            max_colors[subset].r = max_colors[subset].r.max(color.r);
            max_colors[subset].g = max_colors[subset].g.max(color.g);
            max_colors[subset].b = max_colors[subset].b.max(color.b);
            max_colors[subset].a = max_colors[subset].a.max(color.a);
        }
    }
}

/// Selects best-match indices for a single endpoint pair and returns total error.
pub fn select_indices_simple(
    values: &[u32],
    end_point0: u32,
    end_point1: u32,
    p_bit0: i32,
    p_bit1: i32,
    index_bit_count: i32,
    index_count: i32,
    color_depth: i32,
    alpha_depth: i32,
    alpha_mask: u32,
) -> i32 {
    let mut error_sum: i32 = 0;

    let mut alpha_mask_for_palette = alpha_mask;
    if alpha_depth == 0 {
        alpha_mask_for_palette |= RgbaColor8::new(0, 0, 0, 255).to_u32();
    }

    let c0 = quantize(
        RgbaColor8::from_u32(end_point0),
        color_depth,
        alpha_depth,
        p_bit0,
    );
    let c1 = quantize(
        RgbaColor8::from_u32(end_point1),
        color_depth,
        alpha_depth,
        p_bit1,
    );

    let c0_masked = RgbaColor8::from_u32(c0.to_u32() | alpha_mask_for_palette);
    let c1_masked = RgbaColor8::from_u32(c1.to_u32() | alpha_mask_for_palette);

    let mut palette = [0u32; 16];
    palette[0] = c0_masked.to_u32();
    palette[(index_count - 1) as usize] = c1_masked.to_u32();

    for j in 1..(index_count - 1) as usize {
        palette[j] = interpolate_color8(c0_masked, c1_masked, j, index_bit_count as usize).to_u32();
    }

    for &val in values {
        let color = val | alpha_mask;

        let mut best_score = i32::MAX;

        for j in 0..index_count as usize {
            let score = squared_difference(
                RgbaColor8::from_u32(color).get_color32(),
                RgbaColor8::from_u32(palette[j]).get_color32(),
            );

            if score < best_score {
                best_score = score;
            }
        }

        error_sum += best_score;
    }

    error_sum
}

/// Selects best-match indices for partitioned endpoint pairs, writing indices
/// and returning total error.
pub fn select_indices(
    tile: &[u32],
    w: i32,
    h: i32,
    end_points0: &[u32],
    end_points1: &[u32],
    p_bit_values: &[i32],
    indices: &mut [u8],
    subset_count: usize,
    partition: usize,
    index_bit_count: i32,
    index_count: i32,
    color_depth: i32,
    alpha_depth: i32,
    p_bits: i32,
    alpha_mask: u32,
) -> i32 {
    let mut error_sum: i32 = 0;

    let mut alpha_mask_for_palette = alpha_mask;
    if alpha_depth == 0 {
        alpha_mask_for_palette |= RgbaColor8::new(0, 0, 0, 255).to_u32();
    }

    let mut palette = [0u32; 48]; // max 3 subsets * 16 indices

    for subset in 0..subset_count {
        let pal_base = subset * index_count as usize;

        let (p_bit0, p_bit1) = get_p_bits(p_bits, p_bit_values, subset_count, subset);

        let c0 = quantize(
            RgbaColor8::from_u32(end_points0[subset]),
            color_depth,
            alpha_depth,
            p_bit0,
        );
        let c1 = quantize(
            RgbaColor8::from_u32(end_points1[subset]),
            color_depth,
            alpha_depth,
            p_bit1,
        );

        let c0_masked = RgbaColor8::from_u32(c0.to_u32() | alpha_mask_for_palette);
        let c1_masked = RgbaColor8::from_u32(c1.to_u32() | alpha_mask_for_palette);

        palette[pal_base] = c0_masked.to_u32();
        palette[pal_base + (index_count - 1) as usize] = c1_masked.to_u32();

        for j in 1..(index_count - 1) as usize {
            palette[pal_base + j] =
                interpolate_color8(c0_masked, c1_masked, j, index_bit_count as usize).to_u32();
        }
    }

    let partition_table = &PARTITION_TABLE[subset_count - 1][partition];

    let mut i = 0usize;
    for ty in 0..h {
        for tx in 0..w {
            let tile_offset = (ty * 4 + tx) as usize;
            let subset = partition_table[tile_offset] as usize;
            let color = tile[i] | alpha_mask;
            i += 1;

            let mut best_score = i32::MAX;
            let mut best_index = 0u8;

            let pal_base = subset * index_count as usize;
            for j in 0..index_count as usize {
                let score = squared_difference(
                    RgbaColor8::from_u32(color).get_color32(),
                    RgbaColor8::from_u32(palette[pal_base + j]).get_color32(),
                );

                if score < best_score {
                    best_score = score;
                    best_index = j as u8;
                }
            }

            indices[tile_offset] = best_index;
            error_sum += best_score;
        }
    }

    error_sum
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Resolves p-bit pair for a subset given the mode's p-bit configuration.
fn get_p_bits(p_bits: i32, p_bit_values: &[i32], subset_count: usize, subset: usize) -> (i32, i32) {
    if p_bits == subset_count as i32 {
        let v = p_bit_values[subset];
        (v, v)
    } else if p_bits != 0 {
        (p_bit_values[subset * 2], p_bit_values[subset * 2 + 1])
    } else {
        (-1, -1)
    }
}

/// Full fallback quantization (used when alpha has separate depth).
fn quantize_fallback(
    color: RgbaColor8,
    color_bits: i32,
    alpha_bits: i32,
    p_bit: i32,
) -> RgbaColor8 {
    let r = unquantize_component(
        quantize_component(color.r, color_bits, p_bit),
        color_bits,
        p_bit,
    );
    let g = unquantize_component(
        quantize_component(color.g, color_bits, p_bit),
        color_bits,
        p_bit,
    );
    let b = unquantize_component(
        quantize_component(color.b, color_bits, p_bit),
        color_bits,
        p_bit,
    );
    let a = if alpha_bits == 0 {
        color.a
    } else {
        unquantize_component(
            quantize_component(color.a, alpha_bits, p_bit),
            alpha_bits,
            p_bit,
        )
    };
    RgbaColor8::new(r, g, b, a)
}

/// Builds one entry of the quantization LUT.
fn quantize_component_for_lut(component: u8, bits: i32, p_bit: i32) -> u8 {
    let shift = 8 - bits;
    let mut fill = (component as i32) >> bits;

    if p_bit >= 0 {
        debug_assert!(p_bit <= 1);
        fill >>= 1;
        // When bits==8, shift==0 so shift-1 would underflow.
        // In C# this wraps (<<31) but the result is unused for 8-bit depth.
        if shift > 0 {
            fill |= p_bit << (shift - 1);
        }
    }

    let q1 = (component as i32) >> shift;
    let q2 = (q1 - 1).max(0);
    let q3 = (q1 + 1).min((1 << bits) - 1);

    let delta1 = fast_abs(((q1 << shift) | fill) - component as i32);
    let delta2 = component as i32 - ((q2 << shift) | fill);
    let delta3 = ((q3 << shift) | fill) - component as i32;

    if delta1 < delta2 && delta1 < delta3 {
        q1 as u8
    } else if delta2 < delta3 {
        q2 as u8
    } else {
        q3 as u8
    }
}

/// Branchless absolute value.
fn fast_abs(x: i32) -> i32 {
    let sign = x >> 31;
    (x + sign) ^ sign
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squared_difference_zero() {
        let c = RgbaColor32::new(100, 200, 50, 255);
        assert_eq!(squared_difference(c, c), 0);
    }

    #[test]
    fn squared_difference_known() {
        let a = RgbaColor32::new(10, 20, 30, 40);
        let b = RgbaColor32::new(13, 24, 35, 40);
        // (3^2 + 4^2 + 5^2 + 0^2) = 9 + 16 + 25 = 50
        assert_eq!(squared_difference(a, b), 50);
    }

    #[test]
    fn interpolate_endpoints() {
        let c0 = RgbaColor32::new(0, 0, 0, 255);
        let c1 = RgbaColor32::new(255, 255, 255, 255);

        // Weight index 0 with 2-bit -> weight=0 -> c0 fully
        let result = interpolate(c0, c1, 0, 2);
        assert_eq!(result, RgbaColor32::new(0, 0, 0, 255));

        // Weight index 3 with 2-bit -> weight=64 -> c1 fully
        let result2 = interpolate(c0, c1, 3, 2);
        assert_eq!(result2, RgbaColor32::new(255, 255, 255, 255));
    }

    #[test]
    fn interpolate_midpoint() {
        let c0 = RgbaColor32::new(0, 0, 0, 0);
        let c1 = RgbaColor32::new(64, 64, 64, 64);

        // 3-bit, weight_index=4 -> weight = (4*128/7 +1)>>1 = (73+1)>>1 = 37
        // result = (0*(64-37) + 64*37 + 32) >> 6 = (2368 + 32) >> 6 = 2400 >> 6 = 37
        let result = interpolate(c0, c1, 4, 3);
        assert_eq!(result.r, 37);
    }

    #[test]
    fn quantize_component_roundtrip() {
        // Force lazy init
        let _ = &*QUANTIZATION_LUT;
        let _ = &*QUANTIZATION_LUT_NO_PBIT;

        let q = quantize_component(200, 7, -1);
        let u = unquantize_component(q, 7, -1);
        // Should be close to 200
        assert!((u as i32 - 200).unsigned_abs() <= 2);
    }

    #[test]
    fn get_min_max_simple() {
        let tile = [
            RgbaColor8::new(10, 20, 30, 40).to_u32(),
            RgbaColor8::new(50, 60, 70, 80).to_u32(),
            RgbaColor8::new(5, 100, 15, 200).to_u32(),
        ];
        let (mn, mx) = get_min_max_colors(&tile, 3, 1);
        assert_eq!(mn, RgbaColor8::new(5, 20, 15, 40));
        assert_eq!(mx, RgbaColor8::new(50, 100, 70, 200));
    }

    #[test]
    fn fast_abs_works() {
        assert_eq!(fast_abs(0), 0);
        assert_eq!(fast_abs(42), 42);
        assert_eq!(fast_abs(-42), 42);
        assert_eq!(fast_abs(-1), 1);
    }

    #[test]
    fn interpolate_color8_endpoints() {
        let c0 = RgbaColor8::new(0, 0, 0, 255);
        let c1 = RgbaColor8::new(255, 255, 255, 255);

        let r0 = interpolate_color8(c0, c1, 0, 2);
        assert_eq!(r0, RgbaColor8::new(0, 0, 0, 255));

        let r3 = interpolate_color8(c0, c1, 3, 2);
        assert_eq!(r3, RgbaColor8::new(255, 255, 255, 255));
    }

    #[test]
    fn unquantize_component_no_pbit() {
        // 5-bit depth, component=15, no p-bit
        // shift=3, value=15<<3=120, value|=(120>>5)=120|3=123
        let result = unquantize_component(15, 5, -1);
        assert_eq!(result, 123);
    }
}
