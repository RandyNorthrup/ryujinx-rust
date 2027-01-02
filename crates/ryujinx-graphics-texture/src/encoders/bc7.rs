// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ultra-fast parallel BC7 Mode 6 (BPTC unorm / sRGB) block encoder.
//!
//! Encodes tightly-packed `RGBA8` texel data across arbitrary mip chains,
//! array layers, and depth slices into 128-bit BC7 Mode 6 blocks (16 bytes per
//! 4x4 texels — a 4x memory & GPU texture-bandwidth reduction over uncompressed
//! `RGBA8` on desktop GPUs lacking hardware ASTC).
//!
//! Designed for real-time Switch / Switch 2 texture streaming (multi-GB/s
//! across CPU cores) with high visual fidelity (~40+ dB PSNR on gradients and
//! game textures, bit-exact on solid & 2-color font/UI blocks):
//! 1. Single-pass per-channel `min`/`max` bounding box + constant-block fast path.
//! 2. Sign-split dominant-channel correlation axis (captures positive and
//!    negative cross-channel correlation without a 4x4 covariance matrix).
//! 3. Exact projection extremes -> 1-pass fast endpoint selection -> branchless
//!    p-bit parity selection -> reciprocal-scaled 4-bit index quantization.
//! 4. Direct shift-based 128-bit Mode 6 packing.
//!
//! On x86 CPUs with AVX2 the same algorithm runs eight blocks at a time in
//! `bc7_simd`, with bit-identical output. The scalar encoder here is the
//! portable fallback and the reference for that path.

const BLOCK_WIDTH: usize = 4;
const BLOCK_HEIGHT: usize = 4;
const BLOCK_BYTES: usize = 16;

/// Minimum number of 4x4 blocks in one [`encode_bc7`] call before the scalar
/// encoder is spread across the worker pool.
const PARALLEL_BLOCK_THRESHOLD: usize = 256;

/// [`PARALLEL_BLOCK_THRESHOLD`] for the AVX2 encoder. At 10-20 ns per block,
/// waking the pool costs more than encoding smaller images on the caller.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const PARALLEL_BLOCK_THRESHOLD_AVX2: usize = 4096;

/// Total BC7-compressed byte size for an image of `width`x`height`x`depth`
/// with `levels` mip levels and `layers` array layers.
#[must_use]
pub fn query_encoded_size(
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> usize {
    let mut size = 0usize;
    for l in 0..levels {
        let w = (width >> l).max(1);
        let h = (height >> l).max(1);
        let d = (depth >> l).max(1);
        size += w.div_ceil(BLOCK_WIDTH) * h.div_ceil(BLOCK_HEIGHT) * d * layers * BLOCK_BYTES;
    }
    size
}

/// Encode tightly-packed `RGBA8` texels (`levels` outer, `layers` middle,
/// `depth` inner — matching [`crate::decoders::astc::decode_to_rgba8`] and
/// [`crate::decoders::bc7::decode_bc7`]) into BC7 Mode 6 blocks.
#[must_use]
pub fn encode_bc7(
    data: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> Vec<u8> {
    let out_size = query_encoded_size(width, height, depth, levels, layers);
    let mut output = vec![0u8; out_size];
    if out_size == 0 {
        return output;
    }

    let workers = crate::worker_pool::worker_threads();

    struct SurfaceBand {
        in_off: usize,
        in_len: usize,
        out_off: usize,
        out_len: usize,
        w: usize,
        h: usize,
        bw: usize,
        row_start: usize,
        row_end: usize,
    }

    let total_blocks = out_size / BLOCK_BYTES;
    if workers <= 1 || total_blocks < parallel_block_threshold() {
        let (mut w, mut h, mut d) = (width, height, depth);
        let mut in_off = 0usize;
        let mut out_off = 0usize;
        for _ in 0..levels {
            let bw = w.div_ceil(BLOCK_WIDTH);
            let bh = h.div_ceil(BLOCK_HEIGHT);
            let in_surface_bytes = w * h * 4;
            let out_surface_bytes = bw * bh * BLOCK_BYTES;
            for _ in 0..layers {
                for _ in 0..d {
                    let src_end = (in_off + in_surface_bytes).min(data.len());
                    let src = if in_off < src_end {
                        &data[in_off..src_end]
                    } else {
                        &[]
                    };
                    let dst = &mut output[out_off..out_off + out_surface_bytes];
                    encode_block_rows(src, dst, w, h, bw, 0, bh);
                    in_off += in_surface_bytes;
                    out_off += out_surface_bytes;
                }
            }
            w = (w >> 1).max(1);
            h = (h >> 1).max(1);
            d = (d >> 1).max(1);
        }
        return output;
    }

    let mut tasks: Vec<SurfaceBand> = Vec::with_capacity(levels * layers * 4);
    let (mut w, mut h, mut d) = (width, height, depth);
    let mut in_off = 0usize;
    let mut out_off = 0usize;

    for _ in 0..levels {
        let bw = w.div_ceil(BLOCK_WIDTH);
        let bh = h.div_ceil(BLOCK_HEIGHT);
        let in_surface_bytes = w * h * 4;
        let row_bytes = bw * BLOCK_BYTES;
        let out_surface_bytes = bh * row_bytes;
        // Aim for ~256 blocks per work-stealing strip so large single surfaces
        // and multi-layer arrays both balance cleanly across all cores.
        let rows_per_task = (256usize / bw.max(1)).max(1).min(bh.max(1));

        for _ in 0..layers {
            for _ in 0..d {
                let mut row_start = 0usize;
                let mut slice_out = out_off;
                while row_start < bh {
                    let row_end = (row_start + rows_per_task).min(bh);
                    let slice_len = (row_end - row_start) * row_bytes;
                    tasks.push(SurfaceBand {
                        in_off,
                        in_len: in_surface_bytes,
                        out_off: slice_out,
                        out_len: slice_len,
                        w,
                        h,
                        bw,
                        row_start,
                        row_end,
                    });
                    slice_out += slice_len;
                    row_start = row_end;
                }
                in_off += in_surface_bytes;
                out_off += out_surface_bytes;
            }
        }

        w = (w >> 1).max(1);
        h = (h >> 1).max(1);
        d = (d >> 1).max(1);
    }
    debug_assert_eq!(out_off, out_size);

    #[derive(Clone, Copy)]
    struct SendMutPtr(*mut u8);
    // SAFETY: Every `SurfaceBand` targets a strictly disjoint `[out_off..out_off + out_len)`
    // byte range inside `output`.
    unsafe impl Send for SendMutPtr {}
    unsafe impl Sync for SendMutPtr {}

    let out_ptr = SendMutPtr(output.as_mut_ptr());
    crate::worker_pool::parallel_for(tasks.len(), |idx| {
        let t = &tasks[idx];
        let src_end = (t.in_off + t.in_len).min(data.len());
        let src = if t.in_off < src_end {
            &data[t.in_off..src_end]
        } else {
            &[]
        };
        let ptr = out_ptr;
        // SAFETY: `SurfaceBand` intervals are strictly non-overlapping within `0..out_size`.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(t.out_off), t.out_len) };
        encode_block_rows(src, dst, t.w, t.h, t.bw, t.row_start, t.row_end);
    });

    output
}

/// Encode `bc7_rows` rows of 4x4 BC7 Mode 6 blocks from a tightly-packed
/// `width x band_height` RGBA8 strip directly into `dst` (used by fused
/// L1/L2-resident [`crate::decoders::astc::decode_to_bc7`]).
#[inline]
pub(crate) fn encode_block_rows_band(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    band_height: usize,
    bw: usize,
    bc7_rows: usize,
) {
    encode_block_rows(src, dst, width, band_height, bw, 0, bc7_rows);
}

/// Whether the AVX2 batch encoder can run on this CPU (detected once).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn avx2_available() -> bool {
    static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX2.get_or_init(|| std::is_x86_feature_detected!("avx2"))
}

#[inline]
fn parallel_block_threshold() -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if avx2_available() {
        return PARALLEL_BLOCK_THRESHOLD_AVX2;
    }
    PARALLEL_BLOCK_THRESHOLD
}

/// Encode block rows `row_start..row_end` of a tightly-packed `width x height`
/// RGBA8 surface into `dst`, using AVX2 when available.
///
/// Truncated surfaces always take the scalar path, which substitutes opaque
/// black for missing texels.
fn encode_block_rows(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    bw: usize,
    row_start: usize,
    row_end: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if avx2_available() && src.len() >= width * height * 4 {
        debug_assert_eq!(bw, width.div_ceil(BLOCK_WIDTH));
        // SAFETY: AVX2 support was just verified.
        unsafe {
            super::bc7_simd::encode_block_rows_avx2(src, dst, width, height, row_start, row_end);
        }
        return;
    }
    encode_block_rows_scalar(src, dst, width, height, bw, row_start, row_end);
}

/// Portable encoder and bit-exact reference for the AVX2 path.
fn encode_block_rows_scalar(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    bw: usize,
    row_start: usize,
    row_end: usize,
) {
    let mut pixels = [[0u8; 4]; 16];
    let full_rows = src.len() >= width * height * 4;

    for by in row_start..row_end {
        let y0 = by * BLOCK_HEIGHT;
        let dst_row_base = (by - row_start) * bw * BLOCK_BYTES;
        let interior_y = full_rows && y0 + BLOCK_HEIGHT <= height;

        for bx in 0..bw {
            let x0 = bx * BLOCK_WIDTH;
            if interior_y && x0 + BLOCK_WIDTH <= width {
                for ty in 0..4 {
                    let row_off = ((y0 + ty) * width + x0) * 4;
                    let row = &src[row_off..row_off + 16];
                    let base = ty * 4;
                    pixels[base] = [row[0], row[1], row[2], row[3]];
                    pixels[base + 1] = [row[4], row[5], row[6], row[7]];
                    pixels[base + 2] = [row[8], row[9], row[10], row[11]];
                    pixels[base + 3] = [row[12], row[13], row[14], row[15]];
                }
            } else {
                for ty in 0..4 {
                    let py = (y0 + ty).min(height.saturating_sub(1));
                    for tx in 0..4 {
                        let px = (x0 + tx).min(width.saturating_sub(1));
                        let off = (py * width + px) * 4;
                        pixels[ty * 4 + tx] = if off + 4 <= src.len() {
                            [src[off], src[off + 1], src[off + 2], src[off + 3]]
                        } else {
                            [0, 0, 0, 255]
                        };
                    }
                }
            }

            let (low, high) = encode_block_mode6_fast(&pixels);
            let out_off = dst_row_base + bx * BLOCK_BYTES;
            dst[out_off..out_off + 8].copy_from_slice(&low.to_le_bytes());
            dst[out_off + 8..out_off + 16].copy_from_slice(&high.to_le_bytes());
        }
    }
}

#[inline(always)]
fn quant7_with_p(v: u8, p: u8) -> u8 {
    let shifted = i32::from(v) - i32::from(p);
    ((shifted + 1) >> 1).clamp(0, 127) as u8
}

/// Choose majority LSB parity bit for a 4-channel 8-bit endpoint (gives exact
/// 8-bit reproduction whenever all 4 channels share LSB parity, and <=1 LSB
/// error otherwise).
///
/// Fully transparent and opaque endpoints use the parity of their alpha instead,
/// as alpha tests and blending make an error there visible.
#[inline(always)]
fn choose_pbit(c: [u8; 4]) -> u8 {
    match c[3] {
        0 => 0,
        255 => 1,
        _ => {
            let ones = (c[0] & 1) + (c[1] & 1) + (c[2] & 1) + (c[3] & 1);
            u8::from(ones >= 2)
        }
    }
}

/// Fast-pack a BC7 Mode 6 block directly into `(low, high)` using shift/or
/// operations with zero loop-based bit-cursor overhead.
///
/// Mode 6 bit layout (128 bits total):
/// - `[0..7)`:   mode `0b100_0000` (`0x40`)
/// - `[7..63)`:  `R0, R1, G0, G1, B0, B1, A0, A1` (7 bits each)
/// - `[63]`:     `p0` (1 bit)
/// - `[64]`:     `p1` (1 bit)
/// - `[65..68)`: `indices[0]` (3-bit fix-up index, MSB guaranteed `0`)
/// - `[68..128)`: `indices[1..16]` (15 x 4 bits = 60 bits)
#[inline(always)]
fn pack_mode6_direct(q0: [u8; 4], q1: [u8; 4], p0: u8, p1: u8, indices: &[u8; 16]) -> (u64, u64) {
    let low = 0x40u64
        | (u64::from(q0[0]) << 7)
        | (u64::from(q1[0]) << 14)
        | (u64::from(q0[1]) << 21)
        | (u64::from(q1[1]) << 28)
        | (u64::from(q0[2]) << 35)
        | (u64::from(q1[2]) << 42)
        | (u64::from(q0[3]) << 49)
        | (u64::from(q1[3]) << 56)
        | (u64::from(p0 & 1) << 63);

    debug_assert!(indices[0] < 8);
    let mut high = u64::from(p1 & 1) | (u64::from(indices[0] & 7) << 1);
    high |= u64::from(indices[1] & 15) << 4;
    high |= u64::from(indices[2] & 15) << 8;
    high |= u64::from(indices[3] & 15) << 12;
    high |= u64::from(indices[4] & 15) << 16;
    high |= u64::from(indices[5] & 15) << 20;
    high |= u64::from(indices[6] & 15) << 24;
    high |= u64::from(indices[7] & 15) << 28;
    high |= u64::from(indices[8] & 15) << 32;
    high |= u64::from(indices[9] & 15) << 36;
    high |= u64::from(indices[10] & 15) << 40;
    high |= u64::from(indices[11] & 15) << 44;
    high |= u64::from(indices[12] & 15) << 48;
    high |= u64::from(indices[13] & 15) << 52;
    high |= u64::from(indices[14] & 15) << 56;
    high |= u64::from(indices[15] & 15) << 60;

    (low, high)
}

/// Scalar single-block BC7 Mode 6 encoder.
#[inline(always)]
fn encode_block_mode6_fast(pixels: &[[u8; 4]; 16]) -> (u64, u64) {
    // 1. Single-pass per-channel bounding box.
    let mut min_c = pixels[0];
    let mut max_c = pixels[0];
    for p in &pixels[1..] {
        if p[0] < min_c[0] {
            min_c[0] = p[0];
        } else if p[0] > max_c[0] {
            max_c[0] = p[0];
        }
        if p[1] < min_c[1] {
            min_c[1] = p[1];
        } else if p[1] > max_c[1] {
            max_c[1] = p[1];
        }
        if p[2] < min_c[2] {
            min_c[2] = p[2];
        } else if p[2] > max_c[2] {
            max_c[2] = p[2];
        }
        if p[3] < min_c[3] {
            min_c[3] = p[3];
        } else if p[3] > max_c[3] {
            max_c[3] = p[3];
        }
    }

    let sr = i32::from(max_c[0]) - i32::from(min_c[0]);
    let sg = i32::from(max_c[1]) - i32::from(min_c[1]);
    let sb = i32::from(max_c[2]) - i32::from(min_c[2]);
    let sa = i32::from(max_c[3]) - i32::from(min_c[3]);

    // Fast path: solid constant block (exact 8-bit color, zero indices).
    if (sr | sg | sb | sa) == 0 {
        let p0 = choose_pbit(min_c);
        let q0 = [
            quant7_with_p(min_c[0], p0),
            quant7_with_p(min_c[1], p0),
            quant7_with_p(min_c[2], p0),
            quant7_with_p(min_c[3], p0),
        ];
        return pack_mode6_direct(q0, q0, p0, p0, &[0u8; 16]);
    }

    // 2. Dominant-channel sign-split correlation axis (integer only, no 4x4 covariance).
    let mut dom_ch = 0usize;
    let mut dom_spread = sr;
    if sg > dom_spread {
        dom_ch = 1;
        dom_spread = sg;
    }
    if sb > dom_spread {
        dom_ch = 2;
        dom_spread = sb;
    }
    if sa > dom_spread {
        dom_ch = 3;
    }

    let mid_dom = (i32::from(min_c[dom_ch]) + i32::from(max_c[dom_ch])) >> 1;
    let mut lo_sum = [0i32; 4];
    let mut hi_sum = [0i32; 4];
    let mut lo_cnt = 0i32;
    let mut hi_cnt = 0i32;

    for p in pixels {
        if i32::from(p[dom_ch]) <= mid_dom {
            lo_sum[0] += i32::from(p[0]);
            lo_sum[1] += i32::from(p[1]);
            lo_sum[2] += i32::from(p[2]);
            lo_sum[3] += i32::from(p[3]);
            lo_cnt += 1;
        } else {
            hi_sum[0] += i32::from(p[0]);
            hi_sum[1] += i32::from(p[1]);
            hi_sum[2] += i32::from(p[2]);
            hi_sum[3] += i32::from(p[3]);
            hi_cnt += 1;
        }
    }

    // Direction `dir = avg_hi - avg_lo` scaled by `lo_cnt * hi_cnt` (integer, zero div).
    let dir = if lo_cnt > 0 && hi_cnt > 0 {
        [
            hi_sum[0] * lo_cnt - lo_sum[0] * hi_cnt,
            hi_sum[1] * lo_cnt - lo_sum[1] * hi_cnt,
            hi_sum[2] * lo_cnt - lo_sum[2] * hi_cnt,
            hi_sum[3] * lo_cnt - lo_sum[3] * hi_cnt,
        ]
    } else {
        [sr, sg, sb, sa]
    };

    // 3. Project texels onto `dir` around the block mean to compute exact
    // least-bias endpoints along the principal axis (avoids clamping an
    // orthogonal channel when multiple texels tie at min/max projection).
    let mut sum = [0i32; 4];
    for p in pixels {
        sum[0] += i32::from(p[0]);
        sum[1] += i32::from(p[1]);
        sum[2] += i32::from(p[2]);
        sum[3] += i32::from(p[3]);
    }
    let mean = [
        sum[0] as f32 * (1.0 / 16.0),
        sum[1] as f32 * (1.0 / 16.0),
        sum[2] as f32 * (1.0 / 16.0),
        sum[3] as f32 * (1.0 / 16.0),
    ];
    let fdir = [dir[0] as f32, dir[1] as f32, dir[2] as f32, dir[3] as f32];
    let dir_len_sq = fdir[0] * fdir[0] + fdir[1] * fdir[1] + fdir[2] * fdir[2] + fdir[3] * fdir[3];

    let (c0, c1) = if dir_len_sq > 1e-6 {
        let inv_len_sq = 1.0 / dir_len_sq;
        let mut min_t = f32::INFINITY;
        let mut max_t = f32::NEG_INFINITY;
        for p in pixels {
            let t = (f32::from(p[0]) - mean[0]) * fdir[0]
                + (f32::from(p[1]) - mean[1]) * fdir[1]
                + (f32::from(p[2]) - mean[2]) * fdir[2]
                + (f32::from(p[3]) - mean[3]) * fdir[3];
            if t < min_t {
                min_t = t;
            }
            if t > max_t {
                max_t = t;
            }
        }
        let t0 = min_t * inv_len_sq;
        let t1 = max_t * inv_len_sq;
        (
            [
                (mean[0] + t0 * fdir[0]).round().clamp(0.0, 255.0) as u8,
                (mean[1] + t0 * fdir[1]).round().clamp(0.0, 255.0) as u8,
                (mean[2] + t0 * fdir[2]).round().clamp(0.0, 255.0) as u8,
                (mean[3] + t0 * fdir[3]).round().clamp(0.0, 255.0) as u8,
            ],
            [
                (mean[0] + t1 * fdir[0]).round().clamp(0.0, 255.0) as u8,
                (mean[1] + t1 * fdir[1]).round().clamp(0.0, 255.0) as u8,
                (mean[2] + t1 * fdir[2]).round().clamp(0.0, 255.0) as u8,
                (mean[3] + t1 * fdir[3]).round().clamp(0.0, 255.0) as u8,
            ],
        )
    } else {
        (min_c, max_c)
    };

    let mut p0 = choose_pbit(c0);
    let mut p1 = choose_pbit(c1);
    let mut q0 = [
        quant7_with_p(c0[0], p0),
        quant7_with_p(c0[1], p0),
        quant7_with_p(c0[2], p0),
        quant7_with_p(c0[3], p0),
    ];
    let mut q1 = [
        quant7_with_p(c1[0], p1),
        quant7_with_p(c1[1], p1),
        quant7_with_p(c1[2], p1),
        quant7_with_p(c1[3], p1),
    ];

    let u0 = [
        i32::from((q0[0] << 1) | p0),
        i32::from((q0[1] << 1) | p0),
        i32::from((q0[2] << 1) | p0),
        i32::from((q0[3] << 1) | p0),
    ];
    let u1 = [
        i32::from((q1[0] << 1) | p1),
        i32::from((q1[1] << 1) | p1),
        i32::from((q1[2] << 1) | p1),
        i32::from((q1[3] << 1) | p1),
    ];

    let d0 = u1[0] - u0[0];
    let d1 = u1[1] - u0[1];
    let d2 = u1[2] - u0[2];
    let d3 = u1[3] - u0[3];
    let denom = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;

    // 4. Quantize all 16 texels into 4-bit indices using a single reciprocal multiply.
    let mut indices = [0u8; 16];
    if denom > 0 {
        let scale = 15.0f32 / (denom as f32);
        let fd0 = d0 as f32 * scale;
        let fd1 = d1 as f32 * scale;
        let fd2 = d2 as f32 * scale;
        let fd3 = d3 as f32 * scale;
        let bias = 0.5f32
            - (u0[0] as f32 * fd0 + u0[1] as f32 * fd1 + u0[2] as f32 * fd2 + u0[3] as f32 * fd3);

        for (i, p) in pixels.iter().enumerate() {
            let t = f32::from(p[0]) * fd0
                + f32::from(p[1]) * fd1
                + f32::from(p[2]) * fd2
                + f32::from(p[3]) * fd3
                + bias;
            indices[i] = t.clamp(0.0, 15.0) as u8;
        }
    }

    // 5. Enforce Mode 6 fix-up: index[0] MSB must be 0 (`indices[0] <= 7`).
    if indices[0] >= 8 {
        std::mem::swap(&mut q0, &mut q1);
        std::mem::swap(&mut p0, &mut p1);
        for idx in &mut indices {
            *idx = 15 - *idx;
        }
    }

    pack_mode6_direct(q0, q1, p0, p1, &indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoders::bc7::decode_bc7;

    fn psnr_db(orig: &[u8], decoded: &[u8]) -> f64 {
        assert_eq!(orig.len(), decoded.len());
        let mse: f64 = orig
            .iter()
            .zip(decoded.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / orig.len() as f64;
        if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    #[test]
    fn bc7_roundtrip_constant_and_two_color_font_blocks() {
        let mut rgba = vec![0u8; 8 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let off = (y * 8 + x) * 4;
                rgba[off..off + 4].copy_from_slice(&[240, 128, 32, 254]);
            }
            for x in 4..8 {
                let off = (y * 8 + x) * 4;
                let glyph = (x + y) % 2 == 0;
                rgba[off..off + 4].copy_from_slice(if glyph {
                    &[255, 255, 255, 255]
                } else {
                    &[0, 0, 0, 0]
                });
            }
        }
        let bc7 = encode_bc7(&rgba, 8, 4, 1, 1, 1);
        assert_eq!(bc7.len(), 2 * 16);
        let decoded = decode_bc7(&bc7, 8, 4, 1, 1, 1);
        assert_eq!(decoded, rgba, "constant & 2-color blocks must be bit-exact");
    }

    #[test]
    fn bc7_roundtrip_smooth_gradient_high_psnr() {
        let w = 64;
        let h = 64;
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                rgba[off] = (x * 4) as u8;
                rgba[off + 1] = (y * 4) as u8;
                rgba[off + 2] = 255 - (x * 4) as u8;
                rgba[off + 3] = 128 + (x * 2) as u8;
            }
        }
        let bc7 = encode_bc7(&rgba, w, h, 1, 1, 1);
        assert_eq!(bc7.len(), (w / 4) * (h / 4) * 16);
        let decoded = decode_bc7(&bc7, w, h, 1, 1, 1);
        let psnr = psnr_db(&rgba, &decoded);
        assert!(psnr > 39.0, "expected >39 dB BC7 PSNR, got {psnr:.2} dB");
    }

    #[test]
    fn bc7_roundtrip_non_multiple_of_4_mip_chain_and_layers() {
        let w = 13;
        let h = 9;
        let levels = 3;
        let layers = 2;
        let mut rgba = Vec::new();
        for l in 0..levels {
            let mw = (w >> l).max(1);
            let mh = (h >> l).max(1);
            for ly in 0..layers {
                for y in 0..mh {
                    for x in 0..mw {
                        rgba.push((x * 15 + ly * 40) as u8);
                        rgba.push((y * 20 + l * 30) as u8);
                        rgba.push(180);
                        rgba.push(255);
                    }
                }
            }
        }
        let bc7 = encode_bc7(&rgba, w, h, 1, levels, layers);
        assert_eq!(bc7.len(), query_encoded_size(w, h, 1, levels, layers));
        let decoded = decode_bc7(&bc7, w, h, 1, levels, layers);
        assert_eq!(decoded.len(), rgba.len());
        let psnr = psnr_db(&rgba, &decoded);
        assert!(
            psnr > 30.0,
            "expected >30 dB PSNR on orthogonal 2D multi-mip non-pow2 image, got {psnr:.2} dB"
        );
    }

    #[test]
    fn bc7_parallel_1k_throughput_and_determinism() {
        let w = 1024;
        let h = 1024;
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                rgba[off] = (x >> 2) as u8;
                rgba[off + 1] = (y >> 2) as u8;
                rgba[off + 2] = (((x + y) >> 3) & 0xFF) as u8;
                rgba[off + 3] = 255 - ((x >> 3) as u8);
            }
        }
        let t0 = std::time::Instant::now();
        let parallel = encode_bc7(&rgba, w, h, 1, 1, 1);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let bw = w / 4;
        let bh = h / 4;
        let mut single = vec![0u8; bw * bh * BLOCK_BYTES];
        encode_block_rows(&rgba, &mut single, w, h, bw, 0, bh);
        assert_eq!(
            parallel, single,
            "parallel BC7 output must match single-threaded output bit-for-bit"
        );
        let decoded = decode_bc7(&parallel, w, h, 1, 1, 1);
        let psnr = psnr_db(&rgba, &decoded);
        eprintln!(
            "BC7 1024x1024 (65536 blocks, 4 MiB RGBA8): {dt_ms:.2} ms ({:.0} MB/s), PSNR={psnr:.2} dB",
            4.0 / (dt_ms / 1000.0)
        );
        assert!(psnr > 45.0, "expected >45 dB PSNR, got {psnr:.2} dB");
    }

    /// SplitMix64: deterministic test data without a dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u64) -> u64 {
            (self.next() >> 32) % n
        }

        fn rgba(&mut self) -> [u8; 4] {
            (self.next() as u32).to_le_bytes()
        }
    }

    type Block = [[u8; 4]; 16];

    /// Block families that together reach every branch of the encoder.
    const BLOCK_KINDS: u64 = 12;

    fn test_block(kind: u64, rng: &mut Rng) -> Block {
        let (a, b) = (rng.rgba(), rng.rgba());
        let split = rng.below(17) as usize;
        let amplitude = 1 + rng.below(64);
        let channels = rng.below(16);
        let slope: [i32; 8] = std::array::from_fn(|_| rng.below(41) as i32 - 20);
        std::array::from_fn(|t| {
            let noise = rng.rgba();
            let jitter: [u8; 4] = std::array::from_fn(|_| rng.below(amplitude) as u8);
            std::array::from_fn(|c| {
                let selected = (channels >> c) & 1 == 1;
                match kind {
                    // Constant colour.
                    0 => a[c],
                    // Opaque and translucent white noise.
                    1 if c == 3 => 255,
                    1 | 2 => noise[c],
                    // Low-contrast texture, opaque and translucent.
                    3 if c == 3 => 255,
                    3 | 4 => a[c].saturating_add(jitter[c]),
                    // Two colours with every possible population split.
                    5 => [a[c], b[c]][usize::from(t < split)],
                    // Black/white corners: the largest possible axis.
                    6 => 255 * u8::from((t < split) == selected),
                    7 => 255 * (noise[c] & 1),
                    // Planar gradients, including anti-correlated channels.
                    8 => {
                        let (x, y) = ((t % 4) as i32, (t / 4) as i32);
                        (i32::from(a[c]) + slope[c] * x + slope[c + 4] * y).clamp(0, 255) as u8
                    }
                    // Only some channels vary (dominant-channel choice, alpha-only).
                    9 => a[c].saturating_add(if selected { jitter[c] } else { 0 }),
                    // Greyscale: the RGB spreads always tie.
                    10 => a[0].saturating_add(jitter[0]),
                    // One-step differences: p-bit ties and coincident endpoints.
                    _ => a[c] ^ (noise[c] & 1),
                }
            })
        })
    }

    /// Lay out `blocks` as an image `blocks_per_row` blocks wide.
    fn tile_blocks(blocks: &[Block], blocks_per_row: usize) -> Vec<u8> {
        assert_eq!(blocks.len() % blocks_per_row, 0);
        let mut rgba = Vec::with_capacity(blocks.len() * 64);
        for row in blocks.chunks_exact(blocks_per_row) {
            for y in 0..4 {
                for block in row {
                    rgba.extend_from_slice(block[y * 4..y * 4 + 4].as_flattened());
                }
            }
        }
        rgba
    }

    fn encode_scalar(rgba: &[u8], w: usize, h: usize) -> Vec<u8> {
        let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
        let mut out = vec![0u8; bw * bh * BLOCK_BYTES];
        encode_block_rows_scalar(rgba, &mut out, w, h, bw, 0, bh);
        out
    }

    fn encode_dispatched(rgba: &[u8], w: usize, h: usize) -> Vec<u8> {
        let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
        let mut out = vec![0u8; bw * bh * BLOCK_BYTES];
        encode_block_rows_band(rgba, &mut out, w, h, bw, bh);
        out
    }

    /// The dispatched encoder (AVX2 where available) must match the scalar one.
    #[test]
    fn bc7_dispatched_matches_scalar_on_130k_blocks() {
        const BLOCKS_PER_ROW: usize = 128;
        const BLOCKS: usize = BLOCKS_PER_ROW * 84;
        let mut rng = Rng(1);

        // One family per image, then all families mixed within each batch.
        for kind in 0..=BLOCK_KINDS {
            let blocks: Vec<Block> = (0..BLOCKS)
                .map(|_| {
                    let kind = if kind == BLOCK_KINDS {
                        rng.below(BLOCK_KINDS)
                    } else {
                        kind
                    };
                    test_block(kind, &mut rng)
                })
                .collect();
            let rgba = tile_blocks(&blocks, BLOCKS_PER_ROW);
            let (w, h) = (BLOCKS_PER_ROW * 4, BLOCKS / BLOCKS_PER_ROW * 4);
            let scalar = encode_scalar(&rgba, w, h);
            let dispatched = encode_dispatched(&rgba, w, h);
            for (i, block) in blocks.iter().enumerate() {
                let range = i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES;
                assert_eq!(
                    dispatched[range.clone()],
                    scalar[range],
                    "kind {kind} block {i} diverged: {block:?}"
                );
            }
        }
    }

    /// A block's encoding must not depend on its neighbours or batch position.
    #[test]
    fn bc7_single_block_images_match_scalar_and_batched_encoding() {
        let mut rng = Rng(2);
        let blocks: Vec<Block> = (0..64 * BLOCK_KINDS)
            .map(|i| test_block(i % BLOCK_KINDS, &mut rng))
            .collect();
        let batched = encode_dispatched(&tile_blocks(&blocks, 64), 256, blocks.len() / 16);
        for (block, batched) in blocks.iter().zip(batched.chunks_exact(BLOCK_BYTES)) {
            let (low, high) = encode_block_mode6_fast(block);
            let expected = [low.to_le_bytes(), high.to_le_bytes()].concat();
            assert_eq!(encode_bc7(block.as_flattened(), 4, 4, 1, 1, 1), expected);
            assert_eq!(batched, expected);
        }
    }

    #[test]
    fn bc7_dispatched_matches_scalar_for_every_edge_size() {
        let mut rng = Rng(3);
        for w in 1..=70usize {
            for h in 1..=9usize {
                let rgba: Vec<u8> = (0..w * h).flat_map(|_| rng.rgba()).collect();
                assert_eq!(
                    encode_dispatched(&rgba, w, h),
                    encode_scalar(&rgba, w, h),
                    "{w}x{h}"
                );
            }
        }
    }

    #[test]
    fn bc7_dispatched_matches_scalar_on_row_subranges_and_truncated_input() {
        let (w, h) = (75usize, 30usize);
        let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
        let row_bytes = bw * BLOCK_BYTES;
        let mut rng = Rng(4);
        let rgba: Vec<u8> = (0..w * h).flat_map(|_| rng.rgba()).collect();

        let whole = encode_scalar(&rgba, w, h);
        for start in 0..bh {
            for end in start..=bh {
                let mut out = vec![0u8; (end - start) * row_bytes];
                encode_block_rows(&rgba, &mut out, w, h, bw, start, end);
                assert_eq!(out, whole[start * row_bytes..end * row_bytes]);
            }
        }

        for len in [0, 1, 3, 4, 301, rgba.len() / 2, rgba.len() - 1] {
            let truncated = &rgba[..len];
            assert_eq!(
                encode_dispatched(truncated, w, h),
                encode_scalar(truncated, w, h),
                "{len} source bytes"
            );
        }
    }

    /// Mips, layers and depth slices through the worker pool.
    #[test]
    fn bc7_parallel_mip_chain_matches_scalar_surfaces() {
        let (w, h, d, levels, layers) = (517usize, 259usize, 2usize, 5usize, 2usize);
        let mut rng = Rng(5);
        let mut rgba = Vec::new();
        let mut expected = Vec::new();
        for l in 0..levels {
            let (lw, lh, ld) = ((w >> l).max(1), (h >> l).max(1), (d >> l).max(1));
            for _ in 0..layers * ld {
                let base = rng.rgba();
                let surface: Vec<u8> = (0..lw * lh)
                    .flat_map(|_| base.map(|c| c.saturating_add(rng.below(24) as u8)))
                    .collect();
                expected.extend(encode_scalar(&surface, lw, lh));
                rgba.extend(surface);
            }
        }
        assert!(expected.len() / BLOCK_BYTES >= parallel_block_threshold());
        assert_eq!(encode_bc7(&rgba, w, h, d, levels, layers), expected);
    }

    #[test]
    fn bc7_dispatched_matches_scalar_on_astc_decoded_blocks() {
        use crate::decoders::astc::{BlockSize, decode_to_bc7, decode_to_rgba8};

        let mut rng = Rng(6);
        let mut varied_blocks = 0usize;
        for (bw, bh) in [
            (4usize, 4usize),
            (5, 5),
            (6, 6),
            (8, 5),
            (8, 8),
            (10, 10),
            (12, 12),
        ] {
            // Random ASTC blocks: a mix of every valid mode and error blocks. The odd
            // size also covers partial blocks on both edges.
            let (w, h) = (bw * 24 + 3, bh * 16 + 1);
            let astc: Vec<u8> = (0..w.div_ceil(bw) * h.div_ceil(bh) * 2)
                .flat_map(|_| rng.next().to_le_bytes())
                .collect();
            let block_size = || BlockSize {
                width: bw,
                height: bh,
            };
            let rgba = decode_to_rgba8(&astc, block_size(), w, h, 1, 1, 1).data;
            let scalar = encode_scalar(&rgba, w, h);
            // Constant blocks have all-zero indices.
            varied_blocks += scalar
                .chunks_exact(BLOCK_BYTES)
                .filter(|block| block[9..].iter().any(|&b| b != 0))
                .count();
            assert_eq!(encode_dispatched(&rgba, w, h), scalar, "ASTC {bw}x{bh}");
            assert_eq!(
                decode_to_bc7(&astc, block_size(), w, h, 1, 1, 1),
                scalar,
                "fused ASTC {bw}x{bh}"
            );
        }
        assert!(varied_blocks > 1000, "only {varied_blocks} varied blocks");
    }

    /// Prints throughput with `--nocapture`; only the output is asserted.
    #[test]
    fn bc7_dispatched_vs_scalar_throughput() {
        const SIZE: usize = 512;
        let mut rng = Rng(7);
        let families: [(&str, u64); 4] = [
            ("constant", 0),
            ("opaque texture", 3),
            ("alpha texture", 4),
            ("noise", 2),
        ];
        for (name, kind) in families {
            let blocks: Vec<Block> = (0..SIZE * SIZE / 16)
                .map(|_| test_block(kind, &mut rng))
                .collect();
            let rgba = tile_blocks(&blocks, SIZE / 4);
            let best_ns = |reps: usize, encode: &mut dyn FnMut()| {
                let mut best = f64::INFINITY;
                for _ in 0..reps {
                    let start = std::time::Instant::now();
                    encode();
                    best = best.min(start.elapsed().as_secs_f64());
                }
                best * 1e9 / blocks.len() as f64
            };
            // The single-core runs reuse their output so that they time only the
            // encoder; `encode_bc7` always allocates.
            let (bw, bh) = (SIZE / 4, SIZE / 4);
            let mut scalar = vec![0u8; blocks.len() * BLOCK_BYTES];
            let mut single = scalar.clone();
            let mut pool = Vec::new();
            let scalar_ns = best_ns(3, &mut || {
                encode_block_rows_scalar(&rgba, &mut scalar, SIZE, SIZE, bw, 0, bh);
            });
            let single_ns = best_ns(10, &mut || {
                encode_block_rows(&rgba, &mut single, SIZE, SIZE, bw, 0, bh);
            });
            let pool_ns = best_ns(10, &mut || {
                pool = encode_bc7(&rgba, SIZE, SIZE, 1, 1, 1);
            });
            assert_eq!(single, scalar);
            assert_eq!(pool, scalar);
            eprintln!(
                "BC7 {name:>14}: scalar {scalar_ns:6.1} ns/block, dispatched {single_ns:5.1} \
                 ({:.1}x), worker pool {pool_ns:5.1} ({:.1}x)",
                scalar_ns / single_ns,
                scalar_ns / pool_ns
            );
        }
    }

    /// Transparent and opaque texels must stay so for every parity of the colour.
    #[test]
    fn bc7_transparent_and_opaque_alpha_is_exact() {
        let color = |base: [u8; 3], parity: u8, alpha: u8| {
            let [r, g, b] = std::array::from_fn(|c| (base[c] & !1) | ((parity >> c) & 1));
            [r, g, b, alpha]
        };
        let mut blocks: Vec<Block> = Vec::new();
        for alpha in [0, 255] {
            for parity in 0..8 {
                for base in [[0, 0, 0], [254, 254, 254], [200, 100, 50]] {
                    blocks.push([color(base, parity, alpha); 16]);
                }
            }
            for parity in 0..64 {
                let a = color([30, 90, 180], parity & 7, alpha);
                for other_alpha in [0, 255] {
                    let b = color([220, 10, 120], parity >> 3, other_alpha);
                    blocks.push(std::array::from_fn(|t| if t % 3 == 0 { a } else { b }));
                }
            }
            // Arbitrary colours, which are not at the endpoints.
            let mut rng = Rng(3);
            for i in 0..8 * BLOCK_KINDS {
                let block = test_block(i % BLOCK_KINDS, &mut rng);
                blocks.push(block.map(|[r, g, b, _]| [r, g, b, alpha]));
            }
        }

        let (w, h) = (blocks.len() * 4, 4);
        let rgba = tile_blocks(&blocks, blocks.len());
        let scalar = encode_scalar(&rgba, w, h);
        assert_eq!(encode_dispatched(&rgba, w, h), scalar);
        let decoded = decode_bc7(&scalar, w, h, 1, 1, 1);
        for (i, (texel, expected)) in decoded.iter().zip(&rgba).skip(3).step_by(4).enumerate() {
            assert_eq!(texel, expected, "block {:?}", blocks[i % w / 4]);
        }
    }
}
