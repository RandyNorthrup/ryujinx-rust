// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! AVX2 BC7 Mode 6 encoder: eight 4x4 blocks per batch, bit-identical to the
//! scalar encoder in [`super::bc7`].
//!
//! The batch is laid out *across* blocks: vector `t` holds texel `t` of eight
//! different blocks, one RGBA8 texel per `u32` lane. Every per-block decision
//! of the scalar encoder (dominant channel, endpoints, p-bits, fix-up swap)
//! then becomes one lane-wise operation shared by eight blocks, with no
//! horizontal reductions.
//!
//! Encoding one block is a long dependency chain (box, split, projection,
//! endpoints, indices), so a single batch cannot keep the execution ports busy.
//! Non-constant batches are therefore queued and run stage by stage, which lets
//! the CPU overlap the same stage of several independent batches.
//!
//! # Why the output is bit-identical
//!
//! * Endpoint and index arithmetic uses the same IEEE-754 single-precision
//!   operations in the same order as the scalar code, without FMA.
//! * The texel projection onto the principal axis runs in exact `i32`
//!   arithmetic when a per-batch bound proves that every scalar `f32`
//!   intermediate is exact too. Batches that fail the bound use the scalar
//!   `f32` operation sequence instead.
//! * `f32::round` (half away from zero) is `trunc(x + 0.5_f32.next_down())`.
//!   Endpoints are clamped to `0..=255` afterwards, so negative inputs only
//!   need to land at or below zero.
//! * Constant blocks need no special case: their axis is zero, so both
//!   endpoints equal the block mean (the colour itself) and every index is 0.

// AVX2 value intrinsics are `unsafe fn` on the 1.85 MSRV but safe to call from
// a matching `#[target_feature]` function on newer toolchains, where the
// `unsafe` blocks that the MSRV needs would be reported as unused.
#![allow(unused_unsafe)]

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Blocks encoded per batch.
const BATCH_BLOCKS: usize = 8;
/// Texels per batch row.
const BATCH_TEXELS: usize = BATCH_BLOCKS * 4;
/// Source bytes per batch row.
const BATCH_ROW_BYTES: usize = BATCH_TEXELS * 4;
/// Destination bytes per batch.
const BATCH_OUT_BYTES: usize = BATCH_BLOCKS * 16;

/// Batches queued before the encoding stages run.
const QUEUE_BATCHES: usize = 4;

/// Largest `f32` below `0.5`; `trunc(x + HALF_BELOW)` equals `x.round()` for
/// every non-negative `f32` below `2^23`.
const HALF_BELOW: f32 = 0.499_999_97;

/// One queued batch: its texels, destination and inter-stage results.
#[derive(Clone, Copy)]
struct Batch {
    /// `px[t]` holds texel `t` of all eight blocks.
    px: [__m256i; 16],
    min_c: __m256i,
    max_c: __m256i,
    /// Output of [`split_threshold`].
    threshold: __m256i,
    /// Channel sums and split axis as `i16` pairs: R in the low and B in the high
    /// half of each lane, likewise G and A.
    sum_rb: __m256i,
    sum_ga: __m256i,
    dir_rb: __m256i,
    dir_ga: __m256i,
    /// Texels on the low side of the split, in both halves of each lane.
    lo_cnt: __m256i,
    mean: [__m256; 4],
    fdir: [__m256; 4],
    /// Endpoint positions along `fdir`, relative to `mean`.
    t: [__m256; 2],
    q0: __m256i,
    q1: __m256i,
    p0: __m256i,
    p1: __m256i,
    axis: [__m256; 4],
    bias: __m256,
    /// Destination offset of the first block and number of blocks to keep.
    out_off: usize,
    out_blocks: usize,
}

/// Encode block rows `row_start..row_end` of a tightly-packed RGBA8 surface.
///
/// Texels past the right and bottom edges replicate the nearest edge texel,
/// matching the scalar encoder.
///
/// # Safety
///
/// The CPU must support AVX2.
///
/// # Panics
///
/// Panics if `src` holds less than `width * height` texels or `dst` is too
/// small for the requested rows.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn encode_block_rows_avx2(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    row_start: usize,
    row_end: usize,
) {
    if width == 0 || height == 0 || row_start >= row_end {
        return;
    }
    let row_bytes = width * 4;
    let bw = width.div_ceil(4);
    assert!(src.len() >= row_bytes * height);
    assert!(dst.len() >= (row_end - row_start) * bw * 16);

    let full_batches = width / BATCH_TEXELS;
    let tail_start = full_batches * BATCH_ROW_BYTES;
    let mut tail = [0u8; BATCH_ROW_BYTES * 4];

    // SAFETY: AVX2 is guaranteed by the caller and an all-zero `Batch` is valid.
    let mut queue: [Batch; QUEUE_BATCHES] = unsafe { std::mem::zeroed() };
    let mut queued = 0usize;

    for by in row_start..row_end {
        let rows: [&[u8]; 4] = std::array::from_fn(|ty| {
            let y = (by * 4 + ty).min(height - 1);
            &src[y * row_bytes..(y + 1) * row_bytes]
        });
        let dst_row = (by - row_start) * bw * 16;

        if tail_start < row_bytes {
            for (row, padded) in rows.iter().zip(tail.chunks_exact_mut(BATCH_ROW_BYTES)) {
                let (texels, padding) = padded.split_at_mut(row_bytes - tail_start);
                texels.copy_from_slice(&row[tail_start..]);
                for texel in padding.chunks_exact_mut(4) {
                    texel.copy_from_slice(&row[row_bytes - 4..]);
                }
            }
        }

        for first_block in (0..bw).step_by(BATCH_BLOCKS) {
            let out_blocks = (bw - first_block).min(BATCH_BLOCKS);
            let batch = &mut queue[queued];
            batch.out_off = dst_row + first_block * 16;
            batch.out_blocks = out_blocks;

            let src_off = first_block * 16;
            let ptrs: [*const u8; 4] = std::array::from_fn(|ty| {
                if src_off < tail_start {
                    rows[ty][src_off..src_off + BATCH_ROW_BYTES].as_ptr()
                } else {
                    tail[ty * BATCH_ROW_BYTES..][..BATCH_ROW_BYTES].as_ptr()
                }
            });
            // SAFETY: AVX2 is guaranteed by the caller and every pointer comes from a
            // slice of `BATCH_ROW_BYTES`.
            unsafe {
                if load_batch(batch, ptrs) {
                    store_constant(batch, dst);
                } else {
                    queued += 1;
                    if queued == QUEUE_BATCHES {
                        encode_queue(&mut queue, dst);
                        queued = 0;
                    }
                }
            }
        }
    }
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe { encode_queue(&mut queue[..queued], dst) };
}

/// Run every encoding stage over the queued batches.
///
/// # Safety
///
/// The CPU must support AVX2 and every batch must come from [`load_batch`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn encode_queue(queue: &mut [Batch], dst: &mut [u8]) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        for batch in &mut *queue {
            split_axis(batch);
        }
        for batch in &mut *queue {
            project(batch);
        }
        for batch in &mut *queue {
            select_endpoints(batch);
        }
        for batch in &mut *queue {
            index_axis(batch);
        }
        for batch in &*queue {
            store_indexed(batch, dst);
        }
    }
}

/// Load eight horizontally adjacent blocks and compute their bounding boxes.
/// Returns whether all eight are constant.
///
/// Lanes hold blocks in the order `0, 2, 4, 6 | 1, 3, 5, 7`. That is what an
/// in-lane 4x4 transpose of the source produces, and the final in-lane unpack
/// in [`store_blocks`] undoes it, so no cross-lane permute is needed.
///
/// # Safety
///
/// The CPU must support AVX2 and each pointer in `rows` must be readable for
/// [`BATCH_ROW_BYTES`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_batch(batch: &mut Batch, rows: [*const u8; 4]) -> bool {
    // SAFETY: AVX2 and pointer validity are guaranteed by the caller.
    unsafe {
        let mut min_c = _mm256_set1_epi8(-1);
        let mut max_c = _mm256_setzero_si256();
        for (row, out) in rows.iter().zip(batch.px.chunks_exact_mut(4)) {
            let src = row.cast::<__m256i>();
            let r0 = _mm256_loadu_si256(src);
            let r1 = _mm256_loadu_si256(src.add(1));
            let r2 = _mm256_loadu_si256(src.add(2));
            let r3 = _mm256_loadu_si256(src.add(3));
            let lo01 = _mm256_unpacklo_epi32(r0, r1);
            let hi01 = _mm256_unpackhi_epi32(r0, r1);
            let lo23 = _mm256_unpacklo_epi32(r2, r3);
            let hi23 = _mm256_unpackhi_epi32(r2, r3);
            out[0] = _mm256_unpacklo_epi64(lo01, lo23);
            out[1] = _mm256_unpackhi_epi64(lo01, lo23);
            out[2] = _mm256_unpacklo_epi64(hi01, hi23);
            out[3] = _mm256_unpackhi_epi64(hi01, hi23);
            for &p in out.iter() {
                min_c = _mm256_min_epu8(min_c, p);
                max_c = _mm256_max_epu8(max_c, p);
            }
        }
        batch.min_c = min_c;
        batch.max_c = max_c;
        let diff = _mm256_xor_si256(min_c, max_c);
        if _mm256_testz_si256(diff, diff) != 0 {
            return true;
        }
        batch.threshold = split_threshold(min_c, max_c);
        false
    }
}

/// Midpoint `(min + max) >> 1` in the byte of each lane's dominant channel and
/// 255 in the other bytes. The dominant channel is the lowest-numbered one with
/// the largest spread.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn split_threshold(min_c: __m256i, max_c: __m256i) -> __m256i {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let spread = _mm256_sub_epi8(max_c, min_c);
        let widest = _mm256_max_epu8(spread, _mm256_srli_epi32::<16>(spread));
        let widest = _mm256_max_epu8(widest, _mm256_srli_epi32::<8>(widest));
        let widest = _mm256_shuffle_epi8(
            widest,
            _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, //
                0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
            ),
        );
        // Isolate the lowest set bit, then widen it to a full byte mask. A compare
        // would be shorter, but LLVM then turns the per-texel test in `split_axis`
        // into a `vpblendvb` each.
        let is_widest = _mm256_cmpeq_epi8(spread, widest);
        let low_bit = _mm256_sub_epi32(_mm256_setzero_si256(), is_widest);
        let dominant_bit = _mm256_and_si256(is_widest, low_bit);
        let dominant = _mm256_sub_epi32(_mm256_slli_epi32::<8>(dominant_bit), dominant_bit);

        let round_up = _mm256_and_si256(_mm256_xor_si256(min_c, max_c), _mm256_set1_epi8(1));
        let mid = _mm256_sub_epi8(_mm256_avg_epu8(min_c, max_c), round_up);
        _mm256_or_si256(mid, _mm256_xor_si256(dominant, _mm256_set1_epi8(-1)))
    }
}

/// Emit eight constant blocks: equal endpoints and all indices zero.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_constant(batch: &Batch, dst: &mut [u8]) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let zero = _mm256_setzero_si256();
        let (q, p) = quantize_endpoint(batch.min_c);
        store_blocks(batch, dst, [q, q], [p, p], [zero, zero]);
    }
}

/// Dominant-channel split: channel sums and the axis between both side means.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn split_axis(batch: &mut Batch) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let zero = _mm256_setzero_si256();
        let threshold = batch.threshold;

        // Channel sums over all texels and over the low side of the split. The
        // `*_all` accumulators add whole 16-bit words (`even + 256 * odd`, wrapping);
        // the even bytes are recovered below because their sum is at most 4080.
        let mut sum_all = zero;
        let mut sum_ga = zero;
        let mut lo_all = zero;
        let mut lo_ga = zero;
        let mut lo_cnt = zero;
        for &p in &batch.px {
            // Every byte outside the dominant channel passes the comparison.
            let is_lo = _mm256_cmpeq_epi32(_mm256_min_epu8(p, threshold), p);
            let lo = _mm256_and_si256(p, is_lo);
            sum_all = _mm256_add_epi16(sum_all, p);
            sum_ga = _mm256_add_epi16(sum_ga, _mm256_srli_epi16::<8>(p));
            lo_all = _mm256_add_epi16(lo_all, lo);
            lo_ga = _mm256_add_epi16(lo_ga, _mm256_srli_epi16::<8>(lo));
            lo_cnt = _mm256_sub_epi16(lo_cnt, is_lo);
        }
        let sum_rb = _mm256_sub_epi16(sum_all, _mm256_slli_epi16::<8>(sum_ga));
        let lo_rb = _mm256_sub_epi16(lo_all, _mm256_slli_epi16::<8>(lo_ga));

        // `dir = hi_sum * lo_cnt - lo_sum * hi_cnt`, which equals
        // `sum * lo_cnt - 16 * lo_sum` because `lo_cnt + hi_cnt == 16`. The result is
        // within +-16320, so wrapping 16-bit arithmetic is exact.
        batch.dir_rb = _mm256_sub_epi16(
            _mm256_mullo_epi16(sum_rb, lo_cnt),
            _mm256_slli_epi16::<4>(lo_rb),
        );
        batch.dir_ga = _mm256_sub_epi16(
            _mm256_mullo_epi16(sum_ga, lo_cnt),
            _mm256_slli_epi16::<4>(lo_ga),
        );
        batch.sum_rb = sum_rb;
        batch.sum_ga = sum_ga;
        batch.lo_cnt = lo_cnt;
    }
}

/// Projection extremes along the split axis around the block mean.
///
/// In units of 1/16 the scalar terms are integers `(16 * p - sum) * dir`, all
/// multiples of `g`, the lowest set bit of `lo_cnt` (which `sum * lo_cnt` and
/// `16 * lo_sum` share). If the sum of their magnitudes is at most `g * 2^24`,
/// every scalar product and partial sum fits a 24-bit significand, so the
/// scalar `f32` result is the exact integer.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn project(batch: &mut Batch) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let (sum_rb, sum_ga) = (batch.sum_rb, batch.sum_ga);
        let (dir_rb, dir_ga) = (batch.dir_rb, batch.dir_ga);
        let low_half = _mm256_set1_epi32(0xFFFF);
        let sixteenth = _mm256_set1_ps(1.0 / 16.0);
        batch.mean = [
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(sum_rb, low_half)),
                sixteenth,
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(sum_ga, low_half)),
                sixteenth,
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(sum_rb)),
                sixteenth,
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(sum_ga)),
                sixteenth,
            ),
        ];
        batch.fdir = [
            _mm256_cvtepi32_ps(_mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(dir_rb))),
            _mm256_cvtepi32_ps(_mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(dir_ga))),
            _mm256_cvtepi32_ps(_mm256_srai_epi32::<16>(dir_rb)),
            _mm256_cvtepi32_ps(_mm256_srai_epi32::<16>(dir_ga)),
        ];

        let max_ga = _mm256_srli_epi16::<8>(batch.max_c);
        let min_ga = _mm256_srli_epi16::<8>(batch.min_c);
        let reach_rb = _mm256_max_epi16(
            _mm256_sub_epi16(_mm256_slli_epi16::<4>(even_bytes(batch.max_c)), sum_rb),
            _mm256_sub_epi16(sum_rb, _mm256_slli_epi16::<4>(even_bytes(batch.min_c))),
        );
        let reach_ga = _mm256_max_epi16(
            _mm256_sub_epi16(_mm256_slli_epi16::<4>(max_ga), sum_ga),
            _mm256_sub_epi16(sum_ga, _mm256_slli_epi16::<4>(min_ga)),
        );
        let bound = _mm256_add_epi32(
            _mm256_madd_epi16(reach_rb, _mm256_abs_epi16(dir_rb)),
            _mm256_madd_epi16(reach_ga, _mm256_abs_epi16(dir_ga)),
        );
        let lo_cnt = _mm256_and_si256(batch.lo_cnt, low_half);
        let g = _mm256_and_si256(lo_cnt, _mm256_sub_epi32(_mm256_setzero_si256(), lo_cnt));
        let inexact = _mm256_cmpgt_epi32(bound, _mm256_slli_epi32::<24>(g));
        let (min_t, max_t) = if _mm256_testz_si256(inexact, inexact) != 0 {
            project_extremes_exact(&batch.px, sum_rb, sum_ga, dir_rb, dir_ga)
        } else {
            project_extremes_f32(&batch.px, &batch.mean, &batch.fdir)
        };

        // `|dir|^2 >= 1` for every non-constant block. Constant blocks have
        // `dir == 0`; the `max` turns their division into a harmless 1 / 1.
        let one = _mm256_set1_ps(1.0);
        let len_sq = dot4(&batch.fdir, &batch.fdir);
        let inv_len_sq = _mm256_div_ps(one, _mm256_max_ps(len_sq, one));
        batch.t = [
            _mm256_mul_ps(min_t, inv_len_sq),
            _mm256_mul_ps(max_t, inv_len_sq),
        ];
    }
}

/// Quantized endpoints at the projection extremes.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn select_endpoints(batch: &mut Batch) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let (mean, fdir) = (&batch.mean, &batch.fdir);
        (batch.q0, batch.p0) = quantize_endpoint(endpoint(mean, fdir, batch.t[0]));
        (batch.q1, batch.p1) = quantize_endpoint(endpoint(mean, fdir, batch.t[1]));
    }
}

/// Scaled axis and bias that map a texel to its index.
///
/// Every value up to `denom` is a small integer, hence exact in `f32`.
/// `denom == 0` means equal endpoints: the axis is zero and every index
/// becomes `trunc(0.5) == 0`.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn index_axis(batch: &mut Batch) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let u0 = channels_ps(dequantize_endpoint(batch.q0, batch.p0));
        let u1 = channels_ps(dequantize_endpoint(batch.q1, batch.p1));
        let d = [
            _mm256_sub_ps(u1[0], u0[0]),
            _mm256_sub_ps(u1[1], u0[1]),
            _mm256_sub_ps(u1[2], u0[2]),
            _mm256_sub_ps(u1[3], u0[3]),
        ];
        let denom = _mm256_max_ps(dot4(&d, &d), _mm256_set1_ps(1.0));
        let scale = _mm256_div_ps(_mm256_set1_ps(15.0), denom);
        let axis = [
            _mm256_mul_ps(d[0], scale),
            _mm256_mul_ps(d[1], scale),
            _mm256_mul_ps(d[2], scale),
            _mm256_mul_ps(d[3], scale),
        ];
        batch.bias = _mm256_sub_ps(_mm256_set1_ps(0.5), dot4(&u0, &axis));
        batch.axis = axis;
    }
}

/// Quantize all indices, apply the fix-up rule and emit the blocks.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_indexed(batch: &Batch, dst: &mut [u8]) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let varies = _mm256_xor_si256(batch.min_c, batch.max_c);
        let alpha = _mm256_set1_epi32(0xFF00_0000_u32 as i32);
        let idx = if _mm256_testz_si256(varies, alpha) != 0 {
            quantize_indices::<true>(batch)
        } else {
            quantize_indices::<false>(batch)
        };

        // Index 0 (the low nibble) must stay below 8, otherwise swap the endpoints
        // and complement every index.
        let swap = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<28>(idx[0]));
        let idx = [
            _mm256_xor_si256(idx[0], swap),
            _mm256_xor_si256(idx[1], swap),
        ];
        let q_diff = _mm256_and_si256(_mm256_xor_si256(batch.q0, batch.q1), swap);
        let p_diff = _mm256_and_si256(_mm256_xor_si256(batch.p0, batch.p1), swap);
        store_blocks(
            batch,
            dst,
            [
                _mm256_xor_si256(batch.q0, q_diff),
                _mm256_xor_si256(batch.q1, q_diff),
            ],
            [
                _mm256_xor_si256(batch.p0, p_diff),
                _mm256_xor_si256(batch.p1, p_diff),
            ],
            [
                _mm256_unpacklo_epi32(idx[0], idx[1]),
                _mm256_unpackhi_epi32(idx[0], idx[1]),
            ],
        );
    }
}

/// Zero-extend the even bytes (R and B) to 16 bits.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn even_bytes(v: __m256i) -> __m256i {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe { _mm256_and_si256(v, _mm256_set1_epi16(0xFF)) }
}

/// `((a0 * b0 + a1 * b1) + a2 * b2) + a3 * b3`, in the scalar encoder's order.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot4(a: &[__m256; 4], b: &[__m256; 4]) -> __m256 {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let s = _mm256_add_ps(_mm256_mul_ps(a[0], b[0]), _mm256_mul_ps(a[1], b[1]));
        let s = _mm256_add_ps(s, _mm256_mul_ps(a[2], b[2]));
        _mm256_add_ps(s, _mm256_mul_ps(a[3], b[3]))
    }
}

/// Split RGBA8 lanes into four `f32` channel vectors.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn channels_ps(v: __m256i) -> [__m256; 4] {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let byte = _mm256_set1_epi32(0xFF);
        [
            _mm256_cvtepi32_ps(_mm256_and_si256(v, byte)),
            _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<8>(v), byte)),
            _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<16>(v), byte)),
            _mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(v)),
        ]
    }
}

/// Projection extremes in exact integer arithmetic.
///
/// `sum(p * dir)` is at most `4 * 255 * 16320` in magnitude, and scaling by 16
/// or summing `sum * dir` stays below `2^29`, so nothing overflows `i32`.
///
/// # Safety
///
/// The CPU must support AVX2. The result only equals the scalar encoder's when
/// the caller has checked the exactness bound.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn project_extremes_exact(
    px: &[__m256i; 16],
    sum_rb: __m256i,
    sum_ga: __m256i,
    dir_rb: __m256i,
    dir_ga: __m256i,
) -> (__m256, __m256) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let mut min_t = _mm256_set1_epi32(i32::MAX);
        let mut max_t = _mm256_set1_epi32(i32::MIN);
        for &p in px {
            let t = _mm256_add_epi32(
                _mm256_madd_epi16(even_bytes(p), dir_rb),
                _mm256_madd_epi16(_mm256_srli_epi16::<8>(p), dir_ga),
            );
            min_t = _mm256_min_epi32(min_t, t);
            max_t = _mm256_max_epi32(max_t, t);
        }
        let center = _mm256_add_epi32(
            _mm256_madd_epi16(sum_rb, dir_rb),
            _mm256_madd_epi16(sum_ga, dir_ga),
        );
        let sixteenth = _mm256_set1_ps(1.0 / 16.0);
        let min_t = _mm256_sub_epi32(_mm256_slli_epi32::<4>(min_t), center);
        let max_t = _mm256_sub_epi32(_mm256_slli_epi32::<4>(max_t), center);
        (
            _mm256_mul_ps(_mm256_cvtepi32_ps(min_t), sixteenth),
            _mm256_mul_ps(_mm256_cvtepi32_ps(max_t), sixteenth),
        )
    }
}

/// Projection extremes with the scalar encoder's `f32` operation sequence.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn project_extremes_f32(
    px: &[__m256i; 16],
    mean: &[__m256; 4],
    fdir: &[__m256; 4],
) -> (__m256, __m256) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let mut min_t = _mm256_set1_ps(f32::INFINITY);
        let mut max_t = _mm256_set1_ps(f32::NEG_INFINITY);
        for &p in px {
            let c = channels_ps(p);
            let centered = [
                _mm256_sub_ps(c[0], mean[0]),
                _mm256_sub_ps(c[1], mean[1]),
                _mm256_sub_ps(c[2], mean[2]),
                _mm256_sub_ps(c[3], mean[3]),
            ];
            let t = dot4(&centered, fdir);
            min_t = _mm256_min_ps(min_t, t);
            max_t = _mm256_max_ps(max_t, t);
        }
        (min_t, max_t)
    }
}

/// `(mean + t * dir).round().clamp(0, 255)` packed to RGBA8 lanes.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn endpoint(mean: &[__m256; 4], fdir: &[__m256; 4], t: __m256) -> __m256i {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let half = _mm256_set1_ps(HALF_BELOW);
        let mut c = [_mm256_setzero_si256(); 4];
        for ((c, &m), &dir) in c.iter_mut().zip(mean).zip(fdir) {
            let v = _mm256_add_ps(m, _mm256_mul_ps(t, dir));
            *c = _mm256_cvttps_epi32(_mm256_add_ps(v, half));
        }
        // Saturating packs implement the clamp; the shuffle interleaves the planes.
        let planes = _mm256_packus_epi16(
            _mm256_packs_epi32(c[0], c[1]),
            _mm256_packs_epi32(c[2], c[3]),
        );
        _mm256_shuffle_epi8(planes, transpose_4x4_bytes())
    }
}

/// `pshufb` control that transposes a 4x4 byte matrix in each 128-bit lane.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose_4x4_bytes() -> __m256i {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        _mm256_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, //
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        )
    }
}

/// P-bit (as an all-ones/all-zeros lane mask) and 7-bit channels for one RGBA8
/// endpoint per lane: `(quantized, p_mask)`. The p-bit is the majority LSB, or
/// that of alpha if the endpoint is fully transparent or opaque.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn quantize_endpoint(c: __m256i) -> (__m256i, __m256i) {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let one8 = _mm256_set1_epi8(1);
        let odd = _mm256_and_si256(c, one8);
        let ones = _mm256_madd_epi16(_mm256_maddubs_epi16(odd, one8), _mm256_set1_epi16(1));
        let majority = _mm256_cmpgt_epi32(ones, _mm256_set1_epi32(1));
        // Sign-extended, so 255 is -1.
        let alpha = _mm256_srai_epi32::<24>(c);
        let is_opaque = _mm256_cmpeq_epi32(alpha, _mm256_set1_epi32(-1));
        let is_transparent = _mm256_cmpeq_epi32(alpha, _mm256_setzero_si256());
        let p_mask = _mm256_andnot_si256(is_transparent, _mm256_or_si256(majority, is_opaque));
        // `(c - p + 1) >> 1` clamped to `0..=127`. The saturating subtraction only
        // differs from the signed one at `c == 0, p == 1`, where both yield 0.
        let shifted = _mm256_subs_epu8(c, _mm256_and_si256(p_mask, one8));
        let q = _mm256_min_epu8(
            _mm256_avg_epu8(shifted, _mm256_setzero_si256()),
            _mm256_set1_epi8(127),
        );
        (q, p_mask)
    }
}

/// `(q << 1) | p` for each channel byte.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dequantize_endpoint(q: __m256i, p_mask: __m256i) -> __m256i {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        _mm256_or_si256(
            _mm256_add_epi8(q, q),
            _mm256_and_si256(p_mask, _mm256_set1_epi8(1)),
        )
    }
}

/// Index of every texel along the batch's axis, clamped to `0..=15`.
///
/// Returns texels `0..8` and `8..16` as one `u32` per block, four bits per
/// texel, first texel lowest.
///
/// `CONST_ALPHA` promises that alpha is constant within each block, which makes
/// the alpha term a per-block constant.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn quantize_indices<const CONST_ALPHA: bool>(batch: &Batch) -> [__m256i; 2] {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let const_alpha = alpha_term(batch.px[0], batch.axis[3]);
        let mut rows = [_mm256_setzero_ps(); 4];
        for (out, texels) in rows.iter_mut().zip(batch.px.chunks_exact(4)) {
            let mut idx = [_mm256_setzero_si256(); 4];
            for (out, &p) in idx.iter_mut().zip(texels) {
                let alpha = if CONST_ALPHA {
                    const_alpha
                } else {
                    alpha_term(p, batch.axis[3])
                };
                *out = quantize_texel(p, &batch.axis, alpha, batch.bias);
            }
            // Saturating packs clamp at 0. Per 128-bit lane, dword `n` of `bytes`
            // holds texel `n` of this row for four blocks.
            let bytes = _mm256_packus_epi16(
                _mm256_packs_epi32(idx[0], idx[1]),
                _mm256_packs_epi32(idx[2], idx[3]),
            );
            let bytes = _mm256_min_epu8(bytes, _mm256_set1_epi8(15));
            // Dwords 0 and 2 become `t0 | t1 << 4` and `t2 | t3 << 4`.
            let merged = _mm256_or_si256(bytes, _mm256_srli_epi64::<28>(bytes));
            *out = _mm256_castsi256_ps(merged);
        }
        let gather = transpose_4x4_bytes();
        let rows01 = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(rows[0], rows[1]));
        let rows23 = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(rows[2], rows[3]));
        [
            _mm256_shuffle_epi8(rows01, gather),
            _mm256_shuffle_epi8(rows23, gather),
        ]
    }
}

/// `alpha * axis_a` for one texel of each block.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn alpha_term(p: __m256i, axis_a: __m256) -> __m256 {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe { _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(p)), axis_a) }
}

/// Truncated, unclamped index of one texel of each block.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn quantize_texel(
    p: __m256i,
    axis: &[__m256; 4],
    alpha_term: __m256,
    bias: __m256,
) -> __m256i {
    const Z: i8 = -1;
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        let green = _mm256_setr_epi8(
            1, Z, Z, Z, 5, Z, Z, Z, 9, Z, Z, Z, 13, Z, Z, Z, //
            1, Z, Z, Z, 5, Z, Z, Z, 9, Z, Z, Z, 13, Z, Z, Z,
        );
        let blue = _mm256_setr_epi8(
            2, Z, Z, Z, 6, Z, Z, Z, 10, Z, Z, Z, 14, Z, Z, Z, //
            2, Z, Z, Z, 6, Z, Z, Z, 10, Z, Z, Z, 14, Z, Z, Z,
        );
        let r = _mm256_cvtepi32_ps(_mm256_and_si256(p, _mm256_set1_epi32(0xFF)));
        let g = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(p, green));
        let b = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(p, blue));
        let t = _mm256_add_ps(_mm256_mul_ps(r, axis[0]), _mm256_mul_ps(g, axis[1]));
        let t = _mm256_add_ps(t, _mm256_mul_ps(b, axis[2]));
        _mm256_cvttps_epi32(_mm256_add_ps(_mm256_add_ps(t, alpha_term), bias))
    }
}

/// Assemble the Mode 6 blocks of a batch (bit layout: see `pack_mode6_direct`
/// in [`super::bc7`]) and copy the first `out_blocks` of them to `dst`.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_blocks(
    batch: &Batch,
    dst: &mut [u8],
    q: [__m256i; 2],
    p: [__m256i; 2],
    idx: [__m256i; 2],
) {
    let out = &mut dst[batch.out_off..batch.out_off + batch.out_blocks * 16];
    // SAFETY: AVX2 is guaranteed by the caller. The direct stores run only when
    // `out` is `BATCH_OUT_BYTES` long, and `tail` always is.
    unsafe {
        let zero = _mm256_setzero_si256();
        let low_lo = pack_low_word(
            _mm256_unpacklo_epi8(q[0], q[1]),
            _mm256_unpacklo_epi32(zero, p[0]),
        );
        let low_hi = pack_low_word(
            _mm256_unpackhi_epi8(q[0], q[1]),
            _mm256_unpackhi_epi32(zero, p[0]),
        );
        let high_lo = pack_high_word(idx[0], _mm256_unpacklo_epi32(p[1], zero));
        let high_hi = pack_high_word(idx[1], _mm256_unpackhi_epi32(p[1], zero));

        let mut tail = [0u8; BATCH_OUT_BYTES];
        let is_full = out.len() == BATCH_OUT_BYTES;
        let ptr = if is_full {
            out.as_mut_ptr()
        } else {
            tail.as_mut_ptr()
        }
        .cast::<__m256i>();
        _mm256_storeu_si256(ptr, _mm256_unpacklo_epi64(low_lo, high_lo));
        _mm256_storeu_si256(ptr.add(1), _mm256_unpackhi_epi64(low_lo, high_lo));
        _mm256_storeu_si256(ptr.add(2), _mm256_unpacklo_epi64(low_hi, high_hi));
        _mm256_storeu_si256(ptr.add(3), _mm256_unpackhi_epi64(low_hi, high_hi));
        if !is_full {
            out.copy_from_slice(&tail[..out.len()]);
        }
    }
}

/// Mode bits, eight 7-bit endpoint fields (`q` holds them as bytes) and `p0`
/// (taken from bit 63 of `p0_mask`).
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_low_word(q: __m256i, p0_mask: __m256i) -> __m256i {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        // Bytes -> 14-bit pairs -> 28-bit quads. 128 only fits the unsigned operand
        // of `maddubs`, so the 7-bit fields go in the signed one.
        let pairs = _mm256_maddubs_epi16(_mm256_set1_epi16(0x8001_u16 as i16), q);
        let quads = _mm256_madd_epi16(pairs, _mm256_set1_epi32(0x4000_0001));
        let lo28 = _mm256_and_si256(quads, _mm256_set1_epi64x(0x0FFF_FFFF));
        let hi28 = _mm256_and_si256(
            _mm256_srli_epi64::<4>(quads),
            _mm256_set1_epi64x(0x0FFF_FFFF << 28),
        );
        let fields = _mm256_slli_epi64::<7>(_mm256_or_si256(lo28, hi28));
        let mode_and_p0 = _mm256_or_si256(
            _mm256_set1_epi64x(0x40),
            _mm256_and_si256(p0_mask, _mm256_set1_epi64x(i64::MIN)),
        );
        _mm256_or_si256(fields, mode_and_p0)
    }
}

/// `p1` (bit 0 of `p1_mask`), the 3-bit fix-up index and fifteen 4-bit indices.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_high_word(idx: __m256i, p1_mask: __m256i) -> __m256i {
    // SAFETY: AVX2 is guaranteed by the caller.
    unsafe {
        // Adding the low index to itself shifts it left by one inside its nibble.
        let fixup = _mm256_and_si256(idx, _mm256_set1_epi64x(7));
        let p1 = _mm256_and_si256(p1_mask, _mm256_set1_epi64x(1));
        _mm256_or_si256(_mm256_add_epi64(idx, fixup), p1)
    }
}

#[cfg(test)]
mod tests {
    use super::HALF_BELOW;

    /// `trunc(x + HALF_BELOW) == x.round()` around every integer and tie in the
    /// range endpoints can take before clamping.
    #[test]
    fn half_below_rounds_like_f32_round() {
        assert_eq!(HALF_BELOW.to_bits() + 1, 0.5f32.to_bits());
        for half_steps in 0..=2048u32 {
            let bits = (half_steps as f32 * 0.5).to_bits();
            for bits in bits.saturating_sub(4)..=bits + 4 {
                let x = f32::from_bits(bits);
                assert_eq!((x + HALF_BELOW) as i32, x.round() as i32, "{x}");
            }
        }
    }
}
