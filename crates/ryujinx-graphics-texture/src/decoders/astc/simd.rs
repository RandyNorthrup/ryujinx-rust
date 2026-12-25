// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! x86_64 AVX2 inner loops for ASTC weight infill and texel interpolation.
//!
//! All functions in this module are strictly bit-identical to the scalar
//! integer decoder across all 14 standard ASTC 2D footprints (4x4..12x12),
//! 1-4 partitions, and single-plane / dual-plane blocks.

use core::arch::x86_64::{
    __m128i, __m256i, _mm_blendv_epi8, _mm_loadu_si128, _mm_shuffle_epi8, _mm_slli_epi16,
    _mm256_add_epi16, _mm256_cvtepu8_epi16, _mm256_loadu_si256, _mm256_mullo_epi16,
    _mm256_or_si256, _mm256_permute2x128_si256, _mm256_set1_epi16, _mm256_slli_epi16,
    _mm256_srli_epi16, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_unpackhi_epi16,
    _mm256_unpacklo_epi16,
};

/// Exact 16-lane interpolation for one colour channel in `i16`:
/// `s = c0_x64 + dc * w` (in `0..=16320`)
/// `out = (s + 32 - (s >> 13)) >> 6` (in `0..=255`).
///
/// Bit-identical to `(REPLICATE_8_16[c0] * (64 - w) + REPLICATE_8_16[c1] * w + 32) / 64`
/// followed by the reference `f64` `[0..=65535] -> [0..=255]` conversion for all
/// `4,259,840` possible `(c0, c1, w)` combinations.
macro_rules! interp_channel_16 {
    ($c0_x64:expr, $dc:expr, $w:expr, $c32:expr) => {{
        let s = _mm256_add_epi16($c0_x64, _mm256_mullo_epi16($dc, $w));
        let adj = _mm256_srli_epi16::<13>(s);
        let s32 = _mm256_add_epi16(s, $c32);
        _mm256_srli_epi16::<6>(_mm256_sub_epi16(s32, adj))
    }};
}

/// Pack four 16-lane `u16` channels (`0..=255`) into 16 little-endian RGBA8
/// `u32` pixels (`R | G<<8 | B<<16 | A<<24`) and store to `out_ptr + offset`.
macro_rules! pack_store_rgba16 {
    ($out_ptr:expr, $offset:expr, $r:expr, $g:expr, $b:expr, $a:expr) => {{
        let rg = _mm256_or_si256($r, _mm256_slli_epi16::<8>($g));
        let ba = _mm256_or_si256($b, _mm256_slli_epi16::<8>($a));
        let lo = _mm256_unpacklo_epi16(rg, ba);
        let hi = _mm256_unpackhi_epi16(rg, ba);
        let px0_7 = _mm256_permute2x128_si256::<0x20>(lo, hi);
        let px8_15 = _mm256_permute2x128_si256::<0x31>(lo, hi);
        _mm256_storeu_si256($out_ptr.add($offset).cast::<__m256i>(), px0_7);
        _mm256_storeu_si256($out_ptr.add($offset + 8).cast::<__m256i>(), px8_15);
    }};
}

/// Bilinear weight infill for 16 texels at a time using `pshufb` table gathers
/// when the weight grid has `wxh <= 64` entries.
///
/// # Safety
///
/// * Caller must verify AVX2 support (`is_x86_feature_detected!("avx2")`).
/// * `stride` must be a non-zero multiple of 16 with `stride <= 144`.
/// * `table_data.len()` must equal `8 * stride`.
/// * `wxh` must be `<= 64`, and all index bytes in `table_data[..4 * stride]`
///   must be `< wxh`.
#[target_feature(enable = "avx2")]
pub unsafe fn infill_weights_avx2(
    dst: &mut [i16; 144],
    src: &[u8; 144],
    table_data: &[u8],
    stride: usize,
    wxh: usize,
) {
    debug_assert!(stride > 0 && stride <= 144 && (stride & 15) == 0);
    debug_assert_eq!(table_data.len(), 8 * stride);
    debug_assert!(wxh <= 64);

    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let tbl_ptr = table_data.as_ptr();

    // SAFETY: Caller guarantees AVX2, `stride <= 144` (multiple of 16),
    // `table_data.len() == 8 * stride`, and `src.len() == 144 >= 64`.
    unsafe {
        let idx0_ptr = tbl_ptr;
        let idx1_ptr = tbl_ptr.add(stride);
        let idx2_ptr = tbl_ptr.add(2 * stride);
        let idx3_ptr = tbl_ptr.add(3 * stride);
        let w0_ptr = tbl_ptr.add(4 * stride);
        let w1_ptr = tbl_ptr.add(5 * stride);
        let w2_ptr = tbl_ptr.add(6 * stride);
        let w3_ptr = tbl_ptr.add(7 * stride);
        let c8 = _mm256_set1_epi16(8);

        if wxh <= 16 {
            let lut0 = _mm_loadu_si128(src_ptr.cast::<__m128i>());
            let mut off = 0usize;
            while off < stride {
                let i0 = _mm_loadu_si128(idx0_ptr.add(off).cast::<__m128i>());
                let i1 = _mm_loadu_si128(idx1_ptr.add(off).cast::<__m128i>());
                let i2 = _mm_loadu_si128(idx2_ptr.add(off).cast::<__m128i>());
                let i3 = _mm_loadu_si128(idx3_ptr.add(off).cast::<__m128i>());

                let u0 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(lut0, i0));
                let u1 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(lut0, i1));
                let u2 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(lut0, i2));
                let u3 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(lut0, i3));

                let wt0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w0_ptr.add(off).cast::<__m128i>()));
                let wt1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w1_ptr.add(off).cast::<__m128i>()));
                let wt2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w2_ptr.add(off).cast::<__m128i>()));
                let wt3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w3_ptr.add(off).cast::<__m128i>()));

                let sum0 = _mm256_add_epi16(c8, _mm256_mullo_epi16(u0, wt0));
                let sum1 =
                    _mm256_add_epi16(_mm256_mullo_epi16(u1, wt1), _mm256_mullo_epi16(u2, wt2));
                let sum =
                    _mm256_add_epi16(_mm256_add_epi16(sum0, sum1), _mm256_mullo_epi16(u3, wt3));
                _mm256_storeu_si256(
                    dst_ptr.add(off).cast::<__m256i>(),
                    _mm256_srli_epi16::<4>(sum),
                );
                off += 16;
            }
        } else if wxh <= 32 {
            let lut0 = _mm_loadu_si128(src_ptr.cast::<__m128i>());
            let lut1 = _mm_loadu_si128(src_ptr.add(16).cast::<__m128i>());
            let mut off = 0usize;
            while off < stride {
                let i0 = _mm_loadu_si128(idx0_ptr.add(off).cast::<__m128i>());
                let i1 = _mm_loadu_si128(idx1_ptr.add(off).cast::<__m128i>());
                let i2 = _mm_loadu_si128(idx2_ptr.add(off).cast::<__m128i>());
                let i3 = _mm_loadu_si128(idx3_ptr.add(off).cast::<__m128i>());

                let u0 = _mm256_cvtepu8_epi16(_mm_blendv_epi8(
                    _mm_shuffle_epi8(lut0, i0),
                    _mm_shuffle_epi8(lut1, i0),
                    _mm_slli_epi16::<3>(i0),
                ));
                let u1 = _mm256_cvtepu8_epi16(_mm_blendv_epi8(
                    _mm_shuffle_epi8(lut0, i1),
                    _mm_shuffle_epi8(lut1, i1),
                    _mm_slli_epi16::<3>(i1),
                ));
                let u2 = _mm256_cvtepu8_epi16(_mm_blendv_epi8(
                    _mm_shuffle_epi8(lut0, i2),
                    _mm_shuffle_epi8(lut1, i2),
                    _mm_slli_epi16::<3>(i2),
                ));
                let u3 = _mm256_cvtepu8_epi16(_mm_blendv_epi8(
                    _mm_shuffle_epi8(lut0, i3),
                    _mm_shuffle_epi8(lut1, i3),
                    _mm_slli_epi16::<3>(i3),
                ));

                let wt0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w0_ptr.add(off).cast::<__m128i>()));
                let wt1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w1_ptr.add(off).cast::<__m128i>()));
                let wt2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w2_ptr.add(off).cast::<__m128i>()));
                let wt3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w3_ptr.add(off).cast::<__m128i>()));

                let sum0 = _mm256_add_epi16(c8, _mm256_mullo_epi16(u0, wt0));
                let sum1 =
                    _mm256_add_epi16(_mm256_mullo_epi16(u1, wt1), _mm256_mullo_epi16(u2, wt2));
                let sum =
                    _mm256_add_epi16(_mm256_add_epi16(sum0, sum1), _mm256_mullo_epi16(u3, wt3));
                _mm256_storeu_si256(
                    dst_ptr.add(off).cast::<__m256i>(),
                    _mm256_srli_epi16::<4>(sum),
                );
                off += 16;
            }
        } else {
            let lut0 = _mm_loadu_si128(src_ptr.cast::<__m128i>());
            let lut1 = _mm_loadu_si128(src_ptr.add(16).cast::<__m128i>());
            let lut2 = _mm_loadu_si128(src_ptr.add(32).cast::<__m128i>());
            let lut3 = _mm_loadu_si128(src_ptr.add(48).cast::<__m128i>());
            macro_rules! gather64 {
                ($idx:expr) => {{
                    let m4 = _mm_slli_epi16::<3>($idx);
                    let m5 = _mm_slli_epi16::<2>($idx);
                    let v01 = _mm_blendv_epi8(
                        _mm_shuffle_epi8(lut0, $idx),
                        _mm_shuffle_epi8(lut1, $idx),
                        m4,
                    );
                    let v23 = _mm_blendv_epi8(
                        _mm_shuffle_epi8(lut2, $idx),
                        _mm_shuffle_epi8(lut3, $idx),
                        m4,
                    );
                    _mm_blendv_epi8(v01, v23, m5)
                }};
            }
            let mut off = 0usize;
            while off < stride {
                let i0 = _mm_loadu_si128(idx0_ptr.add(off).cast::<__m128i>());
                let i1 = _mm_loadu_si128(idx1_ptr.add(off).cast::<__m128i>());
                let i2 = _mm_loadu_si128(idx2_ptr.add(off).cast::<__m128i>());
                let i3 = _mm_loadu_si128(idx3_ptr.add(off).cast::<__m128i>());

                let u0 = _mm256_cvtepu8_epi16(gather64!(i0));
                let u1 = _mm256_cvtepu8_epi16(gather64!(i1));
                let u2 = _mm256_cvtepu8_epi16(gather64!(i2));
                let u3 = _mm256_cvtepu8_epi16(gather64!(i3));

                let wt0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w0_ptr.add(off).cast::<__m128i>()));
                let wt1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w1_ptr.add(off).cast::<__m128i>()));
                let wt2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w2_ptr.add(off).cast::<__m128i>()));
                let wt3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(w3_ptr.add(off).cast::<__m128i>()));

                let sum0 = _mm256_add_epi16(c8, _mm256_mullo_epi16(u0, wt0));
                let sum1 =
                    _mm256_add_epi16(_mm256_mullo_epi16(u1, wt1), _mm256_mullo_epi16(u2, wt2));
                let sum =
                    _mm256_add_epi16(_mm256_add_epi16(sum0, sum1), _mm256_mullo_epi16(u3, wt3));
                _mm256_storeu_si256(
                    dst_ptr.add(off).cast::<__m256i>(),
                    _mm256_srli_epi16::<4>(sum),
                );
                off += 16;
            }
        }
    }
}

/// 1-partition single-plane AVX2 texel interpolation (16 RGBA8 pixels per step).
///
/// # Safety
///
/// * Caller must verify AVX2 support (`is_x86_feature_detected!("avx2")`).
/// * `texel_count` must be in `16..=144`.
/// * Every component of `ep0` and `ep1` (`[A, R, G, B]`) must be in `0..=255`.
/// * Every weight in `weights0[..texel_count]` must be in `0..=64`.
#[target_feature(enable = "avx2")]
pub unsafe fn interpolate_1part_single_avx2(
    output_buffer: &mut [u32; 144],
    weights0: &[i16; 144],
    ep0: [i16; 4],
    ep1: [i16; 4],
    texel_count: usize,
) {
    debug_assert!((16..=144).contains(&texel_count));

    let out_ptr = output_buffer.as_mut_ptr();
    let w0_ptr = weights0.as_ptr();

    // SAFETY: Caller guarantees AVX2 and `16 <= texel_count <= 144`, so every
    // `idx` in the loop satisfies `idx + 16 <= texel_count <= 144`.
    unsafe {
        let a0_x64 = _mm256_set1_epi16(ep0[0] << 6);
        let r0_x64 = _mm256_set1_epi16(ep0[1] << 6);
        let g0_x64 = _mm256_set1_epi16(ep0[2] << 6);
        let b0_x64 = _mm256_set1_epi16(ep0[3] << 6);

        let da = _mm256_set1_epi16(ep1[0] - ep0[0]);
        let dr = _mm256_set1_epi16(ep1[1] - ep0[1]);
        let dg = _mm256_set1_epi16(ep1[2] - ep0[2]);
        let db = _mm256_set1_epi16(ep1[3] - ep0[3]);
        let c32 = _mm256_set1_epi16(32);

        let mut idx = 0usize;
        loop {
            let w = _mm256_loadu_si256(w0_ptr.add(idx).cast::<__m256i>());
            let r = interp_channel_16!(r0_x64, dr, w, c32);
            let g = interp_channel_16!(g0_x64, dg, w, c32);
            let b = interp_channel_16!(b0_x64, db, w, c32);
            let a = interp_channel_16!(a0_x64, da, w, c32);
            pack_store_rgba16!(out_ptr, idx, r, g, b, a);

            idx += 16;
            if idx >= texel_count {
                break;
            }
            if idx + 16 > texel_count {
                idx = texel_count - 16;
            }
        }
    }
}

/// 1-partition dual-plane AVX2 texel interpolation (16 RGBA8 pixels per step).
///
/// # Safety
///
/// * Caller must verify AVX2 support (`is_x86_feature_detected!("avx2")`).
/// * `texel_count` must be in `16..=144`.
/// * `dual_plane_channel` must be in `0..4` (`0=A, 1=R, 2=G, 3=B`).
/// * Every component of `ep0` and `ep1` must be in `0..=255`.
/// * Every weight in `weights0[..texel_count]` and `weights1[..texel_count]`
///   must be in `0..=64`.
#[target_feature(enable = "avx2")]
pub unsafe fn interpolate_1part_dual_avx2(
    output_buffer: &mut [u32; 144],
    weights0: &[i16; 144],
    weights1: &[i16; 144],
    ep0: [i16; 4],
    ep1: [i16; 4],
    dual_plane_channel: usize,
    texel_count: usize,
) {
    debug_assert!((16..=144).contains(&texel_count));
    debug_assert!(dual_plane_channel < 4);

    let out_ptr = output_buffer.as_mut_ptr();
    let w0_ptr = weights0.as_ptr();
    let w1_ptr = weights1.as_ptr();

    // SAFETY: Caller guarantees AVX2 and `16 <= texel_count <= 144`, so every
    // `idx` satisfies `idx + 16 <= texel_count <= 144`.
    unsafe {
        let a0_x64 = _mm256_set1_epi16(ep0[0] << 6);
        let r0_x64 = _mm256_set1_epi16(ep0[1] << 6);
        let g0_x64 = _mm256_set1_epi16(ep0[2] << 6);
        let b0_x64 = _mm256_set1_epi16(ep0[3] << 6);

        let da = _mm256_set1_epi16(ep1[0] - ep0[0]);
        let dr = _mm256_set1_epi16(ep1[1] - ep0[1]);
        let dg = _mm256_set1_epi16(ep1[2] - ep0[2]);
        let db = _mm256_set1_epi16(ep1[3] - ep0[3]);
        let c32 = _mm256_set1_epi16(32);

        let mut idx = 0usize;
        loop {
            let w0 = _mm256_loadu_si256(w0_ptr.add(idx).cast::<__m256i>());
            let w1 = _mm256_loadu_si256(w1_ptr.add(idx).cast::<__m256i>());
            let wa = if dual_plane_channel == 0 { w1 } else { w0 };
            let wr = if dual_plane_channel == 1 { w1 } else { w0 };
            let wg = if dual_plane_channel == 2 { w1 } else { w0 };
            let wb = if dual_plane_channel == 3 { w1 } else { w0 };

            let r = interp_channel_16!(r0_x64, dr, wr, c32);
            let g = interp_channel_16!(g0_x64, dg, wg, c32);
            let b = interp_channel_16!(b0_x64, db, wb, c32);
            let a = interp_channel_16!(a0_x64, da, wa, c32);
            pack_store_rgba16!(out_ptr, idx, r, g, b, a);

            idx += 16;
            if idx >= texel_count {
                break;
            }
            if idx + 16 > texel_count {
                idx = texel_count - 16;
            }
        }
    }
}

/// Multi-partition (2..=4 partitions, single-plane or dual-plane) AVX2 texel
/// interpolation using `pshufb` endpoint table lookups (16 RGBA8 pixels per step).
///
/// # Safety
///
/// * Caller must verify AVX2 support (`is_x86_feature_detected!("avx2")`).
/// * `texel_count` must be in `16..=144`.
/// * `partitions.len()` must be `>= texel_count`, with every byte in `0..=3`.
/// * Every endpoint component in `end_points` must be in `0..=255`.
/// * Every weight in `weights0[..texel_count]` (and `weights1[..texel_count]`
///   when `dual_plane_channel < 4`) must be in `0..=64`.
#[target_feature(enable = "avx2")]
pub unsafe fn interpolate_multipart_avx2(
    output_buffer: &mut [u32; 144],
    weights0: &[i16; 144],
    weights1: &[i16; 144],
    partitions: &[u8],
    end_points: &[[[i16; 4]; 2]; 4],
    dual_plane_channel: usize,
    texel_count: usize,
) {
    debug_assert!((16..=144).contains(&texel_count));
    debug_assert!(partitions.len() >= texel_count);

    let make_lut = |side: usize, ch: usize| -> [u8; 16] {
        [
            end_points[0][side][ch] as u8,
            end_points[1][side][ch] as u8,
            end_points[2][side][ch] as u8,
            end_points[3][side][ch] as u8,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
    };

    let a0_arr = make_lut(0, 0);
    let r0_arr = make_lut(0, 1);
    let g0_arr = make_lut(0, 2);
    let b0_arr = make_lut(0, 3);
    let a1_arr = make_lut(1, 0);
    let r1_arr = make_lut(1, 1);
    let g1_arr = make_lut(1, 2);
    let b1_arr = make_lut(1, 3);

    let out_ptr = output_buffer.as_mut_ptr();
    let w0_ptr = weights0.as_ptr();
    let w1_ptr = weights1.as_ptr();
    let part_ptr = partitions.as_ptr();
    let dual_plane = dual_plane_channel < 4;

    // SAFETY: Caller guarantees AVX2, `16 <= texel_count <= 144`, and
    // `partitions.len() >= texel_count`, so every `idx` satisfies
    // `idx + 16 <= texel_count <= 144`.
    unsafe {
        let a0_lut = _mm_loadu_si128(a0_arr.as_ptr().cast::<__m128i>());
        let r0_lut = _mm_loadu_si128(r0_arr.as_ptr().cast::<__m128i>());
        let g0_lut = _mm_loadu_si128(g0_arr.as_ptr().cast::<__m128i>());
        let b0_lut = _mm_loadu_si128(b0_arr.as_ptr().cast::<__m128i>());
        let a1_lut = _mm_loadu_si128(a1_arr.as_ptr().cast::<__m128i>());
        let r1_lut = _mm_loadu_si128(r1_arr.as_ptr().cast::<__m128i>());
        let g1_lut = _mm_loadu_si128(g1_arr.as_ptr().cast::<__m128i>());
        let b1_lut = _mm_loadu_si128(b1_arr.as_ptr().cast::<__m128i>());
        let c32 = _mm256_set1_epi16(32);

        macro_rules! interp_mp_channel {
            ($lut0:expr, $lut1:expr, $p:expr, $w:expr) => {{
                let c0 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8($lut0, $p));
                let c1 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8($lut1, $p));
                let dc = _mm256_sub_epi16(c1, c0);
                let c0_x64 = _mm256_slli_epi16::<6>(c0);
                interp_channel_16!(c0_x64, dc, $w, c32)
            }};
        }

        let mut idx = 0usize;
        loop {
            let p = _mm_loadu_si128(part_ptr.add(idx).cast::<__m128i>());
            let w0 = _mm256_loadu_si256(w0_ptr.add(idx).cast::<__m256i>());
            let (wa, wr, wg, wb) = if dual_plane {
                let w1 = _mm256_loadu_si256(w1_ptr.add(idx).cast::<__m256i>());
                (
                    if dual_plane_channel == 0 { w1 } else { w0 },
                    if dual_plane_channel == 1 { w1 } else { w0 },
                    if dual_plane_channel == 2 { w1 } else { w0 },
                    if dual_plane_channel == 3 { w1 } else { w0 },
                )
            } else {
                (w0, w0, w0, w0)
            };

            let r = interp_mp_channel!(r0_lut, r1_lut, p, wr);
            let g = interp_mp_channel!(g0_lut, g1_lut, p, wg);
            let b = interp_mp_channel!(b0_lut, b1_lut, p, wb);
            let a = interp_mp_channel!(a0_lut, a1_lut, p, wa);
            pack_store_rgba16!(out_ptr, idx, r, g, b, a);

            idx += 16;
            if idx >= texel_count {
                break;
            }
            if idx + 16 > texel_count {
                idx = texel_count - 16;
            }
        }
    }
}
