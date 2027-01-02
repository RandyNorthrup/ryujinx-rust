// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bit-exact `extern "C"` helper routines invoked by Cranelift intrinsic lowering.
//!
//! All 128-bit vector arguments and outputs are passed via raw byte pointers to
//! stack slots (`*const u8` / `*mut u8`, 16 bytes, little-endian) so the calling
//! convention is identical on Linux x86-64, Windows x64, and `AArch64` hosts with
//! zero SIMD struct-passing ABI divergence.

#![allow(unsafe_code, clippy::cast_possible_truncation)]

use crate::instructions::{crypto_helper, soft_fallback};
use crate::state::V128;

/// Read a 16-byte little-endian `V128` from `ptr`.
///
/// # Safety
///
/// `ptr` must point to 16 readable bytes.
#[inline]
const unsafe fn read_v128(ptr: *const u8) -> V128 {
    // SAFETY: Caller guarantees `ptr` points to 16 readable bytes.
    let bytes = unsafe { core::ptr::read_unaligned(ptr.cast::<[u8; 16]>()) };
    let lo = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let hi = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    V128::from_u64(lo, hi)
}

/// Write a 16-byte little-endian `V128` to `ptr`.
///
/// # Safety
///
/// `ptr` must point to 16 writable bytes.
#[inline]
unsafe fn write_v128(ptr: *mut u8, v: V128) {
    let lo = v.extract_u64(0).to_le_bytes();
    let hi = v.extract_u64(1).to_le_bytes();
    let bytes = [
        lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3], hi[4],
        hi[5], hi[6], hi[7],
    ];
    // SAFETY: Caller guarantees `ptr` points to 16 writable bytes.
    unsafe { core::ptr::write_unaligned(ptr.cast::<[u8; 16]>(), bytes) };
}

// =========================================================================
// AES-NI helpers (hardware-accelerated on x86_64 CPUs with AES-NI)
// =========================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hw_aesenc(out: *mut u8, state: *const u8, key: *const u8) {
    use core::arch::x86_64::{_mm_aesenc_si128, _mm_loadu_si128, _mm_storeu_si128};
    // SAFETY: Caller guarantees valid 16-byte buffers; `aes` feature verified.
    unsafe {
        let s = _mm_loadu_si128(state.cast());
        let k = _mm_loadu_si128(key.cast());
        _mm_storeu_si128(out.cast(), _mm_aesenc_si128(s, k));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hw_aesenclast(out: *mut u8, state: *const u8, key: *const u8) {
    use core::arch::x86_64::{_mm_aesenclast_si128, _mm_loadu_si128, _mm_storeu_si128};
    // SAFETY: Caller guarantees valid 16-byte buffers; `aes` feature verified.
    unsafe {
        let s = _mm_loadu_si128(state.cast());
        let k = _mm_loadu_si128(key.cast());
        _mm_storeu_si128(out.cast(), _mm_aesenclast_si128(s, k));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hw_aesdec(out: *mut u8, state: *const u8, key: *const u8) {
    use core::arch::x86_64::{_mm_aesdec_si128, _mm_loadu_si128, _mm_storeu_si128};
    // SAFETY: Caller guarantees valid 16-byte buffers; `aes` feature verified.
    unsafe {
        let s = _mm_loadu_si128(state.cast());
        let k = _mm_loadu_si128(key.cast());
        _mm_storeu_si128(out.cast(), _mm_aesdec_si128(s, k));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hw_aesdeclast(out: *mut u8, state: *const u8, key: *const u8) {
    use core::arch::x86_64::{_mm_aesdeclast_si128, _mm_loadu_si128, _mm_storeu_si128};
    // SAFETY: Caller guarantees valid 16-byte buffers; `aes` feature verified.
    unsafe {
        let s = _mm_loadu_si128(state.cast());
        let k = _mm_loadu_si128(key.cast());
        _mm_storeu_si128(out.cast(), _mm_aesdeclast_si128(s, k));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hw_aesimc(out: *mut u8, state: *const u8) {
    use core::arch::x86_64::{_mm_aesimc_si128, _mm_loadu_si128, _mm_storeu_si128};
    // SAFETY: Caller guarantees valid 16-byte buffers; `aes` feature verified.
    unsafe {
        let s = _mm_loadu_si128(state.cast());
        _mm_storeu_si128(out.cast(), _mm_aesimc_si128(s));
    }
}

/// Intel `AESENC(state, round_key)`: `MixColumns(SubBytes(ShiftRows(state))) ^ key`.
///
/// # Safety
///
/// `out`, `state`, and `key` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_aesenc(out: *mut u8, state: *const u8, key: *const u8) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("aes") {
        // SAFETY: AES-NI verified by CPUID; caller guarantees valid 16-byte buffers.
        unsafe { hw_aesenc(out, state, key) };
        return;
    }
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let s = unsafe { read_v128(state) };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let k = unsafe { read_v128(key) };
    let res = crypto_helper::aes_mix_columns(crypto_helper::aes_sub_bytes(
        crypto_helper::aes_shift_rows(s),
    )) ^ k;
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

/// Intel `AESENCLAST(state, round_key)`: `SubBytes(ShiftRows(state)) ^ key`.
///
/// # Safety
///
/// `out`, `state`, and `key` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_aesenclast(out: *mut u8, state: *const u8, key: *const u8) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("aes") {
        // SAFETY: AES-NI verified by CPUID; caller guarantees valid 16-byte buffers.
        unsafe { hw_aesenclast(out, state, key) };
        return;
    }
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let s = unsafe { read_v128(state) };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let k = unsafe { read_v128(key) };
    let res = crypto_helper::aes_sub_bytes(crypto_helper::aes_shift_rows(s)) ^ k;
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

/// Intel `AESDEC(state, round_key)`: `InvMixColumns(InvSubBytes(InvShiftRows(state))) ^ key`.
///
/// # Safety
///
/// `out`, `state`, and `key` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_aesdec(out: *mut u8, state: *const u8, key: *const u8) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("aes") {
        // SAFETY: AES-NI verified by CPUID; caller guarantees valid 16-byte buffers.
        unsafe { hw_aesdec(out, state, key) };
        return;
    }
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let s = unsafe { read_v128(state) };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let k = unsafe { read_v128(key) };
    let res = crypto_helper::aes_inv_mix_columns(crypto_helper::aes_inv_sub_bytes(
        crypto_helper::aes_inv_shift_rows(s),
    )) ^ k;
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

/// Intel `AESDECLAST(state, round_key)`: `InvSubBytes(InvShiftRows(state)) ^ key`.
///
/// # Safety
///
/// `out`, `state`, and `key` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_aesdeclast(out: *mut u8, state: *const u8, key: *const u8) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("aes") {
        // SAFETY: AES-NI verified by CPUID; caller guarantees valid 16-byte buffers.
        unsafe { hw_aesdeclast(out, state, key) };
        return;
    }
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let s = unsafe { read_v128(state) };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let k = unsafe { read_v128(key) };
    let res = crypto_helper::aes_inv_sub_bytes(crypto_helper::aes_inv_shift_rows(s)) ^ k;
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

/// Intel `AESIMC(state)`: `InvMixColumns(state)`.
///
/// # Safety
///
/// `out` and `state` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_aesimc(out: *mut u8, state: *const u8) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("aes") {
        // SAFETY: AES-NI verified by CPUID; caller guarantees valid 16-byte buffers.
        unsafe { hw_aesimc(out, state) };
        return;
    }
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let s = unsafe { read_v128(state) };
    let res = crypto_helper::aes_inv_mix_columns(s);
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

// =========================================================================
// SHA-256 helpers (exact Intel SHA-NI semantics)
// =========================================================================

#[inline]
const fn sha256_sigma1_sched(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

#[inline]
const fn sha256_big_sigma0(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}

#[inline]
const fn sha256_big_sigma1(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}

#[inline]
const fn sha256_ch(e: u32, f: u32, g: u32) -> u32 {
    (e & f) ^ (!e & g)
}

#[inline]
const fn sha256_maj(a: u32, b: u32, c: u32) -> u32 {
    (a & b) ^ (a & c) ^ (b & c)
}

/// Intel `SHA256MSG1(dst, src)`.
///
/// # Safety
///
/// `out`, `dst`, and `src` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_sha256_msg1(out: *mut u8, dst: *const u8, src: *const u8) {
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let d = unsafe { read_v128(dst) };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let s = unsafe { read_v128(src) };
    let res = soft_fallback::sha256_schedule_part1(d, s);
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

/// Intel `SHA256MSG2(dst, src)`.
///
/// # Safety
///
/// `out`, `dst`, and `src` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_sha256_msg2(out: *mut u8, dst: *const u8, src: *const u8) {
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let d = unsafe { read_v128(dst) };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let s = unsafe { read_v128(src) };
    let w16 = d
        .extract_u32(0)
        .wrapping_add(sha256_sigma1_sched(s.extract_u32(2)));
    let w17 = d
        .extract_u32(1)
        .wrapping_add(sha256_sigma1_sched(s.extract_u32(3)));
    let w18 = d.extract_u32(2).wrapping_add(sha256_sigma1_sched(w16));
    let w19 = d.extract_u32(3).wrapping_add(sha256_sigma1_sched(w17));
    let mut res = V128::ZERO;
    res.insert_u32(0, w16);
    res.insert_u32(1, w17);
    res.insert_u32(2, w18);
    res.insert_u32(3, w19);
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

/// Intel `SHA256RNDS2(cdgh, abef, wk)`.
///
/// # Safety
///
/// `out`, `cdgh`, `abef`, and `wk` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_sha256_rnds2(
    out: *mut u8,
    cdgh: *const u8,
    abef: *const u8,
    wk: *const u8,
) {
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let s1 = unsafe { read_v128(cdgh) };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let s2 = unsafe { read_v128(abef) };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let w = unsafe { read_v128(wk) };

    let mut a = s2.extract_u32(3);
    let mut b = s2.extract_u32(2);
    let mut c = s1.extract_u32(3);
    let mut d = s1.extract_u32(2);
    let mut e = s2.extract_u32(1);
    let mut f = s2.extract_u32(0);
    let mut g = s1.extract_u32(1);
    let mut h = s1.extract_u32(0);

    for round in 0..2usize {
        let t1 = h
            .wrapping_add(sha256_big_sigma1(e))
            .wrapping_add(sha256_ch(e, f, g))
            .wrapping_add(w.extract_u32(round));
        let t2 = sha256_big_sigma0(a).wrapping_add(sha256_maj(a, b, c));
        let new_a = t1.wrapping_add(t2);
        let new_e = d.wrapping_add(t1);
        h = g;
        g = f;
        f = e;
        e = new_e;
        d = c;
        c = b;
        b = a;
        a = new_a;
    }

    let mut res = V128::ZERO;
    res.insert_u32(0, f);
    res.insert_u32(1, e);
    res.insert_u32(2, b);
    res.insert_u32(3, a);
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

// =========================================================================
// PCLMULQDQ & CRC32C helpers
// =========================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq")]
unsafe fn hw_pclmulqdq(out: *mut u8, a: *const u8, b: *const u8, imm: u32) {
    use core::arch::x86_64::{_mm_clmulepi64_si128, _mm_loadu_si128, _mm_storeu_si128};
    // SAFETY: Caller guarantees valid 16-byte buffers; `pclmulqdq` feature verified.
    unsafe {
        let a = _mm_loadu_si128(a.cast());
        let b = _mm_loadu_si128(b.cast());
        // The lane selects are encoded in the instruction, so each needs its own.
        let res = match imm & 0x11 {
            0x00 => _mm_clmulepi64_si128::<0x00>(a, b),
            0x01 => _mm_clmulepi64_si128::<0x01>(a, b),
            0x10 => _mm_clmulepi64_si128::<0x10>(a, b),
            _ => _mm_clmulepi64_si128::<0x11>(a, b),
        };
        _mm_storeu_si128(out.cast(), res);
    }
}

/// Intel `PCLMULQDQ(a, b, imm8)`: 64x64->128 carry-less multiply.
///
/// # Safety
///
/// `out`, `a`, and `b` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_pclmulqdq(out: *mut u8, a: *const u8, b: *const u8, imm: u32) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("pclmulqdq") {
        // SAFETY: PCLMULQDQ verified by CPUID; caller guarantees valid 16-byte buffers.
        unsafe { hw_pclmulqdq(out, a, b, imm) };
        return;
    }
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { soft_pclmulqdq(out, a, b, imm) };
}

/// Portable version of [`x86_pclmulqdq`].
///
/// # Safety
///
/// `out`, `a`, and `b` must each point to 16 valid bytes.
unsafe fn soft_pclmulqdq(out: *mut u8, a: *const u8, b: *const u8, imm: u32) {
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let va = unsafe { read_v128(a) };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let vb = unsafe { read_v128(b) };
    let lhs = va.extract_u64((imm & 1) as usize);
    let rhs = vb.extract_u64(((imm >> 4) & 1) as usize);
    let res = soft_fallback::polynomial_mult64_128(lhs, rhs);
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn hw_crc32_8(crc: u32, value: u8) -> u32 {
    core::arch::x86_64::_mm_crc32_u8(crc, value)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn hw_crc32_16(crc: u32, value: u16) -> u32 {
    core::arch::x86_64::_mm_crc32_u16(crc, value)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn hw_crc32_32(crc: u32, value: u32) -> u32 {
    core::arch::x86_64::_mm_crc32_u32(crc, value)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn hw_crc32_64(crc: u64, value: u64) -> u64 {
    core::arch::x86_64::_mm_crc32_u64(crc, value)
}

/// SSE4.2 `CRC32 r32, r8` (Castagnoli).
#[must_use]
pub extern "C" fn x86_crc32_8(crc: u32, value: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: SSE4.2 verified by CPUID.
        return unsafe { hw_crc32_8(crc, value as u8) };
    }
    soft_fallback::sf_crc32cb(crc, value as u8)
}

/// SSE4.2 `CRC32 r32, r16` (Castagnoli).
#[must_use]
pub extern "C" fn x86_crc32_16(crc: u32, value: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: SSE4.2 verified by CPUID.
        return unsafe { hw_crc32_16(crc, value as u16) };
    }
    soft_fallback::sf_crc32ch(crc, value as u16)
}

/// SSE4.2 `CRC32 r32, r32` (Castagnoli).
#[must_use]
pub extern "C" fn x86_crc32_32(crc: u32, value: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: SSE4.2 verified by CPUID.
        return unsafe { hw_crc32_32(crc, value) };
    }
    soft_fallback::sf_crc32cw(crc, value)
}

/// SSE4.2 `CRC32 r64, r64` (Castagnoli; zero-extends 32-bit result to 64 bits).
#[must_use]
pub extern "C" fn x86_crc32_64(crc: u64, value: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: SSE4.2 verified by CPUID.
        return unsafe { hw_crc32_64(crc, value) };
    }
    u64::from(soft_fallback::sf_crc32cx(crc as u32, value))
}

// =========================================================================
// F16C (`VCVTPH2PS` / `VCVTPS2PH`) exact IEEE-754 binary16 <-> binary32
// =========================================================================

fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x3FF);

    if exp == 0 {
        if frac == 0 {
            return sign;
        }
        // Subnormal binary16 -> normal binary32.
        let mut shift = 0u32;
        let mut m = frac;
        while (m & 0x400) == 0 {
            m <<= 1;
            shift += 1;
        }
        let exp32 = (127 - 14 - shift) << 23;
        let frac32 = (m & 0x3FF) << 13;
        return sign | exp32 | frac32;
    }

    if exp == 0x1F {
        if frac == 0 {
            return sign | 0x7F80_0000; // Inf
        }
        // Quiet NaN preserving payload.
        return sign | 0x7FC0_0000 | (frac << 13);
    }

    let exp32 = (exp + (127 - 15)) << 23;
    let frac32 = frac << 13;
    sign | exp32 | frac32
}

fn f32_to_f16_bits(bits: u32, round_mode: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    // NaN / Inf
    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let payload = (frac >> 13) as u16;
        return sign | 0x7E00 | payload;
    }

    // Round increment helper according to x86 imm8[1:0]:
    // 0 = RNE, 1 = RTN (-inf), 2 = RTP (+inf), 3 = RTZ.
    let should_round_up = |is_neg: bool, lsb: u32, guard: u32, sticky: u32| -> bool {
        match round_mode & 3 {
            0 => guard != 0 && (sticky != 0 || lsb != 0),
            1 => is_neg && (guard != 0 || sticky != 0),
            2 => !is_neg && (guard != 0 || sticky != 0),
            _ => false,
        }
    };

    let is_neg = sign != 0;
    let unbiased = exp - 127;

    // Overflow -> Inf (or max finite under RTZ / directed away from overflow sign).
    if unbiased > 15 {
        let max_finite = match round_mode & 3 {
            1 => !is_neg,
            2 => is_neg,
            3 => true,
            _ => false,
        };
        return sign | if max_finite { 0x7BFF } else { 0x7C00 };
    }

    // Normal binary16 range (-14..=15).
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u16) << 10;
        let h_frac = (frac >> 13) as u16;
        let guard = (frac >> 12) & 1;
        let sticky = frac & 0xFFF;
        let inc = u16::from(should_round_up(
            is_neg,
            u32::from(h_frac) & 1,
            guard,
            sticky,
        ));
        let mut res = (h_exp | h_frac) + inc;
        if res >= 0x7C00 {
            let max_finite = match round_mode & 3 {
                1 => !is_neg,
                2 => is_neg,
                3 => true,
                _ => false,
            };
            res = if max_finite { 0x7BFF } else { 0x7C00 };
        }
        return sign | res;
    }

    // Zero
    if exp == 0 && frac == 0 {
        return sign;
    }

    // Subnormal or underflow to zero.
    let shift = (-14 - unbiased) as u32;
    let mant = if exp == 0 { frac } else { frac | 0x0080_0000 };
    let total_shift = shift + 13;
    if total_shift > 25 {
        // Pure sticky bit below half-ULP.
        let inc = u16::from(should_round_up(is_neg, 0, 0, u32::from(mant != 0)));
        return sign | inc;
    }
    let h_frac = (mant >> total_shift) as u16;
    let guard = (mant >> (total_shift - 1)) & 1;
    let sticky_mask = (1u32 << (total_shift - 1)) - 1;
    let sticky = mant & sticky_mask;
    let inc = u16::from(should_round_up(
        is_neg,
        u32::from(h_frac) & 1,
        guard,
        sticky,
    ));
    sign | (h_frac + inc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn hw_vcvtph2ps(out: *mut u8, src: *const u8) {
    use core::arch::x86_64::{_mm_cvtph_ps, _mm_loadu_si128, _mm_storeu_ps};
    // SAFETY: Caller guarantees valid 16-byte buffers; F16C verified by CPUID.
    unsafe {
        let h = _mm_loadu_si128(src.cast());
        let f = _mm_cvtph_ps(h);
        _mm_storeu_ps(out.cast(), f);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn hw_vcvtps2ph(out: *mut u8, src: *const u8, imm: u32) {
    use core::arch::x86_64::{_mm_cvtps_ph, _mm_loadu_ps, _mm_storeu_si128};
    // SAFETY: Caller guarantees valid 16-byte buffers; F16C verified by CPUID.
    unsafe {
        let f = _mm_loadu_ps(src.cast());
        let h = match imm & 7 {
            0 => _mm_cvtps_ph::<0>(f),
            1 => _mm_cvtps_ph::<1>(f),
            2 => _mm_cvtps_ph::<2>(f),
            3 => _mm_cvtps_ph::<3>(f),
            _ => _mm_cvtps_ph::<4>(f),
        };
        _mm_storeu_si128(out.cast(), h);
    }
}

/// Intel `VCVTPH2PS(src)`: converts 4 low f16 lanes to 4 f32 lanes.
///
/// # Safety
///
/// `out` and `src` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_vcvtph2ps(out: *mut u8, src: *const u8) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") {
        // SAFETY: F16C verified by CPUID; caller guarantees valid 16-byte buffers.
        unsafe { hw_vcvtph2ps(out, src) };
        return;
    }
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let v = unsafe { read_v128(src) };
    let mut res = V128::ZERO;
    for i in 0..4usize {
        let h = v.extract_u16(i);
        res.insert_u32(i, f16_to_f32_bits(h));
    }
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

/// Intel `VCVTPS2PH(src, imm8)`: converts 4 f32 lanes to 4 low f16 lanes.
///
/// Honors `imm8[2]` (bit 2): when set (`imm8 & 4 != 0`), selects the rounding
/// mode from host `MXCSR.RC` (bits `[14:13]`, which tracks the guest FPCR
/// rounding mode inside FP-synced blocks); otherwise uses `imm8[1:0]`.
///
/// # Safety
///
/// `out` and `src` must each point to 16 valid bytes.
pub unsafe extern "C" fn x86_vcvtps2ph(out: *mut u8, src: *const u8, imm: u32) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") {
        // SAFETY: F16C verified by CPUID; caller guarantees valid 16-byte buffers.
        unsafe { hw_vcvtps2ph(out, src, imm) };
        return;
    }
    let effective_rm = if (imm & 4) != 0 {
        #[cfg(target_arch = "x86_64")]
        {
            (crate::instructions::arm_fp_mode::host_get_mxcsr() >> 13) & 3
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    } else {
        imm & 3
    };
    // SAFETY: Caller guarantees valid 16-byte buffers.
    let v = unsafe { read_v128(src) };
    let mut res = V128::ZERO;
    for i in 0..4usize {
        let f = v.extract_u32(i);
        res.insert_u16(i, f32_to_f16_bits(f, effective_rm));
    }
    // SAFETY: Caller guarantees valid 16-byte buffers.
    unsafe { write_v128(out, res) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pclmulqdq_matches_the_portable_version_for_every_lane_select() {
        type Helper = unsafe extern "C" fn(*mut u8, *const u8, *const u8, u32);
        unsafe extern "C" fn soft(out: *mut u8, a: *const u8, b: *const u8, imm: u32) {
            // SAFETY: same contract.
            unsafe { soft_pclmulqdq(out, a, b, imm) };
        }
        let run = |f: Helper, a: (u64, u64), b: (u64, u64), imm| {
            let (a, b) = (V128::from_u64(a.0, a.1), V128::from_u64(b.0, b.1));
            let mut out = V128::ZERO;
            // SAFETY: all three point to 16-byte vectors.
            unsafe {
                f(
                    (&raw mut out).cast(),
                    (&raw const a).cast(),
                    (&raw const b).cast(),
                    imm,
                );
            }
            (out.extract_u64(0), out.extract_u64(1))
        };
        let values = [
            (0, 0),
            (1, u64::MAX),
            (u64::MAX, 1),
            (1 << 63, 1 << 63),
            (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
            (0xDEAD_BEEF_CAFE_BABE, 0x8000_0000_0000_0001),
        ];
        for a in values {
            for b in values {
                for imm in [0x00, 0x01, 0x10, 0x11] {
                    assert_eq!(run(x86_pclmulqdq, a, b, imm), run(soft, a, b, imm));
                }
            }
        }
        // (x^63)^2 = x^126.
        let top = (1 << 63, 0);
        assert_eq!(run(x86_pclmulqdq, top, top, 0), (0, 1 << 62));
    }
}
