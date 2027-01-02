// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `extern "C"` thunks that let JIT-compiled code call the `SoftFloat` routines.
//!
//! These are the call targets emitted by
//! `emit_soft_float_call`
//! for the ARM FP operations that have no single host intrinsic (`FMULX`,
//! `FRECPE`/`FRECPX`/`FRSQRTE`, and the half-precision `FCVT` conversions).
//!
//! Each thunk takes its floating-point operand(s) first, then the guest `FPCR`
//! (packed from the native context by the emitter) and the native-context base
//! pointer (the JIT function's argument 0) as its last two arguments. It
//! evaluates the `SoftFloat` routine in that rounding / flush-to-zero /
//! default-NaN mode in a throwaway [`ExecutionContext`], then propagates any
//! cumulative FPSR exception flags the routine raised into the live guest FPSR
//! via [`NativeContext::accumulate_fpsr_exceptions`] -- the equivalent of C#
//! `SoftFloat`'s `context.Fpsr |= ...`, since our routines run against a
//! throwaway context rather than the (never-registered) thread-local one.
//!
//! Passing `FPCR` and the context pointer explicitly keeps the thunks free of
//! any thread-local execution context: they are correct for any `FPCR` and
//! cannot fault on an unregistered thread. Half-precision values cross the
//! boundary as a zero-extended `u16`.
//!
//! All of these thunks are wired through
//! `emit_soft_float_call`
//! and validated bit-for-bit against the Unicorn reference CPU by
//! `softfloat_fmulx_matches_unicorn`,
//! `softfloat_frecpe_frsqrte_frecpx_match_unicorn`,
//! `fcvt_half_precision_matches_unicorn`, and the FPSR side effect by
//! `softfloat_raises_fpsr_exception_flags`.

use super::{
    fp16_add, fp16_div, fp16_max, fp16_max_num, fp16_min, fp16_min_num, fp16_mul, fp16_mul_add,
    fp16_sub, fp16_to_fp32, fp16_to_fp64, fp32_mul_x, fp32_recip_estimate, fp32_recpx,
    fp32_rsqrt_estimate, fp32_to_fp16, fp64_mul_x, fp64_recip_estimate, fp64_recpx,
    fp64_rsqrt_estimate, fp64_to_fp16,
};
use crate::state::{ExecutionContext, Fpcr, Fpsr, NativeContext, V128};

/// The A32 NEON "standard" FPSCR value: Default-NaN (`DN`, bit 25) +
/// Flush-to-zero (`FZ`, bit 24), round-to-nearest. The A32 `*Fpscr` `SoftFloat`
/// variants evaluate in this fixed mode regardless of the live `FPCR`, matching
/// C# `StandardFpscrValue`.
const STANDARD_FPSCR: u32 = (1 << 25) | (1 << 24);

/// Build a throwaway [`ExecutionContext`] carrying the given `FPCR` bits, for a
/// single `SoftFloat` evaluation.
#[inline]
const fn context_with(fpcr_bits: u32) -> (ExecutionContext, Fpcr) {
    let fpcr = Fpcr::from_bits_retain(fpcr_bits);
    let mut ctx = ExecutionContext::new();
    ctx.fpcr = fpcr;
    (ctx, fpcr)
}

/// Propagate the cumulative FPSR exception flags `ctx` accumulated into the live
/// guest FPSR at `ctx_ptr`.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[inline]
unsafe fn writeback_fpsr(ctx_ptr: *mut u8, ctx: &ExecutionContext) {
    // SAFETY: forwarded from the caller's contract on `ctx_ptr`.
    unsafe { NativeContext::accumulate_fpsr_exceptions(ctx_ptr, ctx.fpsr.bits()) };
}

/// `FPMulX` (single): multiply with ARM's defined `0 * inf == ±2.0` handling.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn fpmulx_f32(a: f32, b: f32, fpcr_bits: u32, ctx_ptr: *mut u8) -> f32 {
    let (mut ctx, fpcr) = context_with(fpcr_bits);
    let res = fp32_mul_x(a, b, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FPMulX` (double).
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn fpmulx_f64(a: f64, b: f64, fpcr_bits: u32, ctx_ptr: *mut u8) -> f64 {
    let (mut ctx, fpcr) = context_with(fpcr_bits);
    let res = fp64_mul_x(a, b, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FPRecipEstimate` (single): reciprocal estimate.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn frecip_estimate_f32(a: f32, fpcr_bits: u32, ctx_ptr: *mut u8) -> f32 {
    let (mut ctx, fpcr) = context_with(fpcr_bits);
    let res = fp32_recip_estimate(a, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FPRecipEstimate` (double).
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn frecip_estimate_f64(a: f64, fpcr_bits: u32, ctx_ptr: *mut u8) -> f64 {
    let (mut ctx, fpcr) = context_with(fpcr_bits);
    let res = fp64_recip_estimate(a, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FPRecpX` (single): reciprocal exponent.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn frecpx_f32(a: f32, fpcr_bits: u32, ctx_ptr: *mut u8) -> f32 {
    let (mut ctx, fpcr) = context_with(fpcr_bits);
    let res = fp32_recpx(a, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FPRecpX` (double).
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn frecpx_f64(a: f64, fpcr_bits: u32, ctx_ptr: *mut u8) -> f64 {
    let (mut ctx, fpcr) = context_with(fpcr_bits);
    let res = fp64_recpx(a, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FPRSqrtEstimate` (single): reciprocal square-root estimate.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn frsqrt_estimate_f32(a: f32, fpcr_bits: u32, ctx_ptr: *mut u8) -> f32 {
    let (mut ctx, fpcr) = context_with(fpcr_bits);
    let res = fp32_rsqrt_estimate(a, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FPRSqrtEstimate` (double).
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn frsqrt_estimate_f64(a: f64, fpcr_bits: u32, ctx_ptr: *mut u8) -> f64 {
    let (mut ctx, fpcr) = context_with(fpcr_bits);
    let res = fp64_rsqrt_estimate(a, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// A32 `VRECPE.F32`: reciprocal estimate in the fixed standard-FPSCR mode (the
/// live `FPCR` is ignored, matching C# `*Fpscr`).
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn frecip_estimate_fpscr_f32(
    a: f32,
    _fpcr_bits: u32,
    ctx_ptr: *mut u8,
) -> f32 {
    let (mut ctx, fpcr) = context_with(STANDARD_FPSCR);
    let res = fp32_recip_estimate(a, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// A32 `VRSQRTE.F32`: reciprocal square-root estimate in standard-FPSCR mode.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn frsqrt_estimate_fpscr_f32(
    a: f32,
    _fpcr_bits: u32,
    ctx_ptr: *mut u8,
) -> f32 {
    let (mut ctx, fpcr) = context_with(STANDARD_FPSCR);
    let res = fp32_rsqrt_estimate(a, &mut ctx, fpcr);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FCVT` single → half; the `u16` half bits are returned zero-extended.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn fcvt_f32_to_f16(a: f32, fpcr_bits: u32, ctx_ptr: *mut u8) -> u32 {
    let (mut ctx, _) = context_with(fpcr_bits);
    let res = u32::from(fp32_to_fp16(a, &mut ctx));
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// Convert one binary32 value to binary16 under the default FPCR (round to
/// nearest even, no flush-to-zero, no default NaN, IEEE half precision),
/// returning the half bits and the cumulative FPSR exception bits raised.
///
/// Integer-only equivalent of [`fp32_to_fp16`] for that one mode.
const fn f32_to_f16_default_fpcr(bits: u32) -> (u16, u32) {
    /// Smallest magnitude that rounds to infinity: halfway past the largest half.
    const OVERFLOW: u32 = 0x477F_F000;
    /// Smallest normal half, `2^-14`.
    const MIN_NORMAL: u32 = 0x3880_0000;
    const INFINITY: u32 = 0x7F80_0000;
    const QUIET_BIT: u32 = 0x0040_0000;

    let sign = (bits >> 16) & 0x8000;
    let magnitude = bits & 0x7FFF_FFFF;

    if magnitude > INFINITY {
        // Quiet the NaN, keeping the payload bits that fit.
        let raised = if magnitude & QUIET_BIT == 0 {
            Fpsr::IOC.bits()
        } else {
            0
        };
        let half = sign | 0x7E00 | ((magnitude >> 13) & 0x01FF);
        return (half as u16, raised);
    }
    if magnitude == INFINITY {
        return ((sign | 0x7C00) as u16, 0);
    }
    if magnitude == 0 {
        return (sign as u16, 0);
    }
    if magnitude >= OVERFLOW {
        let raised = Fpsr::OFC.bits() | Fpsr::IXC.bits();
        return ((sign | 0x7C00) as u16, raised);
    }

    // Express the value as `significand * 2^-shift` in units of the half's last
    // place, with any half exponent already in position above the fraction.
    let (significand, shift, inexact) = if magnitude >= MIN_NORMAL {
        (magnitude - ((127 - 15) << 23), 13, Fpsr::IXC.bits())
    } else {
        let exponent = magnitude >> 23;
        let shift = 126 - exponent;
        let inexact = Fpsr::UFC.bits() | Fpsr::IXC.bits();
        if shift > 24 {
            // Below half of the smallest subnormal (2^-24): rounds to zero.
            return (sign as u16, inexact);
        }
        ((magnitude & 0x007F_FFFF) | 0x0080_0000, shift, inexact)
    };

    let truncated = significand >> shift;
    let remainder = significand & ((1 << shift) - 1);
    let halfway = 1 << (shift - 1);
    let round_up = remainder > halfway || (remainder == halfway && truncated & 1 == 1);
    let half = sign | if round_up { truncated + 1 } else { truncated };
    (half as u16, if remainder == 0 { 0 } else { inexact })
}

/// `FCVTN` 4 x single → 4 x half in one call.
///
/// Returns the packed halves in the low 64 bits and the cumulative FPSR
/// exception bits the conversion raised in the high 64 bits, leaving the caller
/// to accumulate them. Unlike the single-value thunks it never touches the
/// native context, so JIT code keeps its guest registers live across the call.
///
/// `fpcr_bits` needs only the bits that affect the conversion: `AHP`, `DN`, `FZ`,
/// `RMode`, and `UFE`. `#[inline(never)]` pins the address the code generator
/// recognizes the call by.
#[must_use]
#[inline(never)]
pub extern "C" fn fcvtn_f32x4_to_f16x4(value: V128, fpcr_bits: u32) -> V128 {
    let mut halves = 0u64;
    let mut raised = 0u32;
    if fpcr_bits == 0 {
        for lane in 0..4 {
            let (half, lane_raised) = f32_to_f16_default_fpcr(value.extract_u32(lane));
            halves |= u64::from(half) << (16 * lane);
            raised |= lane_raised;
        }
    } else {
        // Non-default guest FPCR modes run inside an FP-bracketed function whose
        // host MXCSR carries the guest rounding/FTZ mode. `fp32_to_fp16` relies
        // on IEEE-754 default host rounding (e.g. `2.0f64.powi` on MSVC UCRT
        // rounds +1 ULP under MXCSR RC=+inf), so temporarily reset MXCSR on
        // this cold fallback path and restore it before returning.
        #[cfg(target_arch = "x86_64")]
        let saved_mxcsr = {
            let cur = crate::instructions::arm_fp_mode::host_get_mxcsr();
            if cur & 0xE040 != 0 {
                crate::instructions::arm_fp_mode::host_set_mxcsr(cur & !0xE040);
            }
            cur
        };
        let (mut ctx, _) = context_with(fpcr_bits);
        for lane in 0..4 {
            let half = fp32_to_fp16(f32::from_bits(value.extract_u32(lane)), &mut ctx);
            halves |= u64::from(half) << (16 * lane);
        }
        raised = ctx.fpsr.bits();
        #[cfg(target_arch = "x86_64")]
        if saved_mxcsr & 0xE040 != 0 {
            crate::instructions::arm_fp_mode::host_set_mxcsr(saved_mxcsr);
        }
    }
    V128::from_u64(halves, u64::from(raised))
}

/// `FCVTXN` of one double: the single, rounded to odd, and the cumulative FPSR
/// exception bits raised. Of the FPCR, only `FZ` and `DN` matter.
const fn f64_to_f32_round_to_odd(bits: u64, fpcr: Fpcr) -> (u32, u32) {
    const INFINITY: u64 = 0x7FF0_0000_0000_0000;
    const QUIET_BIT: u64 = 0x0008_0000_0000_0000;
    const MIN_NORMAL: u64 = 0x0010_0000_0000_0000;
    /// Fraction bits that a normal single has no room for.
    const DROPPED: u32 = 52 - 23;

    let sign = ((bits >> 32) as u32) & 0x8000_0000;
    let magnitude = bits & !(1 << 63);
    let flush_to_zero = fpcr.contains(Fpcr::FZ);

    if magnitude > INFINITY {
        let raised = if magnitude & QUIET_BIT == 0 {
            Fpsr::IOC.bits()
        } else {
            0
        };
        let payload = (magnitude >> DROPPED) as u32 & 0x003F_FFFF;
        let single = if fpcr.contains(Fpcr::DN) {
            0x7FC0_0000
        } else {
            sign | 0x7FC0_0000 | payload
        };
        return (single, raised);
    }
    if magnitude == INFINITY {
        return (sign | 0x7F80_0000, 0);
    }
    if magnitude == 0 {
        return (sign, 0);
    }
    if magnitude < MIN_NORMAL && flush_to_zero {
        return (sign, Fpsr::IDC.bits());
    }

    let exponent = (magnitude >> 52) as i32 - 1023 + 127;
    if exponent >= 255 {
        // Rounding to odd never reaches infinity.
        return (sign | 0x7F7F_FFFF, Fpsr::OFC.bits() | Fpsr::IXC.bits());
    }
    // The single as `significand * 2^-shift` in units of its last place, with a
    // normal exponent already in position above the fraction.
    let (significand, shift, inexact) = if exponent > 0 {
        let rebiased = magnitude - ((1023 - 127) << 52);
        (rebiased, DROPPED, Fpsr::IXC.bits())
    } else if flush_to_zero {
        return (sign, Fpsr::UFC.bits());
    } else {
        let shift = (DROPPED as i32 + 1 - exponent) as u32;
        let significand = (magnitude & (MIN_NORMAL - 1)) | MIN_NORMAL;
        // Past the significand every shift leaves only discarded bits.
        let shift = if shift > 63 { 63 } else { shift };
        (significand, shift, Fpsr::UFC.bits() | Fpsr::IXC.bits())
    };
    let truncated = (significand >> shift) as u32;
    if significand & ((1 << shift) - 1) == 0 {
        (sign | truncated, 0)
    } else {
        (sign | truncated | 1, inexact)
    }
}

/// `FCVTXN` 2 x double → 2 x single in one call.
///
/// Returns the singles in the low 64 bits and the cumulative FPSR exception bits
/// in the high 64 bits. Uses only integer arithmetic, so the host's FP mode does
/// not matter.
#[must_use]
pub extern "C" fn fcvtxn_f64x2_to_f32x2(value: V128, fpcr_bits: u32) -> V128 {
    let fpcr = Fpcr::from_bits_retain(fpcr_bits);
    let (low, low_raised) = f64_to_f32_round_to_odd(value.extract_u64(0), fpcr);
    let (high, high_raised) = f64_to_f32_round_to_odd(value.extract_u64(1), fpcr);
    V128::from_u64(
        u64::from(low) | u64::from(high) << 32,
        u64::from(low_raised | high_raised),
    )
}

/// `FCVTL` 4 x half → 4 x single in one call, for the FPCR modes the inline
/// conversion does not cover (`AHP` or `DN` set).
///
/// `fpcr_bits` needs only those two bits: a half is always exactly
/// representable as a single, so no other mode matters. The only exception it can
/// raise is `IOC`, for a signaling NaN, which the caller accumulates; this never
/// touches the native context. `#[inline(never)]` pins the address the code
/// generator recognizes the call by.
#[must_use]
#[inline(never)]
pub extern "C" fn fcvtl_f16x4_to_f32x4(halves: u64, fpcr_bits: u32) -> V128 {
    let (mut ctx, _) = context_with(fpcr_bits);
    let mut single = |lane: u32| fp16_to_fp32((halves >> (16 * lane)) as u16, &mut ctx);
    V128::from_f32(single(0), single(1), single(2), single(3))
}

/// `FCVT` double → half; the `u16` half bits are returned zero-extended.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn fcvt_f64_to_f16(a: f64, fpcr_bits: u32, ctx_ptr: *mut u8) -> u32 {
    let (mut ctx, _) = context_with(fpcr_bits);
    let res = u32::from(fp64_to_fp16(a, &mut ctx));
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FCVT` half → single; the half bits arrive in the low 16 of `a`.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn fcvt_f16_to_f32(a: u32, fpcr_bits: u32, ctx_ptr: *mut u8) -> f32 {
    let (mut ctx, _) = context_with(fpcr_bits);
    let res = fp16_to_fp32(a as u16, &mut ctx);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// `FCVT` half → double; the half bits arrive in the low 16 of `a`.
///
/// # Safety
///
/// `ctx_ptr` must be the live `NativeContext` base pointer (JIT argument 0).
#[must_use]
pub unsafe extern "C" fn fcvt_f16_to_f64(a: u32, fpcr_bits: u32, ctx_ptr: *mut u8) -> f64 {
    let (mut ctx, _) = context_with(fpcr_bits);
    let res = fp16_to_fp64(a as u16, &mut ctx);
    unsafe { writeback_fpsr(ctx_ptr, &ctx) };
    res
}

/// Apply a half-precision operation to the low `lanes` lanes, zeroing the rest.
fn map_f16_lanes(lanes: u32, op: impl Fn(usize) -> u16) -> V128 {
    let mut res = V128::default();
    for lane in 0..(lanes as usize).min(8) {
        res.insert_u16(lane, op(lane));
    }
    res
}

/// Define the entry point of a two-operand half-precision instruction. Of the
/// FPCR, only `RMode` and `DN` matter.
macro_rules! f16_binary_thunk {
    ($($(#[$doc:meta])* $name:ident => $op:path;)*) => {$(
        $(#[$doc])*
        #[must_use]
        pub extern "C" fn $name(n: V128, m: V128, lanes: u32, fpcr_bits: u32) -> V128 {
            let fpcr = Fpcr::from_bits_retain(fpcr_bits);
            map_f16_lanes(lanes, |i| $op(n.extract_u16(i), m.extract_u16(i), fpcr))
        }
    )*};
}

f16_binary_thunk! {
    /// Half-precision `FADD` of the low `lanes` lanes.
    fadd_f16 => fp16_add;
    /// Half-precision `FSUB` of the low `lanes` lanes.
    fsub_f16 => fp16_sub;
    /// Half-precision `FMUL` of the low `lanes` lanes.
    fmul_f16 => fp16_mul;
    /// Half-precision `FDIV` of the low `lanes` lanes.
    fdiv_f16 => fp16_div;
    /// Half-precision `FMAX` of the low `lanes` lanes.
    fmax_f16 => fp16_max;
    /// Half-precision `FMIN` of the low `lanes` lanes.
    fmin_f16 => fp16_min;
    /// Half-precision `FMAXNM` of the low `lanes` lanes.
    fmaxnm_f16 => fp16_max_num;
    /// Half-precision `FMINNM` of the low `lanes` lanes.
    fminnm_f16 => fp16_min_num;
}

/// Half-precision `a + n * m` of the low `lanes` lanes, rounded once each.
#[must_use]
pub extern "C" fn fmadd_f16(a: V128, n: V128, m: V128, lanes: u32, fpcr_bits: u32) -> V128 {
    let fpcr = Fpcr::from_bits_retain(fpcr_bits);
    map_f16_lanes(lanes, |i| {
        fp16_mul_add(a.extract_u16(i), n.extract_u16(i), m.extract_u16(i), fpcr)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_fpcr_narrowing_matches_soft_float() {
        // Every sign, exponent, and leading fraction, with low fraction bits that
        // land below, on, and above each rounding boundary.
        for high in 0u32..=0xFFFF {
            for low in [
                0x0000, 0x0001, 0x0FFF, 0x1000, 0x1001, 0x3000, 0x8000, 0xFFFF,
            ] {
                let bits = (high << 16) | low;
                let (mut ctx, _) = context_with(0);
                let expected = fp32_to_fp16(f32::from_bits(bits), &mut ctx);
                assert_eq!(
                    f32_to_f16_default_fpcr(bits),
                    (expected, ctx.fpsr.bits()),
                    "single {bits:#010x}"
                );
            }
        }
    }
}
