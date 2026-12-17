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
    fp16_to_fp32, fp16_to_fp64, fp32_mul_x, fp32_recip_estimate, fp32_recpx, fp32_rsqrt_estimate,
    fp32_to_fp16, fp64_mul_x, fp64_recip_estimate, fp64_recpx, fp64_rsqrt_estimate, fp64_to_fp16,
};
use crate::state::{ExecutionContext, Fpcr, NativeContext};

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
