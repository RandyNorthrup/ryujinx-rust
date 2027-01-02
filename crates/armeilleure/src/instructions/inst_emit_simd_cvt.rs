// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD conversion instruction emitters (A64).
//!
//! Mirrors the C# `InstEmitSimdCvt` class.
//! ARM64 (AdvSimd) fast-paths are skipped.
//! SSE2/SSE4.1/F16C fast-paths are ported where available.

#![allow(
    dead_code,
    missing_docs,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::items_after_statements,
    clippy::missing_const_for_fn,
    clippy::needless_type_cast,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::zero_prefixed_literal
)]

use crate::decoders::{OpCode, RegisterSize};
use crate::intermediate_repr::{BasicBlockFrequency, Intrinsic, OperandId, OperandType};
use crate::state::FpState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_fp_flag, get_int_or_zr, get_vec, set_fp_flag, set_int_or_zr};
use super::inst_emit_simd_helper::{
    cmp_condition, emit_native_call, emit_soft_float_call,
    emit_sse41_round_to_nearest_with_ties_to_away_op_f, emit_vector_extract_zx, emit_vector_insert,
    fp_rounding_mode, get_imm_shr, read_simd_op, x86_get_all_elements_i32,
    x86_get_all_elements_i64, x86_get_round_control, x86_get_scalar_i32, x86_get_scalar_i64,
};
use super::soft_float;

// =========================================================================
// Helper opcode readers
// =========================================================================

/// Fields extracted from a SIMD conversion opcode.
struct SimdCvtOp {
    rd: u32,
    rn: u32,
    size: u32,
    fbits: u32,
    register_size: RegisterSize,
}

fn read_simd_cvt_op(ctx: &ArmEmitterContext) -> SimdCvtOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    let fbits = match op {
        OpCode::SimdCvt(v) => v.fbits,
        _ => panic!("read_simd_cvt_op: expected SimdCvt"),
    };
    SimdCvtOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        size: op.simd_size(),
        fbits,
        register_size: op.register_size(),
    }
}

/// Get the `opc` field from the raw instruction (bits [16:15]).
fn get_opc(ctx: &ArmEmitterContext) -> u32 {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    (op.raw_op_code() >> 15) & 0x3
}

/// Get fBits from either a SimdShImm opcode or 0 for non-fixed-point.
fn get_fbits(ctx: &ArmEmitterContext) -> u32 {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    match op {
        OpCode::SimdShImm(_) => get_imm_shr(op),
        _ => 0,
    }
}

/// Check if the current opcode is a SimdShImm (fixed-point).
fn is_fixed_point(ctx: &ArmEmitterContext) -> bool {
    let curr = ctx.curr_op.expect("no current opcode");
    matches!(curr.as_a64(), OpCode::SimdShImm(_))
}

/// Get bytes_count from the current SIMD opcode.
fn get_bytes_count(ctx: &ArmEmitterContext) -> u32 {
    let curr = ctx.curr_op.expect("no current opcode");
    curr.as_a64().get_bytes_count()
}

/// Get register_size from the current SIMD opcode.
fn get_register_size(ctx: &ArmEmitterContext) -> RegisterSize {
    let curr = ctx.curr_op.expect("no current opcode");
    curr.as_a64().register_size()
}

/// Get size from the current SIMD opcode.
fn get_size(ctx: &ArmEmitterContext) -> u32 {
    let curr = ctx.curr_op.expect("no current opcode");
    curr.as_a64().simd_size()
}

/// Get rd from the current SIMD opcode.
fn get_rd(ctx: &ArmEmitterContext) -> u32 {
    let curr = ctx.curr_op.expect("no current opcode");
    curr.as_a64().simd_rd()
}

/// Get rn from the current SIMD opcode.
fn get_rn(ctx: &ArmEmitterContext) -> u32 {
    let curr = ctx.curr_op.expect("no current opcode");
    curr.as_a64().simd_rn()
}

// =========================================================================
// Half-precision conversion helpers
// =========================================================================

/// Accumulate a raised (0 or 1) exception into a cumulative FPSR flag.
fn emit_raise_fpsr_flag(ctx: &mut ArmEmitterContext, flag: FpState, raised: OperandId) {
    let current = get_fp_flag(ctx, flag);
    let merged = ctx.ctx.bitwise_or(current, raised);
    set_fp_flag(ctx, flag, merged);
}

/// Accumulate the exceptions of `raised`, laid out like the FPSR, that a narrowing
/// conversion can cause.
fn emit_raise_fpsr_flags(ctx: &mut ArmEmitterContext, raised: OperandId) {
    let one = ctx.ctx.const_i32(1);
    for flag in [
        FpState::IocFlag,
        FpState::OfcFlag,
        FpState::UfcFlag,
        FpState::IxcFlag,
        FpState::IdcFlag,
    ] {
        let shift = ctx.ctx.const_i32(flag as i32);
        let bit = ctx.ctx.shift_right_ui(raised, shift);
        let bit = ctx.ctx.bitwise_and(bit, one);
        emit_raise_fpsr_flag(ctx, flag, bit);
    }
}

/// Pack only the named FPCR flags into a control word, so a conversion does not
/// keep every other FPCR flag live.
pub fn emit_pack_fpcr_flags(ctx: &mut ArmEmitterContext, flags: &[FpState]) -> OperandId {
    let mut fpcr = ctx.ctx.const_i32(0);
    for &flag in flags {
        let value = get_fp_flag(ctx, flag);
        let shift = ctx.ctx.const_i32(flag as i32);
        let shifted = ctx.ctx.shift_left(value, shift);
        fpcr = ctx.ctx.bitwise_or(fpcr, shifted);
    }
    fpcr
}

/// Convert 4 packed halves to 4 singles with `FCVT`/`FCVTL` semantics, including
/// the cumulative `FPSR.IOC` a signaling NaN raises.
///
/// `vector` holds the halves in its low 64 bits and `halves` is the same 64 bits
/// as an I64. The conversion is exact, so only `FPCR.AHP` and `FPCR.DN` can
/// change the result; with both clear it runs inline.
fn emit_half_to_single(
    ctx: &mut ArmEmitterContext,
    vector: OperandId,
    halves: OperandId,
) -> OperandId {
    let res = ctx.ctx.allocate_local(OperandType::V128);
    let lbl_soft = ctx.ctx.label();
    let lbl_done = ctx.ctx.label();

    let ahp = get_fp_flag(ctx, FpState::AhpFlag);
    let dn = get_fp_flag(ctx, FpState::DnFlag);
    let non_default = ctx.ctx.bitwise_or(ahp, dn);
    ctx.ctx
        .branch_if_true(lbl_soft, non_default, BasicBlockFrequency::Default);

    let converted = ctx.ctx.add_intrinsic(Intrinsic::X86_VCVTPH2PS, &[vector]);
    ctx.ctx.copy_to(res, converted);
    ctx.ctx.branch(lbl_done);

    ctx.ctx.mark_label(lbl_soft, BasicBlockFrequency::Cold);
    let fpcr = emit_pack_fpcr_flags(ctx, &[FpState::DnFlag, FpState::AhpFlag]);
    let converted = emit_native_call(
        ctx,
        soft_float::jit::fcvtl_f16x4_to_f32x4 as *const (),
        OperandType::V128,
        &[halves, fpcr],
    );
    ctx.ctx.copy_to(res, converted);

    ctx.ctx.mark_label(lbl_done, BasicBlockFrequency::Default);

    // Find signaling NaNs in all four halves at once. Adding 0x3FF to a 15-bit
    // magnitude sets bit 15 exactly when it exceeds infinity (0x7C00), without
    // carrying into the next half; a NaN with bit 9 clear is signaling.
    let magnitude_mask = ctx.ctx.const_i64(0x7FFF_7FFF_7FFF_7FFF);
    let magnitude = ctx.ctx.bitwise_and(halves, magnitude_mask);
    let to_bit15 = ctx.ctx.const_i64(0x03FF_03FF_03FF_03FF);
    let nan = ctx.ctx.add(magnitude, to_bit15);
    let bit15_to_bit9 = ctx.ctx.const_i32(6);
    let nan = ctx.ctx.shift_right_ui(nan, bit15_to_bit9);
    let not_quiet = ctx.ctx.bitwise_not(halves);
    let signaling = ctx.ctx.bitwise_and(nan, not_quiet);
    let quiet_bits = ctx.ctx.const_i64(0x0200_0200_0200_0200);
    let signaling = ctx.ctx.bitwise_and(signaling, quiet_bits);
    let zero = ctx.ctx.const_i64(0);
    let invalid = ctx.ctx.i_compare_not_equal(signaling, zero);
    // The alternative half-precision format has no NaNs.
    let ahp = get_fp_flag(ctx, FpState::AhpFlag);
    let one = ctx.ctx.const_i32(1);
    let ieee = ctx.ctx.bitwise_exclusive_or(ahp, one);
    let invalid = ctx.ctx.bitwise_and(invalid, ieee);
    emit_raise_fpsr_flag(ctx, FpState::IocFlag, invalid);

    res
}

/// Convert the 4 singles of `vector` to 4 halves with `FCVT`/`FCVTN` semantics,
/// accumulating the FPSR exceptions raised. The halves are returned in the low 64
/// bits; the high 64 bits are not part of the result.
///
/// Mirrors [`emit_half_to_single`]: when every FPCR mode flag that affects
/// narrowing (`UFE`, `RMode`, `FZ`, `DN`, `AHP`) is clear (default IEEE-754
/// round-to-nearest-even), runs inline via `X86_VCVTPS2PH(vector, 0)` (lowered
/// to pure SIMD Cranelift IR returning packed halves in the low 64 bits and the
/// exact raised FPSR bitmask in lane 2); otherwise branches to the cold
/// `fcvtn_f32x4_to_f16x4` helper.
fn emit_single_to_half(ctx: &mut ArmEmitterContext, vector: OperandId) -> OperandId {
    let res = ctx.ctx.allocate_local(OperandType::V128);
    let lbl_soft = ctx.ctx.label();
    let lbl_done = ctx.ctx.label();

    let mut non_default = get_fp_flag(ctx, FpState::UfeFlag);
    for flag in [
        FpState::RMode0Flag,
        FpState::RMode1Flag,
        FpState::FzFlag,
        FpState::DnFlag,
        FpState::AhpFlag,
    ] {
        let bit = get_fp_flag(ctx, flag);
        non_default = ctx.ctx.bitwise_or(non_default, bit);
    }
    ctx.ctx
        .branch_if_true(lbl_soft, non_default, BasicBlockFrequency::Default);

    let round_ctrl = ctx.ctx.const_i32(0);
    let converted = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_VCVTPS2PH, &[vector, round_ctrl]);
    ctx.ctx.copy_to(res, converted);
    ctx.ctx.branch(lbl_done);

    ctx.ctx.mark_label(lbl_soft, BasicBlockFrequency::Cold);
    // Every FPCR flag that affects the conversion.
    let fpcr = emit_pack_fpcr_flags(
        ctx,
        &[
            FpState::UfeFlag,
            FpState::RMode0Flag,
            FpState::RMode1Flag,
            FpState::FzFlag,
            FpState::DnFlag,
            FpState::AhpFlag,
        ],
    );
    let converted = emit_native_call(
        ctx,
        soft_float::jit::fcvtn_f32x4_to_f16x4 as *const (),
        OperandType::V128,
        &[vector, fpcr],
    );
    ctx.ctx.copy_to(res, converted);

    ctx.ctx.mark_label(lbl_done, BasicBlockFrequency::Default);

    let raised = ctx.ctx.vector_extract(OperandType::I32, res, 2);
    emit_raise_fpsr_flags(ctx, raised);

    res
}

// =========================================================================
// Fcvt_S -- Floating-point precision conversion (scalar)
// =========================================================================

pub fn emit_fcvt_s(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let opc = get_opc(ctx);

    if op.size == 0 && opc == 1 {
        // Single -> Double (SSE2 path)
        let n = get_vec(ctx, op.rn as i32);
        let zero = ctx.ctx.vector_zero();
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTSS2SD, &[zero, n]);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else if op.size == 1 && opc == 0 {
        // Double -> Single (SSE2 path)
        let n = get_vec(ctx, op.rn as i32);
        let zero = ctx.ctx.vector_zero();
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTSD2SS, &[zero, n]);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else if op.size == 0 && opc == 3 {
        // Single -> Half. The three zeroed lanes convert to zero and raise nothing.
        let rn = get_vec(ctx, op.rn as i32);
        let ne = ctx.ctx.vector_zero_upper96(rn);
        let res = emit_single_to_half(ctx, ne);
        let res = ctx.ctx.vector_zero_upper64(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else if op.size == 3 && opc == 0 {
        // Half -> Single. The three zeroed lanes convert to zero and raise nothing.
        let ne = emit_vector_extract_zx(ctx, op.rn, 0, 1);
        let vector = ctx.ctx.vector_create_scalar(ne);
        let res = emit_half_to_single(ctx, vector, ne);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else if op.size == 1 && opc == 3 {
        // Double -> Half (soft fallback)
        let rn = get_vec(ctx, op.rn as i32);
        let ne = ctx.ctx.vector_extract(OperandType::FP64, rn, 0);
        let res = emit_soft_float_call(ctx, "SoftFloat64_16.FPConvert", &[ne], 0);
        let res = ctx.ctx.zero_extend16(OperandType::I64, res);
        let zero = ctx.ctx.vector_zero();
        let d_val = emit_vector_insert(ctx, zero, res, 0, 1);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, d_val);
    } else if op.size == 3 && opc == 1 {
        // Half -> Double (soft fallback)
        let ne = emit_vector_extract_zx(ctx, op.rn, 0, 1);
        let res = emit_soft_float_call(ctx, "SoftFloat16_64.FPConvert", &[ne], 0);
        let zero = ctx.ctx.vector_zero();
        let d_val = ctx.ctx.vector_insert(zero, res, 0);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, d_val);
    }
    // else: invalid encoding, silently ignored (matches C# Debug.Assert)
}

// =========================================================================
// Fcvtas -- FP to Signed Int, Round to Nearest with Ties Away
// =========================================================================

pub fn emit_fcvtas_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_gp(ctx, fp_rounding_mode::TO_NEAREST_AWAY, false);
}

pub fn emit_fcvtas_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TO_NEAREST_AWAY, true);
}

pub fn emit_fcvtas_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TO_NEAREST_AWAY, false);
}

// =========================================================================
// Fcvtau -- FP to Unsigned Int, Round to Nearest with Ties Away
// =========================================================================

pub fn emit_fcvtau_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_gp(ctx, fp_rounding_mode::TO_NEAREST_AWAY, false);
}

pub fn emit_fcvtau_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TO_NEAREST_AWAY, true);
}

pub fn emit_fcvtau_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TO_NEAREST_AWAY, false);
}

// =========================================================================
// Fcvtl -- FP Convert Long (widen)
// =========================================================================

pub fn emit_fcvtl_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;

    if size_f == 1 {
        // f32 -> f64 (SSE2 path)
        let n = get_vec(ctx, op.rn as i32);
        let res = if op.is_simd128 {
            ctx.ctx.add_intrinsic(Intrinsic::X86_MOVHLPS, &[n, n])
        } else {
            n
        };
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTPS2PD, &[res]);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        // f16 -> f32 (`FCVTL2` converts the high half of the source)
        let n = get_vec(ctx, op.rn as i32);
        let (vector, part) = if op.is_simd128 {
            (ctx.ctx.add_intrinsic(Intrinsic::X86_MOVHLPS, &[n, n]), 1)
        } else {
            (n, 0)
        };
        let halves = ctx.ctx.vector_extract(OperandType::I64, n, part);
        let res = emit_half_to_single(ctx, vector, halves);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fcvtms -- FP to Signed Int, Round toward Minus Infinity
// =========================================================================

pub fn emit_fcvtms_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_gp(ctx, fp_rounding_mode::TOWARDS_MINUS_INFINITY, false);
}

pub fn emit_fcvtms_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TOWARDS_MINUS_INFINITY, true);
}

pub fn emit_fcvtms_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TOWARDS_MINUS_INFINITY, false);
}

// =========================================================================
// Fcvtmu -- FP to Unsigned Int, Round toward Minus Infinity
// =========================================================================

pub fn emit_fcvtmu_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_gp(ctx, fp_rounding_mode::TOWARDS_MINUS_INFINITY, false);
}

pub fn emit_fcvtmu_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TOWARDS_MINUS_INFINITY, true);
}

pub fn emit_fcvtmu_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TOWARDS_MINUS_INFINITY, false);
}

// =========================================================================
// Fcvtn -- FP Convert Narrow
// =========================================================================

pub fn emit_fcvtn_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;

    if size_f == 1 {
        // f64 -> f32 (SSE2 path)
        let d = get_vec(ctx, op.rd as i32);
        let mov_inst = if op.is_simd128 {
            Intrinsic::X86_MOVLHPS
        } else {
            Intrinsic::X86_MOVHLPS
        };

        let rn = get_vec(ctx, op.rn as i32);
        let n_int = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTPD2PS, &[rn]);
        let n_int = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_MOVLHPS, &[n_int, n_int]);

        let res = ctx.ctx.vector_zero_upper64(d);
        let res = ctx.ctx.add_intrinsic(mov_inst, &[res, n_int]);
        ctx.ctx.copy_to(d, res);
    } else {
        // f32 -> f16 (`FCVTN2` writes the high half and keeps the low half)
        let rn = get_vec(ctx, op.rn as i32);
        let halves = emit_single_to_half(ctx, rn);
        let d = get_vec(ctx, op.rd as i32);
        let res = if op.is_simd128 {
            ctx.ctx.add_intrinsic(Intrinsic::X86_MOVLHPS, &[d, halves])
        } else {
            ctx.ctx.vector_zero_upper64(halves)
        };
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fcvtns -- FP to Signed Int, Round to Nearest (Ties to Even)
// =========================================================================

pub fn emit_fcvtns_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_gp(ctx, fp_rounding_mode::TO_NEAREST, false);
}

pub fn emit_fcvtns_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TO_NEAREST, true);
}

pub fn emit_fcvtns_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TO_NEAREST, false);
}

// =========================================================================
// Fcvtnu -- FP to Unsigned Int, Round to Nearest (Ties to Even)
// =========================================================================

pub fn emit_fcvtnu_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_gp(ctx, fp_rounding_mode::TO_NEAREST, false);
}

pub fn emit_fcvtnu_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TO_NEAREST, true);
}

pub fn emit_fcvtnu_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TO_NEAREST, false);
}

// =========================================================================
// Fcvtps -- FP to Signed Int, Round toward Plus Infinity
// =========================================================================

pub fn emit_fcvtps_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_gp(ctx, fp_rounding_mode::TOWARDS_PLUS_INFINITY, false);
}

pub fn emit_fcvtps_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TOWARDS_PLUS_INFINITY, true);
}

pub fn emit_fcvtps_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TOWARDS_PLUS_INFINITY, false);
}

// =========================================================================
// Fcvtpu -- FP to Unsigned Int, Round toward Plus Infinity
// =========================================================================

pub fn emit_fcvtpu_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_gp(ctx, fp_rounding_mode::TOWARDS_PLUS_INFINITY, false);
}

pub fn emit_fcvtpu_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TOWARDS_PLUS_INFINITY, true);
}

pub fn emit_fcvtpu_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TOWARDS_PLUS_INFINITY, false);
}

// =========================================================================
// Fcvtxn -- FP Convert Narrow, Round to Odd
// =========================================================================

/// Convert the 2 doubles of `vector` to singles in the low 64 bits, rounding to
/// odd and accumulating the FPSR exceptions raised. The high 64 bits are not part
/// of the result.
fn emit_double_to_single_odd(ctx: &mut ArmEmitterContext, vector: OperandId) -> OperandId {
    // Rounding to odd ignores RMode.
    let fpcr = emit_pack_fpcr_flags(ctx, &[FpState::FzFlag, FpState::DnFlag]);
    let res = emit_native_call(
        ctx,
        soft_float::jit::fcvtxn_f64x2_to_f32x2 as *const (),
        OperandType::V128,
        &[vector, fpcr],
    );
    let raised = ctx.ctx.vector_extract(OperandType::I32, res, 2);
    emit_raise_fpsr_flags(ctx, raised);
    res
}

pub fn emit_fcvtxn_s(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    // Zero converts to zero without exceptions.
    let n = ctx.ctx.vector_zero_upper64(n);
    let single = emit_double_to_single_odd(ctx, n);
    let res = ctx.ctx.vector_zero_upper96(single);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

pub fn emit_fcvtxn_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let singles = emit_double_to_single_odd(ctx, n);
    let d = get_vec(ctx, op.rd as i32);
    let res = if op.is_simd128 {
        ctx.ctx.add_intrinsic(Intrinsic::X86_MOVLHPS, &[d, singles])
    } else {
        ctx.ctx.vector_zero_upper64(singles)
    };
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Fcvtzs -- FP to Signed Int, Round toward Zero
// =========================================================================

pub fn emit_fcvtzs_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_gp(ctx, fp_rounding_mode::TOWARDS_ZERO, false);
}

pub fn emit_fcvtzs_gp_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_gp(ctx, fp_rounding_mode::TOWARDS_ZERO, true);
}

pub fn emit_fcvtzs_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO, true);
}

pub fn emit_fcvtzs_s_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO, true);
}

pub fn emit_fcvtzs_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO, false);
}

pub fn emit_fcvtzs_v_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvts_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO, false);
}

// =========================================================================
// Fcvtzu -- FP to Unsigned Int, Round toward Zero
// =========================================================================

pub fn emit_fcvtzu_gp(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_gp(ctx, fp_rounding_mode::TOWARDS_ZERO, false);
}

pub fn emit_fcvtzu_gp_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_gp(ctx, fp_rounding_mode::TOWARDS_ZERO, true);
}

pub fn emit_fcvtzu_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO, true);
}

pub fn emit_fcvtzu_s_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO, true);
}

pub fn emit_fcvtzu_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO, false);
}

pub fn emit_fcvtzu_v_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse41_fcvtu_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO, false);
}

// =========================================================================
// Scvtf -- Signed Int to FP
// =========================================================================

pub fn emit_scvtf_gp(ctx: &mut ArmEmitterContext) {
    let cvt_op = read_simd_cvt_op(ctx);

    let mut res = get_int_or_zr(ctx, cvt_op.rn as i32);

    if cvt_op.register_size == RegisterSize::Int32 {
        res = ctx.ctx.sign_extend32(OperandType::I64, res);
    }

    res = emit_fp_convert(ctx, res, cvt_op.size, true);

    let zero = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(zero, res, 0);
    let d = get_vec(ctx, cvt_op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

pub fn emit_scvtf_gp_fixed(ctx: &mut ArmEmitterContext) {
    let cvt_op = read_simd_cvt_op(ctx);

    let mut res = get_int_or_zr(ctx, cvt_op.rn as i32);

    if cvt_op.register_size == RegisterSize::Int32 {
        res = ctx.ctx.sign_extend32(OperandType::I64, res);
    }

    let res = emit_fp_convert(ctx, res, cvt_op.size, true);
    let fp_ty = if cvt_op.size == 0 {
        OperandType::FP32
    } else {
        OperandType::FP64
    };
    let zero = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(zero, res, 0);
    // Apply the fixed-point scale (2^-fbits) on lane 0 in the vector domain.
    let exp = -i32::try_from(cvt_op.fbits).unwrap_or(i32::MAX);
    let d_val = emit_fbits_lane0_scale(ctx, d_val, exp, fp_ty);
    let d = get_vec(ctx, cvt_op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar integer -> FP convert (`SCVTF`/`UCVTF Sd,Sn` / `Dd,Dn`): read the
/// integer from lane 0 of `Rn` at the size width, convert with the IR's native
/// `fcvt_from_sint`/`fcvt_from_uint`, and write it to lane 0 of `Rd` (the zeroed
/// base clears the upper bits, as scalar writes require).
///
/// This uses the native convert IR ops -- the same path the GP-register forms
/// (`emit_scvtf_gp`/`emit_ucvtf_gp`) use -- rather than the SSE2 intrinsic path,
/// whose X86 intrinsics the Cranelift backend lowers as a pass-through of the
/// source operand (the `Instruction::Extended` arm), which would leave the
/// integer bits unconverted.
fn emit_cvtf_scalar_int(ctx: &mut ArmEmitterContext, signed: bool) {
    let op = read_simd_op(ctx);
    let (int_ty, fp_ty) = if op.size & 1 == 0 {
        (OperandType::I32, OperandType::FP32)
    } else {
        (OperandType::I64, OperandType::FP64)
    };
    let n = get_vec(ctx, op.rn as i32);
    let int_val = ctx.ctx.vector_extract(int_ty, n, 0);
    let res = if signed {
        ctx.ctx.convert_to_fp(fp_ty, int_val)
    } else {
        ctx.ctx.convert_to_fp_ui(fp_ty, int_val)
    };
    let zero = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(zero, res, 0);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

pub fn emit_scvtf_s(ctx: &mut ArmEmitterContext) {
    emit_cvtf_scalar_int(ctx, true);
}

pub fn emit_scvtf_s_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse2_scvtf_op(ctx, true);
}

pub fn emit_scvtf_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_scvtf_op(ctx, false);
}

pub fn emit_scvtf_v_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse2_scvtf_op(ctx, false);
}

// =========================================================================
// Ucvtf -- Unsigned Int to FP
// =========================================================================

pub fn emit_ucvtf_gp(ctx: &mut ArmEmitterContext) {
    let cvt_op = read_simd_cvt_op(ctx);

    let res = get_int_or_zr(ctx, cvt_op.rn as i32);
    let res = emit_fp_convert(ctx, res, cvt_op.size, false);

    let zero = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(zero, res, 0);
    let d = get_vec(ctx, cvt_op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

pub fn emit_ucvtf_gp_fixed(ctx: &mut ArmEmitterContext) {
    let cvt_op = read_simd_cvt_op(ctx);

    let res = get_int_or_zr(ctx, cvt_op.rn as i32);
    let res = emit_fp_convert(ctx, res, cvt_op.size, false);
    let fp_ty = if cvt_op.size == 0 {
        OperandType::FP32
    } else {
        OperandType::FP64
    };
    let zero = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(zero, res, 0);
    // Apply the fixed-point scale (2^-fbits) on lane 0 in the vector domain.
    let exp = -i32::try_from(cvt_op.fbits).unwrap_or(i32::MAX);
    let d_val = emit_fbits_lane0_scale(ctx, d_val, exp, fp_ty);
    let d = get_vec(ctx, cvt_op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

pub fn emit_ucvtf_s(ctx: &mut ArmEmitterContext) {
    emit_cvtf_scalar_int(ctx, false);
}

pub fn emit_ucvtf_s_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse2_ucvtf_op(ctx, true);
}

pub fn emit_ucvtf_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_ucvtf_op(ctx, false);
}

pub fn emit_ucvtf_v_fixed(ctx: &mut ArmEmitterContext) {
    emit_sse2_ucvtf_op(ctx, false);
}

// =========================================================================
// Private helpers -- fixed-point scaling
// =========================================================================

/// Multiply lane 0 of the FP vector `vec` (lane type `fp_ty`) by `2^exp` (`exp`
/// may be negative -- the int->FP scale-down), and return the resulting vector.
/// Relocation-free: the scale is built as an integer-immediate scalar in a vector
/// (the proven `x86_get_scalar_*` idiom) and applied with the scalar-FP multiply
/// intrinsic (the same `MULSS`/`MULSD` path `FMUL Sd`/`Dd` uses). `2^exp` is exact
/// for the supported `fbits` range (a power of two). A Cranelift FP constant would
/// instead lower to a rodata-pool load needing a relocation, which the JIT's
/// `compile_with_isa` discards -- reading a bad address and faulting.
fn emit_fbits_lane0_scale(
    ctx: &mut ArmEmitterContext,
    vec: OperandId,
    exp: i32,
    fp_ty: OperandType,
) -> OperandId {
    if exp == 0 {
        return vec;
    }
    // Build the scale in lane 0 via an I64 immediate moved into a vector (`movq`);
    // a narrow I32 `scalar_to_vector` has no x64 lowering. For the FP32 case the
    // f32 bit pattern sits in the low 32 bits (the upper lane is an unused 0).
    if fp_ty == OperandType::FP32 {
        let s = x86_get_scalar_i64(ctx, i64::from(2.0_f32.powi(exp).to_bits()));
        ctx.ctx.add_intrinsic(Intrinsic::X86_MULSS, &[vec, s])
    } else {
        let bits = i64::from_ne_bytes(2.0_f64.powi(exp).to_bits().to_ne_bytes());
        let s = x86_get_scalar_i64(ctx, bits);
        ctx.ctx.add_intrinsic(Intrinsic::X86_MULSD, &[vec, s])
    }
}

/// Convert an integer operand to FP (signed or unsigned).
fn emit_fp_convert(
    ctx: &mut ArmEmitterContext,
    value: OperandId,
    size: u32,
    signed: bool,
) -> OperandId {
    let ty = if size == 0 {
        OperandType::FP32
    } else {
        OperandType::FP64
    };
    if signed {
        ctx.ctx.convert_to_fp(ty, value)
    } else {
        ctx.ctx.convert_to_fp_ui(ty, value)
    }
}

/// Extract a long (I64) or int (I32) from a vector lane.
fn emit_vector_long_extract(
    ctx: &mut ArmEmitterContext,
    reg: u32,
    index: u32,
    size: u32,
) -> OperandId {
    let ty = if size == 3 {
        OperandType::I64
    } else {
        OperandType::I32
    };
    let vec = get_vec(ctx, reg as i32);
    ctx.ctx.vector_extract(ty, vec, index as i32)
}

// =========================================================================
// SSE2 helpers -- Int64 <-> Double conversion
// =========================================================================

/// SSE2 convert double vector to int64 vector.
pub fn emit_sse2_cvt_double_to_int64_op_f(
    ctx: &mut ArmEmitterContext,
    op_f: OperandId,
    scalar: bool,
) -> OperandId {
    let long_l = ctx.ctx.add_intrinsic_long(Intrinsic::X86_CVTSD2SI, &[op_f]);
    let mut res = ctx.ctx.vector_create_scalar(long_l);

    if !scalar {
        let op_fh = ctx.ctx.add_intrinsic(Intrinsic::X86_MOVHLPS, &[res, op_f]);
        let long_h = ctx
            .ctx
            .add_intrinsic_long(Intrinsic::X86_CVTSD2SI, &[op_fh]);
        let res_h = ctx.ctx.vector_create_scalar(long_h);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_MOVLHPS, &[res, res_h]);
    }

    res
}

/// SSE2 convert int64 vector to double vector.
fn emit_sse2_cvt_int64_to_double_op(
    ctx: &mut ArmEmitterContext,
    op: OperandId,
    scalar: bool,
) -> OperandId {
    let long_l = ctx.ctx.add_intrinsic_long(Intrinsic::X86_CVTSI2SI, &[op]);
    let zero = ctx.ctx.vector_zero();
    let mut res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_CVTSI2SD, &[zero, long_l]);

    if !scalar {
        let op_h = ctx.ctx.add_intrinsic(Intrinsic::X86_MOVHLPS, &[res, op]);
        let long_h = ctx.ctx.add_intrinsic_long(Intrinsic::X86_CVTSI2SI, &[op_h]);
        let res_h = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CVTSI2SD, &[res, long_h]);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_MOVLHPS, &[res, res_h]);
    }

    res
}

// =========================================================================
// SSE2 Scvtf (signed int-to-float)
// =========================================================================

fn emit_sse2_scvtf_op(ctx: &mut ArmEmitterContext, scalar: bool) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTDQ2PS, &[n]);

        if is_fixed_point(ctx) {
            let fbits = get_fbits(ctx);
            // 1f / MathF.Pow(2f, fBits)
            let fp_scaled = 0x3F80_0000_i32 - fbits as i32 * 0x0080_0000;
            let fp_scaled_mask = if scalar {
                x86_get_scalar_i32(ctx, fp_scaled)
            } else {
                x86_get_all_elements_i32(ctx, fp_scaled)
            };
            res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MULPS, &[res, fp_scaled_mask]);
        }

        if scalar {
            res = ctx.ctx.vector_zero_upper96(res);
        } else if op.is_simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let mut res = emit_sse2_cvt_int64_to_double_op(ctx, n, scalar);

        if is_fixed_point(ctx) {
            let fbits = get_fbits(ctx);
            // 1d / Math.Pow(2d, fBits)
            let fp_scaled = 0x3FF0_0000_0000_0000_i64 - i64::from(fbits) * 0x0010_0000_0000_0000;
            let fp_scaled_mask = if scalar {
                x86_get_scalar_i64(ctx, fp_scaled)
            } else {
                x86_get_all_elements_i64(ctx, fp_scaled)
            };
            res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MULPD, &[res, fp_scaled_mask]);
        }

        if scalar {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// SSE2 Ucvtf (unsigned int-to-float)
// =========================================================================

fn emit_sse2_ucvtf_op(ctx: &mut ArmEmitterContext, scalar: bool) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        // 65536.0f (1 << 16)
        let mask = if scalar {
            x86_get_scalar_i32(ctx, 0x4780_0000)
        } else {
            x86_get_all_elements_i32(ctx, 0x4780_0000)
        };

        let c16 = ctx.ctx.const_i32(16);
        let hi = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[n, c16]);
        let hi = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTDQ2PS, &[hi]);
        let hi = ctx.ctx.add_intrinsic(Intrinsic::X86_MULPS, &[hi, mask]);

        let lo = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLD, &[n, c16]);
        let lo = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[lo, c16]);
        let lo = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTDQ2PS, &[lo]);

        let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_ADDPS, &[hi, lo]);

        if is_fixed_point(ctx) {
            let fbits = get_fbits(ctx);
            let fp_scaled = 0x3F80_0000_i32 - fbits as i32 * 0x0080_0000;
            let fp_scaled_mask = if scalar {
                x86_get_scalar_i32(ctx, fp_scaled)
            } else {
                x86_get_all_elements_i32(ctx, fp_scaled)
            };
            res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MULPS, &[res, fp_scaled_mask]);
        }

        if scalar {
            res = ctx.ctx.vector_zero_upper96(res);
        } else if op.is_simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        // 4294967296.0d (1L << 32)
        let mask = if scalar {
            x86_get_scalar_i64(ctx, 0x41F0_0000_0000_0000)
        } else {
            x86_get_all_elements_i64(ctx, 0x41F0_0000_0000_0000)
        };

        let c32 = ctx.ctx.const_i32(32);
        let hi = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLQ, &[n, c32]);
        let hi = emit_sse2_cvt_int64_to_double_op(ctx, hi, scalar);
        let hi = ctx.ctx.add_intrinsic(Intrinsic::X86_MULPD, &[hi, mask]);

        let lo = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLQ, &[n, c32]);
        let lo = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLQ, &[lo, c32]);
        let lo = emit_sse2_cvt_int64_to_double_op(ctx, lo, scalar);

        let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_ADDPD, &[hi, lo]);

        if is_fixed_point(ctx) {
            let fbits = get_fbits(ctx);
            let fp_scaled = 0x3FF0_0000_0000_0000_i64 - i64::from(fbits) * 0x0010_0000_0000_0000;
            let fp_scaled_mask = if scalar {
                x86_get_scalar_i64(ctx, fp_scaled)
            } else {
                x86_get_all_elements_i64(ctx, fp_scaled)
            };
            res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MULPD, &[res, fp_scaled_mask]);
        }

        if scalar {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// SSE4.1 Fcvts (FP-to-signed-int, vector/scalar)
// =========================================================================

fn emit_sse41_fcvts_op_f(ctx: &mut ArmEmitterContext, round_mode: u32, scalar: bool) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        // f32 path
        let ord_q = ctx.ctx.const_i32(cmp_condition::ORDERED_Q);
        let mut n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_CMPPS, &[n, n, ord_q]);
        n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n]);

        if is_fixed_point(ctx) {
            let fbits = get_fbits(ctx);
            let fp_scaled = 0x3F80_0000_i32 + fbits as i32 * 0x0080_0000;
            let fp_scaled_mask = if scalar {
                x86_get_scalar_i32(ctx, fp_scaled)
            } else {
                x86_get_all_elements_i32(ctx, fp_scaled)
            };
            n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MULPS, &[n_res, fp_scaled_mask]);
        }

        if round_mode != fp_rounding_mode::TO_NEAREST_AWAY {
            let rc = ctx.ctx.const_i32(x86_get_round_control(round_mode));
            n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_ROUNDPS, &[n_res, rc]);
        } else {
            n_res = emit_sse41_round_to_nearest_with_ties_to_away_op_f(ctx, n_res, scalar);
        }

        let n_int = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTPS2DQ, &[n_res]);

        // 2.14748365E9f (2147483648)
        let fp_max_val_mask = if scalar {
            x86_get_scalar_i32(ctx, 0x4F00_0000)
        } else {
            x86_get_all_elements_i32(ctx, 0x4F00_0000)
        };

        let not_lt = ctx.ctx.const_i32(cmp_condition::NOT_LESS_THAN);
        n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPS, &[n_res, fp_max_val_mask, not_lt]);

        let mut d_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n_int, n_res]);

        if scalar {
            d_res = ctx.ctx.vector_zero_upper96(d_res);
        } else if op.is_simd64 {
            d_res = ctx.ctx.vector_zero_upper64(d_res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, d_res);
    } else {
        // f64 path
        let ord_q = ctx.ctx.const_i32(cmp_condition::ORDERED_Q);
        let mut n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_CMPPD, &[n, n, ord_q]);
        n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n]);

        if is_fixed_point(ctx) {
            let fbits = get_fbits(ctx);
            let fp_scaled = 0x3FF0_0000_0000_0000_i64 + i64::from(fbits) * 0x0010_0000_0000_0000;
            let fp_scaled_mask = if scalar {
                x86_get_scalar_i64(ctx, fp_scaled)
            } else {
                x86_get_all_elements_i64(ctx, fp_scaled)
            };
            n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MULPD, &[n_res, fp_scaled_mask]);
        }

        if round_mode != fp_rounding_mode::TO_NEAREST_AWAY {
            let rc = ctx.ctx.const_i32(x86_get_round_control(round_mode));
            n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_ROUNDPD, &[n_res, rc]);
        } else {
            n_res = emit_sse41_round_to_nearest_with_ties_to_away_op_f(ctx, n_res, scalar);
        }

        let n_long = emit_sse2_cvt_double_to_int64_op_f(ctx, n_res, scalar);

        // 9.2233720368547760E18d (9223372036854775808)
        let fp_max_val_mask = if scalar {
            x86_get_scalar_i64(ctx, 0x43E0_0000_0000_0000)
        } else {
            x86_get_all_elements_i64(ctx, 0x43E0_0000_0000_0000)
        };

        let not_lt = ctx.ctx.const_i32(cmp_condition::NOT_LESS_THAN);
        n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPD, &[n_res, fp_max_val_mask, not_lt]);

        let mut d_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n_long, n_res]);

        if scalar {
            d_res = ctx.ctx.vector_zero_upper64(d_res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, d_res);
    }
}

// =========================================================================
// SSE4.1 Fcvtu (FP-to-unsigned-int, vector/scalar)
// =========================================================================

fn emit_sse41_fcvtu_op_f(ctx: &mut ArmEmitterContext, round_mode: u32, scalar: bool) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        // f32 path
        let ord_q = ctx.ctx.const_i32(cmp_condition::ORDERED_Q);
        let mut n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_CMPPS, &[n, n, ord_q]);
        n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n]);

        if is_fixed_point(ctx) {
            let fbits = get_fbits(ctx);
            let fp_scaled = 0x3F80_0000_i32 + fbits as i32 * 0x0080_0000;
            let fp_scaled_mask = if scalar {
                x86_get_scalar_i32(ctx, fp_scaled)
            } else {
                x86_get_all_elements_i32(ctx, fp_scaled)
            };
            n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MULPS, &[n_res, fp_scaled_mask]);
        }

        if round_mode != fp_rounding_mode::TO_NEAREST_AWAY {
            let rc = ctx.ctx.const_i32(x86_get_round_control(round_mode));
            n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_ROUNDPS, &[n_res, rc]);
        } else {
            n_res = emit_sse41_round_to_nearest_with_ties_to_away_op_f(ctx, n_res, scalar);
        }

        let zero = ctx.ctx.vector_zero();

        let not_lte = ctx.ctx.const_i32(cmp_condition::NOT_LESS_THAN_OR_EQUAL);
        let n_cmp = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPS, &[n_res, zero, not_lte]);
        n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);

        // 2.14748365E9f (2147483648)
        let fp_max_val_mask = if scalar {
            x86_get_scalar_i32(ctx, 0x4F00_0000)
        } else {
            x86_get_all_elements_i32(ctx, 0x4F00_0000)
        };

        let n_int = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTPS2DQ, &[n_res]);

        n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_SUBPS, &[n_res, fp_max_val_mask]);

        let n_cmp = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPS, &[n_res, zero, not_lte]);
        n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);

        let n_int2 = ctx.ctx.add_intrinsic(Intrinsic::X86_CVTPS2DQ, &[n_res]);

        let not_lt = ctx.ctx.const_i32(cmp_condition::NOT_LESS_THAN);
        n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPS, &[n_res, fp_max_val_mask, not_lt]);

        let mut d_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n_int2, n_res]);
        d_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[d_res, n_int]);

        if scalar {
            d_res = ctx.ctx.vector_zero_upper96(d_res);
        } else if op.is_simd64 {
            d_res = ctx.ctx.vector_zero_upper64(d_res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, d_res);
    } else {
        // f64 path
        let ord_q = ctx.ctx.const_i32(cmp_condition::ORDERED_Q);
        let mut n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_CMPPD, &[n, n, ord_q]);
        n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n]);

        if is_fixed_point(ctx) {
            let fbits = get_fbits(ctx);
            let fp_scaled = 0x3FF0_0000_0000_0000_i64 + i64::from(fbits) * 0x0010_0000_0000_0000;
            let fp_scaled_mask = if scalar {
                x86_get_scalar_i64(ctx, fp_scaled)
            } else {
                x86_get_all_elements_i64(ctx, fp_scaled)
            };
            n_res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MULPD, &[n_res, fp_scaled_mask]);
        }

        if round_mode != fp_rounding_mode::TO_NEAREST_AWAY {
            let rc = ctx.ctx.const_i32(x86_get_round_control(round_mode));
            n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_ROUNDPD, &[n_res, rc]);
        } else {
            n_res = emit_sse41_round_to_nearest_with_ties_to_away_op_f(ctx, n_res, scalar);
        }

        let zero = ctx.ctx.vector_zero();

        let not_lte = ctx.ctx.const_i32(cmp_condition::NOT_LESS_THAN_OR_EQUAL);
        let n_cmp = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPD, &[n_res, zero, not_lte]);
        n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);

        // 9.2233720368547760E18d (9223372036854775808)
        let fp_max_val_mask = if scalar {
            x86_get_scalar_i64(ctx, 0x43E0_0000_0000_0000)
        } else {
            x86_get_all_elements_i64(ctx, 0x43E0_0000_0000_0000)
        };

        let n_long = emit_sse2_cvt_double_to_int64_op_f(ctx, n_res, scalar);

        n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_SUBPD, &[n_res, fp_max_val_mask]);

        let n_cmp = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPD, &[n_res, zero, not_lte]);
        n_res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n_res, n_cmp]);

        let n_long2 = emit_sse2_cvt_double_to_int64_op_f(ctx, n_res, scalar);

        let not_lt = ctx.ctx.const_i32(cmp_condition::NOT_LESS_THAN);
        n_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPD, &[n_res, fp_max_val_mask, not_lt]);

        let mut d_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PXOR, &[n_long2, n_res]);
        d_res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PADDQ, &[d_res, n_long]);

        if scalar {
            d_res = ctx.ctx.vector_zero_upper64(d_res);
        }

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, d_res);
    }
}

// =========================================================================
// Fcvts_Gp / Fcvtu_Gp (FP-to-int, scalar to GP register)
// =========================================================================

fn emit_sse41_fcvts_gp(ctx: &mut ArmEmitterContext, round_mode: u32, is_fixed: bool) {
    emit_fcvt_gp(ctx, round_mode, is_fixed, true);
}

fn emit_sse41_fcvtu_gp(ctx: &mut ArmEmitterContext, round_mode: u32, is_fixed: bool) {
    emit_fcvt_gp(ctx, round_mode, is_fixed, false);
}

/// Convert the scalar floating-point value in lane 0 of `Rn` to a signed or
/// unsigned integer in the general-purpose register `Rd`, with the given
/// `round_mode` and optional fixed-point `fbits` scaling.
///
/// Uses Cranelift's native saturating FP-to-int conversion (`fcvt_to_sint_sat` /
/// `fcvt_to_uint_sat`): the value is rounded per the mode, then converted with
/// truncation toward zero and `AArch64` saturation (out-of-range clamps to the
/// integer min/max, NaN maps to 0). This replaces the SSE compare / round /
/// `CVTSS2SI` + overflow-XOR sequence the C# x86 backend uses (which relies on
/// x86's INT_MIN-on-overflow `CVTSS2SI` semantics); the native op yields the
/// exact `AArch64` `FCVTxS` / `FCVTxU` result directly.
fn emit_fcvt_gp(ctx: &mut ArmEmitterContext, round_mode: u32, is_fixed: bool, signed: bool) {
    let cvt_op = read_simd_cvt_op(ctx);
    let fp_ty = if cvt_op.size == 0 {
        OperandType::FP32
    } else {
        OperandType::FP64
    };

    let n = get_vec(ctx, cvt_op.rn as i32);
    // Fixed-point: scale lane 0 by 2^fbits (in the vector domain) before the
    // truncating conversion.
    let scaled = if is_fixed {
        let exp = i32::try_from(cvt_op.fbits).unwrap_or(i32::MAX);
        emit_fbits_lane0_scale(ctx, n, exp, fp_ty)
    } else {
        n
    };
    let mut val = ctx.ctx.vector_extract(fp_ty, scaled, 0);
    val = ctx.ctx.fp_round(val, round_mode);

    let int_ty = if cvt_op.register_size == RegisterSize::Int32 {
        OperandType::I32
    } else {
        OperandType::I64
    };
    let res = if signed {
        ctx.ctx.convert_to_sint_sat(int_ty, val)
    } else {
        ctx.ctx.convert_to_uint_sat(int_ty, val)
    };

    set_int_or_zr(ctx, cvt_op.rd as i32, res);
}
