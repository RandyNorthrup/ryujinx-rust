// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD shift instruction emitters (A64).
//!
//! Mirrors the C# `InstEmitSimdShift` class. Implements immediate and
//! register-variable shift operations (SHL, SHR, SRI, SLI, SSHL, USHL,
//! saturating and rounding variants, widen/narrow variants).
//!
//! ARM64 (AdvSimd) fast-paths are skipped; GFNI paths are skipped.
//! SSE2/SSSE3/SSE4.1 fast-paths are ported where available.

#![allow(
    dead_code,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::needless_type_cast,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::zero_prefixed_literal
)]

use crate::decoders::RegisterSize;
use crate::intermediate_repr::{
    BasicBlockFrequency, Comparison, Intrinsic, OperandId, OperandType,
};
use crate::state::FpState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_vec, set_fp_flag};
use super::inst_emit_simd_helper::{
    EVEN_MASKS, X86_PADD_INSTRUCTION, X86_PMOVSXINSTRUCTION, X86_PMOVZX_INSTRUCTION,
    X86_PSLL_INSTRUCTION, X86_PSRA_INSTRUCTION, X86_PSRL_INSTRUCTION, emit_signed_sign_sat_q,
    emit_signed_src_sat_q, emit_unsigned_sign_sat_q, emit_unsigned_src_sat_q, emit_vector_extract,
    emit_vector_extract_sx, emit_vector_extract_zx, emit_vector_insert, get_imm_shl, get_imm_shr,
    x86_get_all_elements_i32, x86_get_all_elements_i64,
};

// =========================================================================
// Masks
// =========================================================================

static MASKS_SLI_SRI: [i64; 4] = [
    0x0101_0101_0101_0101_i64,
    0x0001_0001_0001_0001_i64,
    0x0000_0001_0000_0001_i64,
    0x0000_0000_0000_0001_i64,
];

// =========================================================================
// ShrImmFlags
// =========================================================================

const SHR_SCALAR: u32 = 1 << 0;
const SHR_SIGNED: u32 = 1 << 1;
const SHR_ROUND: u32 = 1 << 2;
const SHR_ACCUMULATE: u32 = 1 << 3;

const SHR_SCALAR_SX: u32 = SHR_SCALAR | SHR_SIGNED;
const SHR_SCALAR_ZX: u32 = SHR_SCALAR;
const SHR_VECTOR_SX: u32 = SHR_SIGNED;
const SHR_VECTOR_ZX: u32 = 0;

// =========================================================================
// ShrImmSaturatingNarrowFlags
// =========================================================================

const SAT_SCALAR: u32 = 1 << 0;
const SAT_SIGNED_SRC: u32 = 1 << 1;
const SAT_SIGNED_DST: u32 = 1 << 2;
const SAT_ROUND: u32 = 1 << 3;

const SAT_SCALAR_SX_SX: u32 = SAT_SCALAR | SAT_SIGNED_SRC | SAT_SIGNED_DST;
const SAT_SCALAR_SX_ZX: u32 = SAT_SCALAR | SAT_SIGNED_SRC;
const SAT_SCALAR_ZX_ZX: u32 = SAT_SCALAR;
const SAT_VECTOR_SX_SX: u32 = SAT_SIGNED_SRC | SAT_SIGNED_DST;
const SAT_VECTOR_SX_ZX: u32 = SAT_SIGNED_SRC;
const SAT_VECTOR_ZX_ZX: u32 = 0;

// =========================================================================
// ShlRegFlags
// =========================================================================

const SHL_NONE: u32 = 0;
const SHL_SCALAR: u32 = 1 << 0;
const SHL_SIGNED: u32 = 1 << 1;
const SHL_ROUND: u32 = 1 << 2;
const SHL_SATURATING: u32 = 1 << 3;

// =========================================================================
// Public emitters -- Rounding Shift Right Narrow
// =========================================================================

/// Emits the `RSHRN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_rshrn_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let shift = get_imm_shr(op) as i32;

    // SSSE3 fast path
    if size < 3 {
        let round_const = 1_i64 << (shift - 1);

        let d = get_vec(ctx, rd as i32);
        let n = get_vec(ctx, rn as i32);

        let d_low = ctx.ctx.vector_zero_upper64(d);

        let mask = match size + 1 {
            1 => x86_get_all_elements_i32(ctx, (round_const as i32).wrapping_mul(0x0001_0001)),
            2 => x86_get_all_elements_i32(ctx, round_const as i32),
            3 => x86_get_all_elements_i64(ctx, round_const),
            _ => unreachable!(),
        };

        let add_inst = X86_PADD_INSTRUCTION[(size + 1) as usize];
        let res = ctx.ctx.add_intrinsic(add_inst, &[n, mask]);

        let srl_inst = X86_PSRL_INSTRUCTION[(size + 1) as usize];
        let shift_c = ctx.ctx.const_i32(shift);
        let res = ctx.ctx.add_intrinsic(srl_inst, &[res, shift_c]);

        let mask2 = x86_get_all_elements_i64(ctx, EVEN_MASKS[size as usize]);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[res, mask2]);

        let mov_inst = if reg_size == RegisterSize::Simd128 {
            Intrinsic::X86_MOVLHPS
        } else {
            Intrinsic::X86_MOVHLPS
        };
        let res = ctx.ctx.add_intrinsic(mov_inst, &[d_low, res]);

        let d_dst = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d_dst, res);
    } else {
        emit_vector_shr_imm_narrow_op_zx(ctx, true);
    }
}

// =========================================================================
// SHL (scalar / vector)
// =========================================================================

/// Emits the `SHL` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_shl_s(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let shift = get_imm_shl(op) as i32;

    let n = emit_vector_extract_zx(ctx, rn, 0, size);
    let shift_c = ctx.ctx.const_i32(shift);
    let result = ctx.ctx.shift_left(n, shift_c);
    let z = ctx.ctx.vector_zero();
    let d_val = emit_vector_insert(ctx, z, result, 0, size);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Emits the `SHL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_shl_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let shift = get_imm_shl(op);
    let e_size = 8_u32 << size;

    if shift >= e_size {
        // Shift amount >= element size: result is zero (or keep lower half)
        if reg_size == RegisterSize::Simd64 {
            let d_vec = get_vec(ctx, rd as i32);
            let res = ctx.ctx.vector_zero_upper64(d_vec);
            let d = get_vec(ctx, rd as i32);
            ctx.ctx.copy_to(d, res);
        }
    } else if size > 0 {
        // SSE2 fast path for 16/32/64-bit elements
        let n = get_vec(ctx, rn as i32);
        let sll_inst = X86_PSLL_INSTRUCTION[size as usize];
        let shift_c = ctx.ctx.const_i32(shift as i32);
        let mut res = ctx.ctx.add_intrinsic(sll_inst, &[n, shift_c]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        // SSE2 has no byte shift: shift 16-bit elements, then clear the bits that
        // crossed over from the lower byte of each.
        let n = get_vec(ctx, rn as i32);
        let shift_c = ctx.ctx.const_i32(shift as i32);
        let shifted = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLW, &[n, shift_c]);
        let mask = x86_get_all_elements_i32(ctx, i32::from_ne_bytes([0xFF_u8 << shift; 4]));
        let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[shifted, mask]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// SHLL (vector)
// =========================================================================

/// Emits the `SHLL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_shll_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let shift = (8_i32) << size;

    // SSE4.1 fast path
    {
        let mut n = get_vec(ctx, rn as i32);

        if reg_size == RegisterSize::Simd128 {
            let eight = ctx.ctx.const_i32(8);
            n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[n, eight]);
        }

        let movsx_inst = X86_PMOVSXINSTRUCTION[size as usize];
        let res = ctx.ctx.add_intrinsic(movsx_inst, &[n]);

        let sll_inst = X86_PSLL_INSTRUCTION[(size + 1) as usize];
        let shift_c = ctx.ctx.const_i32(shift);
        let res = ctx.ctx.add_intrinsic(sll_inst, &[res, shift_c]);

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// SHRN (vector)
// =========================================================================

/// Emits the `SHRN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_shrn_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let shift = get_imm_shr(op) as i32;

    // SSSE3 fast path
    if size < 3 {
        let d = get_vec(ctx, rd as i32);
        let n = get_vec(ctx, rn as i32);

        let d_low = ctx.ctx.vector_zero_upper64(d);

        let srl_inst = X86_PSRL_INSTRUCTION[(size + 1) as usize];
        let shift_c = ctx.ctx.const_i32(shift);
        let n_shifted = ctx.ctx.add_intrinsic(srl_inst, &[n, shift_c]);

        let mask = x86_get_all_elements_i64(ctx, EVEN_MASKS[size as usize]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSHUFB, &[n_shifted, mask]);

        let mov_inst = if reg_size == RegisterSize::Simd128 {
            Intrinsic::X86_MOVLHPS
        } else {
            Intrinsic::X86_MOVHLPS
        };
        let res = ctx.ctx.add_intrinsic(mov_inst, &[d_low, res]);

        let d_dst = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d_dst, res);
    } else {
        emit_vector_shr_imm_narrow_op_zx(ctx, false);
    }
}

// =========================================================================
// SLI (scalar / vector)
// =========================================================================

/// Emits the `SLI` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sli_s(ctx: &mut ArmEmitterContext) {
    emit_sli(ctx, true);
}

/// Emits the `SLI` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sli_v(ctx: &mut ArmEmitterContext) {
    emit_sli(ctx, false);
}

// =========================================================================
// SRI (scalar / vector)
// =========================================================================

/// Emits the `SRI` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sri_s(ctx: &mut ArmEmitterContext) {
    emit_sri(ctx, true);
}

/// Emits the `SRI` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sri_v(ctx: &mut ArmEmitterContext) {
    emit_sri(ctx, false);
}

// =========================================================================
// SQRSHL (vector)
// =========================================================================

/// Emits the `SQRSHL` (scalar, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrshl_s(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SCALAR | SHL_SIGNED | SHL_ROUND | SHL_SATURATING);
}

/// Emits the `SQRSHL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrshl_v(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SIGNED | SHL_ROUND | SHL_SATURATING);
}

// =========================================================================
// SQRSHRN (scalar / vector)
// =========================================================================

/// Emits the `SQRSHRN` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrshrn_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_ROUND | SAT_SCALAR_SX_SX);
}

/// Emits the `SQRSHRN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrshrn_v(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_ROUND | SAT_VECTOR_SX_SX);
}

// =========================================================================
// SQRSHRUN (scalar / vector)
// =========================================================================

/// Emits the `SQRSHRUN` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrshrun_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_ROUND | SAT_SCALAR_SX_ZX);
}

/// Emits the `SQRSHRUN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrshrun_v(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_ROUND | SAT_VECTOR_SX_ZX);
}

// =========================================================================
// SQSHL (vector / immediate)
// =========================================================================

/// Emits the `SQSHL` (scalar, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshl_s(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SCALAR | SHL_SIGNED | SHL_SATURATING);
}

/// Emits the `SQSHL` (vector, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshl_v(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SIGNED | SHL_SATURATING);
}

/// Emits the `SQSHL` (scalar, immediate) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshl_si(ctx: &mut ArmEmitterContext) {
    emit_shl_imm_op(ctx, true, SHL_SIGNED | SHL_SCALAR | SHL_SATURATING);
}

/// Emits the `SQSHL` (vector, immediate) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshl_vi(ctx: &mut ArmEmitterContext) {
    emit_shl_imm_op(ctx, true, SHL_SIGNED | SHL_SATURATING);
}

// =========================================================================
// SQSHRN (scalar / vector)
// =========================================================================

/// Emits the `SQSHRN` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshrn_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_SCALAR_SX_SX);
}

/// Emits the `SQSHRN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshrn_v(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_VECTOR_SX_SX);
}

// =========================================================================
// SQSHRUN (scalar / vector)
// =========================================================================

/// Emits the `SQSHRUN` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshrun_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_SCALAR_SX_ZX);
}

/// Emits the `SQSHRUN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshrun_v(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_VECTOR_SX_ZX);
}

// =========================================================================
// SRSHL (vector)
// =========================================================================

/// Emits the `SRSHL` (scalar, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_srshl_s(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SCALAR | SHL_SIGNED | SHL_ROUND);
}

/// Emits the `SRSHL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_srshl_v(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SIGNED | SHL_ROUND);
}

// =========================================================================
// SRSHR (scalar / vector)
// =========================================================================

/// Emits the `SRSHR` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_srshr_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_op(ctx, SHR_SCALAR_SX | SHR_ROUND);
}

/// Emits the `SRSHR` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_srshr_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size > 0 && size < 3 {
        // SSE2 fast path for 16/32-bit elements
        let shift = get_imm_shr(op) as i32;
        let e_size = (8_i32) << size;

        let n = get_vec(ctx, rn as i32);

        let sll_inst = X86_PSLL_INSTRUCTION[size as usize];
        let sll_c = ctx.ctx.const_i32(e_size - shift);
        let res = ctx.ctx.add_intrinsic(sll_inst, &[n, sll_c]);

        let srl_inst = X86_PSRL_INSTRUCTION[size as usize];
        let srl_c = ctx.ctx.const_i32(e_size - 1);
        let res = ctx.ctx.add_intrinsic(srl_inst, &[res, srl_c]);

        let sra_inst = X86_PSRA_INSTRUCTION[size as usize];
        let sra_c = ctx.ctx.const_i32(shift);
        let n_sra = ctx.ctx.add_intrinsic(sra_inst, &[n, sra_c]);

        let add_inst = X86_PADD_INSTRUCTION[size as usize];
        let mut res = ctx.ctx.add_intrinsic(add_inst, &[res, n_sra]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_shr_imm_op(ctx, SHR_VECTOR_SX | SHR_ROUND);
    }
}

// =========================================================================
// SRSRA (scalar / vector)
// =========================================================================

/// Emits the `SRSRA` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_srsra_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_op(ctx, SHR_SCALAR_SX | SHR_ROUND | SHR_ACCUMULATE);
}

/// Emits the `SRSRA` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_srsra_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size > 0 && size < 3 {
        let shift = get_imm_shr(op) as i32;
        let e_size = (8_i32) << size;

        let d = get_vec(ctx, rd as i32);
        let n = get_vec(ctx, rn as i32);

        let sll_inst = X86_PSLL_INSTRUCTION[size as usize];
        let sll_c = ctx.ctx.const_i32(e_size - shift);
        let res = ctx.ctx.add_intrinsic(sll_inst, &[n, sll_c]);

        let srl_inst = X86_PSRL_INSTRUCTION[size as usize];
        let srl_c = ctx.ctx.const_i32(e_size - 1);
        let res = ctx.ctx.add_intrinsic(srl_inst, &[res, srl_c]);

        let sra_inst = X86_PSRA_INSTRUCTION[size as usize];
        let sra_c = ctx.ctx.const_i32(shift);
        let n_sra = ctx.ctx.add_intrinsic(sra_inst, &[n, sra_c]);

        let add_inst = X86_PADD_INSTRUCTION[size as usize];
        let res = ctx.ctx.add_intrinsic(add_inst, &[res, n_sra]);
        let mut res = ctx.ctx.add_intrinsic(add_inst, &[res, d]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d_dst = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d_dst, res);
    } else {
        emit_shr_imm_op(ctx, SHR_VECTOR_SX | SHR_ROUND | SHR_ACCUMULATE);
    }
}

// =========================================================================
// SSHL (scalar / vector)
// =========================================================================

/// Emits the `SSHL` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sshl_s(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SCALAR | SHL_SIGNED);
}

/// Emits the `SSHL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sshl_v(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SIGNED);
}

// =========================================================================
// SSHLL (vector)
// =========================================================================

/// Emits the `SSHLL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sshll_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let shift = get_imm_shl(op) as i32;

    // SSE4.1 fast path
    {
        let mut n = get_vec(ctx, rn as i32);

        if reg_size == RegisterSize::Simd128 {
            let eight = ctx.ctx.const_i32(8);
            n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[n, eight]);
        }

        let movsx_inst = X86_PMOVSXINSTRUCTION[size as usize];
        let mut res = ctx.ctx.add_intrinsic(movsx_inst, &[n]);

        if shift != 0 {
            let sll_inst = X86_PSLL_INSTRUCTION[(size + 1) as usize];
            let shift_c = ctx.ctx.const_i32(shift);
            res = ctx.ctx.add_intrinsic(sll_inst, &[res, shift_c]);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// SSHR (scalar / vector)
// =========================================================================

/// Emits the `SSHR` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sshr_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_op(ctx, SHR_SCALAR_SX);
}

/// Emits the `SSHR` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sshr_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size > 0 && size < 3 {
        // SSE2 fast path for 16/32-bit (no PSRAQ for 64-bit)
        let shift = get_imm_shr(op) as i32;

        let n = get_vec(ctx, rn as i32);
        let sra_inst = X86_PSRA_INSTRUCTION[size as usize];
        let shift_c = ctx.ctx.const_i32(shift);
        let mut res = ctx.ctx.add_intrinsic(sra_inst, &[n, shift_c]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_shr_imm_op(ctx, SHR_VECTOR_SX);
    }
}

// =========================================================================
// SSRA (scalar / vector)
// =========================================================================

/// Emits the `SSRA` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ssra_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_op(ctx, SHR_SCALAR_SX | SHR_ACCUMULATE);
}

/// Emits the `SSRA` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ssra_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size > 0 && size < 3 {
        let shift = get_imm_shr(op) as i32;

        let d = get_vec(ctx, rd as i32);
        let n = get_vec(ctx, rn as i32);

        let sra_inst = X86_PSRA_INSTRUCTION[size as usize];
        let shift_c = ctx.ctx.const_i32(shift);
        let res = ctx.ctx.add_intrinsic(sra_inst, &[n, shift_c]);

        let add_inst = X86_PADD_INSTRUCTION[size as usize];
        let mut res = ctx.ctx.add_intrinsic(add_inst, &[res, d]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d_dst = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d_dst, res);
    } else {
        emit_shr_imm_op(ctx, SHR_VECTOR_SX | SHR_ACCUMULATE);
    }
}

// =========================================================================
// UQRSHL (vector)
// =========================================================================

/// Emits the `UQRSHL` (scalar, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqrshl_s(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SCALAR | SHL_ROUND | SHL_SATURATING);
}

/// Emits the `UQRSHL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqrshl_v(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_ROUND | SHL_SATURATING);
}

// =========================================================================
// UQRSHRN (scalar / vector)
// =========================================================================

/// Emits the `UQRSHRN` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqrshrn_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_ROUND | SAT_SCALAR_ZX_ZX);
}

/// Emits the `UQRSHRN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqrshrn_v(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_ROUND | SAT_VECTOR_ZX_ZX);
}

// =========================================================================
// UQSHL (vector)
// =========================================================================

/// Emits the `UQSHL` (scalar, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqshl_s(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SCALAR | SHL_SATURATING);
}

/// Emits the `UQSHL` (vector, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqshl_v(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SATURATING);
}

/// Emits the `UQSHL` (scalar, immediate) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqshl_si(ctx: &mut ArmEmitterContext) {
    emit_shl_imm_op(ctx, false, SHL_SCALAR | SHL_SATURATING);
}

/// Emits the `UQSHL` (vector, immediate) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqshl_vi(ctx: &mut ArmEmitterContext) {
    emit_shl_imm_op(ctx, false, SHL_SATURATING);
}

/// Emits the `SQSHLU` (scalar, immediate) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshlu_si(ctx: &mut ArmEmitterContext) {
    emit_shl_imm_op(ctx, false, SHL_SIGNED | SHL_SCALAR | SHL_SATURATING);
}

/// Emits the `SQSHLU` (vector, immediate) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqshlu_vi(ctx: &mut ArmEmitterContext) {
    emit_shl_imm_op(ctx, false, SHL_SIGNED | SHL_SATURATING);
}

// =========================================================================
// UQSHRN (scalar / vector)
// =========================================================================

/// Emits the `UQSHRN` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqshrn_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_SCALAR_ZX_ZX);
}

/// Emits the `UQSHRN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqshrn_v(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SAT_VECTOR_ZX_ZX);
}

// =========================================================================
// URSHL (vector)
// =========================================================================

/// Emits the `URSHL` (scalar, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_urshl_s(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SCALAR | SHL_ROUND);
}

/// Emits the `URSHL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_urshl_v(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_ROUND);
}

// =========================================================================
// URSHR (scalar / vector)
// =========================================================================

/// Emits the `URSHR` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_urshr_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_op(ctx, SHR_SCALAR_ZX | SHR_ROUND);
}

/// Emits the `URSHR` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_urshr_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size > 0 {
        let shift = get_imm_shr(op) as i32;
        let e_size = (8_i32) << size;

        let n = get_vec(ctx, rn as i32);

        let sll_inst = X86_PSLL_INSTRUCTION[size as usize];
        let sll_c = ctx.ctx.const_i32(e_size - shift);
        let res = ctx.ctx.add_intrinsic(sll_inst, &[n, sll_c]);

        let srl_inst = X86_PSRL_INSTRUCTION[size as usize];
        let srl_c = ctx.ctx.const_i32(e_size - 1);
        let res = ctx.ctx.add_intrinsic(srl_inst, &[res, srl_c]);

        let n_srl_c = ctx.ctx.const_i32(shift);
        let n_srl = ctx.ctx.add_intrinsic(srl_inst, &[n, n_srl_c]);

        let add_inst = X86_PADD_INSTRUCTION[size as usize];
        let mut res = ctx.ctx.add_intrinsic(add_inst, &[res, n_srl]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_shr_imm_op(ctx, SHR_VECTOR_ZX | SHR_ROUND);
    }
}

// =========================================================================
// URSRA (scalar / vector)
// =========================================================================

/// Emits the `URSRA` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ursra_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_op(ctx, SHR_SCALAR_ZX | SHR_ROUND | SHR_ACCUMULATE);
}

/// Emits the `URSRA` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ursra_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size > 0 {
        let shift = get_imm_shr(op) as i32;
        let e_size = (8_i32) << size;

        let d = get_vec(ctx, rd as i32);
        let n = get_vec(ctx, rn as i32);

        let sll_inst = X86_PSLL_INSTRUCTION[size as usize];
        let sll_c = ctx.ctx.const_i32(e_size - shift);
        let res = ctx.ctx.add_intrinsic(sll_inst, &[n, sll_c]);

        let srl_inst = X86_PSRL_INSTRUCTION[size as usize];
        let srl_c = ctx.ctx.const_i32(e_size - 1);
        let res = ctx.ctx.add_intrinsic(srl_inst, &[res, srl_c]);

        let n_srl_c = ctx.ctx.const_i32(shift);
        let n_srl = ctx.ctx.add_intrinsic(srl_inst, &[n, n_srl_c]);

        let add_inst = X86_PADD_INSTRUCTION[size as usize];
        let res = ctx.ctx.add_intrinsic(add_inst, &[res, n_srl]);
        let mut res = ctx.ctx.add_intrinsic(add_inst, &[res, d]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d_dst = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d_dst, res);
    } else {
        emit_shr_imm_op(ctx, SHR_VECTOR_ZX | SHR_ROUND | SHR_ACCUMULATE);
    }
}

// =========================================================================
// USHL (scalar / vector)
// =========================================================================

/// Emits the `USHL` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ushl_s(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_SCALAR);
}

/// Emits the `USHL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ushl_v(ctx: &mut ArmEmitterContext) {
    emit_shl_reg_op(ctx, SHL_NONE);
}

// =========================================================================
// USHLL (vector)
// =========================================================================

/// Emits the `USHLL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ushll_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let shift = get_imm_shl(op) as i32;

    // SSE4.1 fast path
    {
        let mut n = get_vec(ctx, rn as i32);

        if reg_size == RegisterSize::Simd128 {
            let eight = ctx.ctx.const_i32(8);
            n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[n, eight]);
        }

        let movzx_inst = X86_PMOVZX_INSTRUCTION[size as usize];
        let mut res = ctx.ctx.add_intrinsic(movzx_inst, &[n]);

        if shift != 0 {
            let sll_inst = X86_PSLL_INSTRUCTION[(size + 1) as usize];
            let shift_c = ctx.ctx.const_i32(shift);
            res = ctx.ctx.add_intrinsic(sll_inst, &[res, shift_c]);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// USHR (scalar / vector)
// =========================================================================

/// Emits the `USHR` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ushr_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_op(ctx, SHR_SCALAR_ZX);
}

/// Emits the `USHR` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ushr_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size > 0 {
        let shift = get_imm_shr(op) as i32;

        let n = get_vec(ctx, rn as i32);
        let srl_inst = X86_PSRL_INSTRUCTION[size as usize];
        let shift_c = ctx.ctx.const_i32(shift);
        let mut res = ctx.ctx.add_intrinsic(srl_inst, &[n, shift_c]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_shr_imm_op(ctx, SHR_VECTOR_ZX);
    }
}

// =========================================================================
// USRA (scalar / vector)
// =========================================================================

/// Emits the `USRA` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_usra_s(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_op(ctx, SHR_SCALAR_ZX | SHR_ACCUMULATE);
}

/// Emits the `USRA` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_usra_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size > 0 {
        let shift = get_imm_shr(op) as i32;

        let d = get_vec(ctx, rd as i32);
        let n = get_vec(ctx, rn as i32);

        let srl_inst = X86_PSRL_INSTRUCTION[size as usize];
        let shift_c = ctx.ctx.const_i32(shift);
        let res = ctx.ctx.add_intrinsic(srl_inst, &[n, shift_c]);

        let add_inst = X86_PADD_INSTRUCTION[size as usize];
        let mut res = ctx.ctx.add_intrinsic(add_inst, &[res, d]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d_dst = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d_dst, res);
    } else {
        emit_shr_imm_op(ctx, SHR_VECTOR_ZX | SHR_ACCUMULATE);
    }
}

// =========================================================================
// Private helpers
// =========================================================================

// ----- Shift-right immediate (element-by-element) -----

fn emit_shr_imm_op(ctx: &mut ArmEmitterContext, flags: u32) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let bytes_count = op.get_bytes_count();

    let scalar = (flags & SHR_SCALAR) != 0;
    let signed = (flags & SHR_SIGNED) != 0;
    let round = (flags & SHR_ROUND) != 0;
    let accumulate = (flags & SHR_ACCUMULATE) != 0;

    let shift = get_imm_shr(op);
    let round_const = 1_i64 << (shift - 1);

    let elems = if !scalar { bytes_count >> size } else { 1 };

    let mut res = ctx.ctx.vector_zero();

    for index in 0..elems {
        let mut e = emit_vector_extract(ctx, rn, index, size, signed);

        if size <= 2 {
            if round {
                let rc = ctx.ctx.const_i64(round_const);
                e = ctx.ctx.add(e, rc);
            }

            let shift_c = ctx.ctx.const_i32(shift as i32);
            e = if signed {
                ctx.ctx.shift_right_si(e, shift_c)
            } else {
                ctx.ctx.shift_right_ui(e, shift_c)
            };
        } else {
            // size == 3 (64-bit elements)
            e = emit_shr_imm64(ctx, e, signed, round, shift);
        }

        if accumulate {
            let de = emit_vector_extract(ctx, rd, index, size, signed);
            e = ctx.ctx.add(e, de);
        }

        res = emit_vector_insert(ctx, res, e, index, size);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// ----- Narrow shift-right immediate (element-by-element) -----

fn emit_vector_shr_imm_narrow_op_zx(ctx: &mut ArmEmitterContext, round: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let shift = get_imm_shr(op);
    let round_const = 1_i64 << (shift - 1);

    let elems = 8_u32 >> size;
    let part = if reg_size == RegisterSize::Simd128 {
        elems
    } else {
        0
    };

    let d = get_vec(ctx, rd as i32);
    let mut res = if part == 0 {
        ctx.ctx.vector_zero()
    } else {
        ctx.ctx.copy(d)
    };

    for index in 0..elems {
        let mut e = emit_vector_extract_zx(ctx, rn, index, size + 1);

        if round {
            let rc = ctx.ctx.const_i64(round_const);
            e = ctx.ctx.add(e, rc);
        }

        let shift_c = ctx.ctx.const_i32(shift as i32);
        e = ctx.ctx.shift_right_ui(e, shift_c);

        res = emit_vector_insert(ctx, res, e, part + index, size);
    }

    let d_dst = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d_dst, res);
}

// ----- Saturating narrow shift-right immediate -----

fn emit_shr_imm_saturating_narrow_op(ctx: &mut ArmEmitterContext, flags: u32) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let scalar = (flags & SAT_SCALAR) != 0;
    let signed_src = (flags & SAT_SIGNED_SRC) != 0;
    let signed_dst = (flags & SAT_SIGNED_DST) != 0;
    let round = (flags & SAT_ROUND) != 0;

    let shift = get_imm_shr(op);
    let round_const = 1_i64 << (shift - 1);

    let elems = if !scalar { 8_u32 >> size } else { 1 };
    let part = if !scalar && reg_size == RegisterSize::Simd128 {
        elems
    } else {
        0
    };

    let d = get_vec(ctx, rd as i32);
    let mut res = if part == 0 {
        ctx.ctx.vector_zero()
    } else {
        ctx.ctx.copy(d)
    };

    for index in 0..elems {
        let mut e = emit_vector_extract(ctx, rn, index, size + 1, signed_src);

        if size <= 1 || !round {
            if round {
                let rc = ctx.ctx.const_i64(round_const);
                e = ctx.ctx.add(e, rc);
            }

            let shift_c = ctx.ctx.const_i32(shift as i32);
            e = if signed_src {
                ctx.ctx.shift_right_si(e, shift_c)
            } else {
                ctx.ctx.shift_right_ui(e, shift_c)
            };
        } else {
            // size == 2 && round => 64-bit shift with rounding
            e = emit_shr_imm64(ctx, e, signed_src, round, shift);
        }

        e = if signed_src {
            emit_signed_src_sat_q(ctx, e, size, signed_dst)
        } else {
            emit_unsigned_src_sat_q(ctx, e, size, signed_dst)
        };

        res = emit_vector_insert(ctx, res, e, part + index, size);
    }

    let d_dst = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d_dst, res);
}

// ----- 64-bit shift right with optional rounding (inlined SoftFallback) -----

/// Shift a 64-bit element right by `1..=64`, optionally rounding.
///
/// Host shifts mask their count to six bits, so a shift by 64 is resolved here.
/// The rounding bit is added *after* the shift: adding `1 << (shift - 1)` first
/// would lose the carry out of bit 63.
fn emit_shr_imm64(
    ctx: &mut ArmEmitterContext,
    value: OperandId,
    signed: bool,
    round: bool,
    shift: u32,
) -> OperandId {
    debug_assert!((1..=64).contains(&shift));

    if round && signed && shift == 64 {
        // The sign bit cancels against the rounding bit: always zero.
        return ctx.ctx.const_i64(0);
    }

    let shifted = if signed {
        let shift_c = ctx.ctx.const_i32(shift.min(63) as i32);
        ctx.ctx.shift_right_si(value, shift_c)
    } else if shift == 64 {
        ctx.ctx.const_i64(0)
    } else {
        let shift_c = ctx.ctx.const_i32(shift as i32);
        ctx.ctx.shift_right_ui(value, shift_c)
    };

    if !round {
        return shifted;
    }

    let round_shift_c = ctx.ctx.const_i32((shift - 1) as i32);
    let round_bit = ctx.ctx.shift_right_ui(value, round_shift_c);
    let one = ctx.ctx.const_i64(1);
    let round_bit = ctx.ctx.bitwise_and(round_bit, one);

    if shift == 64 {
        round_bit
    } else {
        ctx.ctx.add(shifted, round_bit)
    }
}

// ----- Widen shift-left immediate (element-by-element) -----

fn emit_vector_sh_imm_widen_binary_op(ctx: &mut ArmEmitterContext, imm: i32, signed: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let mut res = ctx.ctx.vector_zero();

    let elems = 8_u32 >> size;
    let part = if reg_size == RegisterSize::Simd128 {
        elems
    } else {
        0
    };

    for index in 0..elems {
        let ne = emit_vector_extract(ctx, rn, part + index, size, signed);
        let imm_c = ctx.ctx.const_i32(imm);
        let val = ctx.ctx.shift_left(ne, imm_c);
        res = emit_vector_insert(ctx, res, val, index, size + 1);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// ----- SLI (shift left and insert) -----

fn emit_sli(ctx: &mut ArmEmitterContext, scalar: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let bytes_count = op.get_bytes_count();
    let shift = get_imm_shl(op);
    let e_size = 8_u32 << size;

    let mask: u64 = if shift != 0 {
        u64::MAX >> (64 - shift)
    } else {
        0
    };

    if shift >= e_size {
        if reg_size == RegisterSize::Simd64 || scalar {
            let d_vec = get_vec(ctx, rd as i32);
            let res = ctx.ctx.vector_zero_upper64(d_vec);
            let d = get_vec(ctx, rd as i32);
            ctx.ctx.copy_to(d, res);
        }
    } else if size > 0 {
        // SSE2 fast path
        let d = get_vec(ctx, rd as i32);
        let n = get_vec(ctx, rn as i32);

        let sll_inst = X86_PSLL_INSTRUCTION[size as usize];
        let shift_c = ctx.ctx.const_i32(shift as i32);
        let n_shifted = ctx.ctx.add_intrinsic(sll_inst, &[n, shift_c]);

        let d_mask = x86_get_all_elements_i64(
            ctx,
            (mask as i64).wrapping_mul(MASKS_SLI_SRI[size as usize]),
        );
        let d_masked = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[d, d_mask]);

        let mut res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_POR, &[n_shifted, d_masked]);

        if reg_size == RegisterSize::Simd64 || scalar {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d_dst = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d_dst, res);
    } else {
        // Element-by-element fallback
        let mut res = ctx.ctx.vector_zero();
        let elems = if !scalar { bytes_count >> size } else { 1 };

        for index in 0..elems {
            let ne = emit_vector_extract_zx(ctx, rn, index, size);
            let shift_c = ctx.ctx.const_i32(shift as i32);
            let ne_shifted = ctx.ctx.shift_left(ne, shift_c);

            let de = emit_vector_extract_zx(ctx, rd, index, size);
            let mask_c = ctx.ctx.const_i64(mask as i64);
            let de_masked = ctx.ctx.bitwise_and(de, mask_c);

            let e = ctx.ctx.bitwise_or(ne_shifted, de_masked);
            res = emit_vector_insert(ctx, res, e, index, size);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// ----- SRI (shift right and insert) -----

fn emit_sri(ctx: &mut ArmEmitterContext, scalar: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let bytes_count = op.get_bytes_count();
    let shift = get_imm_shr(op);
    let e_size = 8_u32 << size;

    let mask: u64 = (u64::MAX << (e_size - shift)) & (u64::MAX >> (64 - e_size));

    if shift >= e_size {
        if reg_size == RegisterSize::Simd64 || scalar {
            let d_vec = get_vec(ctx, rd as i32);
            let res = ctx.ctx.vector_zero_upper64(d_vec);
            let d = get_vec(ctx, rd as i32);
            ctx.ctx.copy_to(d, res);
        }
    } else if size > 0 {
        // SSE2 fast path
        let d = get_vec(ctx, rd as i32);
        let n = get_vec(ctx, rn as i32);

        let srl_inst = X86_PSRL_INSTRUCTION[size as usize];
        let shift_c = ctx.ctx.const_i32(shift as i32);
        let n_shifted = ctx.ctx.add_intrinsic(srl_inst, &[n, shift_c]);

        let d_mask = x86_get_all_elements_i64(
            ctx,
            (mask as i64).wrapping_mul(MASKS_SLI_SRI[size as usize]),
        );
        let d_masked = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[d, d_mask]);

        let mut res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_POR, &[n_shifted, d_masked]);

        if reg_size == RegisterSize::Simd64 || scalar {
            res = ctx.ctx.vector_zero_upper64(res);
        }

        let d_dst = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d_dst, res);
    } else {
        // Element-by-element fallback
        let mut res = ctx.ctx.vector_zero();
        let elems = if !scalar { bytes_count >> size } else { 1 };

        for index in 0..elems {
            let ne = emit_vector_extract_zx(ctx, rn, index, size);
            let ne_shifted = if shift != 64 {
                let shift_c = ctx.ctx.const_i32(shift as i32);
                ctx.ctx.shift_right_ui(ne, shift_c)
            } else {
                ctx.ctx.const_i64(0)
            };

            let de = emit_vector_extract_zx(ctx, rd, index, size);
            let mask_c = ctx.ctx.const_i64(mask as i64);
            let de_masked = ctx.ctx.bitwise_and(de, mask_c);

            let e = ctx.ctx.bitwise_or(ne_shifted, de_masked);
            res = emit_vector_insert(ctx, res, e, index, size);
        }

        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// ----- Immediate shift-left with optional saturation -----

fn emit_shl_imm_op(ctx: &mut ArmEmitterContext, signed_dst: bool, flags: u32) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let bytes_count = op.get_bytes_count();

    let scalar = (flags & SHL_SCALAR) != 0;
    let signed = (flags & SHL_SIGNED) != 0;
    let saturating = (flags & SHL_SATURATING) != 0;

    let mut res = ctx.ctx.vector_zero();

    let elems = if !scalar { bytes_count >> size } else { 1 };

    let imm_shl = get_imm_shl(op);

    for index in 0..elems {
        let ne = emit_vector_extract(ctx, rn, index, size, signed);

        let e = if !saturating {
            emit_shl_imm(ctx, ne, imm_shl, size)
        } else {
            emit_shl_imm_sat_q(ctx, ne, imm_shl, size, signed, signed_dst)
        };

        res = emit_vector_insert(ctx, res, e, index, size);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Simple shift-left immediate (non-saturating).
fn emit_shl_imm(
    ctx: &mut ArmEmitterContext,
    op_val: OperandId,
    shift_lsb: u32,
    size: u32,
) -> OperandId {
    let e_size = 8_u32 << size;

    let res = ctx.ctx.allocate_local(OperandType::I64);

    if shift_lsb < e_size {
        let shift_c = ctx.ctx.const_i32(shift_lsb as i32);
        let shl = ctx.ctx.shift_left(op_val, shift_c);
        ctx.ctx.copy_to(res, shl);
    } else {
        let zero_l = ctx.ctx.const_i64(0);
        ctx.ctx.copy_to(res, zero_l);
    }

    res
}

/// Saturating shift-left immediate.
fn emit_shl_imm_sat_q(
    ctx: &mut ArmEmitterContext,
    op_val: OperandId,
    shift_lsb: u32,
    size: u32,
    signed_src: bool,
    signed_dst: bool,
) -> OperandId {
    let e_size = 8_u32 << size;

    let lbl_end = ctx.ctx.label();

    let res = ctx.ctx.allocate_local(OperandType::I64);
    ctx.ctx.copy_to(res, op_val);

    if e_size == 64 && signed_src && !signed_dst {
        let sat = emit_shl_imm_sat_q_signed_to_unsigned64(ctx, op_val, shift_lsb);
        ctx.ctx.copy_to(res, sat);
    } else if shift_lsb >= e_size {
        let sat = if signed_src {
            emit_signed_sign_sat_q(ctx, op_val, size)
        } else {
            emit_unsigned_sign_sat_q(ctx, op_val, size)
        };
        ctx.ctx.copy_to(res, sat);
    } else {
        let shift_c = ctx.ctx.const_i32(shift_lsb as i32);
        let shl = ctx.ctx.shift_left(op_val, shift_c);

        if e_size == 64 {
            let sar_or_shr = if signed_src {
                ctx.ctx.shift_right_si(shl, shift_c)
            } else {
                ctx.ctx.shift_right_ui(shl, shift_c)
            };
            ctx.ctx.copy_to(res, shl);
            ctx.ctx.branch_if(
                lbl_end,
                sar_or_shr,
                op_val,
                Comparison::Equal,
                BasicBlockFrequency::Default,
            );
            let sat = if signed_src {
                emit_signed_sign_sat_q(ctx, op_val, size)
            } else {
                emit_unsigned_sign_sat_q(ctx, op_val, size)
            };
            ctx.ctx.copy_to(res, sat);
        } else {
            let sat = if signed_src {
                emit_signed_src_sat_q(ctx, shl, size, signed_dst)
            } else {
                emit_unsigned_src_sat_q(ctx, shl, size, signed_dst)
            };
            ctx.ctx.copy_to(res, sat);
        }
    }

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);

    res
}

/// `SQSHLU` on 64-bit elements: negative inputs saturate to zero, overflowing
/// ones to `u64::MAX`, and either sets `FPSR.QC`.
fn emit_shl_imm_sat_q_signed_to_unsigned64(
    ctx: &mut ArmEmitterContext,
    op_val: OperandId,
    shift_lsb: u32,
) -> OperandId {
    let lbl_end = ctx.ctx.label();

    let zero_l = ctx.ctx.const_i64(0);
    let max_l = ctx.ctx.const_i64(-1);
    let shift_c = ctx.ctx.const_i32(shift_lsb as i32);

    let res = ctx.ctx.allocate_local(OperandType::I64);
    let shl = ctx.ctx.shift_left(op_val, shift_c);
    ctx.ctx.copy_to(res, shl);

    // A negative input keeps its sign bits out of the round trip only when
    // `shift_lsb` is zero, so test the sign separately.
    let round_trip = ctx.ctx.shift_right_ui(shl, shift_c);
    let lost_bits = ctx.ctx.i_compare_not_equal(round_trip, op_val);
    let is_negative = ctx.ctx.i_compare_less(op_val, zero_l);
    let saturated = ctx.ctx.bitwise_or(lost_bits, is_negative);
    ctx.ctx
        .branch_if_false(lbl_end, saturated, BasicBlockFrequency::Default);

    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    let sat = ctx.ctx.conditional_select(is_negative, zero_l, max_l);
    ctx.ctx.copy_to(res, sat);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);

    res
}

// ----- Variable shift via register -----

fn emit_shl_reg_op(ctx: &mut ArmEmitterContext, flags: u32) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let bytes_count = op.get_bytes_count();

    let scalar = (flags & SHL_SCALAR) != 0;
    let signed = (flags & SHL_SIGNED) != 0;
    let round = (flags & SHL_ROUND) != 0;
    let saturating = (flags & SHL_SATURATING) != 0;

    let mut res = ctx.ctx.vector_zero();

    let elems = if !scalar { bytes_count >> size } else { 1 };

    for index in 0..elems {
        let ne = emit_vector_extract(ctx, rn, index, size, signed);
        let me = emit_vector_extract_sx(ctx, rm, index << size, 0);
        let me_i32 = ctx.ctx.convert_i64_to_i32(me);

        let e = if !saturating {
            emit_shl_reg(ctx, ne, me_i32, round, size, signed)
        } else {
            emit_shl_reg_sat_q(ctx, ne, me_i32, round, size, signed)
        };

        res = emit_vector_insert(ctx, res, e, index, size);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Variable shift-left/right by register amount (non-saturating).
fn emit_shl_reg(
    ctx: &mut ArmEmitterContext,
    op_val: OperandId,
    shift_lsb: OperandId,
    round: bool,
    size: u32,
    signed: bool,
) -> OperandId {
    let e_size = (8_i32) << size;

    let lbl1 = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let e_size_op = ctx.ctx.const_i32(e_size);
    let zero = ctx.ctx.const_i32(0);
    let zero_l = ctx.ctx.const_i64(0);

    let res = ctx.ctx.allocate_local(OperandType::I64);
    ctx.ctx.copy_to(res, op_val);

    // if shift_lsb < 0 -> right shift
    ctx.ctx.branch_if(
        lbl1,
        shift_lsb,
        zero,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );
    let neg_shift = ctx.ctx.negate(shift_lsb);
    let shr_res = if signed {
        emit_signed_shr_reg(ctx, op_val, neg_shift, round, e_size)
    } else {
        emit_unsigned_shr_reg(ctx, op_val, neg_shift, round, e_size)
    };
    ctx.ctx.copy_to(res, shr_res);
    ctx.ctx.branch(lbl_end);

    // shift_lsb >= 0
    ctx.ctx.mark_label(lbl1, BasicBlockFrequency::Default);
    // if shift_lsb == 0 -> skip (res already = op)
    ctx.ctx.branch_if(
        lbl_end,
        shift_lsb,
        zero,
        Comparison::LessOrEqual,
        BasicBlockFrequency::Default,
    );
    let shl = ctx.ctx.shift_left(op_val, shift_lsb);
    let is_ge = ctx.ctx.i_compare_greater_or_equal(shift_lsb, e_size_op);
    let selected = ctx.ctx.conditional_select(is_ge, zero_l, shl);
    ctx.ctx.copy_to(res, selected);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);

    res
}

/// Variable shift-left/right by register amount (saturating).
fn emit_shl_reg_sat_q(
    ctx: &mut ArmEmitterContext,
    op_val: OperandId,
    shift_lsb: OperandId,
    round: bool,
    size: u32,
    signed: bool,
) -> OperandId {
    let e_size = (8_i32) << size;

    let lbl1 = ctx.ctx.label();
    let lbl2 = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let e_size_op = ctx.ctx.const_i32(e_size);
    let zero = ctx.ctx.const_i32(0);

    let res = ctx.ctx.allocate_local(OperandType::I64);
    ctx.ctx.copy_to(res, op_val);

    // if shift_lsb < 0 -> right shift (no saturation needed)
    ctx.ctx.branch_if(
        lbl1,
        shift_lsb,
        zero,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );
    let neg_shift = ctx.ctx.negate(shift_lsb);
    let shr_res = if signed {
        emit_signed_shr_reg(ctx, op_val, neg_shift, round, e_size)
    } else {
        emit_unsigned_shr_reg(ctx, op_val, neg_shift, round, e_size)
    };
    ctx.ctx.copy_to(res, shr_res);
    ctx.ctx.branch(lbl_end);

    // shift_lsb >= 0
    ctx.ctx.mark_label(lbl1, BasicBlockFrequency::Default);
    ctx.ctx.branch_if(
        lbl_end,
        shift_lsb,
        zero,
        Comparison::LessOrEqual,
        BasicBlockFrequency::Default,
    );

    // shift_lsb > 0: check if shift >= eSize (saturate)
    ctx.ctx.branch_if(
        lbl2,
        shift_lsb,
        e_size_op,
        Comparison::Less,
        BasicBlockFrequency::Default,
    );
    let sat = if signed {
        emit_signed_sign_sat_q(ctx, op_val, size)
    } else {
        emit_unsigned_sign_sat_q(ctx, op_val, size)
    };
    ctx.ctx.copy_to(res, sat);
    ctx.ctx.branch(lbl_end);

    // 0 < shift_lsb < eSize
    ctx.ctx.mark_label(lbl2, BasicBlockFrequency::Default);
    let shl = ctx.ctx.shift_left(op_val, shift_lsb);

    if e_size == 64 {
        let sar_or_shr = if signed {
            ctx.ctx.shift_right_si(shl, shift_lsb)
        } else {
            ctx.ctx.shift_right_ui(shl, shift_lsb)
        };
        ctx.ctx.copy_to(res, shl);
        ctx.ctx.branch_if(
            lbl_end,
            sar_or_shr,
            op_val,
            Comparison::Equal,
            BasicBlockFrequency::Default,
        );
        let sat = if signed {
            emit_signed_sign_sat_q(ctx, op_val, size)
        } else {
            emit_unsigned_sign_sat_q(ctx, op_val, size)
        };
        ctx.ctx.copy_to(res, sat);
    } else {
        let sat = if signed {
            emit_signed_src_sat_q(ctx, shl, size, true)
        } else {
            emit_unsigned_src_sat_q(ctx, shl, size, false)
        };
        ctx.ctx.copy_to(res, sat);
    }

    ctx.ctx.branch(lbl_end);
    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);

    res
}

// ----- Signed shift-right by variable amount -----

fn emit_signed_shr_reg(
    ctx: &mut ArmEmitterContext,
    op_val: OperandId,
    shift: OperandId,
    round: bool,
    e_size: i32,
) -> OperandId {
    if round {
        let lbl_end = ctx.ctx.label();

        let e_size_op = ctx.ctx.const_i32(e_size);
        let zero_l = ctx.ctx.const_i64(0);
        let one = ctx.ctx.const_i32(1);
        let one_l = ctx.ctx.const_i64(1);

        let res = ctx.ctx.allocate_local(OperandType::I64);
        ctx.ctx.copy_to(res, zero_l);

        ctx.ctx.branch_if(
            lbl_end,
            shift,
            e_size_op,
            Comparison::GreaterOrEqual,
            BasicBlockFrequency::Default,
        );

        let shift_m1 = ctx.ctx.subtract(shift, one);
        let round_c = ctx.ctx.shift_left(one_l, shift_m1);
        let add = ctx.ctx.add(op_val, round_c);
        let sar = ctx.ctx.shift_right_si(add, shift);

        if e_size == 64 {
            let shr = ctx.ctx.shift_right_ui(add, shift);
            let neg = ctx.ctx.negate(op_val);
            let xor = ctx.ctx.bitwise_exclusive_or(op_val, add);
            let left = ctx.ctx.bitwise_and(neg, xor);
            let is_less = ctx.ctx.i_compare_less(left, zero_l);
            let selected = ctx.ctx.conditional_select(is_less, shr, sar);
            ctx.ctx.copy_to(res, selected);
        } else {
            ctx.ctx.copy_to(res, sar);
        }

        ctx.ctx.branch(lbl_end);
        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);

        res
    } else {
        let lbl_end = ctx.ctx.label();

        let e_size_op = ctx.ctx.const_i32(e_size);
        let zero_l = ctx.ctx.const_i64(0);
        let neg_one_l = ctx.ctx.const_i64(-1);

        let sar = ctx.ctx.shift_right_si(op_val, shift);
        let res = ctx.ctx.allocate_local(OperandType::I64);
        ctx.ctx.copy_to(res, sar);

        ctx.ctx.branch_if(
            lbl_end,
            shift,
            e_size_op,
            Comparison::Less,
            BasicBlockFrequency::Default,
        );
        let is_less = ctx.ctx.i_compare_less(op_val, zero_l);
        let selected = ctx.ctx.conditional_select(is_less, neg_one_l, zero_l);
        ctx.ctx.copy_to(res, selected);
        ctx.ctx.branch(lbl_end);

        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);

        res
    }
}

// ----- Unsigned shift-right by variable amount -----

fn emit_unsigned_shr_reg(
    ctx: &mut ArmEmitterContext,
    op_val: OperandId,
    shift: OperandId,
    round: bool,
    e_size: i32,
) -> OperandId {
    if round {
        let lbl_end = ctx.ctx.label();

        let zero_ul = ctx.ctx.const_i64(0);
        let one = ctx.ctx.const_i32(1);
        let one_ul = ctx.ctx.const_i64(1);
        let e_size_max_op = ctx.ctx.const_i32(64);
        let one_shl63_ul = ctx.ctx.const_i64(1_i64 << 63);

        let res = ctx.ctx.allocate_local(OperandType::I64);
        ctx.ctx.copy_to(res, zero_ul);

        ctx.ctx.branch_if(
            lbl_end,
            shift,
            e_size_max_op,
            Comparison::Greater,
            BasicBlockFrequency::Default,
        );

        let shift_m1 = ctx.ctx.subtract(shift, one);
        let round_c = ctx.ctx.shift_left(one_ul, shift_m1);
        let add = ctx.ctx.add(op_val, round_c);
        let shr = ctx.ctx.shift_right_ui(add, shift);
        let is_equal = ctx.ctx.i_compare_equal(shift, e_size_max_op);
        let selected = ctx.ctx.conditional_select(is_equal, zero_ul, shr);
        ctx.ctx.copy_to(res, selected);

        if e_size == 64 {
            ctx.ctx.branch_if(
                lbl_end,
                add,
                op_val,
                Comparison::GreaterOrEqualUi,
                BasicBlockFrequency::Default,
            );
            let shifted_hi = ctx.ctx.shift_right_ui(one_shl63_ul, shift_m1);
            let right = ctx.ctx.bitwise_or(shr, shifted_hi);
            let selected2 = ctx.ctx.conditional_select(is_equal, one_ul, right);
            ctx.ctx.copy_to(res, selected2);
        }

        ctx.ctx.branch(lbl_end);
        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);

        res
    } else {
        let lbl_end = ctx.ctx.label();

        let e_size_op = ctx.ctx.const_i32(e_size);
        let zero_ul = ctx.ctx.const_i64(0);

        let shr = ctx.ctx.shift_right_ui(op_val, shift);
        let res = ctx.ctx.allocate_local(OperandType::I64);
        ctx.ctx.copy_to(res, shr);

        ctx.ctx.branch_if(
            lbl_end,
            shift,
            e_size_op,
            Comparison::Less,
            BasicBlockFrequency::Default,
        );
        ctx.ctx.copy_to(res, zero_ul);
        ctx.ctx.branch(lbl_end);

        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);

        res
    }
}
