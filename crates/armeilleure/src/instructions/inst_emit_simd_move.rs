// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD move/permute instruction emitters (A64).
//!
//! Mirrors the C# `InstEmitSimdMove` class -- all of its instructions (DUP,
//! EXT, FMOV variants, INS, MOVI/MVNI, SMOV/UMOV, TBL/TBX, TRN/UZP/ZIP, XTN)
//! are implemented via the SSE intrinsic paths. `TBL`/`TBX` use the `PSHUFB`
//! table lookup; C#'s non-SSSE3 `SoftFallback` software path is unnecessary on
//! this port's SSE-target host.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::decimal_bitwise_operands,
    clippy::identity_op,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::similar_names,
    clippy::useless_let_if_seq,
    clippy::zero_prefixed_literal
)]

use crate::decoders::{OpCode, RegisterSize};
use crate::intermediate_repr::{Intrinsic, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_flow_helper::get_cond_true;
use super::inst_emit_helper::{get_int_or_zr, get_vec, set_int_or_zr};
use super::inst_emit_simd_helper::{
    EVEN_MASKS, ODD_MASKS, X86_PUNPCKH_INSTRUCTION, X86_PUNPCKL_INSTRUCTION,
    emit_vector_extract_sx, emit_vector_extract_zx, emit_vector_insert, x86_get_all_elements_i32,
    x86_get_all_elements_i64, x86_get_scalar_i32, x86_get_scalar_i64,
};

// =========================================================================
// UZP masks for Simd64 path
// =========================================================================

static MASKS_E0_UZP: [i64; 2] = [
    13 << 56 | 09 << 48 | 05 << 40 | 01 << 32 | 12 << 24 | 08 << 16 | 04 << 8 | 00,
    11 << 56 | 10 << 48 | 03 << 40 | 02 << 32 | 09 << 24 | 08 << 16 | 01 << 8 | 00,
];

static MASKS_E1_UZP: [i64; 2] = [
    15 << 56 | 11 << 48 | 07 << 40 | 03 << 32 | 14 << 24 | 10 << 16 | 06 << 8 | 02,
    15 << 56 | 14 << 48 | 07 << 40 | 06 << 32 | 13 << 24 | 12 << 16 | 05 << 8 | 04,
];

// =========================================================================
// DUP (general)
// =========================================================================

/// Emits the `DUP` (from general-purpose register) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdIns` opcode.
pub fn emit_dup_gp(ctx: &mut ArmEmitterContext) {
    let (rd, rn, size, register_size) = read_simd_ins_op(ctx);

    let mut n = get_int_or_zr(ctx, rn as i32);

    match size {
        0 => {
            n = ctx.ctx.zero_extend8(OperandType::I64, n);
            let mult = ctx.ctx.const_i64(0x0101_0101);
            n = ctx.ctx.multiply(n, mult);
        }
        1 => {
            n = ctx.ctx.zero_extend16(OperandType::I64, n);
            let mult = ctx.ctx.const_i64(0x0001_0001);
            n = ctx.ctx.multiply(n, mult);
        }
        2 => {
            n = ctx.ctx.zero_extend32(OperandType::I64, n);
        }
        _ => {}
    }

    let zero = ctx.ctx.vector_zero();
    let mut res = ctx.ctx.vector_insert(zero, n, 0);

    if size < 3 {
        if register_size == RegisterSize::Simd64 {
            let c = ctx.ctx.const_i32(0xf0);
            res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[res, res, c]);
        } else {
            let c = ctx.ctx.const_i32(0);
            res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[res, res, c]);
        }
    } else {
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_MOVLHPS, &[res, res]);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// DUP (element, scalar)
// =========================================================================

/// Emits the `DUP` (scalar from element) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdIns` opcode.
pub fn emit_dup_s(ctx: &mut ArmEmitterContext) {
    let (rd, rn, size, _) = read_simd_ins_op(ctx);
    let (dst_index, _) = read_simd_ins_indices(ctx);

    let ne = emit_vector_extract_zx(ctx, rn, dst_index, size);
    let zero = ctx.ctx.vector_zero();
    let res = emit_vector_insert(ctx, zero, ne, 0, size);

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// DUP (element, vector)
// =========================================================================

/// Emits the `DUP` (vector from element) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdIns` opcode.
pub fn emit_dup_v(ctx: &mut ArmEmitterContext) {
    let (rd, rn, size, register_size) = read_simd_ins_op(ctx);
    let (dst_index, _) = read_simd_ins_indices(ctx);

    let mut res = get_vec(ctx, rn as i32);

    if size == 0 {
        if dst_index != 0 {
            let c = ctx.ctx.const_i32(dst_index as i32);
            res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[res, c]);
        }
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKLBW, &[res, res]);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKLWD, &[res, res]);
        let c = ctx.ctx.const_i32(0);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[res, res, c]);
    } else if size == 1 {
        if dst_index != 0 {
            let c = ctx.ctx.const_i32((dst_index * 2) as i32);
            res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[res, c]);
        }
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKLWD, &[res, res]);
        let c = ctx.ctx.const_i32(0);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[res, res, c]);
    } else if size == 2 {
        let mask = (dst_index * 0b0101_0101) as i32;
        let c = ctx.ctx.const_i32(mask);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[res, res, c]);
    } else if dst_index == 0 && register_size != RegisterSize::Simd64 {
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_MOVLHPS, &[res, res]);
    } else if dst_index == 1 {
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_MOVHLPS, &[res, res]);
    }

    if register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// EXT (vector)
// =========================================================================

/// Emits the `EXT` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdExt` opcode.
pub fn emit_ext_v(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm, imm4, register_size, bytes_count) = read_simd_ext_op(ctx);

    let mut n_shifted = get_vec(ctx, rn as i32);
    if register_size == RegisterSize::Simd64 {
        n_shifted = ctx.ctx.vector_zero_upper64(n_shifted);
    }
    let c_imm4 = ctx.ctx.const_i32(imm4 as i32);
    n_shifted = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PSRLDQ, &[n_shifted, c_imm4]);

    let mut m_shifted = get_vec(ctx, rm as i32);
    let c_shift = ctx.ctx.const_i32((bytes_count - imm4) as i32);
    m_shifted = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PSLLDQ, &[m_shifted, c_shift]);
    if register_size == RegisterSize::Simd64 {
        m_shifted = ctx.ctx.vector_zero_upper64(m_shifted);
    }

    let res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_POR, &[n_shifted, m_shifted]);

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// FMOV (register to/from GP)
// =========================================================================

/// Element size (log2 of the bytes) moved by `FMOV` between a general-purpose
/// register and a single (`ftype` 00), double (01) or half (11).
const fn fmov_element_size(ftype: u32) -> u32 {
    if ftype == 3 { 1 } else { ftype + 2 }
}

/// Emits the `FMOV` (FP to integer) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_fmov_ftoi(ctx: &mut ArmEmitterContext) {
    let (rd, rn, ftype) = read_simd_base_op(ctx);
    let ne = emit_vector_extract_zx(ctx, rn, 0, fmov_element_size(ftype));
    set_int_or_zr(ctx, rd as i32, ne);
}

/// Emits the `FMOV` (FP upper to integer) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_fmov_ftoi1(ctx: &mut ArmEmitterContext) {
    let (rd, rn, _) = read_simd_base_op(ctx);
    let ne = emit_vector_extract_zx(ctx, rn, 1, 3);
    set_int_or_zr(ctx, rd as i32, ne);
}

/// Emits the `FMOV` (integer to FP) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_fmov_itof(ctx: &mut ArmEmitterContext) {
    let (rd, rn, ftype) = read_simd_base_op(ctx);
    let n = get_int_or_zr(ctx, rn as i32);
    let zero = ctx.ctx.vector_zero();
    let res = emit_vector_insert(ctx, zero, n, 0, fmov_element_size(ftype));
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emits the `FMOV` (integer to FP upper) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_fmov_itof1(ctx: &mut ArmEmitterContext) {
    let (rd, rn, _) = read_simd_base_op(ctx);
    let d = get_vec(ctx, rd as i32);
    let n = get_int_or_zr(ctx, rn as i32);
    let res = emit_vector_insert(ctx, d, n, 1, 3);
    let d2 = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d2, res);
}

/// Emits the `FMOV` (FP register to FP register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_fmov_s(ctx: &mut ArmEmitterContext) {
    let (rd, rn, size) = read_simd_base_op(ctx);
    let ty = if size == 0 {
        OperandType::FP32
    } else {
        OperandType::FP64
    };
    let n_vec = get_vec(ctx, rn as i32);
    let ne = ctx.ctx.vector_extract(ty, n_vec, 0);
    let zero = ctx.ctx.vector_zero();
    let res = ctx.ctx.vector_insert(zero, ne, 0);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// FCSEL (scalar)
// =========================================================================

/// Emits the `FCSEL` (scalar floating-point conditional select) instruction.
///
/// Mirrors C# `InstEmitSimdMove.Fcsel_S`, but selects the lane-0 scalar with a
/// `ConditionalSelect` (as the integer `CSEL` does) instead of branching: the
/// result is `Rn[0]` when the condition holds and `Rm[0]` otherwise, written to
/// `Vd` with the upper lanes zeroed.
///
/// # Panics
///
/// Panics if there is no current `SimdFcond` opcode.
pub fn emit_fcsel_s(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm, size, cond) = {
        let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
        let OpCode::SimdFcond(v) = op else {
            panic!("emit_fcsel_s: expected SimdFcond opcode");
        };
        (v.simd.rd, v.simd.rn, v.rm, v.simd.size, v.cond)
    };

    let ty = if size == 0 {
        OperandType::FP32
    } else {
        OperandType::FP64
    };

    let n_vec = get_vec(ctx, rn as i32);
    let ne = ctx.ctx.vector_extract(ty, n_vec, 0);
    let m_vec = get_vec(ctx, rm as i32);
    let me = ctx.ctx.vector_extract(ty, m_vec, 0);

    let cond_true = get_cond_true(ctx, cond);
    let res = ctx.ctx.conditional_select(cond_true, ne, me);

    let zero = ctx.ctx.vector_zero();
    let inserted = ctx.ctx.vector_insert(zero, res, 0);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, inserted);
}

// =========================================================================
// INS (general)
// =========================================================================

/// Emits the `INS` (from general-purpose register) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdIns` opcode.
pub fn emit_ins_gp(ctx: &mut ArmEmitterContext) {
    let (rd, rn, size, _) = read_simd_ins_op(ctx);
    let (dst_index, _) = read_simd_ins_indices(ctx);

    let d = get_vec(ctx, rd as i32);
    let n = get_int_or_zr(ctx, rn as i32);

    let res = emit_vector_insert(ctx, d, n, dst_index, size);
    let d2 = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d2, res);
}

// =========================================================================
// INS (element)
// =========================================================================

/// Emits the `INS` (element to element) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdIns` opcode.
pub fn emit_ins_v(ctx: &mut ArmEmitterContext) {
    let (rd, rn, size, _) = read_simd_ins_op(ctx);
    let (dst_index, src_index) = read_simd_ins_indices(ctx);

    let d = get_vec(ctx, rd as i32);
    let ne = emit_vector_extract_zx(ctx, rn, src_index, size);

    let res = emit_vector_insert(ctx, d, ne, dst_index, size);
    let d2 = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d2, res);
}

// =========================================================================
// MOVI / MVNI
// =========================================================================

/// Emits the `MOVI` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdImm` opcode.
pub fn emit_movi_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_movi_mvni(ctx, false);
}

/// Emits the `MVNI` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdImm` opcode.
pub fn emit_mvni_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_movi_mvni(ctx, true);
}

fn emit_sse2_movi_mvni(ctx: &mut ArmEmitterContext, not: bool) {
    let (rd, size, immediate, register_size) = read_simd_imm_op(ctx);

    let mut imm = immediate;

    match size {
        0 => imm = imm.wrapping_mul(0x0101_0101),
        1 => imm = imm.wrapping_mul(0x0001_0001),
        _ => {}
    }

    if not {
        imm = !imm;
    }

    let mut mask = if size < 3 {
        x86_get_all_elements_i32(ctx, imm as i32)
    } else {
        x86_get_all_elements_i64(ctx, imm)
    };

    if register_size == RegisterSize::Simd64 {
        mask = ctx.ctx.vector_zero_upper64(mask);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, mask);
}

/// Emits the `FMOV` (vector, immediate) instruction.
///
/// The FP immediate is already expanded to a 64-bit value by `OpCodeSimdImm`
/// (FP32 duplicated into both halves for the `.2S`/`.4S` form, FP64 for `.2D`);
/// splat it across the vector (`X86GetAllElements`), zeroing the upper half for
/// the 64-bit register form (`X86GetScalar`). Mirrors C# `Fmov_Vi`. Unlike
/// `MOVI`, no size-based byte replication is applied -- the immediate is used
/// directly.
///
/// # Panics
///
/// Panics if there is no current `SimdImm` opcode.
pub fn emit_fmov_vi(ctx: &mut ArmEmitterContext) {
    let (rd, _size, immediate, register_size) = read_simd_imm_op(ctx);

    let mut mask = x86_get_all_elements_i64(ctx, immediate);

    if register_size == RegisterSize::Simd64 {
        mask = ctx.ctx.vector_zero_upper64(mask);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, mask);
}

/// Emits the `FMOV` (scalar, immediate) instruction.
///
/// `OpCodeSimdFmov` has already expanded the 8-bit immediate into its FP32
/// (`size == 0`) or FP64 bit pattern. Place it in lane 0 of the destination,
/// zeroing the rest (`X86GetScalar`). Mirrors C# `Fmov_Si`.
///
/// # Panics
///
/// Panics if there is no current `SimdFmov` opcode.
pub fn emit_fmov_si(ctx: &mut ArmEmitterContext) {
    let (rd, size, immediate) = read_simd_fmov_op(ctx);

    let res = if size == 0 {
        x86_get_scalar_i32(ctx, immediate as i32)
    } else {
        x86_get_scalar_i64(ctx, immediate)
    };

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// SMOV (scalar signed move to GP)
// =========================================================================

/// Emits the `SMOV` instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdIns` opcode.
pub fn emit_smov_s(ctx: &mut ArmEmitterContext) {
    let (rd, rn, size, register_size) = read_simd_ins_op(ctx);
    let (dst_index, _) = read_simd_ins_indices(ctx);

    let mut ne = emit_vector_extract_sx(ctx, rn, dst_index, size);

    if register_size == RegisterSize::Simd64 {
        ne = ctx.ctx.zero_extend32(OperandType::I64, ne);
    }

    set_int_or_zr(ctx, rd as i32, ne);
}

// =========================================================================
// TBL / TBX
// =========================================================================

/// Emits the `TBL` (vector) instruction (SSE path only).
///
/// # Panics
///
/// Panics if there is no current `SimdTbl` opcode.
pub fn emit_tbl_v(ctx: &mut ArmEmitterContext) {
    emit_table_vector_lookup(ctx, true);
}

/// Emits the `TBX` (vector) instruction (SSE path only).
///
/// # Panics
///
/// Panics if there is no current `SimdTbl` opcode.
pub fn emit_tbx_v(ctx: &mut ArmEmitterContext) {
    emit_table_vector_lookup(ctx, false);
}

fn emit_table_vector_lookup(ctx: &mut ArmEmitterContext, is_tbl: bool) {
    let (rd, rn, rm, len, register_size) = read_simd_tbl_op(ctx);

    let d = get_vec(ctx, rd as i32);
    let m = get_vec(ctx, rm as i32);

    let mask = x86_get_all_elements_i64(ctx, 0x0F0F_0F0F_0F0F_0F0F);

    // Fast path for first register.
    let n = get_vec(ctx, rn as i32);
    let m_mask = ctx.ctx.add_intrinsic(Intrinsic::X86_PCMPGTB, &[m, mask]);
    let m_mask = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[m_mask, m]);
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[n, m_mask]);

    for index in 1..len {
        let ni = get_vec(ctx, ((rn + index) & 0x1F) as i32);
        let idx_mask =
            x86_get_all_elements_i64(ctx, 0x1010_1010_1010_1010_i64.wrapping_mul(index as i64));
        let m_sub = ctx.ctx.add_intrinsic(Intrinsic::X86_PSUBB, &[m, idx_mask]);
        let m_mask2 = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PCMPGTB, &[m_sub, mask]);
        let m_mask2 = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[m_mask2, m_sub]);
        let res2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[ni, m_mask2]);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[res, res2]);
    }

    if !is_tbl {
        let idx_mask = x86_get_all_elements_i64(
            ctx,
            (0x1010_1010_1010_1010_i64.wrapping_mul(len as i64))
                .wrapping_sub(0x0101_0101_0101_0101),
        );
        let zero_mask = ctx.ctx.vector_zero();
        let m_pos_mask = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PCMPGTB, &[m, idx_mask]);
        let m_neg_mask = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PCMPGTB, &[zero_mask, m]);
        let m_mask3 = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_POR, &[m_pos_mask, m_neg_mask]);
        let d_mask = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[d, m_mask3]);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[res, d_mask]);
    }

    if register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d2 = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d2, res);
}

// =========================================================================
// TRN1 / TRN2 (transpose)
// =========================================================================

/// Emits the `TRN1` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_trn1_v(ctx: &mut ArmEmitterContext) {
    emit_vector_transpose(ctx, 0);
}

/// Emits the `TRN2` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_trn2_v(ctx: &mut ArmEmitterContext) {
    emit_vector_transpose(ctx, 1);
}

fn emit_vector_transpose(ctx: &mut ArmEmitterContext, part: u32) {
    let op = read_simd_reg_op(ctx);

    let mut mask_op = None;
    if op.size < 3 {
        let mask_e0 = EVEN_MASKS[op.size as usize];
        let mask_e1 = ODD_MASKS[op.size as usize];
        let m = x86_get_scalar_i64(ctx, mask_e0);
        let c_e1 = ctx.ctx.const_i64(mask_e1);
        mask_op = Some(emit_vector_insert(ctx, m, c_e1, 1, 3));
    }

    let mut n = get_vec(ctx, op.rn as i32);
    if let Some(mask) = mask_op {
        n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[n, mask]);
    }

    let mut m = get_vec(ctx, op.rm as i32);
    if let Some(mask) = mask_op {
        m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[m, mask]);
    }

    let punpck_inst = if part == 0 {
        X86_PUNPCKL_INSTRUCTION[op.size as usize]
    } else {
        X86_PUNPCKH_INSTRUCTION[op.size as usize]
    };

    let mut res = ctx.ctx.add_intrinsic(punpck_inst, &[n, m]);

    if op.register_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// UMOV (scalar unsigned move to GP)
// =========================================================================

/// Emits the `UMOV` instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdIns` opcode.
pub fn emit_umov_s(ctx: &mut ArmEmitterContext) {
    let (rd, rn, size, _) = read_simd_ins_op(ctx);
    let (dst_index, _) = read_simd_ins_indices(ctx);

    let ne = emit_vector_extract_zx(ctx, rn, dst_index, size);
    set_int_or_zr(ctx, rd as i32, ne);
}

// =========================================================================
// UZP1 / UZP2 (unzip)
// =========================================================================

/// Emits the `UZP1` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_uzp1_v(ctx: &mut ArmEmitterContext) {
    emit_vector_unzip(ctx, 0);
}

/// Emits the `UZP2` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_uzp2_v(ctx: &mut ArmEmitterContext) {
    emit_vector_unzip(ctx, 1);
}

fn emit_vector_unzip(ctx: &mut ArmEmitterContext, part: u32) {
    let op = read_simd_reg_op(ctx);

    if op.register_size == RegisterSize::Simd128 {
        let mut mask_op = None;
        if op.size < 3 {
            let mask_e0 = EVEN_MASKS[op.size as usize];
            let mask_e1 = ODD_MASKS[op.size as usize];
            let m = x86_get_scalar_i64(ctx, mask_e0);
            let c_e1 = ctx.ctx.const_i64(mask_e1);
            mask_op = Some(emit_vector_insert(ctx, m, c_e1, 1, 3));
        }

        let mut n = get_vec(ctx, op.rn as i32);
        if let Some(mask) = mask_op {
            n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[n, mask]);
        }

        let mut m = get_vec(ctx, op.rm as i32);
        if let Some(mask) = mask_op {
            m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[m, mask]);
        }

        let punpck_inst = if part == 0 {
            Intrinsic::X86_PUNPCKLQDQ
        } else {
            Intrinsic::X86_PUNPCKHQDQ
        };

        let res = ctx.ctx.add_intrinsic(punpck_inst, &[n, m]);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        // Simd64 path
        let n = get_vec(ctx, op.rn as i32);
        let m = get_vec(ctx, op.rm as i32);

        let punpckl_inst = X86_PUNPCKL_INSTRUCTION[op.size as usize];
        let mut res = ctx.ctx.add_intrinsic(punpckl_inst, &[n, m]);

        if op.size < 2 {
            let mask_e0 = MASKS_E0_UZP[op.size as usize];
            let mask_e1 = MASKS_E1_UZP[op.size as usize];
            let mask = x86_get_scalar_i64(ctx, mask_e0);
            let c_e1 = ctx.ctx.const_i64(mask_e1);
            let mask = emit_vector_insert(ctx, mask, c_e1, 1, 3);
            res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[res, mask]);
        }

        let punpck_inst = if part == 0 {
            Intrinsic::X86_PUNPCKLQDQ
        } else {
            Intrinsic::X86_PUNPCKHQDQ
        };

        let zero = ctx.ctx.vector_zero();
        res = ctx.ctx.add_intrinsic(punpck_inst, &[res, zero]);

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// XTN (extract narrow)
// =========================================================================

/// Emits the `XTN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_xtn_v(ctx: &mut ArmEmitterContext) {
    let (rd, rn, size, register_size, bytes_count) = read_simd_base_full_op(ctx);
    let _ = bytes_count;

    let d = get_vec(ctx, rd as i32);
    let mut res = ctx.ctx.vector_zero_upper64(d);

    let mask = x86_get_all_elements_i64(ctx, EVEN_MASKS[size as usize]);
    let rn_vec = get_vec(ctx, rn as i32);
    let res2 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PSHUFB, &[rn_vec, mask]);

    let mov_inst = if register_size == RegisterSize::Simd128 {
        Intrinsic::X86_MOVLHPS
    } else {
        Intrinsic::X86_MOVHLPS
    };

    res = ctx.ctx.add_intrinsic(mov_inst, &[res, res2]);

    let d2 = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d2, res);
}

// =========================================================================
// ZIP1 / ZIP2 (interleave)
// =========================================================================

/// Emits the `ZIP1` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_zip1_v(ctx: &mut ArmEmitterContext) {
    emit_vector_zip(ctx, 0);
}

/// Emits the `ZIP2` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_zip2_v(ctx: &mut ArmEmitterContext) {
    emit_vector_zip(ctx, 1);
}

fn emit_vector_zip(ctx: &mut ArmEmitterContext, part: u32) {
    let op = read_simd_reg_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    if op.register_size == RegisterSize::Simd128 {
        let punpck_inst = if part == 0 {
            X86_PUNPCKL_INSTRUCTION[op.size as usize]
        } else {
            X86_PUNPCKH_INSTRUCTION[op.size as usize]
        };

        let res = ctx.ctx.add_intrinsic(punpck_inst, &[n, m]);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let punpckl_inst = X86_PUNPCKL_INSTRUCTION[op.size as usize];
        let mut res = ctx.ctx.add_intrinsic(punpckl_inst, &[n, m]);

        let punpck_inst = if part == 0 {
            Intrinsic::X86_PUNPCKLQDQ
        } else {
            Intrinsic::X86_PUNPCKHQDQ
        };

        let zero = ctx.ctx.vector_zero();
        res = ctx.ctx.add_intrinsic(punpck_inst, &[res, zero]);

        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Private opcode-reading helpers
// =========================================================================

fn read_simd_base_op(ctx: &ArmEmitterContext) -> (u32, u32, u32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    (op.simd_rd(), op.simd_rn(), op.simd_size())
}

fn read_simd_base_full_op(ctx: &ArmEmitterContext) -> (u32, u32, u32, RegisterSize, u32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    (
        op.simd_rd(),
        op.simd_rn(),
        op.simd_size(),
        op.register_size(),
        op.get_bytes_count(),
    )
}

fn read_simd_ins_op(ctx: &ArmEmitterContext) -> (u32, u32, u32, RegisterSize) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    (
        op.simd_rd(),
        op.simd_rn(),
        op.simd_size(),
        op.register_size(),
    )
}

fn read_simd_ins_indices(ctx: &ArmEmitterContext) -> (u32, u32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    match op {
        OpCode::SimdIns(v) => (v.dst_index, v.src_index),
        _ => panic!("expected SimdIns opcode"),
    }
}

struct SimdRegOp {
    rd: u32,
    rn: u32,
    rm: u32,
    size: u32,
    register_size: RegisterSize,
}

fn read_simd_reg_op(ctx: &ArmEmitterContext) -> SimdRegOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    SimdRegOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        rm: op.simd_rm(),
        size: op.simd_size(),
        register_size: op.register_size(),
    }
}

fn read_simd_ext_op(ctx: &ArmEmitterContext) -> (u32, u32, u32, u32, RegisterSize, u32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    let (rm, imm4) = match op {
        OpCode::SimdExt(v) => (v.rm, v.imm4),
        _ => panic!("expected SimdExt opcode"),
    };
    (
        op.simd_rd(),
        op.simd_rn(),
        rm,
        imm4,
        op.register_size(),
        op.get_bytes_count(),
    )
}

fn read_simd_tbl_op(ctx: &ArmEmitterContext) -> (u32, u32, u32, u32, RegisterSize) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    let (rm, len) = match op {
        OpCode::SimdTbl(v) => (v.rm, v.len),
        _ => panic!("expected SimdTbl opcode"),
    };
    (op.simd_rd(), op.simd_rn(), rm, len, op.register_size())
}

fn read_simd_imm_op(ctx: &ArmEmitterContext) -> (u32, u32, i64, RegisterSize) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    let immediate = match op {
        OpCode::SimdImm(v) => v.immediate,
        _ => panic!("expected SimdImm opcode"),
    };
    (op.simd_rd(), op.simd_size(), immediate, op.register_size())
}

fn read_simd_fmov_op(ctx: &ArmEmitterContext) -> (u32, u32, i64) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    let immediate = match op {
        OpCode::SimdFmov(v) => v.immediate,
        _ => panic!("expected SimdFmov opcode"),
    };
    (op.simd_rd(), op.simd_size(), immediate)
}
