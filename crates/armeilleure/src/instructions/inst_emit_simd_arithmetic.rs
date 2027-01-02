// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD arithmetic instruction emitters (A64) -- integer operations only.
//!
//! Mirrors the integer portions of the C# `InstEmitSimdArithmetic` class.
//! All FP operations are omitted. ARM64 (AdvSimd) fast-paths are skipped.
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
use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec;
use super::inst_emit_simd_helper::{
    SaturatingFlags, SaturatingNarrowFlags, X86_PADD_INSTRUCTION, X86_PCMPEQ_INSTRUCTION,
    X86_PCMPGT_INSTRUCTION, X86_PMAXS_INSTRUCTION, X86_PMAXU_INSTRUCTION, X86_PMINS_INSTRUCTION,
    X86_PMINU_INSTRUCTION, X86_PMOVSXINSTRUCTION, X86_PMOVZX_INSTRUCTION, X86_PSUB_INSTRUCTION,
    emit_binary_signed_sat_q_add, emit_binary_signed_sat_q_sub, emit_native_call,
    emit_packed_add_sub_sat_q, emit_packed_doubling_mul_high_16, emit_saturating_binary_op,
    emit_saturating_narrow_op, emit_saturating_unary_op_sx, emit_scalar_binary_op_zx,
    emit_scalar_unary_op_sx, emit_set_qc_if_any, emit_signed_src_sat_q,
    emit_ssse3_vector_pairwise_op, emit_vector_binary_op_sx, emit_vector_binary_op_zx,
    emit_vector_extract, emit_vector_extract_sx, emit_vector_extract_zx, emit_vector_insert,
    emit_vector_long_across_vector_op_sx, emit_vector_long_across_vector_op_zx,
    emit_vector_pairwise_op_sx, emit_vector_pairwise_op_zx, emit_vector_ternary_op_sx,
    emit_vector_ternary_op_zx, emit_vector_unary_op_sx, emit_vector_widen_binary_op_by_elem_sx,
    emit_vector_widen_binary_op_by_elem_zx, emit_vector_widen_rm_binary_op_sx,
    emit_vector_widen_rm_binary_op_zx, emit_vector_widen_rn_rm_binary_op_sx,
    emit_vector_widen_rn_rm_binary_op_zx, emit_vector_widen_rn_rm_ternary_op_sx,
    emit_vector_widen_rn_rm_ternary_op_zx, emit_vector_widen_ternary_op_by_elem_sx,
    emit_vector_widen_ternary_op_by_elem_zx, get_vec_m_or_splat, x86_get_all_elements_i32,
    x86_get_all_elements_i64, x86_get_elements, x86_get_scalar_i64,
};
use super::soft_fallback::count_leading_signs;
use super::soft_float::{unsigned_recip_estimate, unsigned_rsqrt_estimate};

// =========================================================================
// Private helpers -- Abs
// =========================================================================

/// Compute the absolute value of a scalar element.
fn emit_abs(ctx: &mut ArmEmitterContext, op1: OperandId) -> OperandId {
    let zero = ctx.ctx.const_i64(0);
    let neg = ctx.ctx.negate(op1);
    let cmp = ctx.ctx.i_compare_greater_or_equal(op1, zero);
    ctx.ctx.conditional_select(cmp, op1, neg)
}

// =========================================================================
// Private helpers -- AddSub enum for SSE4.1 multiply
// =========================================================================

enum AddSub {
    None,
    Add,
    Subtract,
}

// =========================================================================
// Private helpers -- Max / Min for 64-bit fallback
// =========================================================================

fn emit_max_64_op(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    op2: OperandId,
    signed: bool,
) -> OperandId {
    let cmp = if signed {
        ctx.ctx.i_compare_greater_or_equal(op1, op2)
    } else {
        ctx.ctx.i_compare_greater_or_equal_ui(op1, op2)
    };
    ctx.ctx.conditional_select(cmp, op1, op2)
}

fn emit_min_64_op(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    op2: OperandId,
    signed: bool,
) -> OperandId {
    let cmp = if signed {
        ctx.ctx.i_compare_less_or_equal(op1, op2)
    } else {
        ctx.ctx.i_compare_less_or_equal_ui(op1, op2)
    };
    ctx.ctx.conditional_select(cmp, op1, op2)
}

// =========================================================================
// Private helpers -- High narrow
// =========================================================================

fn emit_high_narrow(
    ctx: &mut ArmEmitterContext,
    emit: fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    round: bool,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let elems = 8_u32 >> size;
    let e_size = 8_u32 << size;
    let part = if reg_size == RegisterSize::Simd128 {
        elems
    } else {
        0
    };

    let d = get_vec(ctx, rd as i32);
    let mut res = if part == 0 { ctx.ctx.vector_zero() } else { d };
    let round_const = 1_i64 << (e_size - 1);

    for index in 0..elems {
        let ne = emit_vector_extract_zx(ctx, rn, index, size + 1);
        let me = emit_vector_extract_zx(ctx, rm, index, size + 1);
        let mut de = emit(ctx, ne, me);
        if round {
            let rc = ctx.ctx.const_i64(round_const);
            de = ctx.ctx.add(de, rc);
        }
        let shift = ctx.ctx.const_i32(e_size as i32);
        de = ctx.ctx.shift_right_ui(de, shift);
        res = emit_vector_insert(ctx, res, de, part + index, size);
    }
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Private helpers -- Add long pairwise
// =========================================================================

fn emit_add_long_pairwise(ctx: &mut ArmEmitterContext, signed: bool, accumulate: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let pairs = op.get_pairs_count();

    let mut res = ctx.ctx.vector_zero();
    for index in 0..pairs {
        let pair_index = index << 1;
        let ne0 = emit_vector_extract(ctx, rn, pair_index, size, signed);
        let ne1 = emit_vector_extract(ctx, rn, pair_index + 1, size, signed);
        let mut e = ctx.ctx.add(ne0, ne1);
        if accumulate {
            let de = emit_vector_extract(ctx, rd, index, size + 1, signed);
            e = ctx.ctx.add(e, de);
        }
        res = emit_vector_insert(ctx, res, e, index, size + 1);
    }
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Private helpers -- Doubling multiply high half
// =========================================================================

fn emit_doubling_multiply_high_half(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    m: OperandId,
    round: bool,
) -> OperandId {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let e_size = (8_u32 << op.simd_size()) as i32;
    let mut res = ctx.ctx.multiply(n, m);
    if !round {
        let shift = ctx.ctx.const_i32(e_size - 1);
        res = ctx.ctx.shift_right_si(res, shift);
    } else {
        let round_const = 1_i64 << (e_size - 1);
        let one_c = ctx.ctx.const_i32(1);
        res = ctx.ctx.shift_left(res, one_c);
        let rc = ctx.ctx.const_i64(round_const);
        res = ctx.ctx.add(res, rc);
        let shift = ctx.ctx.const_i32(e_size);
        res = ctx.ctx.shift_right_si(res, shift);
        let min_val = ctx.ctx.const_i64(i64::from(i32::MIN));
        let is_int_min = ctx.ctx.i_compare_equal(res, min_val);
        let neg = ctx.ctx.negate(res);
        res = ctx.ctx.conditional_select(is_int_min, neg, res);
    }
    res
}

/// Wrapper: doubling multiply high half, non-rounding.
fn emit_dmulh_no_round(ctx: &mut ArmEmitterContext, n: OperandId, m: OperandId) -> OperandId {
    emit_doubling_multiply_high_half(ctx, n, m, false)
}

/// Wrapper: doubling multiply high half, rounding.
fn emit_dmulh_round(ctx: &mut ArmEmitterContext, n: OperandId, m: OperandId) -> OperandId {
    emit_doubling_multiply_high_half(ctx, n, m, true)
}

/// `SQDMULH` / `SQRDMULH`, vector or by element.
fn emit_doubling_mul_high_v(ctx: &mut ArmEmitterContext, round: bool, by_elem: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let is_simd128 = op.register_size() == RegisterSize::Simd128;

    if op.simd_size() == 1 {
        let n = get_vec(ctx, rn as i32);
        let m = get_vec_m_or_splat(ctx, by_elem);
        let res = emit_packed_doubling_mul_high_16(ctx, n, m, None, round, is_simd128);
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
        return;
    }

    let emit = if round {
        emit_dmulh_round
    } else {
        emit_dmulh_no_round
    };
    let flags = if by_elem {
        SaturatingFlags::SIGNED.or(SaturatingFlags::BY_ELEM)
    } else {
        SaturatingFlags::SIGNED
    };
    emit_saturating_binary_op(ctx, Some(emit), flags);
}

/// `SQRDMLAH` / (`sub`) `SQRDMLSH`: `d ± n * m` in double-width fixed point with a
/// single rounding and saturation (`FEAT_RDM`).
fn emit_rounding_doubling_mul_acc(
    ctx: &mut ArmEmitterContext,
    sub: bool,
    by_elem: bool,
    scalar: bool,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let elem_idx = if by_elem { op.simd_index() } else { 0 };
    let is_simd128 = op.register_size() == RegisterSize::Simd128;
    let elems = if scalar {
        1
    } else {
        op.get_bytes_count() >> size
    };

    if size == 1 && !scalar {
        let n = get_vec(ctx, rn as i32);
        let m = get_vec_m_or_splat(ctx, by_elem);
        let d = get_vec(ctx, rd as i32);
        let res = emit_packed_doubling_mul_high_16(ctx, n, m, Some((d, sub)), true, is_simd128);
        ctx.ctx.copy_to(d, res);
        return;
    }

    // Everything is halved relative to the architectural definition, so the
    // 32-bit case fits 64-bit arithmetic without changing the result.
    let shift = ctx.ctx.const_i32((8 << size) - 1);
    let bias = ctx.ctx.const_i64(1 << ((8 << size) - 2));
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract_sx(ctx, rn, index, size);
        let me = emit_vector_extract_sx(ctx, rm, if by_elem { elem_idx } else { index }, size);
        let de = emit_vector_extract_sx(ctx, rd, index, size);
        let product = ctx.ctx.multiply(ne, me);
        let acc = ctx.ctx.shift_left(de, shift);
        let acc = if sub {
            ctx.ctx.subtract(acc, product)
        } else {
            ctx.ctx.add(acc, product)
        };
        let acc = ctx.ctx.add(acc, bias);
        let acc = ctx.ctx.shift_right_si(acc, shift);
        let acc = emit_signed_src_sat_q(ctx, acc, size, true);
        res = emit_vector_insert(ctx, res, acc, index, size);
    }
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Private helpers -- SSE4.1 vector multiply with optional add/sub
// =========================================================================

fn emit_sse41_vector_mul_add_sub(ctx: &mut ArmEmitterContext, add_sub: &AddSub, by_elem: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec_m_or_splat(ctx, by_elem);

    let res = if size == 0 {
        // 8-bit multiply: split into high/low halves, blend.
        let c8 = ctx.ctx.const_i32(8);
        let ns8 = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLW, &[n, c8]);
        let ms8 = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLW, &[m, c8]);
        let r = ctx.ctx.add_intrinsic(Intrinsic::X86_PMULLW, &[ns8, ms8]);
        let r = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLW, &[r, c8]);
        let r2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PMULLW, &[n, m]);
        let mask = x86_get_all_elements_i32(ctx, 0x00FF_00FF_u32 as i32);
        ctx.ctx
            .add_intrinsic(Intrinsic::X86_PBLENDVB, &[r, r2, mask])
    } else if size == 1 {
        ctx.ctx.add_intrinsic(Intrinsic::X86_PMULLW, &[n, m])
    } else {
        ctx.ctx.add_intrinsic(Intrinsic::X86_PMULLD, &[n, m])
    };

    let d = get_vec(ctx, rd as i32);

    let res = match add_sub {
        AddSub::Add => {
            let add_inst = X86_PADD_INSTRUCTION[size as usize];
            ctx.ctx.add_intrinsic(add_inst, &[d, res])
        }
        AddSub::Subtract => {
            let sub_inst = X86_PSUB_INSTRUCTION[size as usize];
            ctx.ctx.add_intrinsic(sub_inst, &[d, res])
        }
        AddSub::None => res,
    };

    let res = if reg_size == RegisterSize::Simd64 {
        ctx.ctx.vector_zero_upper64(res)
    } else {
        res
    };

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Private helpers -- SSE absolute difference
// =========================================================================

fn emit_sse41_vector_sabd_op(
    ctx: &mut ArmEmitterContext,
    rd: u32,
    size: u32,
    reg_size: RegisterSize,
    n: OperandId,
    m: OperandId,
    is_long: bool,
) {
    let s = if is_long { size + 1 } else { size };
    let cmpgt_inst = X86_PCMPGT_INSTRUCTION[s as usize];
    let cmp_mask = ctx.ctx.add_intrinsic(cmpgt_inst, &[n, m]);
    let sub_inst = X86_PSUB_INSTRUCTION[s as usize];
    let res = ctx.ctx.add_intrinsic(sub_inst, &[n, m]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[cmp_mask, res]);
    let res2 = ctx.ctx.add_intrinsic(sub_inst, &[m, n]);
    let res2 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PANDN, &[cmp_mask, res2]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[res, res2]);
    let res = if !is_long && reg_size == RegisterSize::Simd64 {
        ctx.ctx.vector_zero_upper64(res)
    } else {
        res
    };
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

fn emit_sse41_vector_uabd_op(
    ctx: &mut ArmEmitterContext,
    rd: u32,
    size: u32,
    reg_size: RegisterSize,
    n: OperandId,
    m: OperandId,
    is_long: bool,
) {
    let s = if is_long { size + 1 } else { size };
    let max_inst = X86_PMAXU_INSTRUCTION[s as usize];
    let max = ctx.ctx.add_intrinsic(max_inst, &[m, n]);
    let cmpeq_inst = X86_PCMPEQ_INSTRUCTION[s as usize];
    let cmp_mask = ctx.ctx.add_intrinsic(cmpeq_inst, &[max, m]);
    let ones_mask = x86_get_all_elements_i64(ctx, -1_i64);
    let cmp_mask = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PANDN, &[cmp_mask, ones_mask]);
    let sub_inst = X86_PSUB_INSTRUCTION[s as usize];
    let res = ctx.ctx.add_intrinsic(sub_inst, &[n, m]);
    let res2 = ctx.ctx.add_intrinsic(sub_inst, &[m, n]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[cmp_mask, res]);
    let res2 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PANDN, &[cmp_mask, res2]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[res, res2]);
    let res = if !is_long && reg_size == RegisterSize::Simd64 {
        ctx.ctx.vector_zero_upper64(res)
    } else {
        res
    };
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Private helpers -- SSE widen helpers for SADDL/UADDL etc.
// =========================================================================

/// SSE4.1 widen-both path: sign/zero extend Rn and Rm, then apply op instruction.
fn emit_sse41_widen_both(
    ctx: &mut ArmEmitterContext,
    mov_inst: &[Intrinsic],
    op_inst: [Intrinsic; 4],
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let mut n = get_vec(ctx, rn as i32);
    let mut m = get_vec(ctx, rm as i32);

    if reg_size == RegisterSize::Simd128 {
        let c8 = ctx.ctx.const_i32(8);
        n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[n, c8]);
        m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[m, c8]);
    }

    let ext = mov_inst[size as usize];
    n = ctx.ctx.add_intrinsic(ext, &[n]);
    m = ctx.ctx.add_intrinsic(ext, &[m]);

    let arith = op_inst[(size + 1) as usize];
    let res = ctx.ctx.add_intrinsic(arith, &[n, m]);

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// SSE4.1 widen-Rm-only path: sign/zero extend Rm (not Rn), then apply op.
fn emit_sse41_widen_rm(
    ctx: &mut ArmEmitterContext,
    mov_inst: &[Intrinsic],
    op_inst: [Intrinsic; 4],
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let mut m = get_vec(ctx, rm as i32);

    if reg_size == RegisterSize::Simd128 {
        let c8 = ctx.ctx.const_i32(8);
        m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[m, c8]);
    }

    let ext = mov_inst[size as usize];
    m = ctx.ctx.add_intrinsic(ext, &[m]);

    let arith = op_inst[(size + 1) as usize];
    let res = ctx.ctx.add_intrinsic(arith, &[n, m]);

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// SSE4.1 widen-multiply path for SMULL/UMULL and, with `acc_inst`, for
/// SMLAL/UMLAL/SMLSL/UMLSL. Covers 8-bit and 16-bit source elements.
fn emit_sse41_widen_mul_acc(
    ctx: &mut ArmEmitterContext,
    mov_inst: &[Intrinsic],
    acc_inst: Option<[Intrinsic; 4]>,
    by_elem: bool,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let mut n = get_vec(ctx, rn as i32);
    let mut m = get_vec_m_or_splat(ctx, by_elem);

    if reg_size == RegisterSize::Simd128 {
        let c8 = ctx.ctx.const_i32(8);
        n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[n, c8]);
        m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[m, c8]);
    }

    let ext = mov_inst[size as usize];
    n = ctx.ctx.add_intrinsic(ext, &[n]);
    m = ctx.ctx.add_intrinsic(ext, &[m]);

    // Multiply: uses pmullw (size+1==1 => 16-bit) or pmulld (size+1==2 => 32-bit).
    let mul_inst = if size == 0 {
        Intrinsic::X86_PMULLW
    } else {
        Intrinsic::X86_PMULLD
    };
    let mut res = ctx.ctx.add_intrinsic(mul_inst, &[n, m]);

    if let Some(acc_inst) = acc_inst {
        let d = get_vec(ctx, rd as i32);
        let acc = acc_inst[(size + 1) as usize];
        res = ctx.ctx.add_intrinsic(acc, &[d, res]);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Private helpers -- packed across-vector reduction
// =========================================================================

/// Combine every lane of Rn into lane 0 with the packed operation of `insts`,
/// halving the number of live lanes at each step, and zero the other lanes.
fn emit_packed_across_vector_op(ctx: &mut ArmEmitterContext, insts: &[Intrinsic]) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let inst = insts[size as usize];
    let mut live_bytes = op.get_bytes_count();

    let mut res = get_vec(ctx, rn as i32);
    while live_bytes > 1 << size {
        live_bytes /= 2;
        let count = ctx.ctx.const_i32(live_bytes as i32);
        let upper = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[res, count]);
        res = ctx.ctx.add_intrinsic(inst, &[res, upper]);
    }

    let res = if size == 2 {
        ctx.ctx.vector_zero_upper96(res)
    } else {
        let element = x86_get_scalar_i64(ctx, (1 << (8 << size)) - 1);
        ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[res, element])
    };
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Private helpers -- rounding halving add
// =========================================================================

/// `(n + m + 1) >> 1` of every lane without widening, as
/// `(n | m) - ((n ^ m) >> 1)`.
fn emit_packed_rounding_halving_add(ctx: &mut ArmEmitterContext, signed: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let mut n = get_vec(ctx, rn as i32);
    let mut m = get_vec(ctx, rm as i32);

    // There is no byte shift. Bytes shift as 16-bit lanes with the incoming bit
    // masked off, which is a logical shift, so signed bytes are biased to
    // unsigned around the whole operation.
    let bias = (signed && size == 0).then(|| x86_get_all_elements_i32(ctx, -0x7F7F_7F80));
    if let Some(bias) = bias {
        n = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, bias]);
        m = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[m, bias]);
    }

    let either = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[n, m]);
    let differ = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, m]);
    let shift_inst = match (size, signed) {
        (0, _) | (1, false) => Intrinsic::X86_PSRLW,
        (1, true) => Intrinsic::X86_PSRAW,
        (_, false) => Intrinsic::X86_PSRLD,
        (_, true) => Intrinsic::X86_PSRAD,
    };
    let c1 = ctx.ctx.const_i32(1);
    let mut half = ctx.ctx.add_intrinsic(shift_inst, &[differ, c1]);
    if size == 0 {
        let mask = x86_get_all_elements_i32(ctx, 0x7F7F_7F7F);
        half = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[half, mask]);
    }
    let mut res = ctx
        .ctx
        .add_intrinsic(X86_PSUB_INSTRUCTION[size as usize], &[either, half]);

    if let Some(bias) = bias {
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[res, bias]);
    }
    if reg_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Private helpers -- CLZ vector (SSE)
// =========================================================================

/// CLZ for 8-bit elements using SSSE3 PSHUFB nibble lookup.
fn clz_v_i8(ctx: &mut ArmEmitterContext, arg: OperandId) -> OperandId {
    // CLZ nibble table: [4,3,2,2,1,1,1,1,0,0,0,0,0,0,0,0]
    // packed as scalar i64 = 0x01_01_01_01_02_02_03_04
    let clz_table = x86_get_scalar_i64(ctx, 0x01_01_01_01_02_02_03_04_i64);

    let mask_low = x86_get_all_elements_i32(ctx, 0x0f_0f_0f_0f);
    let c04 = x86_get_all_elements_i32(ctx, 0x04_04_04_04);

    // CLZ of low 4 bits.
    let lo_clz = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PSHUFB, &[clz_table, arg]);

    // High 4 bits.
    let c4 = ctx.ctx.const_i32(4);
    let hi_arg = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLW, &[arg, c4]);
    let hi_arg = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PAND, &[hi_arg, mask_low]);

    // CLZ of high 4 bits.
    let hi_clz = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PSHUFB, &[clz_table, hi_arg]);

    // If high nibble nonzero, discard low CLZ.
    let mask = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCMPEQB, &[hi_clz, c04]);
    let lo_clz = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[lo_clz, mask]);

    ctx.ctx
        .add_intrinsic(Intrinsic::X86_PADDB, &[lo_clz, hi_clz])
}

/// CLZ for 16-bit elements using SSSE3 (delegates to `clz_v_i8`).
fn clz_v_i16(ctx: &mut ArmEmitterContext, arg: OperandId) -> OperandId {
    let mask_swap = x86_get_elements(
        ctx,
        0x80_0f_80_0d_80_0b_80_09_u64 as i64,
        0x80_07_80_05_80_03_80_01_u64 as i64,
    );
    let mask_low = x86_get_all_elements_i32(ctx, 0x00ff_00ff_u32 as i32);
    let c0008 = x86_get_all_elements_i32(ctx, 0x0008_0008);

    // CLZ of each byte.
    let hilo_clz = clz_v_i8(ctx, arg);
    // Low-byte CLZ of each 16-bit element.
    let lo_clz = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PAND, &[hilo_clz, mask_low]);
    // High-byte CLZ of each 16-bit element.
    let hi_clz = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PSHUFB, &[hilo_clz, mask_swap]);

    // If high 8 bits nonzero, discard low CLZ.
    let mask = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCMPEQW, &[hi_clz, c0008]);
    let lo_clz = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[lo_clz, mask]);

    ctx.ctx
        .add_intrinsic(Intrinsic::X86_PADDW, &[lo_clz, hi_clz])
}

/// CLZ for 32-bit elements using SSE2 popcount approach.
fn clz_v_i32(ctx: &mut ArmEmitterContext, arg: OperandId) -> OperandId {
    let c55555555 = x86_get_all_elements_i32(ctx, 0x5555_5555);
    let c33333333 = x86_get_all_elements_i32(ctx, 0x3333_3333);
    let c0f0f0f0f = x86_get_all_elements_i32(ctx, 0x0f0f_0f0f);
    let c0000003f = x86_get_all_elements_i32(ctx, 0x0000_003f);

    let ones = ctx.ctx.vector_one();

    // Spread highest bit down: res |= res >> 1; res |= res >> 2; ...
    let c1 = ctx.ctx.const_i32(1);
    let c2 = ctx.ctx.const_i32(2);
    let c4 = ctx.ctx.const_i32(4);
    let c8 = ctx.ctx.const_i32(8);
    let c16 = ctx.ctx.const_i32(16);

    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[arg, c1]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[t, arg]);
    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res, c2]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[t, res]);
    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res, c4]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[t, res]);
    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res, c8]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[t, res]);
    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res, c16]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[t, res]);

    // Invert: leading zeros become leading ones.
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[res, ones]);

    // Population count of 32-bit elements.
    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res, c1]);
    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[t, c55555555]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSUBD, &[res, t]);

    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res, c2]);
    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[t, c33333333]);
    let t2 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PAND, &[res, c33333333]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[t, t2]);

    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res, c4]);
    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[t, res]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[t, c0f0f0f0f]);

    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res, c8]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[t, res]);

    let t = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLD, &[res, c16]);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[t, res]);

    ctx.ctx
        .add_intrinsic(Intrinsic::X86_PAND, &[res, c0000003f])
}

// =========================================================================
// Private helpers -- SSE2 128-bit shift left (for Pmull)
// =========================================================================

fn emit_sse2_sll_128(ctx: &mut ArmEmitterContext, op: OperandId, shift: i32) -> OperandId {
    if shift == 0 {
        return op;
    }
    let c8 = ctx.ctx.const_i32(8);
    let high = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLDQ, &[op, c8]);
    let c64ms = ctx.ctx.const_i32(64 - shift);
    let high = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLQ, &[high, c64ms]);
    let cs = ctx.ctx.const_i32(shift);
    let low = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLQ, &[op, cs]);
    ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[high, low])
}

// =========================================================================
// Private helpers -- Polynomial multiply (8-bit fallback)
// =========================================================================

fn emit_polynomial_multiply(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    m: OperandId,
    bits: u32,
) -> OperandId {
    let mut res = ctx.ctx.const_i64(0);
    for i in 0..bits {
        let i_c = ctx.ctx.const_i32(i as i32);
        let bit_n = ctx.ctx.shift_right_ui(n, i_c);
        let one = ctx.ctx.const_i64(1);
        let bit_n = ctx.ctx.bitwise_and(bit_n, one);
        // Create mask: 0 or all-ones.
        let zero = ctx.ctx.const_i64(0);
        let mask = ctx.ctx.subtract(zero, bit_n);
        let shifted = ctx.ctx.shift_left(m, i_c);
        let masked = ctx.ctx.bitwise_and(shifted, mask);
        res = ctx.ctx.bitwise_exclusive_or(res, masked);
    }
    res
}

// =========================================================================
// Public emitters -- Abs
// =========================================================================

/// Emits the `ABS` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_abs_s(ctx: &mut ArmEmitterContext) {
    emit_scalar_unary_op_sx(ctx, emit_abs);
}

/// Emits the `ABS` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_abs_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size() as usize;
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let zero = ctx.ctx.vector_zero();
    let neg = ctx
        .ctx
        .add_intrinsic(X86_PSUB_INSTRUCTION[size], &[zero, n]);
    let mut res = if size < 3 {
        ctx.ctx
            .add_intrinsic(X86_PMAXS_INSTRUCTION[size], &[n, neg])
    } else {
        let sign = ctx
            .ctx
            .add_intrinsic(X86_PCMPGT_INSTRUCTION[size], &[zero, n]);
        ctx.ctx
            .add_intrinsic(Intrinsic::X86_PBLENDVB, &[n, neg, sign])
    };
    if reg_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Public emitters -- Add
// =========================================================================

/// Emits the `ADD` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_add_s(ctx: &mut ArmEmitterContext) {
    emit_scalar_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2));
}

/// Emits the `ADD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_add_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 4 {
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        let add_inst = X86_PADD_INSTRUCTION[size as usize];
        let mut res = ctx.ctx.add_intrinsic(add_inst, &[n, m]);
        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2));
    }
}

// =========================================================================
// Public emitters -- Addhn
// =========================================================================

/// Emits the `ADDHN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_addhn_v(ctx: &mut ArmEmitterContext) {
    emit_high_narrow(ctx, |ctx, a, b| ctx.ctx.add(a, b), false);
}

// =========================================================================
// Public emitters -- Addp
// =========================================================================

/// Emits the `ADDP` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_addp_s(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let ne0 = emit_vector_extract_zx(ctx, rn, 0, size);
    let ne1 = emit_vector_extract_zx(ctx, rn, 1, size);
    let res = ctx.ctx.add(ne0, ne1);
    let z = ctx.ctx.vector_zero();
    let d_val = emit_vector_insert(ctx, z, res, 0, size);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Emits the `ADDP` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_addp_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 4 {
        emit_ssse3_vector_pairwise_op(ctx, &X86_PADD_INSTRUCTION);
    } else {
        emit_vector_pairwise_op_zx(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2));
    }
}

// =========================================================================
// Public emitters -- Addv
// =========================================================================

/// Emits the `ADDV` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_addv_v(ctx: &mut ArmEmitterContext) {
    emit_packed_across_vector_op(ctx, &X86_PADD_INSTRUCTION);
}

// =========================================================================
// Public emitters -- Cls
// =========================================================================

/// Emits the `CLS` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cls_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let bytes_count = op.get_bytes_count();
    let reg_size = op.register_size();

    let mut res = ctx.ctx.vector_zero();
    let elems = bytes_count >> size;
    let e_size = 8_i32 << size;

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(count_leading_signs as *const () as usize as i64);

    for index in 0..elems {
        let ne = emit_vector_extract_zx(ctx, rn, index, size);
        let size_op = ctx.ctx.const_i32(e_size);
        let de = ctx.ctx.call(fn_addr, OperandType::I64, &[ne, size_op]);
        res = emit_vector_insert(ctx, res, de, index, size);
    }

    if reg_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Public emitters -- Clz
// =========================================================================

/// Emits the `CLZ` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_clz_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let e_size = 8_u32 << size;
    let bytes_count = op.get_bytes_count();

    let n = get_vec(ctx, rn as i32);

    // SSE fast paths for 8/16/32-bit elements.
    let sse_res = match e_size {
        8 => Some(clz_v_i8(ctx, n)),
        16 => Some(clz_v_i16(ctx, n)),
        32 => Some(clz_v_i32(ctx, n)),
        _ => None,
    };

    let res = if let Some(mut r) = sse_res {
        if reg_size == RegisterSize::Simd64 {
            r = ctx.ctx.vector_zero_upper64(r);
        }
        r
    } else {
        // Fallback element loop (64-bit -- rarely used).
        let elems = bytes_count >> size;
        let mut r = ctx.ctx.vector_zero();
        for index in 0..elems {
            let ne = emit_vector_extract_zx(ctx, rn, index, size);
            // Software CLZ per element: count from MSB down.
            let mut count = ctx.ctx.const_i64(i64::from(e_size));
            for bit in (0..e_size).rev() {
                let bit_c = ctx.ctx.const_i32(bit as i32);
                let shifted = ctx.ctx.shift_right_ui(ne, bit_c);
                let one = ctx.ctx.const_i64(1);
                let is_set = ctx.ctx.bitwise_and(shifted, one);
                let zero = ctx.ctx.const_i64(0);
                let bit_set = ctx.ctx.i_compare_not_equal(is_set, zero);
                let new_count = ctx.ctx.const_i64(i64::from(e_size - 1 - bit));
                count = ctx.ctx.conditional_select(bit_set, new_count, count);
            }
            r = emit_vector_insert(ctx, r, count, index, size);
        }
        r
    };

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Public emitters -- Cnt
// =========================================================================

/// Emits the `CNT` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_cnt_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);

    // Number of set bits in each 4-bit value, 15 down to 0. A byte's count is the
    // sum for its two nibbles.
    let table = x86_get_elements(
        ctx,
        0x04_03_03_02_03_02_02_01_i64,
        0x03_02_02_01_02_01_01_00_i64,
    );
    let mask_low = x86_get_all_elements_i32(ctx, 0x0f_0f_0f_0f);

    let lo = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n, mask_low]);
    let lo_count = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[table, lo]);

    let c4 = ctx.ctx.const_i32(4);
    let hi = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLW, &[n, c4]);
    let hi = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[hi, mask_low]);
    let hi_count = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[table, hi]);

    let mut res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PADDB, &[lo_count, hi_count]);
    if reg_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Public emitters -- Mla / Mls / Mul
// =========================================================================

/// Emits the `MLA` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_mla_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size <= 2 {
        emit_sse41_vector_mul_add_sub(ctx, &AddSub::Add, false);
    } else {
        emit_vector_ternary_op_zx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.add(op1, m)
        });
    }
}

/// Emits the `MLA` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_mla_ve(ctx: &mut ArmEmitterContext) {
    emit_sse41_vector_mul_add_sub(ctx, &AddSub::Add, true);
}

/// Emits the `MLS` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_mls_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size <= 2 {
        emit_sse41_vector_mul_add_sub(ctx, &AddSub::Subtract, false);
    } else {
        emit_vector_ternary_op_zx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.subtract(op1, m)
        });
    }
}

/// Emits the `MLS` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_mls_ve(ctx: &mut ArmEmitterContext) {
    emit_sse41_vector_mul_add_sub(ctx, &AddSub::Subtract, true);
}

/// Emits the `MUL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_mul_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size <= 2 {
        emit_sse41_vector_mul_add_sub(ctx, &AddSub::None, false);
    } else {
        emit_vector_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.multiply(op1, op2));
    }
}

/// Emits the `MUL` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_mul_ve(ctx: &mut ArmEmitterContext) {
    emit_sse41_vector_mul_add_sub(ctx, &AddSub::None, true);
}

// =========================================================================
// Public emitters -- Neg
// =========================================================================

/// Emits the `NEG` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_neg_s(ctx: &mut ArmEmitterContext) {
    emit_scalar_unary_op_sx(ctx, |ctx, op1| ctx.ctx.negate(op1));
}

/// Emits the `NEG` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_neg_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 4 {
        let sub_inst = X86_PSUB_INSTRUCTION[size as usize];
        let z = ctx.ctx.vector_zero();
        let n = get_vec(ctx, rn as i32);
        let mut res = ctx.ctx.add_intrinsic(sub_inst, &[z, n]);
        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_unary_op_sx(ctx, |ctx, op1| ctx.ctx.negate(op1));
    }
}

// =========================================================================
// Public emitters -- Pmull
// =========================================================================

/// Carry-less product of every 16-bit lane of `n` and `m`, truncated to 16 bits.
/// Only the low 8 bits of each lane of `n` are used.
fn emit_polynomial_mul_16(ctx: &mut ArmEmitterContext, n: OperandId, m: OperandId) -> OperandId {
    let mut res = ctx.ctx.vector_zero();
    for i in 0..8_i32 {
        let c15mi = ctx.ctx.const_i32(15 - i);
        let mask = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLW, &[n, c15mi]);
        let c15 = ctx.ctx.const_i32(15);
        let mask = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRAW, &[mask, c15]);
        let ci = ctx.ctx.const_i32(i);
        let tmp = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLW, &[m, ci]);
        let tmp = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[tmp, mask]);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[res, tmp]);
    }
    res
}

/// Emits the `PMUL` (vector) instruction: the low byte of each byte-wise
/// polynomial product.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_pmul_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let c8 = ctx.ctx.const_i32(8);

    // The low byte of a product depends only on the low bytes of its operands,
    // so the even bytes need no widening; the odd ones move down and back up.
    let even = emit_polynomial_mul_16(ctx, n, m);
    let odd_n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLW, &[n, c8]);
    let odd_m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLW, &[m, c8]);
    let odd = emit_polynomial_mul_16(ctx, odd_n, odd_m);
    let odd = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLW, &[odd, c8]);
    let even_mask = x86_get_all_elements_i32(ctx, 0x00FF_00FF);
    let mut res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PBLENDVB, &[odd, even, even_mask]);

    if reg_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emits the `PMULL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_pmull_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size == 3 {
        // PCLMULQDQ path for 64-bit polynomial multiply.
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        let imm8 = if reg_size == RegisterSize::Simd64 {
            0b0000_0000
        } else {
            0b0001_0001
        };
        let imm = ctx.ctx.const_i32(imm8);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PCLMULQDQ, &[n, m, imm]);
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
        return;
    }

    // size == 0: 8-bit polynomial multiply -> 16-bit results.

    // Try SSE4.1 path.
    let mut n = get_vec(ctx, rn as i32);
    let mut m = get_vec(ctx, rm as i32);

    if reg_size == RegisterSize::Simd64 {
        n = ctx.ctx.vector_zero_upper64(n);
        m = ctx.ctx.vector_zero_upper64(m);
    } else {
        let c8 = ctx.ctx.const_i32(8);
        n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[n, c8]);
        m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[m, c8]);
    }

    n = ctx.ctx.add_intrinsic(Intrinsic::X86_PMOVZXBW, &[n]);
    m = ctx.ctx.add_intrinsic(Intrinsic::X86_PMOVZXBW, &[m]);

    let res = emit_polynomial_mul_16(ctx, n, m);

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Public emitters -- Raddhn / Rsubhn
// =========================================================================

/// Emits the `RADDHN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_raddhn_v(ctx: &mut ArmEmitterContext) {
    emit_high_narrow(ctx, |ctx, a, b| ctx.ctx.add(a, b), true);
}

/// Emits the `RSUBHN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_rsubhn_v(ctx: &mut ArmEmitterContext) {
    emit_high_narrow(ctx, |ctx, a, b| ctx.ctx.subtract(a, b), true);
}

// =========================================================================
// Public emitters -- Saba / Sabal
// =========================================================================

/// Emits the `SABA` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_saba_v(ctx: &mut ArmEmitterContext) {
    emit_vector_ternary_op_sx(ctx, |ctx, op1, op2, op3| {
        let diff = ctx.ctx.subtract(op2, op3);
        let abs = emit_abs(ctx, diff);
        ctx.ctx.add(op1, abs)
    });
}

/// Emits the `SABAL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sabal_v(ctx: &mut ArmEmitterContext) {
    emit_vector_widen_rn_rm_ternary_op_sx(ctx, |ctx, op1, op2, op3| {
        let diff = ctx.ctx.subtract(op2, op3);
        let abs = emit_abs(ctx, diff);
        ctx.ctx.add(op1, abs)
    });
}

// =========================================================================
// Public emitters -- Sabd / Sabdl
// =========================================================================

/// Emits the `SABD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sabd_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 3 {
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        emit_sse41_vector_sabd_op(ctx, rd, size, reg_size, n, m, false);
    } else {
        emit_vector_binary_op_sx(ctx, |ctx, op1, op2| {
            let diff = ctx.ctx.subtract(op1, op2);
            emit_abs(ctx, diff)
        });
    }
}

/// Emits the `SABDL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sabdl_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 2 {
        let mut n = get_vec(ctx, rn as i32);
        let mut m = get_vec(ctx, rm as i32);

        if reg_size == RegisterSize::Simd128 {
            let c8 = ctx.ctx.const_i32(8);
            n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[n, c8]);
            m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[m, c8]);
        }

        let ext = X86_PMOVSXINSTRUCTION[size as usize];
        n = ctx.ctx.add_intrinsic(ext, &[n]);
        m = ctx.ctx.add_intrinsic(ext, &[m]);

        emit_sse41_vector_sabd_op(ctx, rd, size, reg_size, n, m, true);
    } else {
        emit_vector_widen_rn_rm_binary_op_sx(ctx, |ctx, op1, op2| {
            let diff = ctx.ctx.subtract(op1, op2);
            emit_abs(ctx, diff)
        });
    }
}

// =========================================================================
// Public emitters -- Sadalp / Saddlp
// =========================================================================

/// Emits the `SADALP` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sadalp_v(ctx: &mut ArmEmitterContext) {
    emit_add_long_pairwise(ctx, true, true);
}

/// Emits the `SADDLP` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_saddlp_v(ctx: &mut ArmEmitterContext) {
    emit_add_long_pairwise(ctx, true, false);
}

// =========================================================================
// Public emitters -- Saddl / Saddw
// =========================================================================

/// Emits the `SADDL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_saddl_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_sse41_widen_both(ctx, &X86_PMOVSXINSTRUCTION, X86_PADD_INSTRUCTION);
    } else {
        emit_vector_widen_rn_rm_binary_op_sx(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2));
    }
}

/// Emits the `SADDLV` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_saddlv_v(ctx: &mut ArmEmitterContext) {
    emit_vector_long_across_vector_op_sx(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2));
}

/// Emits the `SADDW` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_saddw_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_sse41_widen_rm(ctx, &X86_PMOVSXINSTRUCTION, X86_PADD_INSTRUCTION);
    } else {
        emit_vector_widen_rm_binary_op_sx(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2));
    }
}

// =========================================================================
// Public emitters -- Shadd / Shsub
// =========================================================================

/// Emits the `SHADD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_shadd_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    // SSE2 fast path for size > 0 (16/32-bit elements).
    if size > 0 && size < 3 {
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);

        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n, m]);
        let res2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, m]);

        let shift_inst = if size == 1 {
            Intrinsic::X86_PSRAW
        } else {
            Intrinsic::X86_PSRAD
        };
        let c1 = ctx.ctx.const_i32(1);
        let res2 = ctx.ctx.add_intrinsic(shift_inst, &[res2, c1]);

        let add_inst = X86_PADD_INSTRUCTION[size as usize];
        let mut res = ctx.ctx.add_intrinsic(add_inst, &[res, res2]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_binary_op_sx(ctx, |ctx, op1, op2| {
            let s = ctx.ctx.add(op1, op2);
            let one = ctx.ctx.const_i32(1);
            ctx.ctx.shift_right_si(s, one)
        });
    }
}

/// Emits the `SHSUB` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_shsub_v(ctx: &mut ArmEmitterContext) {
    emit_vector_binary_op_sx(ctx, |ctx, op1, op2| {
        let s = ctx.ctx.subtract(op1, op2);
        let one = ctx.ctx.const_i32(1);
        ctx.ctx.shift_right_si(s, one)
    });
}

// =========================================================================
// Public emitters -- Smax / Smin / Smaxp / Sminp / Smaxv / Sminv
// =========================================================================

/// Emits the `SMAX` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smax_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 3 {
        let max_inst = X86_PMAXS_INSTRUCTION[size as usize];
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        let mut res = ctx.ctx.add_intrinsic(max_inst, &[n, m]);
        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_binary_op_sx(ctx, |ctx, op1, op2| emit_max_64_op(ctx, op1, op2, true));
    }
}

/// Emits the `SMAXP` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smaxp_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_ssse3_vector_pairwise_op(ctx, &X86_PMAXS_INSTRUCTION);
    } else {
        emit_vector_pairwise_op_sx(ctx, |ctx, op1, op2| emit_max_64_op(ctx, op1, op2, true));
    }
}

/// Emits the `SMAXV` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smaxv_v(ctx: &mut ArmEmitterContext) {
    emit_packed_across_vector_op(ctx, &X86_PMAXS_INSTRUCTION);
}

/// Emits the `SMIN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smin_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 3 {
        let min_inst = X86_PMINS_INSTRUCTION[size as usize];
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        let mut res = ctx.ctx.add_intrinsic(min_inst, &[n, m]);
        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_binary_op_sx(ctx, |ctx, op1, op2| emit_min_64_op(ctx, op1, op2, true));
    }
}

/// Emits the `SMINP` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sminp_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_ssse3_vector_pairwise_op(ctx, &X86_PMINS_INSTRUCTION);
    } else {
        emit_vector_pairwise_op_sx(ctx, |ctx, op1, op2| emit_min_64_op(ctx, op1, op2, true));
    }
}

/// Emits the `SMINV` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sminv_v(ctx: &mut ArmEmitterContext) {
    emit_packed_across_vector_op(ctx, &X86_PMINS_INSTRUCTION);
}

// =========================================================================
// Public emitters -- Smlal / Smlsl
// =========================================================================

/// Emits the `SMLAL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smlal_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 2 {
        emit_sse41_widen_mul_acc(
            ctx,
            &X86_PMOVSXINSTRUCTION,
            Some(X86_PADD_INSTRUCTION),
            false,
        );
    } else {
        emit_vector_widen_rn_rm_ternary_op_sx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.add(op1, m)
        });
    }
}

/// Emits the `SMLAL` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smlal_ve(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();

    if op.simd_size() < 2 {
        emit_sse41_widen_mul_acc(
            ctx,
            &X86_PMOVSXINSTRUCTION,
            Some(X86_PADD_INSTRUCTION),
            true,
        );
    } else {
        emit_vector_widen_ternary_op_by_elem_sx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.add(op1, m)
        });
    }
}

/// Emits the `SMLSL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smlsl_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 2 {
        emit_sse41_widen_mul_acc(
            ctx,
            &X86_PMOVSXINSTRUCTION,
            Some(X86_PSUB_INSTRUCTION),
            false,
        );
    } else {
        emit_vector_widen_rn_rm_ternary_op_sx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.subtract(op1, m)
        });
    }
}

/// Emits the `SMLSL` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smlsl_ve(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();

    if op.simd_size() < 2 {
        emit_sse41_widen_mul_acc(
            ctx,
            &X86_PMOVSXINSTRUCTION,
            Some(X86_PSUB_INSTRUCTION),
            true,
        );
    } else {
        emit_vector_widen_ternary_op_by_elem_sx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.subtract(op1, m)
        });
    }
}

// =========================================================================
// Public emitters -- Smull
// =========================================================================

/// Emits the `SMULL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smull_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();

    if op.simd_size() < 2 {
        emit_sse41_widen_mul_acc(ctx, &X86_PMOVSXINSTRUCTION, None, false);
    } else {
        emit_vector_widen_rn_rm_binary_op_sx(ctx, |ctx, op1, op2| ctx.ctx.multiply(op1, op2));
    }
}

/// Emits the `SMULL` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_smull_ve(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();

    if op.simd_size() < 2 {
        emit_sse41_widen_mul_acc(ctx, &X86_PMOVSXINSTRUCTION, None, true);
    } else {
        emit_vector_widen_binary_op_by_elem_sx(ctx, |ctx, op1, op2| ctx.ctx.multiply(op1, op2));
    }
}

// =========================================================================
// Public emitters -- Sqabs / Sqneg
// =========================================================================

/// Emits the `SQABS` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqabs_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_unary_op_sx(ctx, emit_abs, true);
}

/// Emits the `SQABS` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqabs_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_unary_op_sx(ctx, emit_abs, false);
}

/// Emits the `SQNEG` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqneg_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_unary_op_sx(ctx, |ctx, op1| ctx.ctx.negate(op1), true);
}

/// Emits the `SQNEG` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqneg_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_unary_op_sx(ctx, |ctx, op1| ctx.ctx.negate(op1), false);
}

// =========================================================================
// Public emitters -- Sqadd / Sqsub / Uqadd / Uqsub
// =========================================================================

/// Emits the `SQADD` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqadd_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(
        ctx,
        None,
        SaturatingFlags::SCALAR
            .or(SaturatingFlags::SIGNED)
            .or(SaturatingFlags::ADD),
    );
}

/// Emits the `SQADD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqadd_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(ctx, None, SaturatingFlags::SIGNED.or(SaturatingFlags::ADD));
}

/// Emits the `SQSUB` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqsub_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(
        ctx,
        None,
        SaturatingFlags::SCALAR
            .or(SaturatingFlags::SIGNED)
            .or(SaturatingFlags::SUB),
    );
}

/// Emits the `SQSUB` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqsub_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(ctx, None, SaturatingFlags::SIGNED.or(SaturatingFlags::SUB));
}

/// Emits the `UQADD` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqadd_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(ctx, None, SaturatingFlags::SCALAR.or(SaturatingFlags::ADD));
}

/// Emits the `UQADD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqadd_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(ctx, None, SaturatingFlags::ADD);
}

/// Emits the `UQSUB` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqsub_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(ctx, None, SaturatingFlags::SCALAR.or(SaturatingFlags::SUB));
}

/// Emits the `UQSUB` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqsub_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(ctx, None, SaturatingFlags::SUB);
}

// =========================================================================
// Public emitters -- Sqdmulh / Sqrdmulh
// =========================================================================

/// Emits the `SQDMULH` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqdmulh_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(
        ctx,
        Some(emit_dmulh_no_round),
        SaturatingFlags::SCALAR.or(SaturatingFlags::SIGNED),
    );
}

/// Emits the `SQDMULH` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqdmulh_v(ctx: &mut ArmEmitterContext) {
    emit_doubling_mul_high_v(ctx, false, false);
}

/// Emits the `SQDMULH` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqdmulh_ve(ctx: &mut ArmEmitterContext) {
    emit_doubling_mul_high_v(ctx, false, true);
}

/// Emits the `SQRDMULH` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrdmulh_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(
        ctx,
        Some(emit_dmulh_round),
        SaturatingFlags::SCALAR.or(SaturatingFlags::SIGNED),
    );
}

/// Emits the `SQRDMULH` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrdmulh_v(ctx: &mut ArmEmitterContext) {
    emit_doubling_mul_high_v(ctx, true, false);
}

/// Emits the `SQRDMULH` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrdmulh_ve(ctx: &mut ArmEmitterContext) {
    emit_doubling_mul_high_v(ctx, true, true);
}

/// Emits the `SQDMULH` (scalar, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqdmulh_se(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(
        ctx,
        Some(emit_dmulh_no_round),
        SaturatingFlags::SCALAR
            .or(SaturatingFlags::SIGNED)
            .or(SaturatingFlags::BY_ELEM),
    );
}

/// Emits the `SQRDMULH` (scalar, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqrdmulh_se(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(
        ctx,
        Some(emit_dmulh_round),
        SaturatingFlags::SCALAR
            .or(SaturatingFlags::SIGNED)
            .or(SaturatingFlags::BY_ELEM),
    );
}

// =========================================================================
// Public emitters -- Sqrdmlah / Sqrdmlsh (FEAT_RDM)
// =========================================================================

/// Emits the `SQRDMLAH` (scalar) instruction (`FEAT_RDM`).
pub fn emit_sqrdmlah_s(ctx: &mut ArmEmitterContext) {
    emit_rounding_doubling_mul_acc(ctx, false, false, true);
}

/// Emits the `SQRDMLAH` (scalar, by element) instruction (`FEAT_RDM`).
pub fn emit_sqrdmlah_se(ctx: &mut ArmEmitterContext) {
    emit_rounding_doubling_mul_acc(ctx, false, true, true);
}

/// Emits the `SQRDMLAH` (vector) instruction (`FEAT_RDM`).
pub fn emit_sqrdmlah_v(ctx: &mut ArmEmitterContext) {
    emit_rounding_doubling_mul_acc(ctx, false, false, false);
}

/// Emits the `SQRDMLAH` (vector, by element) instruction (`FEAT_RDM`).
pub fn emit_sqrdmlah_ve(ctx: &mut ArmEmitterContext) {
    emit_rounding_doubling_mul_acc(ctx, false, true, false);
}

/// Emits the `SQRDMLSH` (scalar) instruction (`FEAT_RDM`).
pub fn emit_sqrdmlsh_s(ctx: &mut ArmEmitterContext) {
    emit_rounding_doubling_mul_acc(ctx, true, false, true);
}

/// Emits the `SQRDMLSH` (scalar, by element) instruction (`FEAT_RDM`).
pub fn emit_sqrdmlsh_se(ctx: &mut ArmEmitterContext) {
    emit_rounding_doubling_mul_acc(ctx, true, true, true);
}

/// Emits the `SQRDMLSH` (vector) instruction (`FEAT_RDM`).
pub fn emit_sqrdmlsh_v(ctx: &mut ArmEmitterContext) {
    emit_rounding_doubling_mul_acc(ctx, true, false, false);
}

/// Emits the `SQRDMLSH` (vector, by element) instruction (`FEAT_RDM`).
pub fn emit_sqrdmlsh_ve(ctx: &mut ArmEmitterContext) {
    emit_rounding_doubling_mul_acc(ctx, true, true, false);
}

// =========================================================================
// Public emitters -- Sqxtn / Sqxtun / Uqxtn
// =========================================================================

/// Emits the `SQXTN` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqxtn_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_narrow_op(ctx, SaturatingNarrowFlags::SCALAR_SX_SX);
}

/// Emits the `SQXTN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqxtn_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_narrow_op(ctx, SaturatingNarrowFlags::VECTOR_SX_SX);
}

/// Emits the `SQXTUN` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqxtun_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_narrow_op(ctx, SaturatingNarrowFlags::SCALAR_SX_ZX);
}

/// Emits the `SQXTUN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sqxtun_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_narrow_op(ctx, SaturatingNarrowFlags::VECTOR_SX_ZX);
}

/// Emits the `UQXTN` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqxtn_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_narrow_op(ctx, SaturatingNarrowFlags::SCALAR_ZX_ZX);
}

/// Emits the `UQXTN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uqxtn_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_narrow_op(ctx, SaturatingNarrowFlags::VECTOR_ZX_ZX);
}

// =========================================================================
// Public emitters -- Srhadd / Ssubl / Ssubw
// =========================================================================

/// Emits the `SRHADD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_srhadd_v(ctx: &mut ArmEmitterContext) {
    emit_packed_rounding_halving_add(ctx, true);
}

/// Emits the `SSUBL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ssubl_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_sse41_widen_both(ctx, &X86_PMOVSXINSTRUCTION, X86_PSUB_INSTRUCTION);
    } else {
        emit_vector_widen_rn_rm_binary_op_sx(ctx, |ctx, op1, op2| ctx.ctx.subtract(op1, op2));
    }
}

/// Emits the `SSUBW` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ssubw_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_sse41_widen_rm(ctx, &X86_PMOVSXINSTRUCTION, X86_PSUB_INSTRUCTION);
    } else {
        emit_vector_widen_rm_binary_op_sx(ctx, |ctx, op1, op2| ctx.ctx.subtract(op1, op2));
    }
}

// =========================================================================
// Public emitters -- Sub / Subhn
// =========================================================================

/// Emits the `SUB` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sub_s(ctx: &mut ArmEmitterContext) {
    emit_scalar_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.subtract(op1, op2));
}

/// Emits the `SUB` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_sub_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 4 {
        let sub_inst = X86_PSUB_INSTRUCTION[size as usize];
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        let mut res = ctx.ctx.add_intrinsic(sub_inst, &[n, m]);
        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.subtract(op1, op2));
    }
}

/// Emits the `SUBHN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_subhn_v(ctx: &mut ArmEmitterContext) {
    emit_high_narrow(ctx, |ctx, a, b| ctx.ctx.subtract(a, b), false);
}

// =========================================================================
// Public emitters -- Urecpe / Ursqrte
// =========================================================================

/// Apply a pure estimate helper to every 32-bit lane of Rn.
fn emit_unsigned_estimate(ctx: &mut ArmEmitterContext, estimate: extern "C" fn(u64) -> u64) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let elems = op.get_bytes_count() >> 2;

    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract_zx(ctx, rn, index, 2);
        let e = emit_native_call(ctx, estimate as *const (), OperandType::I64, &[ne]);
        res = emit_vector_insert(ctx, res, e, index, 2);
    }
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emits the `URECPE` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_urecpe_v(ctx: &mut ArmEmitterContext) {
    emit_unsigned_estimate(ctx, unsigned_recip_estimate);
}

/// Emits the `URSQRTE` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_ursqrte_v(ctx: &mut ArmEmitterContext) {
    emit_unsigned_estimate(ctx, unsigned_rsqrt_estimate);
}

// =========================================================================
// Public emitters -- Suqadd / Usqadd
// =========================================================================

/// Emits the `SUQADD` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_suqadd_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(
        ctx,
        None,
        SaturatingFlags::SCALAR
            .or(SaturatingFlags::SIGNED)
            .or(SaturatingFlags::ACCUMULATE),
    );
}

/// Emits the `SUQADD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_suqadd_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(
        ctx,
        None,
        SaturatingFlags::SIGNED.or(SaturatingFlags::ACCUMULATE),
    );
}

/// Emits the `USQADD` (scalar) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_usqadd_s(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(
        ctx,
        None,
        SaturatingFlags::SCALAR.or(SaturatingFlags::ACCUMULATE),
    );
}

/// Emits the `USQADD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_usqadd_v(ctx: &mut ArmEmitterContext) {
    emit_saturating_binary_op(ctx, None, SaturatingFlags::ACCUMULATE);
}

// =========================================================================
// Public emitters -- Uaba / Uabal
// =========================================================================

/// Emits the `UABA` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uaba_v(ctx: &mut ArmEmitterContext) {
    emit_vector_ternary_op_zx(ctx, |ctx, op1, op2, op3| {
        let diff = ctx.ctx.subtract(op2, op3);
        let abs = emit_abs(ctx, diff);
        ctx.ctx.add(op1, abs)
    });
}

/// Emits the `UABAL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uabal_v(ctx: &mut ArmEmitterContext) {
    emit_vector_widen_rn_rm_ternary_op_zx(ctx, |ctx, op1, op2, op3| {
        let diff = ctx.ctx.subtract(op2, op3);
        let abs = emit_abs(ctx, diff);
        ctx.ctx.add(op1, abs)
    });
}

// =========================================================================
// Public emitters -- Uabd / Uabdl
// =========================================================================

/// Emits the `UABD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uabd_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 3 {
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        emit_sse41_vector_uabd_op(ctx, rd, size, reg_size, n, m, false);
    } else {
        emit_vector_binary_op_zx(ctx, |ctx, op1, op2| {
            let diff = ctx.ctx.subtract(op1, op2);
            emit_abs(ctx, diff)
        });
    }
}

/// Emits the `UABDL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uabdl_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 2 {
        let mut n = get_vec(ctx, rn as i32);
        let mut m = get_vec(ctx, rm as i32);

        if reg_size == RegisterSize::Simd128 {
            let c8 = ctx.ctx.const_i32(8);
            n = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[n, c8]);
            m = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[m, c8]);
        }

        let ext = X86_PMOVZX_INSTRUCTION[size as usize];
        n = ctx.ctx.add_intrinsic(ext, &[n]);
        m = ctx.ctx.add_intrinsic(ext, &[m]);

        emit_sse41_vector_uabd_op(ctx, rd, size, reg_size, n, m, true);
    } else {
        emit_vector_widen_rn_rm_binary_op_zx(ctx, |ctx, op1, op2| {
            let diff = ctx.ctx.subtract(op1, op2);
            emit_abs(ctx, diff)
        });
    }
}

// =========================================================================
// Public emitters -- Uadalp / Uaddlp
// =========================================================================

/// Emits the `UADALP` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uadalp_v(ctx: &mut ArmEmitterContext) {
    emit_add_long_pairwise(ctx, false, true);
}

/// Emits the `UADDLP` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uaddlp_v(ctx: &mut ArmEmitterContext) {
    emit_add_long_pairwise(ctx, false, false);
}

// =========================================================================
// Public emitters -- Uaddl / Uaddlv / Uaddw
// =========================================================================

/// Emits the `UADDL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uaddl_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_sse41_widen_both(ctx, &X86_PMOVZX_INSTRUCTION, X86_PADD_INSTRUCTION);
    } else {
        emit_vector_widen_rn_rm_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2));
    }
}

/// Emits the `UADDLV` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uaddlv_v(ctx: &mut ArmEmitterContext) {
    emit_vector_long_across_vector_op_zx(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2));
}

/// Emits the `UADDW` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uaddw_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_sse41_widen_rm(ctx, &X86_PMOVZX_INSTRUCTION, X86_PADD_INSTRUCTION);
    } else {
        emit_vector_widen_rm_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.add(op1, op2));
    }
}

// =========================================================================
// Public emitters -- Uhadd / Uhsub
// =========================================================================

/// Emits the `UHADD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uhadd_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    // SSE2 fast path for size > 0 (16/32-bit elements).
    if size > 0 && size < 3 {
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);

        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n, m]);
        let res2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, m]);

        let shift_inst = if size == 1 {
            Intrinsic::X86_PSRLW
        } else {
            Intrinsic::X86_PSRLD
        };
        let c1 = ctx.ctx.const_i32(1);
        let res2 = ctx.ctx.add_intrinsic(shift_inst, &[res2, c1]);

        let add_inst = X86_PADD_INSTRUCTION[size as usize];
        let mut res = ctx.ctx.add_intrinsic(add_inst, &[res, res2]);

        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_binary_op_zx(ctx, |ctx, op1, op2| {
            let s = ctx.ctx.add(op1, op2);
            let one = ctx.ctx.const_i32(1);
            ctx.ctx.shift_right_ui(s, one)
        });
    }
}

/// Emits the `UHSUB` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uhsub_v(ctx: &mut ArmEmitterContext) {
    emit_vector_binary_op_zx(ctx, |ctx, op1, op2| {
        let s = ctx.ctx.subtract(op1, op2);
        let one = ctx.ctx.const_i32(1);
        ctx.ctx.shift_right_ui(s, one)
    });
}

// =========================================================================
// Public emitters -- Umax / Umin / Umaxp / Uminp / Umaxv / Uminv
// =========================================================================

/// Emits the `UMAX` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umax_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 3 {
        let max_inst = X86_PMAXU_INSTRUCTION[size as usize];
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        let mut res = ctx.ctx.add_intrinsic(max_inst, &[n, m]);
        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_binary_op_zx(ctx, |ctx, op1, op2| emit_max_64_op(ctx, op1, op2, false));
    }
}

/// Emits the `UMAXP` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umaxp_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_ssse3_vector_pairwise_op(ctx, &X86_PMAXU_INSTRUCTION);
    } else {
        emit_vector_pairwise_op_zx(ctx, |ctx, op1, op2| emit_max_64_op(ctx, op1, op2, false));
    }
}

/// Emits the `UMAXV` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umaxv_v(ctx: &mut ArmEmitterContext) {
    emit_packed_across_vector_op(ctx, &X86_PMAXU_INSTRUCTION);
}

/// Emits the `UMIN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umin_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    if size < 3 {
        let min_inst = X86_PMINU_INSTRUCTION[size as usize];
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        let mut res = ctx.ctx.add_intrinsic(min_inst, &[n, m]);
        if reg_size == RegisterSize::Simd64 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_binary_op_zx(ctx, |ctx, op1, op2| emit_min_64_op(ctx, op1, op2, false));
    }
}

/// Emits the `UMINP` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uminp_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_ssse3_vector_pairwise_op(ctx, &X86_PMINU_INSTRUCTION);
    } else {
        emit_vector_pairwise_op_zx(ctx, |ctx, op1, op2| emit_min_64_op(ctx, op1, op2, false));
    }
}

/// Emits the `UMINV` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_uminv_v(ctx: &mut ArmEmitterContext) {
    emit_packed_across_vector_op(ctx, &X86_PMINU_INSTRUCTION);
}

// =========================================================================
// Public emitters -- Umlal / Umlsl
// =========================================================================

/// Emits the `UMLAL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umlal_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 2 {
        emit_sse41_widen_mul_acc(
            ctx,
            &X86_PMOVZX_INSTRUCTION,
            Some(X86_PADD_INSTRUCTION),
            false,
        );
    } else {
        emit_vector_widen_rn_rm_ternary_op_zx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.add(op1, m)
        });
    }
}

/// Emits the `UMLAL` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umlal_ve(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();

    if op.simd_size() < 2 {
        emit_sse41_widen_mul_acc(
            ctx,
            &X86_PMOVZX_INSTRUCTION,
            Some(X86_PADD_INSTRUCTION),
            true,
        );
    } else {
        emit_vector_widen_ternary_op_by_elem_zx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.add(op1, m)
        });
    }
}

/// Emits the `UMLSL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umlsl_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 2 {
        emit_sse41_widen_mul_acc(
            ctx,
            &X86_PMOVZX_INSTRUCTION,
            Some(X86_PSUB_INSTRUCTION),
            false,
        );
    } else {
        emit_vector_widen_rn_rm_ternary_op_zx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.subtract(op1, m)
        });
    }
}

/// Emits the `UMLSL` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umlsl_ve(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();

    if op.simd_size() < 2 {
        emit_sse41_widen_mul_acc(
            ctx,
            &X86_PMOVZX_INSTRUCTION,
            Some(X86_PSUB_INSTRUCTION),
            true,
        );
    } else {
        emit_vector_widen_ternary_op_by_elem_zx(ctx, |ctx, op1, op2, op3| {
            let m = ctx.ctx.multiply(op2, op3);
            ctx.ctx.subtract(op1, m)
        });
    }
}

// =========================================================================
// Public emitters -- Umull
// =========================================================================

/// Emits the `UMULL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umull_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();

    if op.simd_size() < 2 {
        emit_sse41_widen_mul_acc(ctx, &X86_PMOVZX_INSTRUCTION, None, false);
    } else {
        emit_vector_widen_rn_rm_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.multiply(op1, op2));
    }
}

/// Emits the `UMULL` (vector, by element) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_umull_ve(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();

    if op.simd_size() < 2 {
        emit_sse41_widen_mul_acc(ctx, &X86_PMOVZX_INSTRUCTION, None, true);
    } else {
        emit_vector_widen_binary_op_by_elem_zx(ctx, |ctx, op1, op2| ctx.ctx.multiply(op1, op2));
    }
}

// =========================================================================
// Public emitters -- Urhadd
// =========================================================================

/// Emits the `URHADD` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_urhadd_v(ctx: &mut ArmEmitterContext) {
    emit_packed_rounding_halving_add(ctx, false);
}

// =========================================================================
// Public emitters -- Usubl / Usubw
// =========================================================================

/// Emits the `USUBL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_usubl_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_sse41_widen_both(ctx, &X86_PMOVZX_INSTRUCTION, X86_PSUB_INSTRUCTION);
    } else {
        emit_vector_widen_rn_rm_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.subtract(op1, op2));
    }
}

/// Emits the `USUBW` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_usubw_v(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();

    if size < 3 {
        emit_sse41_widen_rm(ctx, &X86_PMOVZX_INSTRUCTION, X86_PSUB_INSTRUCTION);
    } else {
        emit_vector_widen_rm_binary_op_zx(ctx, |ctx, op1, op2| ctx.ctx.subtract(op1, op2));
    }
}

// =========================================================================
// Public emitters -- ARMv8.2 FEAT_DotProd (SDOT / UDOT)
// =========================================================================

fn emit_dot_prod(ctx: &mut ArmEmitterContext, signed: bool, by_elem: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec_m_or_splat(ctx, by_elem);
    let c8 = ctx.ctx.const_i32(8);
    let c16 = ctx.ctx.const_i32(16);

    let (shr16_inst, shr32_inst) = if signed {
        (Intrinsic::X86_PSRAW, Intrinsic::X86_PSRAD)
    } else {
        (Intrinsic::X86_PSRLW, Intrinsic::X86_PSRLD)
    };
    // Widen the even and odd bytes of each 16-bit lane in place, so all four
    // products of a 32-bit lane stay inside it.
    let even = |ctx: &mut ArmEmitterContext, value: OperandId| {
        let value = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLW, &[value, c8]);
        ctx.ctx.add_intrinsic(shr16_inst, &[value, c8])
    };
    let odd = |ctx: &mut ArmEmitterContext, value: OperandId| {
        ctx.ctx.add_intrinsic(shr16_inst, &[value, c8])
    };
    let even_n = even(ctx, n);
    let even_m = even(ctx, m);
    let even_products = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PMULLW, &[even_n, even_m]);
    let odd_n = odd(ctx, n);
    let odd_m = odd(ctx, m);
    let odd_products = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PMULLW, &[odd_n, odd_m]);

    let mut res = get_vec(ctx, rd as i32);
    for products in [even_products, odd_products] {
        let low = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSLLD, &[products, c16]);
        let low = ctx.ctx.add_intrinsic(shr32_inst, &[low, c16]);
        let high = ctx.ctx.add_intrinsic(shr32_inst, &[products, c16]);
        let pair = ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[low, high]);
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[res, pair]);
    }

    if reg_size == RegisterSize::Simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emits the `SDOT` (vector) instruction (`FEAT_DotProd`).
pub fn emit_sdot_v(ctx: &mut ArmEmitterContext) {
    emit_dot_prod(ctx, true, false);
}

/// Emits the `SDOT` (by element) instruction (`FEAT_DotProd`).
pub fn emit_sdot_ve(ctx: &mut ArmEmitterContext) {
    emit_dot_prod(ctx, true, true);
}

/// Emits the `UDOT` (vector) instruction (`FEAT_DotProd`).
pub fn emit_udot_v(ctx: &mut ArmEmitterContext) {
    emit_dot_prod(ctx, false, false);
}

/// Emits the `UDOT` (by element) instruction (`FEAT_DotProd`).
pub fn emit_udot_ve(ctx: &mut ArmEmitterContext) {
    emit_dot_prod(ctx, false, true);
}

// =========================================================================
// Public emitters -- SQDMLAL / SQDMLSL / SQDMULL (scalar, vector & by-element)
// =========================================================================

#[derive(Clone, Copy)]
enum SqdLongOp {
    Mul,
    Add,
    Sub,
}

/// The vector forms of [`emit_sqd_long`] on 16-bit sources.
fn emit_packed_sqd_long_16(ctx: &mut ArmEmitterContext, kind: SqdLongOp, by_elem: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let high = op.register_size() == RegisterSize::Simd128;

    let n = get_vec(ctx, rn as i32);
    let m = get_vec_m_or_splat(ctx, by_elem);
    let widen = |ctx: &mut ArmEmitterContext, mut value: OperandId| {
        if high {
            let c8 = ctx.ctx.const_i32(8);
            value = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[value, c8]);
        }
        ctx.ctx.add_intrinsic(Intrinsic::X86_PMOVSXWD, &[value])
    };
    let n = widen(ctx, n);
    let m = widen(ctx, m);
    let product = ctx.ctx.add_intrinsic(Intrinsic::X86_PMULLD, &[n, m]);
    let doubled = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PADDD, &[product, product]);
    // Only MIN * MIN overflows, to exactly i32::MIN; inverting that gives MAX.
    let min = x86_get_all_elements_i32(ctx, i32::MIN);
    let mut saturated = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCMPEQD, &[doubled, min]);
    let mut res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PXOR, &[doubled, saturated]);

    if !matches!(kind, SqdLongOp::Mul) {
        let d = get_vec(ctx, rd as i32);
        let sub = matches!(kind, SqdLongOp::Sub);
        let (acc, acc_saturated) = emit_packed_add_sub_sat_q(ctx, d, res, 2, true, sub);
        res = acc;
        saturated = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_POR, &[saturated, acc_saturated]);
    }
    emit_set_qc_if_any(ctx, saturated, true);

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

fn emit_sqd_long(ctx: &mut ArmEmitterContext, kind: SqdLongOp, by_elem: bool, scalar: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();
    let elem_idx = if by_elem { op.simd_index() } else { 0 };

    if size == 1 && !scalar {
        emit_packed_sqd_long_16(ctx, kind, by_elem);
        return;
    }

    let elems = if scalar { 1 } else { 8u32 >> size };
    let part = if !scalar && reg_size == RegisterSize::Simd128 {
        elems
    } else {
        0
    };

    let mut res = ctx.ctx.vector_zero();
    for i in 0..elems {
        let ne = emit_vector_extract_sx(ctx, rn, part + i, size);
        let me = emit_vector_extract_sx(ctx, rm, if by_elem { elem_idx } else { part + i }, size);
        let prod = ctx.ctx.multiply(ne, me);

        // The doubled product saturates on its own before it is accumulated, and
        // either step sets FPSR.QC. Only MIN * MIN overflows the doubling.
        let val = if size == 1 {
            let doubled = ctx.ctx.add(prod, prod);
            let prod = emit_signed_src_sat_q(ctx, doubled, 2, true);
            match kind {
                SqdLongOp::Mul => prod,
                SqdLongOp::Add => {
                    let de = emit_vector_extract_sx(ctx, rd, i, 2);
                    let sum = ctx.ctx.add(de, prod);
                    emit_signed_src_sat_q(ctx, sum, 2, true)
                }
                SqdLongOp::Sub => {
                    let de = emit_vector_extract_sx(ctx, rd, i, 2);
                    let diff = ctx.ctx.subtract(de, prod);
                    emit_signed_src_sat_q(ctx, diff, 2, true)
                }
            }
        } else {
            let prod = emit_binary_signed_sat_q_add(ctx, prod, prod);
            match kind {
                SqdLongOp::Mul => prod,
                SqdLongOp::Add => {
                    let de = emit_vector_extract_sx(ctx, rd, i, 3);
                    emit_binary_signed_sat_q_add(ctx, de, prod)
                }
                SqdLongOp::Sub => {
                    let de = emit_vector_extract_sx(ctx, rd, i, 3);
                    emit_binary_signed_sat_q_sub(ctx, de, prod)
                }
            }
        };

        res = emit_vector_insert(ctx, res, val, i, size + 1);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emits the `SQDMLAL` (scalar) instruction.
pub fn emit_sqdmlal_s(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Add, false, true);
}

/// Emits the `SQDMLAL` (scalar, by element) instruction.
pub fn emit_sqdmlal_se(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Add, true, true);
}

/// Emits the `SQDMLAL` (vector) instruction.
pub fn emit_sqdmlal_v(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Add, false, false);
}

/// Emits the `SQDMLAL` (by element) instruction.
pub fn emit_sqdmlal_ve(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Add, true, false);
}

/// Emits the `SQDMLSL` (scalar) instruction.
pub fn emit_sqdmlsl_s(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Sub, false, true);
}

/// Emits the `SQDMLSL` (scalar, by element) instruction.
pub fn emit_sqdmlsl_se(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Sub, true, true);
}

/// Emits the `SQDMLSL` (vector) instruction.
pub fn emit_sqdmlsl_v(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Sub, false, false);
}

/// Emits the `SQDMLSL` (by element) instruction.
pub fn emit_sqdmlsl_ve(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Sub, true, false);
}

/// Emits the `SQDMULL` (scalar) instruction.
pub fn emit_sqdmull_s(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Mul, false, true);
}

/// Emits the `SQDMULL` (scalar, by element) instruction.
pub fn emit_sqdmull_se(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Mul, true, true);
}

/// Emits the `SQDMULL` (vector) instruction.
pub fn emit_sqdmull_v(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Mul, false, false);
}

/// Emits the `SQDMULL` (by element) instruction.
pub fn emit_sqdmull_ve(ctx: &mut ArmEmitterContext) {
    emit_sqd_long(ctx, SqdLongOp::Mul, true, false);
}
