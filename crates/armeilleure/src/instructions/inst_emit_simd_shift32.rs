// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32 SIMD shift instruction emitters (ported from `InstEmitSimdShift32.cs`).

#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::match_same_arms,
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_ref_mut,
    clippy::redundant_pub_crate,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::comparison_chain,
    clippy::doc_markdown
)]

use std::cmp;

use crate::intermediate_repr::{BasicBlockFrequency, OperandId, OperandType};
use crate::state::FpState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_vec_a32, set_fp_flag};
use super::inst_emit_simd_helper::emit_vector_insert;
use super::inst_emit_simd_helper32::{
    emit_vector_binary_op_sx32, emit_vector_binary_op_zx32, emit_vector_extract_32,
    emit_vector_imm_binary_qd_qm_op_sx32, emit_vector_imm_binary_qd_qm_op_zx32,
    emit_vector_unary_narrow_op32, emit_vector_unary_op_sx32, emit_vector_unary_op_sx32_accum,
    emit_vector_unary_op_zx32, emit_vector_unary_op_zx32_accum, read_a32_simd,
    read_a32_simd_sh_imm,
};
use super::soft_fallback::{signed_shr_imm64, unsigned_shr_imm64};

// =========================================================================
// VQRSHRN / VQRSHRUN
// =========================================================================

pub fn emit_vqrshrn(ctx: &mut ArmEmitterContext) {
    let (op, _) = read_a32_simd_sh_imm(ctx);
    if op.u_flag {
        emit_round_shr_imm_saturating_narrow_op(ctx, SHR_NARROW_VEC_ZX_ZX);
    } else {
        emit_round_shr_imm_saturating_narrow_op(ctx, SHR_NARROW_VEC_SX_SX);
    }
}

pub fn emit_vqrshrun(ctx: &mut ArmEmitterContext) {
    emit_round_shr_imm_saturating_narrow_op(ctx, SHR_NARROW_VEC_SX_ZX);
}

// =========================================================================
// VQSHRN / VQSHRUN
// =========================================================================

pub fn emit_vqshrn(ctx: &mut ArmEmitterContext) {
    let (op, _) = read_a32_simd_sh_imm(ctx);
    if op.u_flag {
        emit_shr_imm_saturating_narrow_op(ctx, SHR_NARROW_VEC_ZX_ZX);
    } else {
        emit_shr_imm_saturating_narrow_op(ctx, SHR_NARROW_VEC_SX_SX);
    }
}

pub fn emit_vqshrun(ctx: &mut ArmEmitterContext) {
    emit_shr_imm_saturating_narrow_op(ctx, SHR_NARROW_VEC_SX_ZX);
}

// =========================================================================
// VRSHR / VRSHRN / VRSRA
// =========================================================================

pub fn emit_vrshr(ctx: &mut ArmEmitterContext) {
    emit_round_shr_imm_op(ctx, false);
}

pub fn emit_vrshrn(ctx: &mut ArmEmitterContext) {
    emit_round_shr_imm_narrow_op(ctx, false);
}

pub fn emit_vrsra(ctx: &mut ArmEmitterContext) {
    emit_round_shr_imm_op(ctx, true);
}

// =========================================================================
// VSHL
// =========================================================================

pub fn emit_vshl(ctx: &mut ArmEmitterContext) {
    let (_op, shift) = read_a32_simd_sh_imm(ctx);
    let shift_const = ctx.ctx.const_i32(shift);
    emit_vector_unary_op_zx32(ctx, |ctx, op1| ctx.ctx.shift_left(op1, shift_const));
}

pub fn emit_vshl_i(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    let size = op.size;
    if op.u_flag {
        emit_vector_binary_op_zx32(ctx, |ctx, op1, op2| {
            emit_shl_reg_op(ctx, op2, op1, size, true)
        });
    } else {
        emit_vector_binary_op_sx32(ctx, |ctx, op1, op2| {
            emit_shl_reg_op(ctx, op2, op1, size, false)
        });
    }
}

// =========================================================================
// VSHLL / VSHLL2
// =========================================================================

pub fn emit_vshll(ctx: &mut ArmEmitterContext) {
    let (op, shift) = read_a32_simd_sh_imm(ctx);
    let mut res = ctx.ctx.vector_zero();
    let elems = op.bytes_count >> op.size as i32;

    for index in 0..elems {
        let mut me = emit_vector_extract_32(ctx, op.qm, op.im + index, op.size, !op.u_flag);

        if op.size == 2 {
            me = if op.u_flag {
                ctx.ctx.zero_extend32(OperandType::I64, me)
            } else {
                ctx.ctx.sign_extend32(OperandType::I64, me)
            };
        }

        let shift_c = ctx.ctx.const_i32(shift);
        me = ctx.ctx.shift_left(me, shift_c);

        res = emit_vector_insert(ctx, res, me, index as u32, op.size + 1);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

pub fn emit_vshll2(ctx: &mut ArmEmitterContext) {
    let op = read_a32_simd(ctx);
    let mut res = ctx.ctx.vector_zero();
    let elems = op.bytes_count >> op.size as i32;

    for index in 0..elems {
        let mut me = emit_vector_extract_32(ctx, op.qm, op.im + index, op.size, !op.u_flag);

        if op.size == 2 {
            me = if op.u_flag {
                ctx.ctx.zero_extend32(OperandType::I64, me)
            } else {
                ctx.ctx.sign_extend32(OperandType::I64, me)
            };
        }

        let shift_amount = 8i32 << op.size;
        let shift_c = ctx.ctx.const_i32(shift_amount);
        me = ctx.ctx.shift_left(me, shift_c);

        res = emit_vector_insert(ctx, res, me, index as u32, op.size + 1);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// VSHR / VSHRN
// =========================================================================

pub fn emit_vshr(ctx: &mut ArmEmitterContext) {
    let (op, shift_field) = read_a32_simd_sh_imm(ctx);
    let shift = get_imm_shr(op.size, shift_field);
    let max_shift = (8i32 << op.size) - 1;

    if op.u_flag {
        emit_vector_unary_op_zx32(ctx, |ctx, op1| {
            if shift > max_shift {
                let ty = ctx.ctx.operand(op1).ty;
                ctx.ctx.const_typed(ty, 0)
            } else {
                let sc = ctx.ctx.const_i32(shift);
                ctx.ctx.shift_right_ui(op1, sc)
            }
        });
    } else {
        let clamped = cmp::min(max_shift, shift);
        emit_vector_unary_op_sx32(ctx, |ctx, op1| {
            let sc = ctx.ctx.const_i32(clamped);
            ctx.ctx.shift_right_si(op1, sc)
        });
    }
}

pub fn emit_vshrn(ctx: &mut ArmEmitterContext) {
    let (op, shift_field) = read_a32_simd_sh_imm(ctx);
    let shift = get_imm_shr(op.size, shift_field);
    let sc = ctx.ctx.const_i32(shift);

    emit_vector_unary_narrow_op32(ctx, |ctx, op1| ctx.ctx.shift_right_ui(op1, sc), false);
}

// =========================================================================
// VSLI
// =========================================================================

pub fn emit_vsli_i(ctx: &mut ArmEmitterContext) {
    let (op, shift_field) = read_a32_simd_sh_imm(ctx);
    let shift = shift_field;

    #[allow(clippy::cast_sign_loss)]
    let mask: u64 = if shift != 0 {
        u64::MAX >> (64 - shift as u32)
    } else {
        0
    };

    let mut res = get_vec_a32(ctx, op.qd);
    let elems = op.bytes_count >> op.size as i32;

    for index in 0..elems {
        let me = emit_vector_extract_32(ctx, op.qm, op.im + index, op.size, false);

        let shift_c = ctx.ctx.const_i32(shift);
        let ne_shifted = ctx.ctx.shift_left(me, shift_c);

        let de = emit_vector_extract_32(ctx, op.qd, op.id + index, op.size, false);

        let mask_c = if op.size < 3 {
            ctx.ctx.const_i32(mask as i32)
        } else {
            ctx.ctx.const_i64(mask as i64)
        };
        let de_masked = ctx.ctx.bitwise_and(de, mask_c);

        let e = ctx.ctx.bitwise_or(ne_shifted, de_masked);

        res = emit_vector_insert(ctx, res, e, (op.id + index) as u32, op.size);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// VSRA
// =========================================================================

pub fn emit_vsra(ctx: &mut ArmEmitterContext) {
    let (op, shift_field) = read_a32_simd_sh_imm(ctx);
    let shift = get_imm_shr(op.size, shift_field);
    let max_shift = (8i32 << op.size) - 1;

    if op.u_flag {
        emit_vector_imm_binary_qd_qm_op_zx32(ctx, |ctx, op1, op2| {
            let shift_res = if shift > max_shift {
                let ty = ctx.ctx.operand(op2).ty;
                ctx.ctx.const_typed(ty, 0)
            } else {
                let sc = ctx.ctx.const_i32(shift);
                ctx.ctx.shift_right_ui(op2, sc)
            };
            ctx.ctx.add(op1, shift_res)
        });
    } else {
        let clamped = cmp::min(max_shift, shift);
        emit_vector_imm_binary_qd_qm_op_sx32(ctx, |ctx, op1, op2| {
            let sc = ctx.ctx.const_i32(clamped);
            let shift_res = ctx.ctx.shift_right_si(op2, sc);
            ctx.ctx.add(op1, shift_res)
        });
    }
}

// =========================================================================
// Private helpers
// =========================================================================

fn get_imm_shr(size: u32, shift: i32) -> i32 {
    (8 << size) - shift
}

fn emit_round_shr_imm_op(ctx: &mut ArmEmitterContext, accumulate: bool) {
    let (op, shift_field) = read_a32_simd_sh_imm(ctx);
    let shift = get_imm_shr(op.size, shift_field);
    let round_const: i64 = 1i64 << (shift - 1);

    if op.u_flag {
        if op.size < 2 {
            emit_vector_unary_op_zx32_accum(
                ctx,
                |ctx, op1| {
                    let rc = ctx.ctx.const_typed(ctx.ctx.operand(op1).ty, round_const);
                    let added = ctx.ctx.add(op1, rc);
                    let sc = ctx.ctx.const_i32(shift);
                    ctx.ctx.shift_right_ui(added, sc)
                },
                accumulate,
            );
        } else if op.size == 2 {
            emit_vector_unary_op_zx32_accum(
                ctx,
                |ctx, op1| {
                    let ext = ctx.ctx.zero_extend32(OperandType::I64, op1);
                    let rc = ctx.ctx.const_typed(ctx.ctx.operand(ext).ty, round_const);
                    let added = ctx.ctx.add(ext, rc);
                    let sc = ctx.ctx.const_i32(shift);
                    let shifted = ctx.ctx.shift_right_ui(added, sc);
                    ctx.ctx.convert_i64_to_i32(shifted)
                },
                accumulate,
            );
        } else {
            emit_vector_unary_op_zx32_accum(
                ctx,
                |ctx, op1| emit_shr_imm64(ctx, op1, false, round_const, shift),
                accumulate,
            );
        }
    } else if op.size < 2 {
        emit_vector_unary_op_sx32_accum(
            ctx,
            |ctx, op1| {
                let rc = ctx.ctx.const_typed(ctx.ctx.operand(op1).ty, round_const);
                let added = ctx.ctx.add(op1, rc);
                let sc = ctx.ctx.const_i32(shift);
                ctx.ctx.shift_right_si(added, sc)
            },
            accumulate,
        );
    } else if op.size == 2 {
        emit_vector_unary_op_sx32_accum(
            ctx,
            |ctx, op1| {
                let ext = ctx.ctx.sign_extend32(OperandType::I64, op1);
                let rc = ctx.ctx.const_typed(ctx.ctx.operand(ext).ty, round_const);
                let added = ctx.ctx.add(ext, rc);
                let sc = ctx.ctx.const_i32(shift);
                let shifted = ctx.ctx.shift_right_si(added, sc);
                ctx.ctx.convert_i64_to_i32(shifted)
            },
            accumulate,
        );
    } else {
        emit_vector_unary_op_zx32_accum(
            ctx,
            |ctx, op1| emit_shr_imm64(ctx, op1, true, round_const, shift),
            accumulate,
        );
    }
}

fn emit_round_shr_imm_narrow_op(ctx: &mut ArmEmitterContext, signed: bool) {
    let (op, shift_field) = read_a32_simd_sh_imm(ctx);
    let shift = get_imm_shr(op.size, shift_field);
    let round_const: i64 = 1i64 << (shift - 1);

    emit_vector_unary_narrow_op32(
        ctx,
        |ctx, op1| {
            if op.size <= 1 {
                let rc = ctx.ctx.const_typed(ctx.ctx.operand(op1).ty, round_const);
                let added = ctx.ctx.add(op1, rc);
                let sc = ctx.ctx.const_i32(shift);
                if signed {
                    ctx.ctx.shift_right_si(added, sc)
                } else {
                    ctx.ctx.shift_right_ui(added, sc)
                }
            } else {
                emit_shr_imm64(ctx, op1, signed, round_const, shift)
            }
        },
        signed,
    );
}

fn emit_shl_reg_op(
    ctx: &mut ArmEmitterContext,
    op: OperandId,
    shift_lsb: OperandId,
    size: u32,
    unsigned: bool,
) -> OperandId {
    let mut shift_lsb = shift_lsb;
    if ctx.ctx.operand(shift_lsb).ty == OperandType::I64 {
        shift_lsb = ctx.ctx.convert_i64_to_i32(shift_lsb);
    }

    shift_lsb = ctx.ctx.sign_extend8(OperandType::I32, shift_lsb);

    let neg_shift_lsb = ctx.ctx.negate(shift_lsb);
    let zero = ctx.ctx.const_i32(0);
    let is_positive = ctx.ctx.i_compare_greater_or_equal(shift_lsb, zero);

    let shl = ctx.ctx.shift_left(op, shift_lsb);
    let shr = if unsigned {
        ctx.ctx.shift_right_ui(op, neg_shift_lsb)
    } else {
        ctx.ctx.shift_right_si(op, neg_shift_lsb)
    };

    let res = ctx.ctx.conditional_select(is_positive, shl, shr);

    let elem_bits = ctx.ctx.const_i32(8i32 << size);

    #[allow(clippy::branches_sharing_code)]
    if unsigned {
        let ge_pos = ctx.ctx.i_compare_greater_or_equal(shift_lsb, elem_bits);
        let ge_neg = ctx.ctx.i_compare_greater_or_equal(neg_shift_lsb, elem_bits);
        let is_out = ctx.ctx.bitwise_or(ge_pos, ge_neg);

        let ty = ctx.ctx.operand(op).ty;
        let zero_val = ctx.ctx.const_typed(ty, 0);
        ctx.ctx.conditional_select(is_out, zero_val, res)
    } else {
        let ge_pos = ctx.ctx.i_compare_greater_or_equal(shift_lsb, elem_bits);
        let ge_neg = ctx.ctx.i_compare_greater_or_equal(neg_shift_lsb, elem_bits);

        let ty = ctx.ctx.operand(op).ty;
        let zero_val = ctx.ctx.const_typed(ty, 0);
        let op_ge_zero = ctx.ctx.i_compare_greater_or_equal(op, zero_val);
        let and_val = ctx.ctx.bitwise_and(ge_neg, op_ge_zero);
        let out_range0 = ctx.ctx.bitwise_or(ge_pos, and_val);

        let min = if ty == OperandType::I64 {
            ctx.ctx.const_i64(-1)
        } else {
            ctx.ctx.const_i32(-1)
        };

        let inner = ctx.ctx.conditional_select(ge_neg, min, res);
        ctx.ctx.conditional_select(out_range0, zero_val, inner)
    }
}

// =========================================================================
// Saturating narrow flags and helpers
// =========================================================================

const SHR_NARROW_SIGNED_SRC: u32 = 1 << 1;
const SHR_NARROW_SIGNED_DST: u32 = 1 << 2;
const SHR_NARROW_ROUND: u32 = 1 << 3;

const SHR_NARROW_VEC_SX_SX: u32 = SHR_NARROW_SIGNED_SRC | SHR_NARROW_SIGNED_DST;
const SHR_NARROW_VEC_SX_ZX: u32 = SHR_NARROW_SIGNED_SRC;
const SHR_NARROW_VEC_ZX_ZX: u32 = 0;

fn emit_round_shr_imm_saturating_narrow_op(ctx: &mut ArmEmitterContext, flags: u32) {
    emit_shr_imm_saturating_narrow_op(ctx, SHR_NARROW_ROUND | flags);
}

fn emit_shr_imm_saturating_narrow_op(ctx: &mut ArmEmitterContext, flags: u32) {
    let (op, shift_field) = read_a32_simd_sh_imm(ctx);

    let signed_src = (flags & SHR_NARROW_SIGNED_SRC) != 0;
    let signed_dst = (flags & SHR_NARROW_SIGNED_DST) != 0;
    let round = (flags & SHR_NARROW_ROUND) != 0;

    let shift = get_imm_shr(op.size, shift_field);
    let round_const: i64 = 1i64 << (shift - 1);

    emit_vector_unary_narrow_op32(
        ctx,
        |ctx, op1| {
            let shifted = if op.size <= 1 || !round {
                let mut v = op1;
                if round {
                    let rc = ctx.ctx.const_typed(ctx.ctx.operand(v).ty, round_const);
                    v = ctx.ctx.add(v, rc);
                }
                let sc = ctx.ctx.const_i32(shift);
                if signed_src {
                    ctx.ctx.shift_right_si(v, sc)
                } else {
                    ctx.ctx.shift_right_ui(v, sc)
                }
            } else {
                emit_shr_imm64(ctx, op1, signed_src, round_const, shift)
            };

            emit_sat_q(ctx, shifted, 8 << op.size, signed_src, signed_dst)
        },
        signed_src,
    );
}

/// dst64 = (Int(src64, signed) + round_const) >> shift
fn emit_shr_imm64(
    ctx: &mut ArmEmitterContext,
    value: OperandId,
    signed: bool,
    round_const: i64,
    shift: i32,
) -> OperandId {
    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = if signed {
        ctx.ctx
            .const_i64(signed_shr_imm64 as *const () as usize as i64)
    } else {
        ctx.ctx
            .const_i64(unsigned_shr_imm64 as *const () as usize as i64)
    };

    let round_const = ctx.ctx.const_i64(round_const);
    let shift = ctx.ctx.const_i32(shift);

    ctx.ctx
        .call(fn_addr, OperandType::I64, &[value, round_const, shift])
}

pub fn emit_sat_q(
    ctx: &mut ArmEmitterContext,
    value: OperandId,
    e_size: i32,
    signed_src: bool,
    signed_dst: bool,
) -> OperandId {
    let int_min: i64 = if signed_dst {
        -(1i64 << (e_size - 1))
    } else {
        0
    };
    let int_max: i64 = if signed_dst {
        (1i64 << (e_size - 1)) - 1
    } else {
        (1i64 << e_size) - 1
    };

    let ty = ctx.ctx.operand(value).ty;
    let max_c = ctx.ctx.const_typed(ty, int_max);
    let min_c = ctx.ctx.const_typed(ty, int_min);

    let gt = if signed_src {
        ctx.ctx.i_compare_greater(value, max_c)
    } else {
        ctx.ctx.i_compare_greater_ui(value, max_c)
    };

    let lt = if signed_src {
        ctx.ctx.i_compare_less(value, min_c)
    } else {
        ctx.ctx.i_compare_less_ui(value, min_c)
    };

    let clamped_hi = ctx.ctx.conditional_select(gt, max_c, value);
    let clamped = ctx.ctx.conditional_select(lt, min_c, clamped_hi);

    let lbl_no_sat = ctx.ctx.label();

    let saturated = ctx.ctx.bitwise_or(gt, lt);
    ctx.ctx
        .branch_if_false(lbl_no_sat, saturated, BasicBlockFrequency::Default);

    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);

    ctx.ctx.mark_label(lbl_no_sat, BasicBlockFrequency::Default);

    clamped
}
