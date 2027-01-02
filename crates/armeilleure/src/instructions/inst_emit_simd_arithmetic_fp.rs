// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD arithmetic instruction emitters (A64) -- floating-point operations.
//!
//! Mirrors the FP portions of the C# `InstEmitSimdArithmetic` class.
//! ARM64 (AdvSimd) fast-paths are skipped.
//! SSE2/SSE3/SSE4.1/FMA fast-paths are ported where available.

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
    clippy::needless_type_cast,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::zero_prefixed_literal
)]

use crate::intermediate_repr::Intrinsic;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec;
use super::inst_emit_simd_arithmetic_fp16::{
    emit_fp16_binary, emit_fp16_multiply_add, emit_fp16_negated_multiply, is_fp16_op,
};
use super::inst_emit_simd_helper::{
    emit_float_abs, emit_max_min_op_f, emit_recip_step_select_op_f, emit_round_by_rmode,
    emit_scalar_binary_op_by_elem_f, emit_scalar_binary_op_f, emit_scalar_binary_op_f_intrinsic,
    emit_scalar_unary_op_f, emit_scalar_unary_op_f_intrinsic, emit_soft_float_call,
    emit_sse2_scalar_pairwise_op_f, emit_sse2_vector_across_vector_op_f,
    emit_sse2_vector_pairwise_op_f, emit_sse41_round_32_exp8_op_f, emit_sse41_scalar_round_op_f,
    emit_sse41_vector_round_op_f, emit_vector_binary_op_by_elem_f, emit_vector_binary_op_f,
    emit_vector_binary_op_f_intrinsic, emit_vector_unary_op_f, emit_vector_unary_op_f_intrinsic,
    fp_rounding_mode, read_simd_op, read_simd_reg_elem_f_op, read_simd_reg_op, read_simd_reg_ra_op,
    x86_get_all_elements_f32, x86_get_all_elements_f64, x86_get_scalar_f32, x86_get_scalar_f64,
};
use super::soft_float;

// =========================================================================
// Fabd -- Floating-point Absolute Difference
// =========================================================================

pub fn emit_fabd_s(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);
    let size_f = op.size & 1;

    if size_f == 0 {
        let n = get_vec(ctx, op.rn as i32);
        let m = get_vec(ctx, op.rm as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SUBSS, &[n, m]);
        let res = emit_float_abs(ctx, res, true, false);
        let res = ctx.ctx.vector_zero_upper96(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let n = get_vec(ctx, op.rn as i32);
        let m = get_vec(ctx, op.rm as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SUBSD, &[n, m]);
        let res = emit_float_abs(ctx, res, false, false);
        let res = ctx.ctx.vector_zero_upper64(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

pub fn emit_fabd_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);
    let size_f = op.size & 1;

    if size_f == 0 {
        let n = get_vec(ctx, op.rn as i32);
        let m = get_vec(ctx, op.rm as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SUBPS, &[n, m]);
        let res = emit_float_abs(ctx, res, true, true);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let n = get_vec(ctx, op.rn as i32);
        let m = get_vec(ctx, op.rm as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SUBPD, &[n, m]);
        let res = emit_float_abs(ctx, res, false, true);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fabs -- Floating-point Absolute Value
// =========================================================================

pub fn emit_fabs_s(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    if op.size == 0 {
        let n = get_vec(ctx, op.rn as i32);
        let res = emit_float_abs(ctx, n, true, false);
        let res = ctx.ctx.vector_zero_upper96(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let n = get_vec(ctx, op.rn as i32);
        let res = emit_float_abs(ctx, n, false, false);
        let res = ctx.ctx.vector_zero_upper64(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

pub fn emit_fabs_v(ctx: &mut ArmEmitterContext) {
    let raw = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .as_a64()
        .raw_op_code();
    let op = read_simd_op(ctx);
    // AdvSIMD two-register misc: FP32/FP64 uses bits[21:17] == 10000 (bit 20 == 0),
    // while FEAT_FP16 (4H/8H) uses bits[21:17] == 11100 (bit 20 == 1, bit 19 == 1).
    if ((raw >> 19) & 3) == 3 {
        // FEAT_FP16 FABS (4H/8H): clear bit 15 of every 16-bit lane.
        let mask_lane = ctx.ctx.const_i64(0x7FFF_7FFF_7FFF_7FFF_i64);
        let z = ctx.ctx.vector_zero();
        let m = ctx.ctx.vector_insert(z, mask_lane, 0);
        let mask = ctx.ctx.vector_insert(m, mask_lane, 1);
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[mask, n]);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
        return;
    }
    let size_f = op.size & 1;

    if size_f == 0 {
        let n = get_vec(ctx, op.rn as i32);
        let res = emit_float_abs(ctx, n, true, true);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let n = get_vec(ctx, op.rn as i32);
        let res = emit_float_abs(ctx, n, false, true);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fadd -- Floating-point Add
// =========================================================================

pub fn emit_fadd_s(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fadd_f16 as *const ());
    }
    emit_scalar_binary_op_f_intrinsic(ctx, Intrinsic::X86_ADDSS, Intrinsic::X86_ADDSD);
}

pub fn emit_fadd_v(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fadd_f16 as *const ());
    }
    emit_vector_binary_op_f_intrinsic(ctx, Intrinsic::X86_ADDPS, Intrinsic::X86_ADDPD);
}

// =========================================================================
// Faddp -- Floating-point Add Pairwise
// =========================================================================

pub fn emit_faddp_s(ctx: &mut ArmEmitterContext) {
    emit_sse2_scalar_pairwise_op_f(ctx, |c, op1, op2| {
        let inst = if read_simd_op(c).size & 1 == 0 {
            Intrinsic::X86_ADDSS
        } else {
            Intrinsic::X86_ADDSD
        };
        c.ctx.add_intrinsic(inst, &[op1, op2])
    });
}

pub fn emit_faddp_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_vector_pairwise_op_f(ctx, |c, op1, op2| {
        let inst = if read_simd_op(c).size & 1 == 0 {
            Intrinsic::X86_ADDPS
        } else {
            Intrinsic::X86_ADDPD
        };
        c.ctx.add_intrinsic(inst, &[op1, op2])
    });
}

// =========================================================================
// Fdiv -- Floating-point Divide
// =========================================================================

pub fn emit_fdiv_s(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fdiv_f16 as *const ());
    }
    emit_scalar_binary_op_f_intrinsic(ctx, Intrinsic::X86_DIVSS, Intrinsic::X86_DIVSD);
}

pub fn emit_fdiv_v(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fdiv_f16 as *const ());
    }
    emit_vector_binary_op_f_intrinsic(ctx, Intrinsic::X86_DIVPS, Intrinsic::X86_DIVPD);
}

// =========================================================================
// Fmadd -- Floating-point Fused Multiply-Add
// =========================================================================

pub fn emit_fmadd_s(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, false, false);
    }
    let op = read_simd_reg_ra_op(ctx);
    let d = get_vec(ctx, op.rd as i32);
    let a = get_vec(ctx, op.ra as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    if op.size == 0 {
        // a + n*m
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFMADD231SS, &[a, n, m]);
        let res = ctx.ctx.vector_zero_upper96(res);
        ctx.ctx.copy_to(d, res);
    } else {
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFMADD231SD, &[a, n, m]);
        let res = ctx.ctx.vector_zero_upper64(res);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fmax -- Floating-point Maximum
// =========================================================================

/// Half-precision `FMAX`, `FMIN`, `FMAXNM` and `FMINNM`.
fn emit_fp16_max_min(ctx: &mut ArmEmitterContext, is_max: bool, is_num: bool) {
    let fn_ptr = match (is_max, is_num) {
        (true, false) => soft_float::jit::fmax_f16 as *const (),
        (false, false) => soft_float::jit::fmin_f16 as *const (),
        (true, true) => soft_float::jit::fmaxnm_f16 as *const (),
        (false, true) => soft_float::jit::fminnm_f16 as *const (),
    };
    emit_fp16_binary(ctx, fn_ptr);
}

/// Shared body of scalar `FMAX`, `FMIN`, `FMAXNM` and `FMINNM`.
fn emit_max_min_s(ctx: &mut ArmEmitterContext, is_max: bool, is_num: bool) {
    if is_fp16_op(ctx) {
        return emit_fp16_max_min(ctx, is_max, is_num);
    }
    let op = read_simd_reg_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let res = emit_max_min_op_f(ctx, n, m, is_max, is_num, true);
    let res = if op.size & 1 == 0 {
        ctx.ctx.vector_zero_upper96(res)
    } else {
        ctx.ctx.vector_zero_upper64(res)
    };
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Shared body of vector `FMAX`, `FMIN`, `FMAXNM` and `FMINNM`.
fn emit_max_min_v(ctx: &mut ArmEmitterContext, is_max: bool, is_num: bool) {
    if is_fp16_op(ctx) {
        return emit_fp16_max_min(ctx, is_max, is_num);
    }
    let op = read_simd_reg_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let res = emit_max_min_op_f(ctx, n, m, is_max, is_num, false);
    let res = if op.is_simd64 {
        ctx.ctx.vector_zero_upper64(res)
    } else {
        res
    };
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

pub fn emit_fmax_s(ctx: &mut ArmEmitterContext) {
    emit_max_min_s(ctx, true, false);
}

pub fn emit_fmax_v(ctx: &mut ArmEmitterContext) {
    emit_max_min_v(ctx, true, false);
}

// =========================================================================
// Fmaxnm -- Floating-point Maximum Number
// =========================================================================

pub fn emit_fmaxnm_s(ctx: &mut ArmEmitterContext) {
    emit_max_min_s(ctx, true, true);
}

pub fn emit_fmaxnm_v(ctx: &mut ArmEmitterContext) {
    emit_max_min_v(ctx, true, true);
}

// =========================================================================
// Fmaxnmp -- Floating-point Maximum Number Pairwise
// =========================================================================

pub fn emit_fmaxnmp_s(ctx: &mut ArmEmitterContext) {
    emit_sse2_scalar_pairwise_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, true, true, true)
    });
}

pub fn emit_fmaxnmp_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_vector_pairwise_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, true, true, false)
    });
}

// =========================================================================
// Fmaxnmv -- Floating-point Maximum Number across Vector
// =========================================================================

pub fn emit_fmaxnmv_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_vector_across_vector_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, true, true, false)
    });
}

// =========================================================================
// Fmaxp -- Floating-point Maximum Pairwise
// =========================================================================

pub fn emit_fmaxp_s(ctx: &mut ArmEmitterContext) {
    emit_sse2_scalar_pairwise_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, true, false, true)
    });
}

pub fn emit_fmaxp_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_vector_pairwise_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, true, false, false)
    });
}

// =========================================================================
// Fmaxv -- Floating-point Maximum across Vector
// =========================================================================

pub fn emit_fmaxv_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_vector_across_vector_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, true, false, false)
    });
}

// =========================================================================
// Fmin -- Floating-point Minimum
// =========================================================================

pub fn emit_fmin_s(ctx: &mut ArmEmitterContext) {
    emit_max_min_s(ctx, false, false);
}

pub fn emit_fmin_v(ctx: &mut ArmEmitterContext) {
    emit_max_min_v(ctx, false, false);
}

// =========================================================================
// Fminnm -- Floating-point Minimum Number
// =========================================================================

pub fn emit_fminnm_s(ctx: &mut ArmEmitterContext) {
    emit_max_min_s(ctx, false, true);
}

pub fn emit_fminnm_v(ctx: &mut ArmEmitterContext) {
    emit_max_min_v(ctx, false, true);
}

// =========================================================================
// Fminnmp -- Floating-point Minimum Number Pairwise
// =========================================================================

pub fn emit_fminnmp_s(ctx: &mut ArmEmitterContext) {
    emit_sse2_scalar_pairwise_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, false, true, true)
    });
}

pub fn emit_fminnmp_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_vector_pairwise_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, false, true, false)
    });
}

// =========================================================================
// Fminnmv -- Floating-point Minimum Number across Vector
// =========================================================================

pub fn emit_fminnmv_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_vector_across_vector_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, false, true, false)
    });
}

// =========================================================================
// Fminp -- Floating-point Minimum Pairwise
// =========================================================================

pub fn emit_fminp_s(ctx: &mut ArmEmitterContext) {
    emit_sse2_scalar_pairwise_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, false, false, true)
    });
}

pub fn emit_fminp_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_vector_pairwise_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, false, false, false)
    });
}

// =========================================================================
// Fminv -- Floating-point Minimum across Vector
// =========================================================================

pub fn emit_fminv_v(ctx: &mut ArmEmitterContext) {
    emit_sse2_vector_across_vector_op_f(ctx, |c, op1, op2| {
        emit_max_min_op_f(c, op1, op2, false, false, false)
    });
}

// =========================================================================
// Fmla -- Floating-point Fused Multiply-Add (to accumulator)
// =========================================================================

/// Emit a scalar fused `Rd op= Rn * Rm[index]` with the given `VF[N]MADD231`
/// intrinsic, which the code generator lowers to a host FMA when there is one.
fn emit_scalar_fused_by_elem(ctx: &mut ArmEmitterContext, inst32: Intrinsic, inst64: Intrinsic) {
    let op = read_simd_reg_elem_f_op(ctx);
    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    if op.size & 1 == 0 {
        // Only lane 0 of the shuffled multiplier is used.
        let lane = ctx.ctx.const_i32(op.index as i32);
        let me = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[m, m, lane]);
        let res = ctx.ctx.add_intrinsic(inst32, &[d, n, me]);
        let res = ctx.ctx.vector_zero_upper96(res);
        ctx.ctx.copy_to(d, res);
    } else {
        let lane = ctx.ctx.const_i32(op.index as i32);
        let me = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPD, &[m, m, lane]);
        let res = ctx.ctx.add_intrinsic(inst64, &[d, n, me]);
        let res = ctx.ctx.vector_zero_upper64(res);
        ctx.ctx.copy_to(d, res);
    }
}

pub fn emit_fmla_se(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, false, false);
    }
    // Scalar by-element fused multiply-add: Rd += Rn * Rm[index]
    emit_scalar_fused_by_elem(ctx, Intrinsic::X86_VFMADD231SS, Intrinsic::X86_VFMADD231SD);
}

pub fn emit_fmla_v(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, false, false);
    }
    let op = read_simd_reg_op(ctx);
    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFMADD231PS, &[d, n, m]);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        ctx.ctx.copy_to(d, res);
    } else {
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFMADD231PD, &[d, n, m]);
        ctx.ctx.copy_to(d, res);
    }
}

pub fn emit_fmla_ve(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, false, false);
    }
    let op = read_simd_reg_elem_f_op(ctx);
    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let shuffle_mask = (op.index | op.index << 2 | op.index << 4 | op.index << 6) as i32;
        let sm = ctx.ctx.const_i32(shuffle_mask);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[m, m, sm]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFMADD231PS, &[d, n, res]);
        let res = if op.bytes_count == 8 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        ctx.ctx.copy_to(d, res);
    } else {
        let shuffle_mask = (op.index | op.index << 1) as i32;
        let sm = ctx.ctx.const_i32(shuffle_mask);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPD, &[m, m, sm]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFMADD231PD, &[d, n, res]);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fmls -- Floating-point Fused Multiply-Subtract (from accumulator)
// =========================================================================

pub fn emit_fmls_se(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, false, true);
    }
    // Scalar by-element fused multiply-subtract: Rd -= Rn * Rm[index]
    emit_scalar_fused_by_elem(
        ctx,
        Intrinsic::X86_VFNMADD231SS,
        Intrinsic::X86_VFNMADD231SD,
    );
}

pub fn emit_fmls_v(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, false, true);
    }
    let op = read_simd_reg_op(ctx);
    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231PS, &[d, n, m]);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        ctx.ctx.copy_to(d, res);
    } else {
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231PD, &[d, n, m]);
        ctx.ctx.copy_to(d, res);
    }
}

pub fn emit_fmls_ve(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, false, true);
    }
    let op = read_simd_reg_elem_f_op(ctx);
    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let shuffle_mask = (op.index | op.index << 2 | op.index << 4 | op.index << 6) as i32;
        let sm = ctx.ctx.const_i32(shuffle_mask);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[m, m, sm]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231PS, &[d, n, res]);
        let res = if op.bytes_count == 8 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        ctx.ctx.copy_to(d, res);
    } else {
        let shuffle_mask = (op.index | op.index << 1) as i32;
        let sm = ctx.ctx.const_i32(shuffle_mask);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPD, &[m, m, sm]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231PD, &[d, n, res]);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fmsub -- Floating-point Fused Multiply-Subtract (scalar, from Ra)
// =========================================================================

pub fn emit_fmsub_s(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, false, true);
    }
    let op = read_simd_reg_ra_op(ctx);
    let d = get_vec(ctx, op.rd as i32);
    let a = get_vec(ctx, op.ra as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    if op.size == 0 {
        // a - n*m
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231SS, &[a, n, m]);
        let res = ctx.ctx.vector_zero_upper96(res);
        ctx.ctx.copy_to(d, res);
    } else {
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231SD, &[a, n, m]);
        let res = ctx.ctx.vector_zero_upper64(res);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fmul -- Floating-point Multiply
// =========================================================================

pub fn emit_fmul_s(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fmul_f16 as *const ());
    }
    emit_scalar_binary_op_f_intrinsic(ctx, Intrinsic::X86_MULSS, Intrinsic::X86_MULSD);
}

pub fn emit_fmul_se(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fmul_f16 as *const ());
    }
    emit_scalar_binary_op_by_elem_f(ctx, |c, op1, op2| c.ctx.multiply(op1, op2));
}

pub fn emit_fmul_v(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fmul_f16 as *const ());
    }
    emit_vector_binary_op_f_intrinsic(ctx, Intrinsic::X86_MULPS, Intrinsic::X86_MULPD);
}

pub fn emit_fmul_ve(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fmul_f16 as *const ());
    }
    let op = read_simd_reg_elem_f_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let shuffle_mask = (op.index | op.index << 2 | op.index << 4 | op.index << 6) as i32;
        let sm = ctx.ctx.const_i32(shuffle_mask);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[m, m, sm]);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_MULPS, &[n, res]);
        let res = if op.bytes_count == 8 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let shuffle_mask = (op.index | op.index << 1) as i32;
        let sm = ctx.ctx.const_i32(shuffle_mask);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPD, &[m, m, sm]);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_MULPD, &[n, res]);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fmulx -- Floating-point Multiply eXtended (handles 0*inf)
// =========================================================================

pub fn emit_fmulx_s(ctx: &mut ArmEmitterContext) {
    emit_scalar_binary_op_f(ctx, |c, op1, op2| {
        emit_soft_float_call(c, "FPMulX", &[op1, op2], 0)
    });
}

pub fn emit_fmulx_se(ctx: &mut ArmEmitterContext) {
    emit_scalar_binary_op_by_elem_f(ctx, |c, op1, op2| {
        emit_soft_float_call(c, "FPMulX", &[op1, op2], 0)
    });
}

pub fn emit_fmulx_v(ctx: &mut ArmEmitterContext) {
    emit_vector_binary_op_f(ctx, |c, op1, op2| {
        emit_soft_float_call(c, "FPMulX", &[op1, op2], 0)
    });
}

pub fn emit_fmulx_ve(ctx: &mut ArmEmitterContext) {
    emit_vector_binary_op_by_elem_f(ctx, |c, op1, op2| {
        emit_soft_float_call(c, "FPMulX", &[op1, op2], 0)
    });
}

// =========================================================================
// Fneg -- Floating-point Negate
// =========================================================================

pub fn emit_fneg_s(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);

    if op.size == 0 {
        let mask = x86_get_scalar_f32(ctx, -0f32);
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPS, &[mask, n]);
        let res = ctx.ctx.vector_zero_upper96(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let mask = x86_get_scalar_f64(ctx, -0f64);
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[mask, n]);
        let res = ctx.ctx.vector_zero_upper64(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

pub fn emit_fneg_v(ctx: &mut ArmEmitterContext) {
    let raw = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .as_a64()
        .raw_op_code();
    let op = read_simd_op(ctx);
    // AdvSIMD two-register misc: FP32/FP64 uses bits[21:17] == 10000 (bit 20 == 0),
    // while FEAT_FP16 (4H/8H) uses bits[21:17] == 11100 (bit 20 == 1, bit 19 == 1).
    if ((raw >> 19) & 3) == 3 {
        // FEAT_FP16 FNEG (4H/8H): flip bit 15 of every 16-bit lane.
        let mask_lane = ctx
            .ctx
            .const_i64(i64::from_ne_bytes(0x8000_8000_8000_8000_u64.to_ne_bytes()));
        let z = ctx.ctx.vector_zero();
        let m = ctx.ctx.vector_insert(z, mask_lane, 0);
        let mask = ctx.ctx.vector_insert(m, mask_lane, 1);
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[mask, n]);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
        return;
    }
    let size_f = op.size & 1;

    if size_f == 0 {
        let mask = x86_get_all_elements_f32(ctx, -0f32);
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPS, &[mask, n]);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let mask = x86_get_all_elements_f64(ctx, -0f64);
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[mask, n]);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fnmadd -- Floating-point Negated Fused Multiply-Add
// =========================================================================

pub fn emit_fnmadd_s(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, true, true);
    }
    let op = read_simd_reg_ra_op(ctx);
    let d = get_vec(ctx, op.rd as i32);
    let a = get_vec(ctx, op.ra as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    if op.size == 0 {
        // -a - n*m
        let mask = x86_get_scalar_f32(ctx, -0f32);
        let a_neg = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPS, &[mask, a]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231SS, &[a_neg, n, m]);
        let res = ctx.ctx.vector_zero_upper96(res);
        ctx.ctx.copy_to(d, res);
    } else {
        let mask = x86_get_scalar_f64(ctx, -0f64);
        let a_neg = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[mask, a]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231SD, &[a_neg, n, m]);
        let res = ctx.ctx.vector_zero_upper64(res);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fnmsub -- Floating-point Negated Fused Multiply-Subtract
// =========================================================================

pub fn emit_fnmsub_s(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_multiply_add(ctx, true, false);
    }
    let op = read_simd_reg_ra_op(ctx);
    let d = get_vec(ctx, op.rd as i32);
    let a = get_vec(ctx, op.ra as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    if op.size == 0 {
        // -a + n*m
        let mask = x86_get_scalar_f32(ctx, -0f32);
        let a_neg = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPS, &[mask, a]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFMADD231SS, &[a_neg, n, m]);
        let res = ctx.ctx.vector_zero_upper96(res);
        ctx.ctx.copy_to(d, res);
    } else {
        let mask = x86_get_scalar_f64(ctx, -0f64);
        let a_neg = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[mask, a]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFMADD231SD, &[a_neg, n, m]);
        let res = ctx.ctx.vector_zero_upper64(res);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fnmul -- Floating-point Negated Multiply
// =========================================================================

pub fn emit_fnmul_s(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_negated_multiply(ctx);
    }
    emit_scalar_binary_op_f(ctx, |c, op1, op2| {
        let prod = c.ctx.multiply(op1, op2);
        c.ctx.negate(prod)
    });
}

// =========================================================================
// Frecpe -- Floating-point Reciprocal Estimate
// =========================================================================

pub fn emit_frecpe_s(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;

    if size_f == 0 {
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_RCPSS, &[n]);
        let res = emit_sse41_round_32_exp8_op_f(ctx, res, true);
        let res = ctx.ctx.vector_zero_upper96(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        // No f64 fast path; use soft float fallback
        emit_scalar_unary_op_f(ctx, |c, op1| {
            emit_soft_float_call(c, "FPRecipEstimate", &[op1], 1)
        });
    }
}

pub fn emit_frecpe_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;

    if size_f == 0 {
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_RCPPS, &[n]);
        let res = emit_sse41_round_32_exp8_op_f(ctx, res, false);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_unary_op_f(ctx, |c, op1| {
            emit_soft_float_call(c, "FPRecipEstimate", &[op1], 1)
        });
    }
}

// =========================================================================
// Frecps -- Floating-point Reciprocal Step (fused)
// =========================================================================

pub fn emit_frecps_s(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let mask = x86_get_scalar_f32(ctx, 2f32);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231SS, &[mask, n, m]);
        let res = emit_recip_step_select_op_f(ctx, n, m, res, mask, size_f);
        let res = ctx.ctx.vector_zero_upper96(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let mask = x86_get_scalar_f64(ctx, 2f64);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231SD, &[mask, n, m]);
        let res = emit_recip_step_select_op_f(ctx, n, m, res, mask, size_f);
        let res = ctx.ctx.vector_zero_upper64(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

pub fn emit_frecps_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let mask = x86_get_all_elements_f32(ctx, 2f32);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231PS, &[mask, n, m]);
        let res = emit_recip_step_select_op_f(ctx, n, m, res, mask, size_f);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let mask = x86_get_all_elements_f64(ctx, 2f64);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231PD, &[mask, n, m]);
        let res = emit_recip_step_select_op_f(ctx, n, m, res, mask, size_f);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Frecpx -- Floating-point Reciprocal Exponent (scalar only)
// =========================================================================

pub fn emit_frecpx_s(ctx: &mut ArmEmitterContext) {
    emit_scalar_unary_op_f(ctx, |c, op1| emit_soft_float_call(c, "FPRecpX", &[op1], 0));
}

// =========================================================================
// Frinta -- Floating-point Round to Integral, to nearest with ties to Away
// =========================================================================

pub fn emit_frinta_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_scalar_round_op_f(ctx, fp_rounding_mode::TO_NEAREST_AWAY);
}

pub fn emit_frinta_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_vector_round_op_f(ctx, fp_rounding_mode::TO_NEAREST_AWAY);
}

// =========================================================================
// Frinti -- Floating-point Round to Integral, using FPCR rounding mode
// =========================================================================

pub fn emit_frinti_s(ctx: &mut ArmEmitterContext) {
    emit_scalar_unary_op_f(ctx, |c, op1| {
        let iop = read_simd_op(c);
        emit_round_by_rmode(c, op1, iop.size)
    });
}

pub fn emit_frinti_v(ctx: &mut ArmEmitterContext) {
    emit_vector_unary_op_f(ctx, |c, op1| {
        let iop = read_simd_op(c);
        emit_round_by_rmode(c, op1, iop.size)
    });
}

// =========================================================================
// Frintm -- Floating-point Round to Integral, toward Minus infinity
// =========================================================================

pub fn emit_frintm_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_scalar_round_op_f(ctx, fp_rounding_mode::TOWARDS_MINUS_INFINITY);
}

pub fn emit_frintm_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_vector_round_op_f(ctx, fp_rounding_mode::TOWARDS_MINUS_INFINITY);
}

// =========================================================================
// Frintn -- Floating-point Round to Integral, to Nearest
// =========================================================================

pub fn emit_frintn_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_scalar_round_op_f(ctx, fp_rounding_mode::TO_NEAREST);
}

pub fn emit_frintn_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_vector_round_op_f(ctx, fp_rounding_mode::TO_NEAREST);
}

// =========================================================================
// Frintp -- Floating-point Round to Integral, toward Plus infinity
// =========================================================================

pub fn emit_frintp_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_scalar_round_op_f(ctx, fp_rounding_mode::TOWARDS_PLUS_INFINITY);
}

pub fn emit_frintp_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_vector_round_op_f(ctx, fp_rounding_mode::TOWARDS_PLUS_INFINITY);
}

// =========================================================================
// Frintx -- Floating-point Round to Integral exact, using FPCR rounding mode
// =========================================================================

pub fn emit_frintx_s(ctx: &mut ArmEmitterContext) {
    emit_scalar_unary_op_f(ctx, |c, op1| {
        let iop = read_simd_op(c);
        emit_round_by_rmode(c, op1, iop.size)
    });
}

pub fn emit_frintx_v(ctx: &mut ArmEmitterContext) {
    emit_vector_unary_op_f(ctx, |c, op1| {
        let iop = read_simd_op(c);
        emit_round_by_rmode(c, op1, iop.size)
    });
}

// =========================================================================
// Frintz -- Floating-point Round to Integral, toward Zero
// =========================================================================

pub fn emit_frintz_s(ctx: &mut ArmEmitterContext) {
    emit_sse41_scalar_round_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO);
}

pub fn emit_frintz_v(ctx: &mut ArmEmitterContext) {
    emit_sse41_vector_round_op_f(ctx, fp_rounding_mode::TOWARDS_ZERO);
}

// =========================================================================
// Frsqrte -- Floating-point Reciprocal Square Root Estimate
// =========================================================================

pub fn emit_frsqrte_s(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;

    if size_f == 0 {
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SQRTSS, &[n]);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_RCPSS, &[res]);
        let res = emit_sse41_round_32_exp8_op_f(ctx, res, true);
        let res = ctx.ctx.vector_zero_upper96(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_scalar_unary_op_f(ctx, |c, op1| {
            emit_soft_float_call(c, "FPRSqrtEstimate", &[op1], 1)
        });
    }
}

pub fn emit_frsqrte_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;

    if size_f == 0 {
        let n = get_vec(ctx, op.rn as i32);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_SQRTPS, &[n]);
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_RCPPS, &[res]);
        let res = emit_sse41_round_32_exp8_op_f(ctx, res, false);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        emit_vector_unary_op_f(ctx, |c, op1| {
            emit_soft_float_call(c, "FPRSqrtEstimate", &[op1], 1)
        });
    }
}

// =========================================================================
// Frsqrts -- Floating-point Reciprocal Square Root Step (fused)
// =========================================================================

pub fn emit_frsqrts_s(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let mask_half = x86_get_scalar_f32(ctx, 0.5f32);
        let mask_three = x86_get_scalar_f32(ctx, 3f32);
        let mask_one_half = x86_get_scalar_f32(ctx, 1.5f32);

        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231SS, &[mask_three, n, m]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_MULSS, &[mask_half, res]);
        let res = emit_recip_step_select_op_f(ctx, n, m, res, mask_one_half, size_f);
        let res = ctx.ctx.vector_zero_upper96(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let mask_half = x86_get_scalar_f64(ctx, 0.5f64);
        let mask_three = x86_get_scalar_f64(ctx, 3f64);
        let mask_one_half = x86_get_scalar_f64(ctx, 1.5f64);

        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231SD, &[mask_three, n, m]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_MULSD, &[mask_half, res]);
        let res = emit_recip_step_select_op_f(ctx, n, m, res, mask_one_half, size_f);
        let res = ctx.ctx.vector_zero_upper64(res);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

pub fn emit_frsqrts_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let size_f = op.size & 1;

    if size_f == 0 {
        let mask_half = x86_get_all_elements_f32(ctx, 0.5f32);
        let mask_three = x86_get_all_elements_f32(ctx, 3f32);
        let mask_one_half = x86_get_all_elements_f32(ctx, 1.5f32);

        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231PS, &[mask_three, n, m]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_MULPS, &[mask_half, res]);
        let res = emit_recip_step_select_op_f(ctx, n, m, res, mask_one_half, size_f);
        let res = if op.is_simd64 {
            ctx.ctx.vector_zero_upper64(res)
        } else {
            res
        };
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    } else {
        let mask_half = x86_get_all_elements_f64(ctx, 0.5f64);
        let mask_three = x86_get_all_elements_f64(ctx, 3f64);
        let mask_one_half = x86_get_all_elements_f64(ctx, 1.5f64);

        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_VFNMADD231PD, &[mask_three, n, m]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_MULPD, &[mask_half, res]);
        let res = emit_recip_step_select_op_f(ctx, n, m, res, mask_one_half, size_f);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

// =========================================================================
// Fsqrt -- Floating-point Square Root
// =========================================================================

pub fn emit_fsqrt_s(ctx: &mut ArmEmitterContext) {
    emit_scalar_unary_op_f_intrinsic(ctx, Intrinsic::X86_SQRTSS, Intrinsic::X86_SQRTSD);
}

pub fn emit_fsqrt_v(ctx: &mut ArmEmitterContext) {
    emit_vector_unary_op_f_intrinsic(ctx, Intrinsic::X86_SQRTPS, Intrinsic::X86_SQRTPD);
}

// =========================================================================
// Fsub -- Floating-point Subtract
// =========================================================================

pub fn emit_fsub_s(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fsub_f16 as *const ());
    }
    emit_scalar_binary_op_f_intrinsic(ctx, Intrinsic::X86_SUBSS, Intrinsic::X86_SUBSD);
}

pub fn emit_fsub_v(ctx: &mut ArmEmitterContext) {
    if is_fp16_op(ctx) {
        return emit_fp16_binary(ctx, soft_float::jit::fsub_f16 as *const ());
    }
    emit_vector_binary_op_f_intrinsic(ctx, Intrinsic::X86_SUBPS, Intrinsic::X86_SUBPD);
}
