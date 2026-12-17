// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM64-specific A32 SIMD helper emitters (ported from `InstEmitSimdHelper32Arm64.cs`).
//!
//! These helpers use ARM64-native AdvSIMD intrinsics to emulate A32 SIMD
//! instructions when the host architecture is AArch64. They handle
//! doubleword/quadword register mapping and element shuffling natively.

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_ref_mut,
    clippy::redundant_pub_crate,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::state::FpState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_vec_a32, set_fp_flag};
use super::inst_emit_simd_helper32::{
    read_a32_simd, read_a32_simd_reg, read_a32_simd_reg_s, read_a32_simd_s,
};

// =========================================================================
// Intrinsic helpers
// =========================================================================

/// Move a doubleword within a V128 register between the low and high halves
/// using ARM64 DUP element intrinsic.
pub(crate) fn emit_move_double_word_to_side_arm64(
    ctx: &mut ArmEmitterContext,
    input: OperandId,
    original_v: u32,
    target_v: u32,
) -> OperandId {
    let original_side = original_v & 1;
    let target_side = target_v & 1;

    if original_side == target_side {
        return input;
    }

    let v_type = Intrinsic::ARM64_VD_WORD | Intrinsic::ARM64_V128;

    if target_side == 1 {
        // Low to high: duplicate element 0.
        let idx = ctx.ctx.const_typed(OperandType::I32, 0);
        ctx.ctx
            .add_intrinsic(Intrinsic::ARM64_DUP_VE | v_type, &[input, idx])
    } else {
        // High to low: duplicate element 1.
        let idx = ctx.ctx.const_typed(OperandType::I32, 1);
        ctx.ctx
            .add_intrinsic(Intrinsic::ARM64_DUP_VE | v_type, &[input, idx])
    }
}

/// Insert a doubleword from `value` into `target` at the given side using
/// ARM64 INS element intrinsic.
pub(crate) fn emit_double_word_insert_arm64(
    ctx: &mut ArmEmitterContext,
    target: OperandId,
    value: OperandId,
    target_v: u32,
) -> OperandId {
    let target_side = target_v & 1;
    let idx = ctx.ctx.const_i32(target_side as i32);
    ctx.ctx.add_intrinsic(
        Intrinsic::ARM64_INS_VE | Intrinsic::ARM64_VD_WORD,
        &[target, idx, value, idx],
    )
}

/// Insert a scalar (at element 0 of `value`) into `target` at the given
/// register index using ARM64 INS element intrinsic.
pub(crate) fn emit_scalar_insert_arm64(
    ctx: &mut ArmEmitterContext,
    target: OperandId,
    value: OperandId,
    reg: u32,
    double_width: bool,
) -> OperandId {
    let index = reg & if double_width { 1 } else { 3 };
    let idx = ctx.ctx.const_i32(index as i32);
    let zero = ctx.ctx.const_i32(0);

    if double_width {
        ctx.ctx.add_intrinsic(
            Intrinsic::ARM64_INS_VE | Intrinsic::ARM64_VD_WORD,
            &[target, idx, value, zero],
        )
    } else {
        ctx.ctx.add_intrinsic(
            Intrinsic::ARM64_INS_VE | Intrinsic::ARM64_V_WORD,
            &[target, idx, value, zero],
        )
    }
}

/// Extract a scalar element to element 0 using ARM64 DUP scalar element
/// intrinsic.
pub(crate) fn emit_extract_scalar_arm64(
    ctx: &mut ArmEmitterContext,
    target: OperandId,
    reg: u32,
    double_width: bool,
) -> OperandId {
    let index = reg & if double_width { 1 } else { 3 };
    if index == 0 {
        return target;
    }

    let idx = ctx.ctx.const_i32(index as i32);
    if double_width {
        ctx.ctx.add_intrinsic(
            Intrinsic::ARM64_DUP_SE | Intrinsic::ARM64_VD_WORD,
            &[target, idx],
        )
    } else {
        ctx.ctx.add_intrinsic(
            Intrinsic::ARM64_DUP_SE | Intrinsic::ARM64_V_WORD,
            &[target, idx],
        )
    }
}

// =========================================================================
// Vector operand templates
// =========================================================================

/// Emit a vector unary operation using a SIMD intrinsic (whole-register, ARM64).
pub(crate) fn emit_vector_unary_op_simd32_arm64(
    ctx: &mut ArmEmitterContext,
    vector_func: impl FnOnce(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_a32_simd(ctx);
    let mut m = get_vec_a32(ctx, op.qm);
    let d = get_vec_a32(ctx, op.qd);

    if !op.q {
        m = emit_move_double_word_to_side_arm64(ctx, m, op.vm, op.vd);
    }

    let mut res = vector_func(ctx, m);

    if !op.q {
        res = emit_double_word_insert_arm64(ctx, d, res, op.vd);
    }

    let d = get_vec_a32(ctx, op.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector unary FP operation using an ARM64 intrinsic.
pub(crate) fn emit_vector_unary_op_f32_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = read_a32_simd(ctx);
    let inst = apply_fp_flags(inst, op.size) | Intrinsic::ARM64_V128;
    emit_vector_unary_op_simd32_arm64(ctx, |ctx, m| ctx.ctx.add_intrinsic(inst, &[m]));
}

/// Emit a vector binary operation using a SIMD intrinsic (whole-register, ARM64).
pub(crate) fn emit_vector_binary_op_simd32_arm64(
    ctx: &mut ArmEmitterContext,
    vector_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    side: i32,
) {
    let op = read_a32_simd_reg(ctx);
    let mut n = get_vec_a32(ctx, op.qn);
    let mut m = get_vec_a32(ctx, op.base.qm);
    let d = get_vec_a32(ctx, op.base.qd);

    let side = if side == -1 { op.base.vd } else { side as u32 };

    if !op.base.q {
        n = emit_move_double_word_to_side_arm64(ctx, n, op.vn, side);
        m = emit_move_double_word_to_side_arm64(ctx, m, op.base.vm, side);
    }

    let mut res = vector_func(ctx, n, m);

    if !op.base.q {
        if side != op.base.vd {
            res = emit_move_double_word_to_side_arm64(ctx, res, side, op.base.vd);
        }
        res = emit_double_word_insert_arm64(ctx, d, res, op.base.vd);
    }

    let d = get_vec_a32(ctx, op.base.qd);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector binary FP operation using an ARM64 intrinsic.
pub(crate) fn emit_vector_binary_op_f32_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = read_a32_simd_reg(ctx);
    let inst = apply_fp_flags(inst, op.base.size) | Intrinsic::ARM64_V128;
    emit_vector_binary_op_simd32_arm64(ctx, |ctx, n, m| ctx.ctx.add_intrinsic(inst, &[n, m]), -1);
}

/// Emit a vector ternary operation using a SIMD intrinsic (whole-register, ARM64).
pub(crate) fn emit_vector_ternary_op_simd32_arm64(
    ctx: &mut ArmEmitterContext,
    vector_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_a32_simd_reg(ctx);
    let mut n = get_vec_a32(ctx, op.qn);
    let mut m = get_vec_a32(ctx, op.base.qm);
    let d = get_vec_a32(ctx, op.base.qd);
    let initial_d = d;

    if !op.base.q {
        n = emit_move_double_word_to_side_arm64(ctx, n, op.vn, op.base.vd);
        m = emit_move_double_word_to_side_arm64(ctx, m, op.base.vm, op.base.vd);
    }

    let mut res = vector_func(ctx, d, n, m);

    if !op.base.q {
        res = emit_double_word_insert_arm64(ctx, initial_d, res, op.base.vd);
    }

    ctx.ctx.copy_to(initial_d, res);
}

/// Emit a vector ternary FP operation using an ARM64 intrinsic.
pub(crate) fn emit_vector_ternary_op_f32_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = read_a32_simd_reg(ctx);
    let inst = apply_fp_flags(inst, op.base.size) | Intrinsic::ARM64_V128;
    emit_vector_ternary_op_simd32_arm64(ctx, |ctx, d, n, m| {
        ctx.ctx.add_intrinsic(inst, &[d, n, m])
    });
}

// =========================================================================
// Scalar operand templates
// =========================================================================

/// Emit a scalar unary operation using an ARM64 SIMD intrinsic.
pub(crate) fn emit_scalar_unary_op_simd32_arm64(
    ctx: &mut ArmEmitterContext,
    scalar_func: impl FnOnce(&mut ArmEmitterContext, OperandId) -> OperandId,
    double_size: bool,
) {
    let (vd, vm, _size) = read_a32_simd_s(ctx);
    let shift = if double_size { 1 } else { 2 };
    let mut m = get_vec_a32(ctx, (vm >> shift) as i32);
    let d = get_vec_a32(ctx, (vd >> shift) as i32);

    m = emit_extract_scalar_arm64(ctx, m, vm, double_size);
    let res = scalar_func(ctx, m);
    let res = emit_scalar_insert_arm64(ctx, d, res, vd, double_size);

    let d = get_vec_a32(ctx, (vd >> shift) as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a scalar unary FP operation using an ARM64 intrinsic.
pub(crate) fn emit_scalar_unary_op_f32_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let (_, _, size) = read_a32_simd_s(ctx);
    emit_scalar_unary_op_f32_arm64_sized(ctx, inst, (size & 1) != 0);
}

/// Emit a scalar unary FP operation with explicit double-size flag.
pub(crate) fn emit_scalar_unary_op_f32_arm64_sized(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    double_size: bool,
) {
    let inst = if double_size {
        inst | Intrinsic::ARM64_V_DOUBLE
    } else {
        inst
    } | Intrinsic::ARM64_V128;

    emit_scalar_unary_op_simd32_arm64(ctx, |ctx, m| ctx.ctx.add_intrinsic(inst, &[m]), double_size);
}

/// Emit a scalar binary operation using an ARM64 SIMD intrinsic.
pub(crate) fn emit_scalar_binary_op_simd32_arm64(
    ctx: &mut ArmEmitterContext,
    scalar_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let (vd, vm, vn, size) = read_a32_simd_reg_s(ctx);
    let double_size = (size & 1) != 0;
    let shift = if double_size { 1 } else { 2 };
    let mut n = get_vec_a32(ctx, (vn >> shift) as i32);
    let mut m = get_vec_a32(ctx, (vm >> shift) as i32);
    let d = get_vec_a32(ctx, (vd >> shift) as i32);

    n = emit_extract_scalar_arm64(ctx, n, vn, double_size);
    m = emit_extract_scalar_arm64(ctx, m, vm, double_size);
    let res = scalar_func(ctx, n, m);
    let res = emit_scalar_insert_arm64(ctx, d, res, vd, double_size);

    let d = get_vec_a32(ctx, (vd >> shift) as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a scalar binary FP operation using an ARM64 intrinsic.
pub(crate) fn emit_scalar_binary_op_f32_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let (_, _, _, size) = read_a32_simd_reg_s(ctx);
    let inst = apply_fp_flags(inst, size) | Intrinsic::ARM64_V128;
    emit_scalar_binary_op_simd32_arm64(ctx, |ctx, n, m| ctx.ctx.add_intrinsic(inst, &[n, m]));
}

/// Emit a scalar ternary operation using an ARM64 SIMD intrinsic.
pub(crate) fn emit_scalar_ternary_op_simd32_arm64(
    ctx: &mut ArmEmitterContext,
    scalar_func: impl FnOnce(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let (vd, vm, vn, size) = read_a32_simd_reg_s(ctx);
    let double_size = (size & 1) != 0;
    let shift = if double_size { 1 } else { 2 };
    let mut n = get_vec_a32(ctx, (vn >> shift) as i32);
    let mut m = get_vec_a32(ctx, (vm >> shift) as i32);
    let mut d = get_vec_a32(ctx, (vd >> shift) as i32);
    let initial_d = d;

    n = emit_extract_scalar_arm64(ctx, n, vn, double_size);
    m = emit_extract_scalar_arm64(ctx, m, vm, double_size);
    d = emit_extract_scalar_arm64(ctx, d, vd, double_size);
    let res = scalar_func(ctx, d, n, m);
    let res = emit_scalar_insert_arm64(ctx, initial_d, res, vd, double_size);

    let d = get_vec_a32(ctx, (vd >> shift) as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a scalar ternary FP operation using an ARM64 intrinsic.
pub(crate) fn emit_scalar_ternary_op_f32_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let (_, _, _, size) = read_a32_simd_reg_s(ctx);
    let inst = apply_fp_flags(inst, size) | Intrinsic::ARM64_V128;
    emit_scalar_ternary_op_simd32_arm64(ctx, |ctx, d, n, m| {
        ctx.ctx.add_intrinsic(inst, &[d, n, m])
    });
}

// =========================================================================
// Pairwise
// =========================================================================

/// Emit a vector pairwise FP operation using an ARM64 intrinsic.
pub(crate) fn emit_vector_pairwise_op_f32_arm64(ctx: &mut ArmEmitterContext, inst32: Intrinsic) {
    let inst = inst32 | Intrinsic::ARM64_V64 | Intrinsic::ARM64_V_FLOAT;
    emit_vector_binary_op_simd32_arm64(ctx, |ctx, n, m| ctx.ctx.add_intrinsic(inst, &[n, m]), 0);
}

// =========================================================================
// Comparison helpers
// =========================================================================

/// Emit VCMP or VCMPE (scalar FP comparison setting FPSCR flags).
pub(crate) fn emit_vcmp_or_vcmpe_arm64(ctx: &mut ArmEmitterContext, signal_nans: bool) {
    let (vd, vm, size) = read_a32_simd_s(ctx);

    // C# reads op.Opc to check cmpWithZero: (op.Opc & 2) != 0.
    // We need to get the opc from the opcode.
    let curr = ctx.curr_op.expect("no current opcode");
    let opc = match curr.as_a32_simd() {
        crate::decoders::OpCode32Simd::SimdS(d) => d.opc,
        _ => 0,
    };
    let cmp_with_zero = (opc & 2) != 0;

    let inst = if signal_nans {
        Intrinsic::ARM64_FCMPE_S
    } else {
        Intrinsic::ARM64_FCMP_S
    };
    let inst = apply_fp_flags(inst, size) | Intrinsic::ARM64_V128;

    let double_size = (size & 1) != 0;
    let shift = if double_size { 1 } else { 2 };
    let mut n = get_vec_a32(ctx, (vd >> shift) as i32);
    let mut m = get_vec_a32(ctx, (vm >> shift) as i32);

    n = emit_extract_scalar_arm64(ctx, n, vd, double_size);
    m = if cmp_with_zero {
        ctx.ctx.const_i32(0)
    } else {
        emit_extract_scalar_arm64(ctx, m, vm, double_size)
    };

    let nzcv = ctx.ctx.add_intrinsic_int(inst, &[n, m]);

    let one = ctx.ctx.const_i32(1);
    let c28 = ctx.ctx.const_i32(28);
    let c29 = ctx.ctx.const_i32(29);
    let c30 = ctx.ctx.const_i32(30);
    let c31 = ctx.ctx.const_i32(31);

    let v = ctx.ctx.shift_right_ui(nzcv, c28);
    let v = ctx.ctx.bitwise_and(v, one);
    set_fp_flag(ctx, FpState::VFlag, v);

    let c = ctx.ctx.shift_right_ui(nzcv, c29);
    let c = ctx.ctx.bitwise_and(c, one);
    set_fp_flag(ctx, FpState::CFlag, c);

    let z = ctx.ctx.shift_right_ui(nzcv, c30);
    let z = ctx.ctx.bitwise_and(z, one);
    set_fp_flag(ctx, FpState::ZFlag, z);

    let n_flag = ctx.ctx.shift_right_ui(nzcv, c31);
    let n_flag = ctx.ctx.bitwise_and(n_flag, one);
    set_fp_flag(ctx, FpState::NFlag, n_flag);
}

/// Emit a vector FP comparison operation (ARM64 path).
pub(crate) fn emit_cmp_op_f32_arm64(ctx: &mut ArmEmitterContext, cond: CmpCondition, zero: bool) {
    let op = read_a32_simd(ctx);
    let size_f = op.size & 1;

    let inst = if zero {
        match cond {
            CmpCondition::Equal => Intrinsic::ARM64_FCMEQ_VZ,
            CmpCondition::GreaterThan => Intrinsic::ARM64_FCMGT_VZ,
            CmpCondition::GreaterThanOrEqual => Intrinsic::ARM64_FCMGE_VZ,
            CmpCondition::LessThan => Intrinsic::ARM64_FCMLT_VZ,
            CmpCondition::LessThanOrEqual => Intrinsic::ARM64_FCMLE_VZ,
            _ => panic!("unsupported zero cmp condition: {cond:?}"),
        }
    } else {
        match cond {
            CmpCondition::Equal => Intrinsic::ARM64_FCMEQ_V,
            CmpCondition::GreaterThan => Intrinsic::ARM64_FCMGT_V,
            CmpCondition::GreaterThanOrEqual => Intrinsic::ARM64_FCMGE_V,
            _ => panic!("unsupported non-zero cmp condition: {cond:?}"),
        }
    };

    let inst = if size_f != 0 {
        inst | Intrinsic::ARM64_V_DOUBLE
    } else {
        inst | Intrinsic::ARM64_V_FLOAT
    } | Intrinsic::ARM64_V128;

    if zero {
        emit_vector_unary_op_simd32_arm64(ctx, |ctx, m| ctx.ctx.add_intrinsic(inst, &[m]));
    } else {
        emit_vector_binary_op_simd32_arm64(
            ctx,
            |ctx, n, m| ctx.ctx.add_intrinsic(inst, &[n, m]),
            -1,
        );
    }
}

// =========================================================================
// Internal helpers
// =========================================================================

/// Apply FP size flags to an ARM64 intrinsic.
fn apply_fp_flags(inst: Intrinsic, size: u32) -> Intrinsic {
    if (size & 1) != 0 {
        inst | Intrinsic::ARM64_V_DOUBLE
    } else {
        inst | Intrinsic::ARM64_V_FLOAT
    }
}

// =========================================================================
// CmpCondition enum (used by EmitCmpOpF32)
// =========================================================================

/// Comparison condition for vector FP compare operations.
///
/// Discriminant values match x86 SSE/AVX comparison predicate immediates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum CmpCondition {
    Equal = 0,
    LessThan = 1,
    LessThanOrEqual = 2,
    UnorderedQ = 3,
    NotLessThan = 5,
    NotLessThanOrEqual = 6,
    OrderedQ = 7,
    GreaterThanOrEqual = 13,
    GreaterThan = 14,
    OrderedS = 23,
}
