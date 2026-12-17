// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM64 AdvSIMD intrinsic helper emitters (ported from `InstEmitSimdHelperArm64.cs`).
//!
//! These helpers emit ARM64-native SIMD intrinsics and are used when the
//! target architecture supports AdvSIMD. Each function reads the current
//! opcode, applies the appropriate intrinsic modifier flags (VDouble, V128,
//! size shift), and emits the corresponding intrinsic call.

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::redundant_pub_crate
)]

use crate::decoders::{OpCode, RegisterSize};
use crate::intermediate_repr::Intrinsic;
use crate::state::PState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_or_zr, get_vec, set_flag, set_int_or_zr};

// =========================================================================
// Internal helpers
// =========================================================================

/// Apply `Arm64VDouble` flag if `size & 1 != 0`.
fn apply_fp_size(inst: Intrinsic, size: u32) -> Intrinsic {
    if (size & 1) != 0 {
        inst | Intrinsic::ARM64_V_DOUBLE
    } else {
        inst
    }
}

/// Apply `size << Arm64VSizeShift`.
fn apply_int_size(inst: Intrinsic, size: u32) -> Intrinsic {
    inst | ((size as u16) << Intrinsic::ARM64_V_SIZE_SHIFT)
}

/// Apply `Arm64V128` if the register size is 128-bit.
fn apply_v128(inst: Intrinsic, reg_size: RegisterSize) -> Intrinsic {
    if reg_size == RegisterSize::Simd128 {
        inst | Intrinsic::ARM64_V128
    } else {
        inst
    }
}

// =========================================================================
// Scalar FP operations
// =========================================================================

/// Scalar unary FP: `Rd = inst(Rn)`.
pub(crate) fn emit_scalar_unary_op_f(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_fp_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar unary FP from GP register: `Vd = inst(Xn)`.
pub(crate) fn emit_scalar_unary_op_f_from_gp(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let n = get_int_or_zr(ctx, rn as i32);
    let inst = apply_fp_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar unary FP to GP register: `Xd = inst(Vn)`.
pub(crate) fn emit_scalar_unary_op_f_to_gp(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_fp_size(inst, size);
    let res = if reg_size == RegisterSize::Int32 {
        ctx.ctx.add_intrinsic_int(inst, &[n])
    } else {
        ctx.ctx.add_intrinsic_long(inst, &[n])
    };
    set_int_or_zr(ctx, rd as i32, res);
}

/// Scalar binary FP: `Rd = inst(Rn, Rm)`.
pub(crate) fn emit_scalar_binary_op_f(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_fp_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar binary FP by element: `Rd = inst(Rn, Rm[index])`.
pub(crate) fn emit_scalar_binary_op_f_by_elem(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (rd, rn, rm, size, index) = match op {
        OpCode::SimdRegElemF(v) => (v.simd.rd, v.simd.rn, v.rm, v.simd.size, v.index),
        _ => panic!("emit_scalar_binary_op_f_by_elem: expected SimdRegElemF"),
    };

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_fp_size(inst, size);
    let idx = ctx.ctx.const_i32(index as i32);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m, idx]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar ternary FP: `Rd = inst(Ra, Rn, Rm)`.
pub(crate) fn emit_scalar_ternary_op_f(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    // Ra is at bits [14:10] of the raw opcode.
    let ra = (op.raw_op_code() >> 10) & 0x1F;

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let a = get_vec(ctx, ra as i32);
    let inst = apply_fp_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[a, n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar ternary FP (Rd as accumulator) by element: `Rd = inst(Rd, Rn, Rm[index])`.
pub(crate) fn emit_scalar_ternary_op_f_rd_by_elem(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (rd, rn, rm, size, index) = match op {
        OpCode::SimdRegElemF(v) => (v.simd.rd, v.simd.rn, v.rm, v.simd.size, v.index),
        _ => panic!("emit_scalar_ternary_op_f_rd_by_elem: expected SimdRegElemF"),
    };

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_fp_size(inst, size);
    let idx = ctx.ctx.const_i32(index as i32);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n, m, idx]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Scalar integer operations
// =========================================================================

/// Scalar unary: `Rd = inst(Rn)` with size encoding.
pub(crate) fn emit_scalar_unary_op(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_int_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar binary: `Rd = inst(Rn, Rm)` with size encoding.
pub(crate) fn emit_scalar_binary_op(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_int_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar binary (Rd as input): `Rd = inst(Rd, Rn)` with size encoding.
pub(crate) fn emit_scalar_binary_op_rd(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let inst = apply_int_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar ternary (Rd as accumulator): `Rd = inst(Rd, Rn, Rm)` with size encoding.
pub(crate) fn emit_scalar_ternary_op_rd(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_int_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar shift binary: `Rd = inst(Rn, shift)` with size encoding.
pub(crate) fn emit_scalar_shift_binary_op(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    shift: i32,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_int_size(inst, size);
    let s = ctx.ctx.const_i32(shift);
    let res = ctx.ctx.add_intrinsic(inst, &[n, s]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar shift ternary (Rd as accumulator): `Rd = inst(Rd, Rn, shift)` with size encoding.
pub(crate) fn emit_scalar_shift_ternary_op_rd(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    shift: i32,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let inst = apply_int_size(inst, size);
    let s = ctx.ctx.const_i32(shift);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n, s]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar saturating shift ternary (Rd as accumulator) + QC flag sync.
pub(crate) fn emit_scalar_saturating_shift_ternary_op_rd(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    shift: i32,
) {
    emit_scalar_shift_ternary_op_rd(ctx, inst, shift);
    ctx.set_pending_qc_flag_sync();
}

/// Scalar saturating unary + QC flag sync.
pub(crate) fn emit_scalar_saturating_unary_op(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_int_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
    ctx.set_pending_qc_flag_sync();
}

/// Scalar saturating binary + QC flag sync.
pub(crate) fn emit_scalar_saturating_binary_op(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_int_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
    ctx.set_pending_qc_flag_sync();
}

/// Scalar saturating binary (Rd as input) + QC flag sync.
pub(crate) fn emit_scalar_saturating_binary_op_rd(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let inst = apply_int_size(inst, size);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
    ctx.set_pending_qc_flag_sync();
}

// =========================================================================
// Scalar convert operations
// =========================================================================

/// Scalar convert binary FP: `Rd = inst(Rn, fBits)`.
pub(crate) fn emit_scalar_convert_binary_op_f(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    f_bits: i32,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_fp_size(inst, size);
    let fb = ctx.ctx.const_i32(f_bits);
    let res = ctx.ctx.add_intrinsic(inst, &[n, fb]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar convert binary FP from GP: `Vd = inst(Xn, fBits)`.
pub(crate) fn emit_scalar_convert_binary_op_f_from_gp(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    f_bits: i32,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();

    let n = get_int_or_zr(ctx, rn as i32);
    let inst = apply_fp_size(inst, size);
    let fb = ctx.ctx.const_i32(f_bits);
    let res = ctx.ctx.add_intrinsic(inst, &[n, fb]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Scalar convert binary FP to GP: `Xd = inst(Vn, fBits)`.
pub(crate) fn emit_scalar_convert_binary_op_f_to_gp(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    f_bits: i32,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_fp_size(inst, size);
    let fb = ctx.ctx.const_i32(f_bits);
    let res = if reg_size == RegisterSize::Int32 {
        ctx.ctx.add_intrinsic_int(inst, &[n, fb])
    } else {
        ctx.ctx.add_intrinsic_long(inst, &[n, fb])
    };
    set_int_or_zr(ctx, rd as i32, res);
}

// =========================================================================
// Vector FP operations
// =========================================================================

/// Vector unary FP: `Vd = inst(Vn)`.
pub(crate) fn emit_vector_unary_op_f(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_v128(apply_fp_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary FP: `Vd = inst(Vn, Vm)`.
pub(crate) fn emit_vector_binary_op_f_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_fp_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary FP (Rd as input): `Vd = inst(Vd, Vn)`.
pub(crate) fn emit_vector_binary_op_f_rd(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let inst = apply_v128(apply_fp_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary FP by element: `Vd = inst(Vn, Vm[index])`.
pub(crate) fn emit_vector_binary_op_f_by_elem(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (rd, rn, rm, size, reg_size, index) = match op {
        OpCode::SimdRegElemF(v) => (
            v.simd.rd,
            v.simd.rn,
            v.rm,
            v.simd.size,
            v.simd.base.register_size,
            v.index,
        ),
        _ => panic!("emit_vector_binary_op_f_by_elem: expected SimdRegElemF"),
    };

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_fp_size(inst, size), reg_size);
    let idx = ctx.ctx.const_i32(index as i32);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m, idx]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector ternary FP (Rd as accumulator): `Vd = inst(Vd, Vn, Vm)`.
pub(crate) fn emit_vector_ternary_op_f_rd(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_fp_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector ternary FP (Rd as accumulator) by element: `Vd = inst(Vd, Vn, Vm[index])`.
pub(crate) fn emit_vector_ternary_op_f_rd_by_elem(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (rd, rn, rm, size, reg_size, index) = match op {
        OpCode::SimdRegElemF(v) => (
            v.simd.rd,
            v.simd.rn,
            v.rm,
            v.simd.size,
            v.simd.base.register_size,
            v.index,
        ),
        _ => panic!("emit_vector_ternary_op_f_rd_by_elem: expected SimdRegElemF"),
    };

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_fp_size(inst, size), reg_size);
    let idx = ctx.ctx.const_i32(index as i32);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n, m, idx]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Vector integer operations
// =========================================================================

/// Vector unary: `Vd = inst(Vn)` with size + V128 encoding.
pub(crate) fn emit_vector_unary_op_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary: `Vd = inst(Vn, Vm)` with size + V128 encoding.
pub(crate) fn emit_vector_binary_op_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary (Rd as input): `Vd = inst(Vd, Vn)` with size + V128 encoding.
pub(crate) fn emit_vector_binary_op_rd_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary by element: `Vd = inst(Vn, Vm[index])` with size + V128 encoding.
pub(crate) fn emit_vector_binary_op_by_elem_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (rd, rn, rm, size, reg_size, index) = match op {
        OpCode::SimdRegElem(v) => (
            v.simd.rd,
            v.simd.rn,
            v.rm,
            v.simd.size,
            v.simd.base.register_size,
            v.index,
        ),
        _ => panic!("emit_vector_binary_op_by_elem_arm64: expected SimdRegElem"),
    };

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let idx = ctx.ctx.const_i32(index as i32);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m, idx]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector ternary (Rd as accumulator): `Vd = inst(Vd, Vn, Vm)` with size + V128 encoding.
pub(crate) fn emit_vector_ternary_op_rd_arm64(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector ternary (Rd as accumulator) by element with size + V128 encoding.
pub(crate) fn emit_vector_ternary_op_rd_by_elem_arm64(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (rd, rn, rm, size, reg_size, index) = match op {
        OpCode::SimdRegElem(v) => (
            v.simd.rd,
            v.simd.rn,
            v.rm,
            v.simd.size,
            v.simd.base.register_size,
            v.index,
        ),
        _ => panic!("emit_vector_ternary_op_rd_by_elem_arm64: expected SimdRegElem"),
    };

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let idx = ctx.ctx.const_i32(index as i32);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n, m, idx]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector shift binary: `Vd = inst(Vn, shift)` with size + V128 encoding.
pub(crate) fn emit_vector_shift_binary_op(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    shift: i32,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let s = ctx.ctx.const_i32(shift);
    let res = ctx.ctx.add_intrinsic(inst, &[n, s]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector shift ternary (Rd as accumulator): `Vd = inst(Vd, Vn, shift)` with size + V128.
pub(crate) fn emit_vector_shift_ternary_op_rd(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    shift: i32,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let s = ctx.ctx.const_i32(shift);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n, s]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector saturating shift ternary (Rd as accumulator) + QC flag sync.
pub(crate) fn emit_vector_saturating_shift_ternary_op_rd(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    shift: i32,
) {
    emit_vector_shift_ternary_op_rd(ctx, inst, shift);
    ctx.set_pending_qc_flag_sync();
}

/// Vector saturating unary + QC flag sync.
pub(crate) fn emit_vector_saturating_unary_op(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
    ctx.set_pending_qc_flag_sync();
}

/// Vector saturating binary + QC flag sync.
pub(crate) fn emit_vector_saturating_binary_op(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
    ctx.set_pending_qc_flag_sync();
}

/// Vector saturating binary (Rd as input) + QC flag sync.
pub(crate) fn emit_vector_saturating_binary_op_rd(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let d = get_vec(ctx, rd as i32);
    let n = get_vec(ctx, rn as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &[d, n]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
    ctx.set_pending_qc_flag_sync();
}

/// Vector saturating binary by element + QC flag sync.
pub(crate) fn emit_vector_saturating_binary_op_by_elem(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (rd, rn, rm, size, reg_size, index) = match op {
        OpCode::SimdRegElem(v) => (
            v.simd.rd,
            v.simd.rn,
            v.rm,
            v.simd.size,
            v.simd.base.register_size,
            v.index,
        ),
        _ => panic!("emit_vector_saturating_binary_op_by_elem: expected SimdRegElem"),
    };

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);
    let inst = apply_v128(apply_int_size(inst, size), reg_size);
    let idx = ctx.ctx.const_i32(index as i32);
    let res = ctx.ctx.add_intrinsic(inst, &[n, m, idx]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
    ctx.set_pending_qc_flag_sync();
}

// =========================================================================
// Vector convert
// =========================================================================

/// Vector convert binary FP: `Vd = inst(Vn, fBits)` with V128 + VDouble.
pub(crate) fn emit_vector_convert_binary_op_f(
    ctx: &mut ArmEmitterContext,
    inst: Intrinsic,
    f_bits: i32,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let size = op.simd_size();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let inst = apply_v128(apply_fp_size(inst, size), reg_size);
    let fb = ctx.ctx.const_i32(f_bits);
    let res = ctx.ctx.add_intrinsic(inst, &[n, fb]);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Lookup table
// =========================================================================

/// Vector table lookup with variable number of source registers.
pub(crate) fn emit_vector_lookup_table(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (rd, rn, rm, len, reg_size) = match op {
        OpCode::SimdTbl(v) => (v.simd.rd, v.simd.rn, v.rm, v.len, v.simd.base.register_size),
        _ => panic!("emit_vector_lookup_table: expected SimdTbl"),
    };

    // Build operands: source registers followed by Rm (the index vector).
    let mut operands = Vec::with_capacity(len as usize + 1);
    for i in 0..len {
        operands.push(get_vec(ctx, ((rn + i) & 0x1F) as i32));
    }
    operands.push(get_vec(ctx, rm as i32));

    let inst = apply_v128(inst, reg_size);
    let res = ctx.ctx.add_intrinsic(inst, &operands);
    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Floating-point compare
// =========================================================================

/// Emit `FCMP` or `FCMPE` and set NZCV flags.
pub(crate) fn emit_fcmp_or_fcmpe(ctx: &mut ArmEmitterContext, signal_nans: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();

    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let size = op.simd_size();

    // Compare-with-zero when the opcode is not FCCMP/FCCMPE (SimdFcond) and bit 3 is set.
    let is_fcond = matches!(op, OpCode::SimdFcond(_));
    let bit3 = (op.raw_op_code() >> 3) & 1 != 0;
    let cmp_with_zero = !is_fcond && bit3;

    let inst = if signal_nans {
        Intrinsic::ARM64_FCMPE_S
    } else {
        Intrinsic::ARM64_FCMP_S
    };
    let inst = apply_fp_size(inst, size);

    let n = get_vec(ctx, rn as i32);
    let m = if cmp_with_zero {
        ctx.ctx.const_i32(0)
    } else {
        get_vec(ctx, rm as i32)
    };

    let nzcv = ctx.ctx.add_intrinsic_int(inst, &[n, m]);
    let one = ctx.ctx.const_i32(1);

    // Extract individual NZCV bits from the result.
    let shift_28 = ctx.ctx.const_i32(28);
    let shift_29 = ctx.ctx.const_i32(29);
    let shift_30 = ctx.ctx.const_i32(30);
    let shift_31 = ctx.ctx.const_i32(31);

    let v = ctx.ctx.shift_right_ui(nzcv, shift_28);
    let v = ctx.ctx.bitwise_and(v, one);
    set_flag(ctx, PState::VFlag, v);

    let c = ctx.ctx.shift_right_ui(nzcv, shift_29);
    let c = ctx.ctx.bitwise_and(c, one);
    set_flag(ctx, PState::CFlag, c);

    let z = ctx.ctx.shift_right_ui(nzcv, shift_30);
    let z = ctx.ctx.bitwise_and(z, one);
    set_flag(ctx, PState::ZFlag, z);

    let n_flag = ctx.ctx.shift_right_ui(nzcv, shift_31);
    let n_flag = ctx.ctx.bitwise_and(n_flag, one);
    set_flag(ctx, PState::NFlag, n_flag);
}
