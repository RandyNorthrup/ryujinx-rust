// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `FEAT_FP16` arithmetic (A64).
//!
//! The half-precision forms share their mnemonics, and so their `InstName`s and
//! emitters, with the single- and double-precision forms. Those emitters hand
//! over to the ones here when [`is_fp16_op`] holds.

#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::state::FpState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec;
use super::inst_emit_simd_cvt::emit_pack_fpcr_flags;
use super::inst_emit_simd_helper::{
    emit_native_call, emit_splat_element, x86_get_all_elements_i64,
};
use super::soft_float;

const fn raw_op_code(ctx: &ArmEmitterContext) -> u32 {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    op.raw_op_code()
}

/// `bits[28:24]` is `1111x` in the scalar data-processing forms (with bit 30
/// clear), `x1111` in the by-element forms and `01110` in the vector forms.
const fn is_by_element(raw: u32) -> bool {
    raw & 0x0F00_0000 == 0x0F00_0000 && raw & 0x5000_0000 != 0x1000_0000
}

/// Whether the current floating-point arithmetic instruction is half-precision.
///
/// # Panics
///
/// Panics if there is no current opcode.
pub const fn is_fp16_op(ctx: &ArmEmitterContext) -> bool {
    let raw = raw_op_code(ctx);
    if is_by_element(raw) {
        raw & 0x00C0_0000 == 0
    } else if raw & 0x1000_0000 != 0 {
        raw & 0x00C0_0000 == 0x00C0_0000
    } else {
        raw & 0x0020_0000 == 0
    }
}

/// Number of half-precision lanes the instruction operates on.
const fn lanes(raw: u32) -> i32 {
    if raw & 0x1000_0000 != 0 {
        1
    } else if raw & 0x4000_0000 != 0 {
        8
    } else {
        4
    }
}

/// Read `Rm`, or a vector of its selected element.
fn get_fp16_m(ctx: &mut ArmEmitterContext, raw: u32) -> OperandId {
    if is_by_element(raw) {
        let index = (raw >> 9) & 4 | (raw >> 20) & 3;
        let m = get_vec(ctx, ((raw >> 16) & 0xF) as i32);
        emit_splat_element(ctx, m, index, 1)
    } else {
        get_vec(ctx, ((raw >> 16) & 0x1F) as i32)
    }
}

/// Call a `soft_float::jit` function on `operands` and write the result, which is
/// zero above the lanes in use, to `Rd`.
fn emit_fp16_call(
    ctx: &mut ArmEmitterContext,
    fn_ptr: *const (),
    operands: &[OperandId],
) -> OperandId {
    let lanes = ctx.ctx.const_i32(lanes(raw_op_code(ctx)));
    let fpcr = emit_pack_fpcr_flags(
        ctx,
        &[FpState::RMode0Flag, FpState::RMode1Flag, FpState::DnFlag],
    );
    let mut args = operands.to_vec();
    args.extend([lanes, fpcr]);
    emit_native_call(ctx, fn_ptr, OperandType::V128, &args)
}

fn set_fp16_d(ctx: &mut ArmEmitterContext, res: OperandId) {
    let d = get_vec(ctx, (raw_op_code(ctx) & 0x1F) as i32);
    ctx.ctx.copy_to(d, res);
}

/// Flip the sign of every half, NaNs included (ARM `FPNeg`).
fn emit_fp16_negate(ctx: &mut ArmEmitterContext, vector: OperandId) -> OperandId {
    let signs = x86_get_all_elements_i64(ctx, 0x8000_8000_8000_8000_u64 as i64);
    ctx.ctx
        .add_intrinsic(Intrinsic::X86_XORPS, &[vector, signs])
}

/// Half-precision `Rd = fn_ptr(Rn, Rm)`.
///
/// # Panics
///
/// Panics if there is no current opcode.
pub fn emit_fp16_binary(ctx: &mut ArmEmitterContext, fn_ptr: *const ()) {
    let raw = raw_op_code(ctx);
    let n = get_vec(ctx, ((raw >> 5) & 0x1F) as i32);
    let m = get_fp16_m(ctx, raw);
    let res = emit_fp16_call(ctx, fn_ptr, &[n, m]);
    set_fp16_d(ctx, res);
}

/// Half-precision `FNMUL`.
///
/// # Panics
///
/// Panics if there is no current opcode.
pub fn emit_fp16_negated_multiply(ctx: &mut ArmEmitterContext) {
    let raw = raw_op_code(ctx);
    let n = get_vec(ctx, ((raw >> 5) & 0x1F) as i32);
    let m = get_fp16_m(ctx, raw);
    let product = emit_fp16_call(ctx, soft_float::jit::fmul_f16 as *const (), &[n, m]);
    let sign = ctx.ctx.const_i32(0x8000);
    let sign = ctx.ctx.vector_create_scalar(sign);
    let res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_XORPS, &[product, sign]);
    set_fp16_d(ctx, res);
}

/// Half-precision fused multiply-add: `Rd = +-A +- Rn * Rm`, where `A` is `Ra`
/// for the scalar three-source instructions and `Rd` for all others.
///
/// # Panics
///
/// Panics if there is no current opcode.
pub fn emit_fp16_multiply_add(ctx: &mut ArmEmitterContext, negate_a: bool, negate_product: bool) {
    let raw = raw_op_code(ctx);
    let is_three_source = raw & 0x5F00_0000 == 0x1F00_0000;
    let ra = if is_three_source { raw >> 10 } else { raw } & 0x1F;
    let mut a = get_vec(ctx, ra as i32);
    if negate_a {
        a = emit_fp16_negate(ctx, a);
    }
    let mut n = get_vec(ctx, ((raw >> 5) & 0x1F) as i32);
    if negate_product {
        n = emit_fp16_negate(ctx, n);
    }
    let m = get_fp16_m(ctx, raw);
    let res = emit_fp16_call(ctx, soft_float::jit::fmadd_f16 as *const (), &[a, n, m]);
    set_fp16_d(ctx, res);
}
