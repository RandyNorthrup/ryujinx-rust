// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SHA-1 and SHA-256 hash instruction emitters (A64).
//!
//! Ported from `InstEmitSimdHash.cs`.
//!
//! SHA-1 instructions call soft-fallback functions in the `sha1` module.
//! SHA-256 instructions use x86 SHA-extension intrinsic fast paths via the
//! helpers in `inst_emit_simd_hash_helper`.

#![allow(dead_code, clippy::cast_possible_wrap)]

use crate::intermediate_repr::OperandType;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec;
use super::inst_emit_simd_hash_helper::{emit_sha256h, emit_sha256su0, emit_sha256su1};
use super::inst_emit_simd_helper::{read_simd_op, read_simd_reg_op};
use super::soft_fallback;

// =========================================================================
// SHA-1
// =========================================================================

/// `SHA1C` -- SHA-1 hash update (choose).
pub fn emit_sha1c_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n_vec = get_vec(ctx, op.rn as i32);
    let ne = ctx.ctx.vector_extract(OperandType::I32, n_vec, 0);
    let m = get_vec(ctx, op.rm as i32);

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(soft_fallback::hash_choose as *const () as usize as i64);
    let res = ctx.ctx.call(fn_addr, OperandType::V128, &[d, ne, m]);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `SHA1H` -- SHA-1 fixed rotate.
pub fn emit_sha1h_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);

    let n_vec = get_vec(ctx, op.rn as i32);
    let ne = ctx.ctx.vector_extract(OperandType::I32, n_vec, 0);

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(soft_fallback::fixed_rotate as *const () as usize as i64);
    let res = ctx.ctx.call(fn_addr, OperandType::I32, &[ne]);
    let scalar = ctx.ctx.vector_create_scalar(res);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, scalar);
}

/// `SHA1M` -- SHA-1 hash update (majority).
pub fn emit_sha1m_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n_vec = get_vec(ctx, op.rn as i32);
    let ne = ctx.ctx.vector_extract(OperandType::I32, n_vec, 0);
    let m = get_vec(ctx, op.rm as i32);

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(soft_fallback::hash_majority as *const () as usize as i64);
    let res = ctx.ctx.call(fn_addr, OperandType::V128, &[d, ne, m]);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `SHA1P` -- SHA-1 hash update (parity).
pub fn emit_sha1p_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n_vec = get_vec(ctx, op.rn as i32);
    let ne = ctx.ctx.vector_extract(OperandType::I32, n_vec, 0);
    let m = get_vec(ctx, op.rm as i32);

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(soft_fallback::hash_parity as *const () as usize as i64);
    let res = ctx.ctx.call(fn_addr, OperandType::V128, &[d, ne, m]);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `SHA1SU0` -- SHA-1 schedule update 0 (three-register).
pub fn emit_sha1su0_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(soft_fallback::sha1_schedule_part1 as *const () as usize as i64);
    let res = ctx.ctx.call(fn_addr, OperandType::V128, &[d, n, m]);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `SHA1SU1` -- SHA-1 schedule update 1 (two-register).
pub fn emit_sha1su1_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(soft_fallback::sha1_schedule_part2 as *const () as usize as i64);
    let res = ctx.ctx.call(fn_addr, OperandType::V128, &[d, n]);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// SHA-256
// =========================================================================

/// `SHA256H` -- SHA-256 hash update part 1.
pub fn emit_sha256h_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    let res = emit_sha256h(ctx, d, n, m, false);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `SHA256H2` -- SHA-256 hash update part 2.
///
/// Note: arguments are swapped vs `SHA256H` -- `(n, d, m)` instead of `(d, n, m)`.
pub fn emit_sha256h2_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    let res = emit_sha256h(ctx, n, d, m, true);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `SHA256SU0` -- SHA-256 schedule update 0 (two-register).
pub fn emit_sha256su0_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);

    let res = emit_sha256su0(ctx, d, n);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `SHA256SU1` -- SHA-256 schedule update 1 (three-register).
pub fn emit_sha256su1_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    let res = emit_sha256su1(ctx, d, n, m);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}
