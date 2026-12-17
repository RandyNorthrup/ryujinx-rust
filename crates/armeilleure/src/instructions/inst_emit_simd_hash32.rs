// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SHA-256 hash instruction emitters (A32).
//!
//! Ported from `InstEmitSimdHash32.cs`.
//!
//! These reuse the same SHA-256 intrinsic helpers as the A64 path
//! (`inst_emit_simd_hash_helper`), but extract register indices from the
//! A32 SIMD opcode format (Qd/Qn/Qm).

#![allow(dead_code, clippy::cast_possible_wrap)]

use crate::decoders::OpCode32Simd;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec_a32;
use super::inst_emit_simd_hash_helper::{emit_sha256h, emit_sha256su0, emit_sha256su1};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Extract (qd, qn, qm) from an `OpCode32Simd::SimdReg` variant.
fn read_simd_reg_qd_qn_qm(ctx: &ArmEmitterContext) -> (i32, i32, i32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a32_simd();
    match op {
        OpCode32Simd::SimdReg(data) => {
            let qd = (data.simd.vd >> 1) as i32;
            let qn = (data.vn >> 1) as i32;
            let qm = (data.simd.vm >> 1) as i32;
            (qd, qn, qm)
        }
        _ => panic!("expected SimdReg opcode variant"),
    }
}

/// Extract (qd, qm) from an `OpCode32Simd::Simd` variant.
fn read_simd_qd_qm(ctx: &ArmEmitterContext) -> (i32, i32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a32_simd();
    match op {
        OpCode32Simd::Simd(data) => {
            let qd = (data.vd >> 1) as i32;
            let qm = (data.vm >> 1) as i32;
            (qd, qm)
        }
        _ => panic!("expected Simd opcode variant"),
    }
}

// =========================================================================
// SHA-256
// =========================================================================

/// `SHA256H` (A32) -- SHA-256 hash update part 1.
pub fn emit_sha256h_v(ctx: &mut ArmEmitterContext) {
    let (qd, qn, qm) = read_simd_reg_qd_qn_qm(ctx);

    let d = get_vec_a32(ctx, qd);
    let n = get_vec_a32(ctx, qn);
    let m = get_vec_a32(ctx, qm);

    let res = emit_sha256h(ctx, d, n, m, false);
    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}

/// `SHA256H2` (A32) -- SHA-256 hash update part 2.
///
/// Note: arguments are swapped vs `SHA256H` -- `(n, d, m)` instead of `(d, n, m)`.
pub fn emit_sha256h2_v(ctx: &mut ArmEmitterContext) {
    let (qd, qn, qm) = read_simd_reg_qd_qn_qm(ctx);

    let d = get_vec_a32(ctx, qd);
    let n = get_vec_a32(ctx, qn);
    let m = get_vec_a32(ctx, qm);

    let res = emit_sha256h(ctx, n, d, m, true);
    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}

/// `SHA256SU0` (A32) -- SHA-256 schedule update 0 (two-register).
pub fn emit_sha256su0_v(ctx: &mut ArmEmitterContext) {
    let (qd, qm) = read_simd_qd_qm(ctx);

    let d = get_vec_a32(ctx, qd);
    let m = get_vec_a32(ctx, qm);

    let res = emit_sha256su0(ctx, d, m);
    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}

/// `SHA256SU1` (A32) -- SHA-256 schedule update 1 (three-register).
pub fn emit_sha256su1_v(ctx: &mut ArmEmitterContext) {
    let (qd, qn, qm) = read_simd_reg_qd_qn_qm(ctx);

    let d = get_vec_a32(ctx, qd);
    let n = get_vec_a32(ctx, qn);
    let m = get_vec_a32(ctx, qm);

    let res = emit_sha256su1(ctx, d, n, m);
    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}
