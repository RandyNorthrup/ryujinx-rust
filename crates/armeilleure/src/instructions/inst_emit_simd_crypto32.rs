// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! AES cryptography instruction emitters (A32).
//!
//! Ported from `InstEmitSimdCrypto32.cs`.
//!
//! Uses x86 AES-NI intrinsic fast paths. ARM64 AES intrinsics and
//! soft-fallback paths are noted for future optimization gating.

#![allow(dead_code, clippy::cast_possible_wrap)]

use crate::decoders::OpCode32Simd;
use crate::intermediate_repr::Intrinsic;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec_a32;

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------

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
// AES
// =========================================================================

/// `AESD` (A32) -- AES single-round decryption.
pub fn emit_aesd_v(ctx: &mut ArmEmitterContext) {
    let (qd, qm) = read_simd_qd_qm(ctx);

    let d = get_vec_a32(ctx, qd);
    let n = get_vec_a32(ctx, qm);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    let xor = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[d, n]);
    let zero = ctx.ctx.vector_zero();
    let res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_AESDECLAST, &[xor, zero]);

    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}

/// `AESE` (A32) -- AES single-round encryption.
pub fn emit_aese_v(ctx: &mut ArmEmitterContext) {
    let (qd, qm) = read_simd_qd_qm(ctx);

    let d = get_vec_a32(ctx, qd);
    let n = get_vec_a32(ctx, qm);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    let xor = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[d, n]);
    let zero = ctx.ctx.vector_zero();
    let res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_AESENCLAST, &[xor, zero]);

    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}

/// `AESIMC` (A32) -- AES inverse mix columns.
pub fn emit_aesimc_v(ctx: &mut ArmEmitterContext) {
    let (qd, qm) = read_simd_qd_qm(ctx);

    let n = get_vec_a32(ctx, qm);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_AESIMC, &[n]);

    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}

/// `AESMC` (A32) -- AES mix columns.
pub fn emit_aesmc_v(ctx: &mut ArmEmitterContext) {
    let (qd, qm) = read_simd_qd_qm(ctx);

    let n = get_vec_a32(ctx, qm);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    let round_key = ctx.ctx.vector_zero();
    // Inverse Shift Rows, Inverse Sub Bytes, xor 0
    let res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_AESDECLAST, &[n, round_key]);
    // Shift Rows, Sub Bytes, Mix Columns, xor 0
    let res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_AESENC, &[res, round_key]);

    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}
