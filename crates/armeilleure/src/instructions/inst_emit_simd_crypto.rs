// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! AES cryptography instruction emitters (A64).
//!
//! Ported from `InstEmitSimdCrypto.cs`.
//!
//! Uses x86 AES-NI intrinsic fast paths. ARM64 AES intrinsics and
//! soft-fallback paths are noted for future optimization gating.

#![allow(dead_code, clippy::cast_possible_wrap)]

use crate::decoders::InstName;
use crate::intermediate_repr::Intrinsic;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec;
use super::inst_emit_simd_helper::read_simd_op;

/// `AESD` -- AES single-round decryption.
pub fn emit_aesd_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    // AES-NI path: AESDECLAST(XOR(d, n), 0), or AESDEC to also do a following AESIMC.
    let xor = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[d, n]);
    let zero = ctx.ctx.vector_zero();
    let round = if ctx.try_fuse_aes_mix(InstName::Aesimc_V, op.rd) {
        Intrinsic::X86_AESDEC
    } else {
        Intrinsic::X86_AESDECLAST
    };
    let res = ctx.ctx.add_intrinsic(round, &[xor, zero]);

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `AESE` -- AES single-round encryption.
pub fn emit_aese_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    // AES-NI path: AESENCLAST(XOR(d, n), 0), or AESENC to also do a following AESMC.
    let xor = ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[d, n]);
    let zero = ctx.ctx.vector_zero();
    let round = if ctx.try_fuse_aes_mix(InstName::Aesmc_V, op.rd) {
        Intrinsic::X86_AESENC
    } else {
        Intrinsic::X86_AESENCLAST
    };
    let res = ctx.ctx.add_intrinsic(round, &[xor, zero]);

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `AESIMC` -- AES inverse mix columns.
pub fn emit_aesimc_v(ctx: &mut ArmEmitterContext) {
    if ctx.take_aes_mix_fused() {
        return;
    }

    let op = read_simd_op(ctx);

    let n = get_vec(ctx, op.rn as i32);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_AESIMC, &[n]);

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// `AESMC` -- AES mix columns.
pub fn emit_aesmc_v(ctx: &mut ArmEmitterContext) {
    if ctx.take_aes_mix_fused() {
        return;
    }

    let op = read_simd_op(ctx);

    let n = get_vec(ctx, op.rn as i32);

    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    // AES-NI path: AESENC(AESDECLAST(n, 0), 0)
    let round_key = ctx.ctx.vector_zero();
    // Inverse Shift Rows, Inverse Sub Bytes, xor 0
    let res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_AESDECLAST, &[n, round_key]);
    // Shift Rows, Sub Bytes, Mix Columns, xor 0
    let res = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_AESENC, &[res, round_key]);

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}
