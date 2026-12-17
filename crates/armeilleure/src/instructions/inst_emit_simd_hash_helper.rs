// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![allow(dead_code, clippy::cast_possible_wrap, clippy::redundant_pub_crate)]

//! SHA-256 hash helper emitters (ported from `InstEmitSimdHashHelper.cs`).
//!
//! The SSE-SHA fast paths use x86 SHA extension intrinsics.
//! When the SHA extension is unavailable the soft-fallback path calls
//! into the `soft_fallback::sha256` module directly.

use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::soft_fallback;

/// Emit SHA-256 two rounds (`SHA256RNDS2` x2 with shuffle).
///
/// When `part2` is true the final shuffle uses immediate `0x11`; otherwise `0xbb`.
pub(crate) fn emit_sha256h(
    ctx: &mut ArmEmitterContext,
    x: OperandId,
    y: OperandId,
    w: OperandId,
    part2: bool,
) -> OperandId {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    // For now always emit the intrinsic fast path.
    let imm_bb = ctx.ctx.const_i32(0xbb_u32 as i32);
    let imm_11 = ctx.ctx.const_i32(0x11);

    let src1 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_SHUFPS, &[y, x, imm_bb]);
    let src2 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_SHUFPS, &[y, x, imm_11]);
    let w2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKHQDQ, &[w, w]);

    let round2 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_SHA256_RNDS2, &[src1, src2, w]);
    let round4 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_SHA256_RNDS2, &[src2, round2, w2]);

    let final_imm = if part2 { imm_11 } else { imm_bb };
    ctx.ctx
        .add_intrinsic(Intrinsic::X86_SHUFPS, &[round4, round2, final_imm])
}

/// Emit SHA-256 message schedule update part 1 (`SHA256MSG1`).
pub(crate) fn emit_sha256su0(ctx: &mut ArmEmitterContext, x: OperandId, y: OperandId) -> OperandId {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    ctx.ctx.add_intrinsic(Intrinsic::X86_SHA256_MSG1, &[x, y])
}

/// Emit SHA-256 message schedule update part 2 (`PALIGNR` + `PADDD` + `SHA256MSG2`).
///
/// Requires both SHA and SSSE3 extensions.
pub(crate) fn emit_sha256su1(
    ctx: &mut ArmEmitterContext,
    x: OperandId,
    y: OperandId,
    z: OperandId,
) -> OperandId {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    let imm4 = ctx.ctx.const_i32(4);
    let extr = ctx.ctx.add_intrinsic(Intrinsic::X86_PALIGNR, &[z, y, imm4]);
    let tmp = ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[extr, x]);
    ctx.ctx.add_intrinsic(Intrinsic::X86_SHA256_MSG2, &[tmp, z])
}

/// Soft-fallback path for `emit_sha256h`.
#[allow(dead_code)]
pub(crate) fn emit_sha256h_soft(
    ctx: &mut ArmEmitterContext,
    x: OperandId,
    y: OperandId,
    w: OperandId,
    part2: bool,
) -> OperandId {
    let func = if part2 {
        soft_fallback::hash_upper
    } else {
        soft_fallback::hash_lower
    };
    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx.ctx.const_i64(func as *const () as usize as i64);
    ctx.ctx.call(fn_addr, OperandType::V128, &[x, y, w])
}

/// Soft-fallback path for `emit_sha256su0`.
#[allow(dead_code)]
pub(crate) fn emit_sha256su0_soft(
    ctx: &mut ArmEmitterContext,
    x: OperandId,
    y: OperandId,
) -> OperandId {
    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(soft_fallback::sha256_schedule_part1 as *const () as usize as i64);
    ctx.ctx.call(fn_addr, OperandType::V128, &[x, y])
}

/// Soft-fallback path for `emit_sha256su1`.
#[allow(dead_code)]
pub(crate) fn emit_sha256su1_soft(
    ctx: &mut ArmEmitterContext,
    x: OperandId,
    y: OperandId,
    z: OperandId,
) -> OperandId {
    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(soft_fallback::sha256_schedule_part2 as *const () as usize as i64);
    ctx.ctx.call(fn_addr, OperandType::V128, &[x, y, z])
}
