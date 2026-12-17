// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32 SIMD logical instruction emitters (ported from `InstEmitSimdLogical32.cs`).

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::redundant_pub_crate,
    clippy::similar_names
)]

use crate::intermediate_repr::Intrinsic;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec_a32;
use super::inst_emit_simd_helper::{emit_vector_extract_zx, emit_vector_insert};
use super::inst_emit_simd_helper32::{
    emit_vector_binary_op_simd32, emit_vector_binary_op_zx32, emit_vector_ternary_op_simd32,
    read_a32_simd_imm,
};

// =========================================================================
// VAND
// =========================================================================

pub fn emit_vand_i(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n, m]),
        -1,
    );
}

// =========================================================================
// VBIC
// =========================================================================

pub fn emit_vbic_i(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    // Note: PANDN(m, n) = ~m & n, so we swap arguments to get n & ~m.
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[m, n]),
        -1,
    );
}

pub fn emit_vbic_ii(ctx: &mut ArmEmitterContext) {
    let (vd, qd, q, immediate, size, _register_size) = read_a32_simd_imm(ctx);

    // Replicate fields to fill 64 bits.
    let immediate = match size {
        0 => immediate.wrapping_mul(0x0101_0101_0101_0101_i64),
        1 => immediate.wrapping_mul(0x0001_0001_0001_0001_i64),
        2 => immediate.wrapping_mul(0x0000_0001_0000_0001_i64),
        _ => immediate,
    };

    let imm = ctx.ctx.const_i64(immediate);
    let not_imm = ctx.ctx.bitwise_not(imm);
    let mut res = get_vec_a32(ctx, qd);

    if q {
        for elem in 0u32..2 {
            let de = emit_vector_extract_zx(ctx, qd as u32, elem, 3);
            let val = ctx.ctx.bitwise_and(de, not_imm);
            res = emit_vector_insert(ctx, res, val, elem, 3);
        }
    } else {
        let idx = vd & 1;
        let de = emit_vector_extract_zx(ctx, qd as u32, idx, 3);
        let val = ctx.ctx.bitwise_and(de, not_imm);
        res = emit_vector_insert(ctx, res, val, idx, 3);
    }

    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// VBIF / VBIT / VBSL
// =========================================================================

pub fn emit_vbif(ctx: &mut ArmEmitterContext) {
    emit_bif_bit(ctx, true);
}

pub fn emit_vbit(ctx: &mut ArmEmitterContext) {
    emit_bif_bit(ctx, false);
}

pub fn emit_vbsl(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_ternary_op_simd32(ctx, |ctx, d, n, m| {
        let xor = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, m]);
        let and = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[xor, d]);
        ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[and, m])
    });
}

// =========================================================================
// VEOR
// =========================================================================

pub fn emit_veor_i(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, m]),
        -1,
    );
}

// =========================================================================
// VORN
// =========================================================================

pub fn emit_vorn_i(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    let mask = ctx.ctx.vector_one();
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| {
            let not_m = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[m, mask]);
            ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[n, not_m])
        },
        -1,
    );
}

// =========================================================================
// VORR
// =========================================================================

pub fn emit_vorr_i(ctx: &mut ArmEmitterContext) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_binary_op_simd32(
        ctx,
        |ctx, n, m| ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[n, m]),
        -1,
    );
}

pub fn emit_vorr_ii(ctx: &mut ArmEmitterContext) {
    let (vd, qd, q, immediate, size, _register_size) = read_a32_simd_imm(ctx);

    // Replicate fields to fill 64 bits.
    let immediate = match size {
        0 => immediate.wrapping_mul(0x0101_0101_0101_0101_i64),
        1 => immediate.wrapping_mul(0x0001_0001_0001_0001_i64),
        2 => immediate.wrapping_mul(0x0000_0001_0000_0001_i64),
        _ => immediate,
    };

    let imm = ctx.ctx.const_i64(immediate);
    let mut res = get_vec_a32(ctx, qd);

    if q {
        for elem in 0u32..2 {
            let de = emit_vector_extract_zx(ctx, qd as u32, elem, 3);
            let val = ctx.ctx.bitwise_or(de, imm);
            res = emit_vector_insert(ctx, res, val, elem, 3);
        }
    } else {
        let idx = vd & 1;
        let de = emit_vector_extract_zx(ctx, qd as u32, idx, 3);
        let val = ctx.ctx.bitwise_or(de, imm);
        res = emit_vector_insert(ctx, res, val, idx, 3);
    }

    let d = get_vec_a32(ctx, qd);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// VTST
// =========================================================================

pub fn emit_vtst(ctx: &mut ArmEmitterContext) {
    emit_vector_binary_op_zx32(ctx, |ctx, op1, op2| {
        let and = ctx.ctx.bitwise_and(op1, op2);
        let zero = ctx.ctx.const_i32(0);
        let is_zero = ctx.ctx.i_compare_equal(and, zero);
        let minus_one = ctx.ctx.const_i32(-1);
        ctx.ctx.conditional_select(is_zero, zero, minus_one)
    });
}

// =========================================================================
// BIF / BIT helper
// =========================================================================

fn emit_bif_bit(ctx: &mut ArmEmitterContext, not_rm: bool) {
    // Host intrinsic emitted directly; the C# runtime CPU-feature / FastFP gate is unnecessary on this port's target host.
    emit_vector_ternary_op_simd32(ctx, |ctx, d, n, m| {
        let xor = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, d]);
        let masked = if not_rm {
            ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[m, xor])
        } else {
            ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[m, xor])
        };
        ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[d, masked])
    });
}
