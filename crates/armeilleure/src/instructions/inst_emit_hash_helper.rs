// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CRC32 hash helper.
//!
//! Mirrors the C# `InstEmitHashHelper` class, implementing CRC32 and
//! CRC32C using the PCLMULQDQ fast-path. The SSE4.2 CRC32C intrinsic
//! path is also included.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_const_for_fn,
    clippy::unusual_byte_groupings
)]

use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_simd_helper::x86_get_scalar_i64;

/// Compute a CRC32 or CRC32C of `value` (size 0..=3 = 8/16/32/64-bit).
///
/// Uses SSE4.2 CRC32 intrinsic for CRC32C, or PCLMULQDQ for the generic
/// CRC32 polynomial. No `SoftFallback` path is emitted.
///
/// # Panics
///
/// Panics if `size` is not in 0..=3.
pub fn emit_crc32(
    ctx: &mut ArmEmitterContext,
    crc: OperandId,
    value: OperandId,
    size: u32,
    castagnoli: bool,
) -> OperandId {
    assert!(size < 4, "CRC32 size must be 0..=3");

    if castagnoli {
        // SSE4.2 CRC32C intrinsic path
        let value = ctx.ctx.copy(value);
        let crc = ctx.ctx.copy(crc);

        let op = match size {
            0 => Intrinsic::X86_CRC32_8,
            1 => Intrinsic::X86_CRC32_16,
            _ => Intrinsic::X86_CRC32,
        };

        if size == 3 {
            let r = ctx.ctx.add_intrinsic_long(op, &[crc, value]);
            ctx.ctx.convert_i64_to_i32(r)
        } else {
            ctx.ctx.add_intrinsic_int(op, &[crc, value])
        }
    } else if size == 3 {
        emit_crc32_optimized_64(ctx, crc, value, castagnoli)
    } else {
        emit_crc32_optimized(ctx, crc, value, castagnoli, size)
    }
}

fn emit_crc32_optimized(
    ctx: &mut ArmEmitterContext,
    crc: OperandId,
    data: OperandId,
    castagnoli: bool,
    size: u32,
) -> OperandId {
    let mu: i64 = if castagnoli {
        0x0DEA_713F1
    } else {
        0x1F701_1641
    };
    let polynomial: i64 = if castagnoli {
        0x105E_C76F0
    } else {
        0x1DB71_0641
    };

    let zero = ctx.ctx.vector_zero();
    let crc_v = ctx.ctx.vector_insert(zero, crc, 0);

    let zero2 = ctx.ctx.vector_zero();
    let data_v = match size {
        0 => ctx.ctx.vector_insert8(zero2, data, 0),
        1 => ctx.ctx.vector_insert16(zero2, data, 0),
        _ => ctx.ctx.vector_insert(zero2, data, 0),
    };

    let bitsize = 8 << size;

    let mut tmp = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[crc_v, data_v]);
    let shift_amt = ctx.ctx.const_i32(64 - bitsize);
    tmp = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PSLLQ, &[tmp, shift_amt]);

    let mu_scalar = x86_get_scalar_i64(ctx, mu);
    let c_zero = ctx.ctx.const_i32(0);
    tmp = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCLMULQDQ, &[tmp, mu_scalar, c_zero]);

    let poly_scalar = x86_get_scalar_i64(ctx, polynomial);
    let c_zero2 = ctx.ctx.const_i32(0);
    tmp = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCLMULQDQ, &[tmp, poly_scalar, c_zero2]);

    if bitsize < 32 {
        let shift = ctx.ctx.const_i32((64 - bitsize) / 8);
        let shifted_crc = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSLLDQ, &[crc_v, shift]);
        tmp = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PXOR, &[tmp, shifted_crc]);
    }

    ctx.ctx.vector_extract(OperandType::I32, tmp, 2)
}

fn emit_crc32_optimized_64(
    ctx: &mut ArmEmitterContext,
    crc: OperandId,
    data: OperandId,
    castagnoli: bool,
) -> OperandId {
    let mu: i64 = if castagnoli {
        0x0DEA_713F1
    } else {
        0x1F701_1641
    };
    let polynomial: i64 = if castagnoli {
        0x105E_C76F0
    } else {
        0x1DB71_0641
    };

    let zero = ctx.ctx.vector_zero();
    let crc_v = ctx.ctx.vector_insert(zero, crc, 0);
    let zero2 = ctx.ctx.vector_zero();
    let data_v = ctx.ctx.vector_insert(zero2, data, 0);

    let tmp = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[crc_v, data_v]);
    let c4 = ctx.ctx.const_i32(4);
    let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLDQ, &[tmp, c4]);

    let mu_scalar = x86_get_scalar_i64(ctx, mu);
    let c_zero = ctx.ctx.const_i32(0);
    let mut tmp = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCLMULQDQ, &[res, mu_scalar, c_zero]);

    let poly_scalar = x86_get_scalar_i64(ctx, polynomial);
    let c_zero2 = ctx.ctx.const_i32(0);
    tmp = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCLMULQDQ, &[tmp, poly_scalar, c_zero2]);

    tmp = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[tmp, res]);
    let c32 = ctx.ctx.const_i32(32);
    tmp = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLQ, &[tmp, c32]);

    let mu_scalar2 = x86_get_scalar_i64(ctx, mu);
    let c_one = ctx.ctx.const_i32(1);
    tmp = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCLMULQDQ, &[tmp, mu_scalar2, c_one]);

    let poly_scalar2 = x86_get_scalar_i64(ctx, polynomial);
    let c_zero3 = ctx.ctx.const_i32(0);
    tmp = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCLMULQDQ, &[tmp, poly_scalar2, c_zero3]);

    ctx.ctx.vector_extract(OperandType::I32, tmp, 2)
}
