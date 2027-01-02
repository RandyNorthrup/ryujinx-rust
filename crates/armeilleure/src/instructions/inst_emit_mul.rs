// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 multiply instruction emitters (MADD, MSUB, SMADDL, SMSUBL, UMADDL,
//! UMSUBL, SMULH, UMULH).
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (Mul portion).

use crate::decoders::OpCode;
use crate::intermediate_repr::{OperandId, OperandType};
use crate::state::RegisterConsts;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_or_zr, set_int_or_zr};

// ---------------------------------------------------------------------------
// MADD / MSUB
// ---------------------------------------------------------------------------

/// `MADD` -- multiply-add: Rd = Ra + (Rn * Rm).
pub fn emit_madd(ctx: &mut ArmEmitterContext) {
    emit_mul_inner(ctx, true);
}

/// `MSUB` -- multiply-subtract: Rd = Ra - (Rn * Rm).
pub fn emit_msub(ctx: &mut ArmEmitterContext) {
    emit_mul_inner(ctx, false);
}

fn emit_mul_inner(ctx: &mut ArmEmitterContext, is_add: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Mul(v) = op else {
        panic!("emit_mul: expected Mul opcode");
    };
    let rd = v.alu.rd;
    let rn = v.alu.rn;
    let rm = v.rm;
    let ra = v.ra;

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    #[allow(clippy::cast_possible_wrap)]
    let m = get_int_or_zr(ctx, rm as i32);

    let product = ctx.ctx.multiply(n, m);

    let res = emit_accumulate(ctx, ra, product, is_add);

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, res);
}

/// Compute `Ra + product` or `Ra - product`, without the add when `Ra` is the
/// zero register (the `MUL` / `MNEG` / `SMULL` / `UMULL` aliases).
fn emit_accumulate(
    ctx: &mut ArmEmitterContext,
    ra: u32,
    product: OperandId,
    is_add: bool,
) -> OperandId {
    if ra == RegisterConsts::ZERO_INDEX as u32 {
        return if is_add {
            product
        } else {
            ctx.ctx.negate(product)
        };
    }

    #[allow(clippy::cast_possible_wrap)]
    let a = get_int_or_zr(ctx, ra as i32);
    if is_add {
        ctx.ctx.add(a, product)
    } else {
        ctx.ctx.subtract(a, product)
    }
}

// ---------------------------------------------------------------------------
// SMADDL / SMSUBL / UMADDL / UMSUBL
// ---------------------------------------------------------------------------

bitflags::bitflags! {
    /// Flags controlling the long multiply operation.
    struct MullFlags: u32 {
        const ADD    = 1 << 0;
        const SIGNED = 1 << 1;
    }
}

/// `SMADDL` -- signed multiply-add long.
pub fn emit_smaddl(ctx: &mut ArmEmitterContext) {
    emit_mull_inner(ctx, &(MullFlags::SIGNED | MullFlags::ADD));
}

/// `SMSUBL` -- signed multiply-subtract long.
pub fn emit_smsubl(ctx: &mut ArmEmitterContext) {
    emit_mull_inner(ctx, &MullFlags::SIGNED);
}

/// `UMADDL` -- unsigned multiply-add long.
pub fn emit_umaddl(ctx: &mut ArmEmitterContext) {
    emit_mull_inner(ctx, &MullFlags::ADD);
}

/// `UMSUBL` -- unsigned multiply-subtract long.
pub fn emit_umsubl(ctx: &mut ArmEmitterContext) {
    emit_mull_inner(ctx, &MullFlags::empty());
}

fn emit_mull_inner(ctx: &mut ArmEmitterContext, flags: &MullFlags) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Mul(v) = op else {
        panic!("emit_mull: expected Mul opcode");
    };
    let rd = v.alu.rd;
    let rn = v.alu.rn;
    let rm = v.rm;
    let ra = v.ra;
    let signed = flags.contains(MullFlags::SIGNED);

    #[allow(clippy::cast_possible_wrap)]
    let n_raw = get_int_or_zr(ctx, rn as i32);
    #[allow(clippy::cast_possible_wrap)]
    let m_raw = get_int_or_zr(ctx, rm as i32);

    let n = if signed {
        ctx.ctx.sign_extend32(OperandType::I64, n_raw)
    } else {
        ctx.ctx.zero_extend32(OperandType::I64, n_raw)
    };

    let m = if signed {
        ctx.ctx.sign_extend32(OperandType::I64, m_raw)
    } else {
        ctx.ctx.zero_extend32(OperandType::I64, m_raw)
    };

    let product = ctx.ctx.multiply(n, m);

    let res = emit_accumulate(ctx, ra, product, flags.contains(MullFlags::ADD));

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, res);
}

// ---------------------------------------------------------------------------
// SMULH / UMULH
// ---------------------------------------------------------------------------

/// `SMULH` -- signed multiply high (upper 64 bits of 128-bit product).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a `Mul` variant.
pub fn emit_smulh(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Mul(v) = op else {
        panic!("emit_smulh: expected Mul opcode");
    };
    let rd = v.alu.rd;
    let rn = v.alu.rn;
    let rm = v.rm;

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    #[allow(clippy::cast_possible_wrap)]
    let m = get_int_or_zr(ctx, rm as i32);

    let d = ctx.ctx.multiply64_high_si(n, m);

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, d);
}

/// `UMULH` -- unsigned multiply high (upper 64 bits of 128-bit product).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a `Mul` variant.
pub fn emit_umulh(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Mul(v) = op else {
        panic!("emit_umulh: expected Mul opcode");
    };
    let rd = v.alu.rd;
    let rn = v.alu.rn;
    let rm = v.rm;

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    #[allow(clippy::cast_possible_wrap)]
    let m = get_int_or_zr(ctx, rm as i32);

    let d = ctx.ctx.multiply64_high_ui(n, m);

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, d);
}
