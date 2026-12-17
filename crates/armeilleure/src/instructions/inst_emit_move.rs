// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 move-wide instruction emitters (MOVK, MOVN, MOVZ).
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (Move portion).

use crate::decoders::OpCode;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_or_zr, set_int_or_zr};

// ---------------------------------------------------------------------------
// MOVK
// ---------------------------------------------------------------------------

/// `MOVK` -- move 16-bit immediate into register, keeping other bits.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a `Mov` variant.
pub fn emit_movk(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Mov(v) = op else {
        panic!("emit_movk: expected Mov opcode");
    };
    let rd = v.rd;
    let bit = v.bit;
    let immediate = v.immediate;
    let op_type = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .operand_type();

    #[allow(clippy::cast_possible_wrap)]
    let mut res = get_int_or_zr(ctx, rd as i32);

    let mask = !(0xFFFF_i64 << bit);
    let mask_op = ctx.ctx.const_typed(op_type, mask);
    res = ctx.ctx.bitwise_and(res, mask_op);

    let imm_op = ctx.ctx.const_typed(op_type, immediate);
    res = ctx.ctx.bitwise_or(res, imm_op);

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, res);
}

// ---------------------------------------------------------------------------
// MOVN
// ---------------------------------------------------------------------------

/// `MOVN` -- move inverted wide immediate.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a `Mov` variant.
pub fn emit_movn(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Mov(v) = op else {
        panic!("emit_movn: expected Mov opcode");
    };
    let rd = v.rd;
    let immediate = v.immediate;
    let op_type = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .operand_type();

    let imm_op = ctx.ctx.const_typed(op_type, !immediate);

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, imm_op);
}

// ---------------------------------------------------------------------------
// MOVZ
// ---------------------------------------------------------------------------

/// `MOVZ` -- move wide immediate (zero other bits).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a `Mov` variant.
pub fn emit_movz(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Mov(v) = op else {
        panic!("emit_movz: expected Mov opcode");
    };
    let rd = v.rd;
    let immediate = v.immediate;
    let op_type = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .operand_type();

    let imm_op = ctx.ctx.const_typed(op_type, immediate);

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, imm_op);
}
