// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 division instruction emitters (SDIV, UDIV).
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (Div portion).

use crate::decoders::OpCode;
use crate::translation::ArmEmitterContext;

use super::inst_emit_alu::set_alu_d_or_zr;
use super::inst_emit_alu_helper::emit_division;
use super::inst_emit_helper::get_int_or_zr;

// ---------------------------------------------------------------------------
// SDIV / UDIV
// ---------------------------------------------------------------------------

/// `SDIV` -- signed divide.
pub fn emit_sdiv(ctx: &mut ArmEmitterContext) {
    emit_div_inner(ctx, false);
}

/// `UDIV` -- unsigned divide.
pub fn emit_udiv(ctx: &mut ArmEmitterContext) {
    emit_div_inner(ctx, true);
}

fn emit_div_inner(ctx: &mut ArmEmitterContext, unsigned: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::AluBinary(v) = op else {
        panic!("emit_div: expected AluBinary opcode");
    };
    let rn = v.alu.rn;
    let rm = v.rm;

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    #[allow(clippy::cast_possible_wrap)]
    let m = get_int_or_zr(ctx, rm as i32);

    emit_division(ctx, n, m, unsigned, set_alu_d_or_zr);
}
