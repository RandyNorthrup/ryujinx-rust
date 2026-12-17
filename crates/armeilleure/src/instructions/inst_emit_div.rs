// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 division instruction emitters (SDIV, UDIV).
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (Div portion).

use crate::decoders::{OpCode, RegisterSize};
use crate::intermediate_repr::BasicBlockFrequency;
use crate::translation::ArmEmitterContext;

use super::inst_emit_alu::set_alu_d_or_zr;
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
    let register_size = v.alu.base.register_size;
    let op_type = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .operand_type();

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    #[allow(clippy::cast_possible_wrap)]
    let m = get_int_or_zr(ctx, rm as i32);

    // If Rm == 0, Rd = 0 (division by zero).
    let zero = ctx.ctx.const_typed(op_type, 0);
    let divisor_is_zero = ctx.ctx.i_compare_equal(m, zero);

    let lbl_bad_div = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    ctx.ctx
        .branch_if_true(lbl_bad_div, divisor_is_zero, BasicBlockFrequency::Default);

    if !unsigned {
        // If Rn == INT_MIN && Rm == -1, Rd = INT_MIN (overflow).
        let is_32bits = register_size == RegisterSize::Int32;

        let int_min = if is_32bits {
            ctx.ctx.const_i32(i32::MIN)
        } else {
            ctx.ctx.const_i64(i64::MIN)
        };
        let minus1 = if is_32bits {
            ctx.ctx.const_i32(-1)
        } else {
            ctx.ctx.const_i64(-1)
        };

        let n_is_int_min = ctx.ctx.i_compare_equal(n, int_min);
        let m_is_minus1 = ctx.ctx.i_compare_equal(m, minus1);

        let lbl_good_div = ctx.ctx.label();

        let overflow = ctx.ctx.bitwise_and(n_is_int_min, m_is_minus1);
        ctx.ctx
            .branch_if_false(lbl_good_div, overflow, BasicBlockFrequency::Default);

        set_alu_d_or_zr(ctx, int_min);

        ctx.ctx.branch(lbl_end);

        ctx.ctx
            .mark_label(lbl_good_div, BasicBlockFrequency::Default);
    }

    let d = if unsigned {
        ctx.ctx.divide_ui(n, m)
    } else {
        ctx.ctx.divide(n, m)
    };

    set_alu_d_or_zr(ctx, d);

    ctx.ctx.branch(lbl_end);

    ctx.ctx
        .mark_label(lbl_bad_div, BasicBlockFrequency::Default);

    let zero_result = ctx.ctx.const_typed(op_type, 0);
    set_alu_d_or_zr(ctx, zero_result);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}
