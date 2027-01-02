// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 conditional select instruction emitters (CSEL, CSINC, CSINV, CSNEG).
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (Csel portion).

use crate::decoders::{Condition, OpCode};
use crate::intermediate_repr::OperandType;
use crate::state::RegisterConsts;
use crate::translation::ArmEmitterContext;

use super::inst_emit_flow_helper::get_cond_true;
use super::inst_emit_helper::{get_int_or_zr, set_int_or_zr};

// ---------------------------------------------------------------------------
// CSEL / CSINC / CSINV / CSNEG
// ---------------------------------------------------------------------------

/// Operation applied to `Rm` before conditional select.
enum CselOperation {
    None,
    Increment,
    Invert,
    Negate,
}

/// `CSEL` -- conditional select (no transform).
pub fn emit_csel(ctx: &mut ArmEmitterContext) {
    emit_csel_inner(ctx, &CselOperation::None);
}

/// `CSINC` -- conditional select, incrementing false-path value.
pub fn emit_csinc(ctx: &mut ArmEmitterContext) {
    emit_csel_inner(ctx, &CselOperation::Increment);
}

/// `CSINV` -- conditional select, inverting false-path value.
pub fn emit_csinv(ctx: &mut ArmEmitterContext) {
    emit_csel_inner(ctx, &CselOperation::Invert);
}

/// `CSNEG` -- conditional select, negating false-path value.
pub fn emit_csneg(ctx: &mut ArmEmitterContext) {
    emit_csel_inner(ctx, &CselOperation::Negate);
}

fn emit_csel_inner(ctx: &mut ArmEmitterContext, csel_op: &CselOperation) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Csel(v) = op else {
        panic!("emit_csel: expected Csel opcode");
    };
    let rd = v.rd;
    let rn = v.rn;
    let rm = v.rm;
    let cond = v.cond;
    let op_type = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .operand_type();

    // `CSET` / `CSETM`: both sources are the zero register, so the result is the
    // inverted condition itself. AL and NV both mean "always", so inverting them
    // does not negate them; they take the general path.
    let zr = RegisterConsts::ZERO_INDEX as u32;
    if rn == zr && rm == zr && !matches!(cond, Condition::Al | Condition::Nv) {
        let is_mask = matches!(csel_op, CselOperation::Invert);
        if is_mask || matches!(csel_op, CselOperation::Increment) {
            let mut d = get_cond_true(ctx, cond.inverse());
            if op_type == OperandType::I64 {
                d = ctx.ctx.zero_extend32(OperandType::I64, d);
            }
            if is_mask {
                d = ctx.ctx.negate(d);
            }
            #[allow(clippy::cast_possible_wrap)]
            set_int_or_zr(ctx, rd as i32, d);
            return;
        }
    }

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    #[allow(clippy::cast_possible_wrap)]
    let mut m = get_int_or_zr(ctx, rm as i32);

    match *csel_op {
        CselOperation::None => {}
        CselOperation::Increment => {
            let one = ctx.ctx.const_typed(op_type, 1);
            m = ctx.ctx.add(m, one);
        }
        CselOperation::Invert => {
            m = ctx.ctx.bitwise_not(m);
        }
        CselOperation::Negate => {
            m = ctx.ctx.negate(m);
        }
    }

    let cond_true = get_cond_true(ctx, cond);
    let d = ctx.ctx.conditional_select(cond_true, n, m);

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, d);
}
