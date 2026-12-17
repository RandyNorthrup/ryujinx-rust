// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 conditional compare instruction emitters (CCMN, CCMP).
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (Ccmp portion).

use crate::intermediate_repr::BasicBlockFrequency;
use crate::state::PState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_alu_helper::{
    emit_adds_c_check, emit_adds_v_check, emit_nz_flags_check, emit_subs_c_check,
    emit_subs_v_check, get_alu_m, get_alu_n,
};
use super::inst_emit_flow_helper::emit_cond_branch;
use super::inst_emit_helper::set_flag;

// ---------------------------------------------------------------------------
// CCMN / CCMP
// ---------------------------------------------------------------------------

/// `CCMN` -- conditional compare negative (add).
pub fn emit_ccmn(ctx: &mut ArmEmitterContext) {
    emit_ccmp_inner(ctx, true);
}

/// `CCMP` -- conditional compare (subtract).
pub fn emit_ccmp(ctx: &mut ArmEmitterContext) {
    emit_ccmp_inner(ctx, false);
}

fn emit_ccmp_inner(ctx: &mut ArmEmitterContext, is_negated: bool) {
    let (nzcv, cond) = {
        let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
        match op {
            crate::decoders::OpCode::CcmpImm(v) => (v.ccmp.nzcv, v.ccmp.cond),
            crate::decoders::OpCode::CcmpReg(v) => (v.ccmp.nzcv, v.ccmp.cond),
            crate::decoders::OpCode::Ccmp(v) => (v.nzcv, v.cond),
            _ => panic!("emit_ccmp: expected Ccmp/CcmpImm/CcmpReg opcode"),
        }
    };

    let lbl_true = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    emit_cond_branch(ctx, lbl_true, cond);

    // False path: set NZCV flags from immediate.
    #[allow(clippy::cast_possible_wrap)]
    let v_flag = ctx.ctx.const_i32((nzcv & 1) as i32);
    #[allow(clippy::cast_possible_wrap)]
    let c_flag = ctx.ctx.const_i32(((nzcv >> 1) & 1) as i32);
    #[allow(clippy::cast_possible_wrap)]
    let z_flag = ctx.ctx.const_i32(((nzcv >> 2) & 1) as i32);
    #[allow(clippy::cast_possible_wrap)]
    let n_flag = ctx.ctx.const_i32(((nzcv >> 3) & 1) as i32);
    set_flag(ctx, PState::VFlag, v_flag);
    set_flag(ctx, PState::CFlag, c_flag);
    set_flag(ctx, PState::ZFlag, z_flag);
    set_flag(ctx, PState::NFlag, n_flag);

    ctx.ctx.branch(lbl_end);

    // True path: compute comparison flags.
    ctx.ctx.mark_label(lbl_true, BasicBlockFrequency::Default);

    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    if is_negated {
        let d = ctx.ctx.add(n, m);
        emit_nz_flags_check(ctx, d);
        emit_adds_c_check(ctx, n, d);
        emit_adds_v_check(ctx, n, m, d);
    } else {
        let d = ctx.ctx.subtract(n, m);
        emit_nz_flags_check(ctx, d);
        emit_subs_c_check(ctx, n, m);
        emit_subs_v_check(ctx, n, m, d);
    }

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}
