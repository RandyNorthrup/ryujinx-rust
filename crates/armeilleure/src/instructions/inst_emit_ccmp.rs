// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 conditional compare instruction emitters (CCMN, CCMP).
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (Ccmp portion).

use crate::decoders::Condition;
use crate::state::PState;
use crate::translation::{ArmEmitterContext, CompareGuard};

use super::inst_emit_alu_helper::{
    emit_adds_c_check, emit_adds_v_check, emit_nz_flags_check, emit_subs_c_check,
    emit_subs_v_check, get_alu_m, get_alu_n,
};
use super::inst_emit_flow_helper::get_cond_true;
use super::inst_emit_helper::{get_flag, set_flag};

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

/// Emitted without branches: the comparison is free of side effects, so it is always
/// made, and each flag picks its result or the immediate. What only the flags need can
/// then be left out on the paths that do not read them, which are most, because a
/// condition following in the same block is evaluated from the comparison itself.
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

    let guard = match cond {
        Condition::Al | Condition::Nv => None,
        _ => {
            // Copied, as they may be the very flag registers written below.
            let made = get_cond_true(ctx, cond);
            let made = ctx.ctx.copy(made);
            let skipped = get_cond_true(ctx, cond.inverse());
            let skipped = ctx.ctx.copy(skipped);
            Some(CompareGuard {
                made,
                skipped,
                nzcv,
            })
        }
    };

    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    if let Some(guard) = guard {
        ctx.mark_conditional_comparison(n, m, guard);
    } else {
        ctx.mark_comparison(n, m);
    }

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

    if let Some(guard) = guard {
        for (state_flag, is_set) in [
            (PState::VFlag, Condition::Vs),
            (PState::CFlag, Condition::GeUn),
            (PState::ZFlag, Condition::Eq),
            (PState::NFlag, Condition::Mi),
        ] {
            let compared = get_flag(ctx, state_flag);
            let flag = ctx.guarded_comparison_result(guard, is_set, compared);
            set_flag(ctx, state_flag, flag);
        }
    }
}
