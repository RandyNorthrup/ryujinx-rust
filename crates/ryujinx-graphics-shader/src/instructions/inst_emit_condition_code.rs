// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Condition-code instruction emitters (CSET, CSETP).

#![allow(dead_code, unsafe_code, missing_docs, clippy::cast_possible_wrap)]

use crate::decoders::inst_decoders::{InstCset, InstCsetp};
use crate::decoders::operand_enums::Ccc;
use crate::ir::{Operand, RegisterType};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::{get_pred_logical_op, set_zn_flags};
use super::inst_emit_helper::{get_cf, get_dest, get_nf, get_predicate, get_vf, get_zf};

// =======================================================================
// CSET (condition-code set)
// =======================================================================

pub fn cset(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstCset>() };

    let mut res = get_condition(context, op.ccc());
    let pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());
    res = get_pred_logical_op(context, op.bop(), res, pred);

    let dest = get_dest(op.dest() as i32);

    if op.b_val() {
        res = context.conditional_select(
            res,
            emitter_context::const_f(1.0),
            emitter_context::const_val(0),
        );
    }

    context.copy_to(dest, res);
    set_zn_flags(context, res, op.write_cc(), false);
}

// =======================================================================
// CSETP (condition-code set predicate)
// =======================================================================

pub fn csetp(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstCsetp>() };

    let mut p0_res = get_condition(context, op.ccc());
    let mut p1_res = context.bitwise_not(p0_res);
    let pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());

    p0_res = get_pred_logical_op(context, op.bop(), p0_res, pred);
    p1_res = get_pred_logical_op(context, op.bop(), p1_res, pred);

    context.copy_to(
        emitter_context::register(op.dest_pred() as i32, RegisterType::Predicate),
        p0_res,
    );
    context.copy_to(
        emitter_context::register(op.dest_pred_inv() as i32, RegisterType::Predicate),
        p1_res,
    );
}

// =======================================================================
// Private helpers
// =======================================================================

/// Evaluate a hardware condition code into an IR boolean operand, defaulting
/// to `IR_TRUE` for unsupported CSM/FCSM codes.
pub fn get_condition(context: &mut EmitterContext, cond: Ccc) -> Operand {
    get_condition_with_default(context, cond, emitter_context::IR_TRUE)
}

/// Evaluate a hardware condition code into an IR boolean operand, returning
/// `default_cond` for unsupported Maxwell CSM/FCSM condition codes (mirrors
/// upstream `InstEmitConditionCode.GetCondition`).
pub fn get_condition_with_default(
    context: &mut EmitterContext,
    cond: Ccc,
    default_cond: i32,
) -> Operand {
    let zf = get_zf();
    let nf = get_nf();
    let cf = get_cf();
    let vf = get_vf();

    match cond {
        Ccc::F => emitter_context::const_val(emitter_context::IR_FALSE),
        Ccc::Lt => {
            let not_zf = context.bitwise_not(zf);
            let nf_and_not_zf = context.bitwise_and(nf, not_zf);
            context.bitwise_exclusive_or(nf_and_not_zf, vf)
        }
        Ccc::Eq => {
            let not_nf = context.bitwise_not(nf);
            context.bitwise_and(not_nf, zf)
        }
        Ccc::Le => {
            let zf_or_vf = context.bitwise_or(zf, vf);
            context.bitwise_exclusive_or(nf, zf_or_vf)
        }
        Ccc::Gt => {
            let nf_xor_vf = context.bitwise_exclusive_or(nf, vf);
            let or_zf = context.bitwise_or(nf_xor_vf, zf);
            context.bitwise_not(or_zf)
        }
        Ccc::Ne => context.bitwise_not(zf),
        Ccc::Ge => {
            let nf_xor_vf = context.bitwise_exclusive_or(nf, vf);
            context.bitwise_not(nf_xor_vf)
        }
        Ccc::Num => {
            let nf_and_zf = context.bitwise_and(nf, zf);
            context.bitwise_not(nf_and_zf)
        }
        Ccc::Nan => context.bitwise_and(nf, zf),
        Ccc::Ltu => context.bitwise_exclusive_or(nf, vf),
        Ccc::Equ => zf,
        Ccc::Leu => {
            let nf_xor_vf = context.bitwise_exclusive_or(nf, vf);
            context.bitwise_or(nf_xor_vf, zf)
        }
        Ccc::Gtu => {
            let not_nf = context.bitwise_not(nf);
            let vf_or_zf = context.bitwise_or(vf, zf);
            context.bitwise_exclusive_or(not_nf, vf_or_zf)
        }
        Ccc::Neu => {
            let not_zf = context.bitwise_not(zf);
            context.bitwise_or(nf, not_zf)
        }
        Ccc::Geu => {
            let not_nf = context.bitwise_not(nf);
            let not_nf_or_zf = context.bitwise_or(not_nf, zf);
            context.bitwise_exclusive_or(not_nf_or_zf, vf)
        }
        Ccc::T => emitter_context::const_val(emitter_context::IR_TRUE),
        Ccc::Off => context.bitwise_not(vf),
        Ccc::Lo => context.bitwise_not(cf),
        Ccc::Sff => context.bitwise_not(nf),
        Ccc::Ls => {
            let not_cf = context.bitwise_not(cf);
            context.bitwise_or(zf, not_cf)
        }
        Ccc::Hi => {
            let not_zf = context.bitwise_not(zf);
            context.bitwise_and(cf, not_zf)
        }
        Ccc::Sft => nf,
        Ccc::Hs => cf,
        Ccc::Oft => vf,
        Ccc::Rle => context.bitwise_or(nf, zf),
        Ccc::Rgt => {
            let nf_or_zf = context.bitwise_or(nf, zf);
            context.bitwise_not(nf_or_zf)
        }
        Ccc::CsmTa | Ccc::CsmTr | Ccc::CsmMx | Ccc::FcsmTa | Ccc::FcsmTr | Ccc::FcsmMx => {
            emitter_context::const_val(default_cond)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csm_codes_respect_default_cond_for_exit() {
        let mut ctx = EmitterContext::new();
        for csm in [
            Ccc::CsmTa,
            Ccc::CsmTr,
            Ccc::CsmMx,
            Ccc::FcsmTa,
            Ccc::FcsmTr,
            Ccc::FcsmMx,
        ] {
            assert_eq!(
                get_condition_with_default(&mut ctx, csm, emitter_context::IR_FALSE),
                emitter_context::const_val(emitter_context::IR_FALSE),
                "EXIT with {csm:?} must evaluate to IR_FALSE instead of unconditional return"
            );
            assert_eq!(
                get_condition(&mut ctx, csm),
                emitter_context::const_val(emitter_context::IR_TRUE),
                "default get_condition with {csm:?} must remain IR_TRUE"
            );
        }
    }
}
