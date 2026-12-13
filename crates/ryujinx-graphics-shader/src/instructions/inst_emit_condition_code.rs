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

/// Evaluate a hardware condition code into an IR boolean operand.
pub fn get_condition(context: &mut EmitterContext, cond: Ccc) -> Operand {
    let zf = get_zf();
    let nf = get_nf();
    let cf = get_cf();
    let vf = get_vf();

    match cond {
        // Always false
        Ccc::F | Ccc::Off => emitter_context::const_val(emitter_context::IR_FALSE),

        // Always true
        Ccc::T
        | Ccc::CsmTa
        | Ccc::CsmTr
        | Ccc::CsmMx
        | Ccc::FcsmTa
        | Ccc::FcsmTr
        | Ccc::FcsmMx
        | Ccc::Rle
        | Ccc::Rgt => emitter_context::const_val(emitter_context::IR_TRUE),

        // ZF == 1  (== / equal)
        Ccc::Eq | Ccc::Equ => zf,

        // ZF == 0  (!= / not equal)
        Ccc::Ne | Ccc::Neu => context.bitwise_not(zf),

        // ------ signed integer comparisons ------
        // NF != VF  (less than)
        Ccc::Lt | Ccc::Ltu => context.bitwise_exclusive_or(nf, vf),
        // NF == VF  (greater or equal)
        Ccc::Ge | Ccc::Geu => {
            let neq = context.bitwise_exclusive_or(nf, vf);
            context.bitwise_not(neq)
        }
        // ZF == 1 || NF != VF  (less or equal)
        Ccc::Le | Ccc::Leu => {
            let lt = context.bitwise_exclusive_or(nf, vf);
            context.bitwise_or(zf, lt)
        }
        // ZF == 0 && NF == VF  (greater than)
        Ccc::Gt | Ccc::Gtu => {
            let lt = context.bitwise_exclusive_or(nf, vf);
            let ge = context.bitwise_not(lt);
            let nz = context.bitwise_not(zf);
            context.bitwise_and(ge, nz)
        }

        // NaN
        Ccc::Nan => nf,

        // Ordered (NUM)
        Ccc::Num => context.bitwise_not(nf),

        // ------ unsigned integer comparisons (carry-based) ------
        // CF == 0  (unsigned lower / borrow)
        Ccc::Lo => context.bitwise_not(cf),

        // CF == 0 || ZF == 1  (unsigned lower or same)
        Ccc::Ls => {
            let not_cf = context.bitwise_not(cf);
            context.bitwise_or(not_cf, zf)
        }
        // CF == 1  (unsigned higher or same / carry set)
        Ccc::Hi | Ccc::Hs => cf,

        // ------ signed overflow ------
        Ccc::Sff => context.bitwise_not(vf),
        Ccc::Sft | Ccc::Oft => vf,
    }
}
