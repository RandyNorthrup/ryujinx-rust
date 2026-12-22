// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Predicate instruction emitters (PSET, PSETP, P2R and encoding variants).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::too_many_arguments
)]

use crate::decoders::inst_decoders::{InstP2rC, InstP2rI, InstP2rR, InstPset, InstPsetp};
use crate::decoders::operand_enums::ByteSel;
use crate::ir::{Operand, RegisterType};
use crate::translation::emitter_context::{self, EmitterContext};
use crate::translation::register_consts;

use super::inst_emit_alu_helper::{get_pred_logical_op, set_zn_flags};
use super::inst_emit_helper::{get_dest, get_predicate, get_src_cbuf, get_src_imm, get_src_reg};

// =======================================================================
// PSET (predicate set -> GPR)
// =======================================================================

pub fn pset(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstPset>() };

    let p1 = get_predicate(context, op.src1_pred() as i32, op.src1_pred_inv());
    let p2 = get_predicate(context, op.src2_pred() as i32, op.src2_pred_inv());

    let mut res = get_pred_logical_op(context, op.bool_op_ab(), p1, p2);
    let pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());
    res = get_pred_logical_op(context, op.bool_op_c(), res, pred);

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
// PSETP (predicate set -> predicate)
// =======================================================================

pub fn psetp(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstPsetp>() };

    let p1 = get_predicate(context, op.src1_pred() as i32, op.src1_pred_inv());
    let p2 = get_predicate(context, op.src2_pred() as i32, op.src2_pred_inv());

    let mut p0_res = get_pred_logical_op(context, op.bool_op_ab(), p1, p2);
    let mut p1_res = context.bitwise_not(p0_res);
    let pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());

    p0_res = get_pred_logical_op(context, op.bool_op_c(), p0_res, pred);
    p1_res = get_pred_logical_op(context, op.bool_op_c(), p1_res, pred);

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
// P2R (predicate-to-register)
// =======================================================================

pub fn p2r_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstP2rR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let mask = get_src_reg(context, op.src_b() as i32, false);
    emit_p2r(
        context,
        src_a,
        op.dest() as i32,
        mask,
        op.byte_sel(),
        op.ccpr(),
    );
}

pub fn p2r_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstP2rI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let mask = get_src_imm(context, op.imm20() as i32, false);
    emit_p2r(
        context,
        src_a,
        op.dest() as i32,
        mask,
        op.byte_sel(),
        op.ccpr(),
    );
}

pub fn p2r_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstP2rC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let mask = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_p2r(
        context,
        src_a,
        op.dest() as i32,
        mask,
        op.byte_sel(),
        op.ccpr(),
    );
}

// =======================================================================
// Private helpers
// =======================================================================

pub(crate) fn emit_p2r(
    context: &mut EmitterContext,
    src_a: Operand,
    rd: i32,
    mask: Operand,
    byte_sel: ByteSel,
    ccpr: bool,
) {
    let shift = (byte_sel as u32) * 8;
    let count = if ccpr {
        register_consts::FLAGS_COUNT
    } else {
        register_consts::PREDS_COUNT
    };
    let mask = context.bitwise_and(mask, emitter_context::const_val(0xff));

    let mut insert = emitter_context::const_val(0);

    for i in 0..count {
        let condition = if ccpr {
            emitter_context::register(i as i32, RegisterType::Flag)
        } else {
            emitter_context::register(i as i32, RegisterType::Predicate)
        };

        let bit = context.conditional_select(
            condition,
            emitter_context::const_val(1 << (i + shift)),
            emitter_context::const_val(0),
        );
        insert = context.bitwise_or(insert, bit);
    }

    let mask_shifted = context.shift_left(mask, emitter_context::const_val(shift as i32));
    let inv_mask = context.bitwise_not(mask_shifted);
    let masked = context.bitwise_and(src_a, inv_mask);
    let inserted = context.bitwise_and(insert, mask_shifted);
    let res = context.bitwise_or(masked, inserted);

    context.copy_to(get_dest(rd), res);
}
