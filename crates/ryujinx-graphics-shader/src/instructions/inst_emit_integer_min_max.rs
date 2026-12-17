// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Integer min/max instruction emitters (IMNMX and encoding variants).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::similar_names
)]

use crate::decoders::inst_decoders::{InstImnmxC, InstImnmxI, InstImnmxR};
use crate::ir::Operand;
use crate::translation::emitter_context::EmitterContext;

use super::inst_emit_alu_helper::set_zn_flags;
use super::inst_emit_helper::{
    get_dest, get_predicate, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_sint,
};

// =======================================================================
// IMNMX
// =======================================================================

pub fn imnmx_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImnmxR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());
    emit_imnmx(
        context,
        src_a,
        src_b,
        src_pred,
        op.dest() as i32,
        op.signed(),
        op.write_cc(),
    );
}

pub fn imnmx_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImnmxI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    let src_pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());
    emit_imnmx(
        context,
        src_a,
        src_b,
        src_pred,
        op.dest() as i32,
        op.signed(),
        op.write_cc(),
    );
}

pub fn imnmx_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImnmxC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());
    emit_imnmx(
        context,
        src_a,
        src_b,
        src_pred,
        op.dest() as i32,
        op.signed(),
        op.write_cc(),
    );
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_imnmx(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    src_pred: Operand,
    rd: i32,
    is_signed: bool,
    write_cc: bool,
) {
    let res_min = if is_signed {
        context.i_minimum_s32(src_a, src_b)
    } else {
        context.i_minimum_u32(src_a, src_b)
    };

    let res_max = if is_signed {
        context.i_maximum_s32(src_a, src_b)
    } else {
        context.i_maximum_u32(src_a, src_b)
    };

    let res = context.conditional_select(src_pred, res_min, res_max);
    context.copy_to(get_dest(rd), res);

    set_zn_flags(context, res, write_cc, false);

    // NOTE: [upstream] X flags.
}
