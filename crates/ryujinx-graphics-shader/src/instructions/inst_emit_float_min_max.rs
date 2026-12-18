// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Floating-point min/max instruction emitters (FMNMX, DMNMX and encoding variants).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools
)]

use crate::decoders::inst_decoders::{
    InstDmnmxC, InstDmnmxI, InstDmnmxR, InstFmnmxC, InstFmnmxI, InstFmnmxR,
};
use crate::ir::{Instruction, Operand};
use crate::translation::emitter_context::EmitterContext;

use super::inst_emit_alu_helper::set_fp_zn_flags;
use super::inst_emit_helper::{
    get_predicate, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_float, set_dest,
};

// =======================================================================
// DMNMX (FP64 min/max)
// =======================================================================

pub fn dmnmx_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDmnmxR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_reg(context, op.src_b() as i32, true);
    emit_fmnmx(
        context,
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        false,
        true,
    );
}

pub fn dmnmx_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDmnmxI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), true);
    emit_fmnmx(
        context,
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        false,
        true,
    );
}

pub fn dmnmx_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDmnmxC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        true,
    );
    emit_fmnmx(
        context,
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        false,
        true,
    );
}

// =======================================================================
// FMNMX (FP32 min/max)
// =======================================================================

pub fn fmnmx_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFmnmxR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_fmnmx(
        context,
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.write_cc(),
        false,
    );
}

pub fn fmnmx_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFmnmxI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), false);
    emit_fmnmx(
        context,
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.write_cc(),
        false,
    );
}

pub fn fmnmx_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFmnmxC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_fmnmx(
        context,
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.write_cc(),
        false,
    );
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_fmnmx(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    src_pred: i32,
    src_pred_inv: bool,
    rd: i32,
    absolute_a: bool,
    absolute_b: bool,
    negate_a: bool,
    negate_b: bool,
    write_cc: bool,
    is_fp64: bool,
) {
    let fp_type = if is_fp64 {
        Instruction::FP64
    } else {
        Instruction::FP32
    };
    let src_a = context.fp_abs_neg(src_a, absolute_a, negate_a, fp_type);
    let src_b = context.fp_abs_neg(src_b, absolute_b, negate_b, fp_type);

    let pred = get_predicate(context, src_pred, src_pred_inv);
    let mn = context.fp_minimum(src_a, src_b, fp_type);
    let mx = context.fp_maximum(src_a, src_b, fp_type);

    let res = context.conditional_select(pred, mn, mx);
    set_dest(context, res, rd, is_fp64);
    set_fp_zn_flags(context, res, write_cc, fp_type);
}
