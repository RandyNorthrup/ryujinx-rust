// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Integer logical instruction emitters (LOP, LOP3 and encoding variants).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::similar_names
)]

use crate::decoders::inst_decoders::{
    InstLop3C, InstLop3I, InstLop3R, InstLop32i, InstLopC, InstLopI, InstLopR,
};
use crate::decoders::operand_enums::{LogicOp, PredicateOp};
use crate::ir::{Operand, RegisterType};
use crate::translation::emitter_context::{self, EmitterContext, IR_FALSE, IR_TRUE};
use crate::translation::register_consts;

use super::inst_emit_alu_helper::set_zn_flags;
use super::inst_emit_helper::{get_dest, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_sint};
use super::lop3_expression;

const PT: u32 = register_consts::PREDICATE_TRUE_INDEX;

// =======================================================================
// LOP
// =======================================================================

pub fn lop_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLopR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_lop(
        context,
        op.lop(),
        op.predicate_op(),
        src_a,
        src_b,
        op.dest() as i32,
        op.dest_pred(),
        op.neg_a(),
        op.neg_b(),
        op.x(),
        op.write_cc(),
    );
}

pub fn lop_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLopI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_lop(
        context,
        op.logic_op(),
        op.predicate_op(),
        src_a,
        src_b,
        op.dest() as i32,
        op.dest_pred(),
        op.neg_a(),
        op.neg_b(),
        op.x(),
        op.write_cc(),
    );
}

pub fn lop_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLopC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_lop(
        context,
        op.logic_op(),
        op.predicate_op(),
        src_a,
        src_b,
        op.dest() as i32,
        op.dest_pred(),
        op.neg_a(),
        op.neg_b(),
        op.x(),
        op.write_cc(),
    );
}

pub fn lop_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLop32i>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, op.imm32() as i32, false);
    emit_lop(
        context,
        op.logic_op(),
        PredicateOp::F,
        src_a,
        src_b,
        op.dest() as i32,
        PT,
        op.neg_a(),
        op.neg_b(),
        op.x(),
        op.write_cc(),
    );
}

// =======================================================================
// LOP3
// =======================================================================

pub fn lop3_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLop3R>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_lop3(
        context,
        op.imm() as i32,
        op.predicate_op(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.dest_pred(),
        op.x(),
        op.write_cc(),
    );
}

pub fn lop3_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLop3I>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_lop3(
        context,
        op.imm() as i32,
        PredicateOp::F,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        PT,
        false,
        op.write_cc(),
    );
}

pub fn lop3_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLop3C>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_lop3(
        context,
        op.imm() as i32,
        PredicateOp::F,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        PT,
        false,
        op.write_cc(),
    );
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_lop(
    context: &mut EmitterContext,
    logic_op: LogicOp,
    pred_op: PredicateOp,
    src_a: Operand,
    src_b: Operand,
    rd: i32,
    dest_pred: u32,
    invert_a: bool,
    invert_b: bool,
    extended: bool,
    write_cc: bool,
) {
    let src_a = context.bitwise_not_cond(src_a, invert_a);
    let src_b = context.bitwise_not_cond(src_b, invert_b);

    let res = match logic_op {
        LogicOp::And => context.bitwise_and(src_a, src_b),
        LogicOp::Or => context.bitwise_or(src_a, src_b),
        LogicOp::Xor => context.bitwise_exclusive_or(src_a, src_b),
        LogicOp::PassB => src_b,
    };

    emit_lop_pred_write(context, res, pred_op, dest_pred);

    context.copy_to(get_dest(rd), res);

    set_zn_flags(context, res, write_cc, extended);
}

fn emit_lop3(
    context: &mut EmitterContext,
    truth_table: i32,
    pred_op: PredicateOp,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    rd: i32,
    dest_pred: u32,
    extended: bool,
    write_cc: bool,
) {
    let res = lop3_expression::get_from_truth_table(context, src_a, src_b, src_c, truth_table)
        .unwrap_or_else(|| emitter_context::const_val(0));

    emit_lop_pred_write(context, res, pred_op, dest_pred);

    context.copy_to(get_dest(rd), res);

    set_zn_flags(context, res, write_cc, extended);
}

fn emit_lop_pred_write(
    context: &mut EmitterContext,
    result: Operand,
    pred_op: PredicateOp,
    pred: u32,
) {
    if pred != register_consts::PREDICATE_TRUE_INDEX {
        let p_res = match pred_op {
            PredicateOp::F => emitter_context::const_val(IR_FALSE),
            PredicateOp::T => emitter_context::const_val(IR_TRUE),
            PredicateOp::Z => context.i_compare_equal(result, emitter_context::const_val(0)),
            PredicateOp::Nz => context.i_compare_not_equal(result, emitter_context::const_val(0)),
        };

        let pred_reg = emitter_context::register(pred as i32, RegisterType::Predicate);
        context.copy_to(pred_reg, p_res);
    }
}
