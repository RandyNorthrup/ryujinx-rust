// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Integer comparison instruction emitters (ICMP, ISET, ISETP and encoding variants).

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
    InstIcmpC, InstIcmpI, InstIcmpR, InstIcmpRc, InstIsetC, InstIsetI, InstIsetR, InstIsetpC,
    InstIsetpI, InstIsetpR,
};
use crate::decoders::operand_enums::{BoolOp, IComp};
use crate::ir::{Instruction, Operand, RegisterType};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::{get_pred_logical_op, set_fp_zn_flags, set_zn_flags};
use super::inst_emit_helper::{
    get_cf, get_dest, get_predicate, get_src_cbuf, get_src_imm, get_src_reg, get_zf, imm20_to_sint,
};

// =======================================================================
// ICMP (integer conditional move on comparison)
// =======================================================================

pub fn icmp_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIcmpR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_icmp(
        context,
        op.i_comp(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.signed(),
    );
}

pub fn icmp_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIcmpI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_icmp(
        context,
        op.i_comp(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.signed(),
    );
}

pub fn icmp_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIcmpC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_icmp(
        context,
        op.i_comp(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.signed(),
    );
}

pub fn icmp_rc(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIcmpRc>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_c() as i32, false);
    let src_c = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_icmp(
        context,
        op.i_comp(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.signed(),
    );
}

// =======================================================================
// ISET (integer set -> GPR)
// =======================================================================

pub fn iset_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIsetR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_iset(
        context,
        op.i_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.b_val(),
        op.signed(),
        op.x(),
        op.write_cc(),
    );
}

pub fn iset_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIsetI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_iset(
        context,
        op.i_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.b_val(),
        op.signed(),
        op.x(),
        op.write_cc(),
    );
}

pub fn iset_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIsetC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_iset(
        context,
        op.i_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.b_val(),
        op.signed(),
        op.x(),
        op.write_cc(),
    );
}

// =======================================================================
// ISETP (integer set predicate)
// =======================================================================

pub fn isetp_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIsetpR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_isetp(
        context,
        op.i_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.signed(),
        op.x(),
    );
}

pub fn isetp_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIsetpI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_isetp(
        context,
        op.i_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.signed(),
        op.x(),
    );
}

pub fn isetp_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIsetpC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_isetp(
        context,
        op.i_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.signed(),
        op.x(),
    );
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_icmp(
    context: &mut EmitterContext,
    cmp_op: IComp,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    rd: i32,
    is_signed: bool,
) {
    let cmp_res = get_int_comparison(
        context,
        cmp_op,
        src_c,
        emitter_context::const_val(0),
        is_signed,
    );
    let res = context.conditional_select(cmp_res, src_a, src_b);
    context.copy_to(get_dest(rd), res);
}

fn emit_iset(
    context: &mut EmitterContext,
    cmp_op: IComp,
    logic_op: BoolOp,
    src_a: Operand,
    src_b: Operand,
    src_pred: i32,
    src_pred_inv: bool,
    rd: i32,
    bool_float: bool,
    is_signed: bool,
    extended: bool,
    write_cc: bool,
) {
    let res = get_int_comparison_ext(context, cmp_op, src_a, src_b, is_signed, extended);
    let pred = get_predicate(context, src_pred, src_pred_inv);
    let res = get_pred_logical_op(context, logic_op, res, pred);

    let dest = get_dest(rd);

    if bool_float {
        let res = context.conditional_select(
            res,
            emitter_context::const_f(1.0),
            emitter_context::const_val(0),
        );
        context.copy_to(dest, res);
        set_fp_zn_flags(context, res, write_cc, Instruction::FP32);
    } else {
        context.copy_to(dest, res);
        set_zn_flags(context, res, write_cc, extended);
    }
}

fn emit_isetp(
    context: &mut EmitterContext,
    cmp_op: IComp,
    logic_op: BoolOp,
    src_a: Operand,
    src_b: Operand,
    src_pred: i32,
    src_pred_inv: bool,
    dest_pred: i32,
    dest_pred_inv: i32,
    is_signed: bool,
    extended: bool,
) {
    let p0_res = get_int_comparison_ext(context, cmp_op, src_a, src_b, is_signed, extended);
    let p1_res = context.bitwise_not(p0_res);
    let pred = get_predicate(context, src_pred, src_pred_inv);

    let p0_res = get_pred_logical_op(context, logic_op, p0_res, pred);
    let p1_res = get_pred_logical_op(context, logic_op, p1_res, pred);

    context.copy_to(
        emitter_context::register(dest_pred, RegisterType::Predicate),
        p0_res,
    );
    context.copy_to(
        emitter_context::register(dest_pred_inv, RegisterType::Predicate),
        p1_res,
    );
}

// -----------------------------------------------------------------------
// Comparison helpers
// -----------------------------------------------------------------------

pub(super) fn get_int_comparison_ext(
    context: &mut EmitterContext,
    cond: IComp,
    src_a: Operand,
    src_b: Operand,
    is_signed: bool,
    extended: bool,
) -> Operand {
    if extended {
        get_int_comparison_extended(context, cond, src_a, src_b, is_signed)
    } else {
        get_int_comparison(context, cond, src_a, src_b, is_signed)
    }
}

fn get_int_comparison_extended(
    context: &mut EmitterContext,
    cond: IComp,
    src_a: Operand,
    src_b: Operand,
    is_signed: bool,
) -> Operand {
    if cond == IComp::T {
        return emitter_context::const_val(emitter_context::IR_TRUE);
    }
    if cond == IComp::F {
        return emitter_context::const_val(emitter_context::IR_FALSE);
    }

    // Emit subtract + add-with-borrow for side effects in the IR graph.
    let sub_res = context.i_subtract(src_a, src_b);
    let not_cf = context.bitwise_not(get_cf());
    let _ = context.i_add(sub_res, not_cf);

    match cond {
        IComp::Eq => {
            // r = xh == yh && xl == yl
            let eq = context.i_compare_equal(src_a, src_b);
            context.bitwise_and(eq, get_zf())
        }
        IComp::Lt => {
            // r = xh < yh || (xh == yh && xl < yl)
            let not_c = context.bitwise_not(get_cf());
            let eq = context.i_compare_equal(src_a, src_b);
            let prev_lt = context.bitwise_and(eq, not_c);
            if is_signed {
                let lt = context.i_compare_less(src_a, src_b);
                context.bitwise_or(lt, prev_lt)
            } else {
                let lt = context.i_compare_less_unsigned(src_a, src_b);
                context.bitwise_or(lt, prev_lt)
            }
        }
        IComp::Le => {
            // r = xh < yh || (xh == yh && xl <= yl)
            let not_cf = context.bitwise_not(get_cf());
            let z_or_not_c = context.bitwise_or(get_zf(), not_cf);
            let eq = context.i_compare_equal(src_a, src_b);
            let prev_le = context.bitwise_and(eq, z_or_not_c);
            if is_signed {
                let lt = context.i_compare_less(src_a, src_b);
                context.bitwise_or(lt, prev_le)
            } else {
                let lt = context.i_compare_less_unsigned(src_a, src_b);
                context.bitwise_or(lt, prev_le)
            }
        }
        IComp::Gt => {
            // r = xh > yh || (xh == yh && xl > yl)
            let not_z = context.bitwise_not(get_zf());
            let not_z_and_c = context.bitwise_and(not_z, get_cf());
            let eq = context.i_compare_equal(src_a, src_b);
            let prev_gt = context.bitwise_and(eq, not_z_and_c);
            if is_signed {
                let gt = context.i_compare_greater(src_a, src_b);
                context.bitwise_or(gt, prev_gt)
            } else {
                let gt = context.i_compare_greater_unsigned(src_a, src_b);
                context.bitwise_or(gt, prev_gt)
            }
        }
        IComp::Ge => {
            // r = xh > yh || (xh == yh && xl >= yl)
            let eq = context.i_compare_equal(src_a, src_b);
            let prev_ge = context.bitwise_and(eq, get_cf());
            if is_signed {
                let gt = context.i_compare_greater(src_a, src_b);
                context.bitwise_or(gt, prev_ge)
            } else {
                let gt = context.i_compare_greater_unsigned(src_a, src_b);
                context.bitwise_or(gt, prev_ge)
            }
        }
        IComp::Ne => {
            // r = xh != yh || xl != yl
            let ne = context.i_compare_not_equal(src_a, src_b);
            let not_z = context.bitwise_not(get_zf());
            context.bitwise_or(ne, not_z)
        }
        _ => unreachable!(),
    }
}

pub(crate) fn get_int_comparison(
    context: &mut EmitterContext,
    cond: IComp,
    src_a: Operand,
    src_b: Operand,
    is_signed: bool,
) -> Operand {
    if cond == IComp::T {
        return emitter_context::const_val(emitter_context::IR_TRUE);
    }
    if cond == IComp::F {
        return emitter_context::const_val(emitter_context::IR_FALSE);
    }

    let mut inst = match cond {
        IComp::Lt => Instruction::COMPARE_LESS_U32,
        IComp::Eq => Instruction::COMPARE_EQUAL,
        IComp::Le => Instruction::COMPARE_LESS_OR_EQUAL_U32,
        IComp::Gt => Instruction::COMPARE_GREATER_U32,
        IComp::Ne => Instruction::COMPARE_NOT_EQUAL,
        IComp::Ge => Instruction::COMPARE_GREATER_OR_EQUAL_U32,
        _ => unreachable!(),
    };

    if is_signed {
        inst = match cond {
            IComp::Lt => Instruction::COMPARE_LESS,
            IComp::Le => Instruction::COMPARE_LESS_OR_EQUAL,
            IComp::Gt => Instruction::COMPARE_GREATER,
            IComp::Ge => Instruction::COMPARE_GREATER_OR_EQUAL,
            _ => inst,
        };
    }

    context
        .add(inst, Some(emitter_context::local()), &[src_a, src_b])
        .unwrap()
}
