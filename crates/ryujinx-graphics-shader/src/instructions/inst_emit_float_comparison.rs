// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Floating-point comparison instruction emitters (FSET, FSETP, FCMP, DSET,
//! DSETP, HSET2, HSETP2 and all encoding variants).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::fn_params_excessive_bools
)]

use crate::decoders::inst_decoders::{
    InstDsetC, InstDsetI, InstDsetR, InstDsetpC, InstDsetpI, InstDsetpR, InstFcmpC, InstFcmpI,
    InstFcmpR, InstFcmpRc, InstFsetC, InstFsetI, InstFsetR, InstFsetpC, InstFsetpI, InstFsetpR,
    InstHset2C, InstHset2I, InstHset2R, InstHsetp2C, InstHsetp2I, InstHsetp2R,
};
use crate::decoders::operand_enums::{BoolOp, FComp, HalfSwizzle};
use crate::ir::{Instruction, Operand, RegisterType};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::{get_pred_logical_op, set_fp_zn_flags, set_zn_flags};
use super::inst_emit_helper::{
    get_dest, get_half_src_cbuf, get_half_src_imm10, get_half_src_reg, get_predicate, get_src_cbuf,
    get_src_imm, get_src_reg, imm20_to_float,
};

// =======================================================================
// DSET (FP64 set)
// =======================================================================

pub fn dset_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDsetR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_reg(context, op.src_b() as i32, true);
    emit_fset(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.b_val(),
        op.write_cc(),
        true,
    );
}

pub fn dset_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDsetI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), true);
    emit_fset(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.b_val(),
        op.write_cc(),
        true,
    );
}

pub fn dset_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDsetC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        true,
    );
    emit_fset(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.b_val(),
        op.write_cc(),
        true,
    );
}

// =======================================================================
// DSETP (FP64 set predicate)
// =======================================================================

pub fn dsetp_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDsetpR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_reg(context, op.src_b() as i32, true);
    emit_fsetp(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        false,
        true,
    );
}

pub fn dsetp_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDsetpI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), true);
    emit_fsetp(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        false,
        true,
    );
}

pub fn dsetp_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDsetpC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        true,
    );
    emit_fsetp(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        false,
        true,
    );
}

// =======================================================================
// FCMP (FP32 conditional move)
// =======================================================================

pub fn fcmp_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFcmpR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_fcmp(context, op.f_comp(), src_a, src_b, src_c, op.dest() as i32);
}

pub fn fcmp_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFcmpI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_fcmp(context, op.f_comp(), src_a, src_b, src_c, op.dest() as i32);
}

pub fn fcmp_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFcmpC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_fcmp(context, op.f_comp(), src_a, src_b, src_c, op.dest() as i32);
}

pub fn fcmp_rc(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFcmpRc>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_c() as i32, false);
    let src_c = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_fcmp(context, op.f_comp(), src_a, src_b, src_c, op.dest() as i32);
}

// =======================================================================
// FSET (FP32 set)
// =======================================================================

pub fn fset_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFsetR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_fset(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.b_val(),
        op.write_cc(),
        false,
    );
}

pub fn fset_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFsetC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_fset(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.b_val(),
        op.write_cc(),
        false,
    );
}

pub fn fset_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFsetI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), false);
    emit_fset(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.b_val(),
        op.write_cc(),
        false,
    );
}

// =======================================================================
// FSETP (FP32 set predicate)
// =======================================================================

pub fn fsetp_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFsetpR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_fsetp(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.write_cc(),
        false,
    );
}

pub fn fsetp_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFsetpI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), false);
    emit_fsetp(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.write_cc(),
        false,
    );
}

pub fn fsetp_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFsetpC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_fsetp(
        context,
        op.f_comp(),
        op.bop(),
        src_a,
        src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.abs_a(),
        op.abs_b(),
        op.neg_a(),
        op.neg_b(),
        op.write_cc(),
        false,
    );
}

// =======================================================================
// HSET2 (FP16x2 set)
// =======================================================================

pub fn hset2_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHset2R>() };
    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        op.neg_a(),
        op.abs_a(),
    );
    let src_b = get_half_src_reg(
        context,
        op.b_swizzle(),
        op.src_b() as i32,
        op.neg_b(),
        op.abs_b(),
    );
    emit_hset2(
        context,
        op.cmp(),
        op.bop(),
        &src_a,
        &src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.bval(),
    );
}

pub fn hset2_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHset2I>() };
    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        op.neg_a(),
        op.abs_a(),
    );
    let src_b = get_half_src_imm10(op.bimm_h0() as i32, op.bimm_h1() as i32);
    emit_hset2(
        context,
        op.cmp(),
        op.bop(),
        &src_a,
        &src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.bval(),
    );
}

pub fn hset2_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHset2C>() };
    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        op.neg_a(),
        op.abs_a(),
    );
    let src_b = get_half_src_cbuf(
        context,
        HalfSwizzle::F32,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        op.neg_b(),
        false,
    );
    emit_hset2(
        context,
        op.cmp(),
        op.bop(),
        &src_a,
        &src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest() as i32,
        op.bval(),
    );
}

// =======================================================================
// HSETP2 (FP16x2 set predicate)
// =======================================================================

pub fn hsetp2_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHsetp2R>() };
    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        op.neg_a(),
        op.abs_a(),
    );
    let src_b = get_half_src_reg(
        context,
        op.b_swizzle(),
        op.src_b() as i32,
        op.neg_b(),
        op.abs_b(),
    );
    emit_hsetp2(
        context,
        op.f_comp2(),
        op.bop(),
        &src_a,
        &src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.h_and(),
    );
}

pub fn hsetp2_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHsetp2I>() };
    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        op.neg_a(),
        op.abs_a(),
    );
    let src_b = get_half_src_imm10(op.bimm_h0() as i32, op.bimm_h1() as i32);
    emit_hsetp2(
        context,
        op.f_comp(),
        op.bop(),
        &src_a,
        &src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.h_and(),
    );
}

pub fn hsetp2_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHsetp2C>() };
    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        op.neg_a(),
        op.abs_a(),
    );
    let src_b = get_half_src_cbuf(
        context,
        HalfSwizzle::F32,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        op.neg_b(),
        op.abs_b(),
    );
    emit_hsetp2(
        context,
        op.f_comp(),
        op.bop(),
        &src_a,
        &src_b,
        op.src_pred() as i32,
        op.src_pred_inv(),
        op.dest_pred() as i32,
        op.dest_pred_inv() as i32,
        op.h_and(),
    );
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_fcmp(
    context: &mut EmitterContext,
    cmp_op: FComp,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    rd: i32,
) {
    let cmp_res = get_fp_comparison(
        context,
        cmp_op,
        src_c,
        emitter_context::const_f(0.0),
        Instruction::FP32,
    );
    let res = context.conditional_select(cmp_res, src_a, src_b);
    context.copy_to(get_dest(rd), res);
}

fn emit_fset(
    context: &mut EmitterContext,
    cmp_op: FComp,
    logic_op: BoolOp,
    src_a: Operand,
    src_b: Operand,
    src_pred: i32,
    src_pred_inv: bool,
    rd: i32,
    absolute_a: bool,
    absolute_b: bool,
    negate_a: bool,
    negate_b: bool,
    bool_float: bool,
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

    let mut res = get_fp_comparison(context, cmp_op, src_a, src_b, fp_type);
    let pred = get_predicate(context, src_pred, src_pred_inv);
    res = get_pred_logical_op(context, logic_op, res, pred);

    let dest = get_dest(rd);

    if bool_float {
        res = context.conditional_select(
            res,
            emitter_context::const_f(1.0),
            emitter_context::const_val(0),
        );
        context.copy_to(dest, res);
        set_fp_zn_flags(context, res, write_cc, Instruction::FP32);
    } else {
        context.copy_to(dest, res);
        set_zn_flags(context, res, write_cc, false);
    }
}

fn emit_fsetp(
    context: &mut EmitterContext,
    cmp_op: FComp,
    logic_op: BoolOp,
    src_a: Operand,
    src_b: Operand,
    src_pred: i32,
    src_pred_inv: bool,
    dest_pred: i32,
    dest_pred_inv: i32,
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

    let mut p0_res = get_fp_comparison(context, cmp_op, src_a, src_b, fp_type);
    let mut p1_res = context.bitwise_not(p0_res);
    let pred = get_predicate(context, src_pred, src_pred_inv);

    p0_res = get_pred_logical_op(context, logic_op, p0_res, pred);
    p1_res = get_pred_logical_op(context, logic_op, p1_res, pred);

    context.copy_to(
        emitter_context::register(dest_pred, RegisterType::Predicate),
        p0_res,
    );
    context.copy_to(
        emitter_context::register(dest_pred_inv, RegisterType::Predicate),
        p1_res,
    );

    let _ = write_cc; // NOTE: [upstream] implement CC write for FSETP
}

fn emit_hset2(
    context: &mut EmitterContext,
    cmp_op: FComp,
    logic_op: BoolOp,
    src_a: &[Operand; 2],
    src_b: &[Operand; 2],
    src_pred: i32,
    src_pred_inv: bool,
    rd: i32,
    bool_float: bool,
) {
    let mut res = [
        get_fp_comparison(context, cmp_op, src_a[0], src_b[0], Instruction::FP32),
        get_fp_comparison(context, cmp_op, src_a[1], src_b[1], Instruction::FP32),
    ];

    let pred = get_predicate(context, src_pred, src_pred_inv);
    res[0] = get_pred_logical_op(context, logic_op, res[0], pred);
    res[1] = get_pred_logical_op(context, logic_op, res[1], pred);

    if bool_float {
        res[0] = context.conditional_select(
            res[0],
            emitter_context::const_f(1.0),
            emitter_context::const_val(0),
        );
        res[1] = context.conditional_select(
            res[1],
            emitter_context::const_f(1.0),
            emitter_context::const_val(0),
        );
        let packed = context.pack_half_2x16(res[0], res[1]);
        context.copy_to(get_dest(rd), packed);
    } else {
        let low = context.bitwise_and(res[0], emitter_context::const_val(0xffff));
        let high = context.shift_left(res[1], emitter_context::const_val(16));
        let packed = context.bitwise_or(low, high);
        context.copy_to(get_dest(rd), packed);
    }
}

fn emit_hsetp2(
    context: &mut EmitterContext,
    cmp_op: FComp,
    logic_op: BoolOp,
    src_a: &[Operand; 2],
    src_b: &[Operand; 2],
    src_pred: i32,
    src_pred_inv: bool,
    dest_pred: i32,
    dest_pred_inv: i32,
    h_and: bool,
) {
    let mut p0 = get_fp_comparison(context, cmp_op, src_a[0], src_b[0], Instruction::FP32);
    let p1 = get_fp_comparison(context, cmp_op, src_a[1], src_b[1], Instruction::FP32);

    let mut p1_res = if h_and {
        p0 = context.bitwise_and(p0, p1);
        context.bitwise_not(p0)
    } else {
        p1
    };

    let pred = get_predicate(context, src_pred, src_pred_inv);
    p0 = get_pred_logical_op(context, logic_op, p0, pred);
    p1_res = get_pred_logical_op(context, logic_op, p1_res, pred);

    context.copy_to(
        emitter_context::register(dest_pred, RegisterType::Predicate),
        p0,
    );
    context.copy_to(
        emitter_context::register(dest_pred_inv, RegisterType::Predicate),
        p1_res,
    );
}

/// Evaluate a floating-point comparison condition.
pub fn get_fp_comparison(
    context: &mut EmitterContext,
    cond: FComp,
    src_a: Operand,
    src_b: Operand,
    fp_type: Instruction,
) -> Operand {
    if cond == FComp::T {
        return emitter_context::const_val(emitter_context::IR_TRUE);
    }
    if cond == FComp::F {
        return emitter_context::const_val(emitter_context::IR_FALSE);
    }

    if cond == FComp::Nan || cond == FComp::Num {
        let mut res = context.is_nan(src_a, fp_type);
        let b_nan = context.is_nan(src_b, fp_type);
        res = context.bitwise_or(res, b_nan);
        if cond == FComp::Num {
            res = context.bitwise_not(res);
        }
        return res;
    }

    // Strip the NaN flag to get the base comparison
    let base = cond as u8 & !(FComp::Nan as u8);
    let inst = match base {
        x if x == FComp::Lt as u8 => Instruction::COMPARE_LESS,
        x if x == FComp::Eq as u8 => Instruction::COMPARE_EQUAL,
        x if x == FComp::Le as u8 => Instruction::COMPARE_LESS_OR_EQUAL,
        x if x == FComp::Gt as u8 => Instruction::COMPARE_GREATER,
        x if x == FComp::Ne as u8 => Instruction::COMPARE_NOT_EQUAL,
        x if x == FComp::Ge as u8 => Instruction::COMPARE_GREATER_OR_EQUAL,
        _ => {
            context.log(&format!("Unexpected FP comparison condition \"{cond:?}\"."));
            Instruction::COMPARE_EQUAL
        }
    };

    let dest = emitter_context::local();
    let mut res = context
        .add(inst | fp_type, Some(dest), &[src_a, src_b])
        .unwrap_or(dest);

    if (cond as u8 & FComp::Nan as u8) != 0 {
        let a_nan = context.is_nan(src_a, fp_type);
        res = context.bitwise_or(res, a_nan);
        let b_nan = context.is_nan(src_b, fp_type);
        res = context.bitwise_or(res, b_nan);
    }

    res
}
