// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Integer arithmetic instruction emitters (IADD, IADD3, IMAD, IMUL, ISCADD, LEA, XMAD
//! and encoding variants).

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
    InstIadd3C, InstIadd3I, InstIadd3R, InstIadd32i, InstIaddC, InstIaddI, InstIaddR, InstImad32i,
    InstImadC, InstImadI, InstImadR, InstImadRc, InstImul32i, InstImulC, InstImulI, InstImulR,
    InstIscadd32i, InstIscaddC, InstIscaddI, InstIscaddR, InstLeaC, InstLeaHiC, InstLeaHiR,
    InstLeaI, InstLeaR, InstPrmtC, InstPrmtI, InstPrmtR, InstPrmtRc, InstXmadC, InstXmadI,
    InstXmadR, InstXmadRc,
};
use crate::decoders::operand_enums::{AvgMode, HalfSelect, Lrs, PMode, XmadCop, XmadCop2};
use crate::ir::{Operand, OperandType};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::{add_with_carry, set_zn_flags};
use super::inst_emit_helper::{
    get_cf, get_dest, get_src_cbuf, get_src_imm, get_src_reg, get_vf, imm20_to_sint,
};

// =======================================================================
// IADD
// =======================================================================

pub fn iadd_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIaddR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_iadd(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.avg_mode(),
        op.x(),
        op.write_cc(),
    );
}

pub fn iadd_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIaddI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_iadd(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.avg_mode(),
        op.x(),
        op.write_cc(),
    );
}

pub fn iadd_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIaddC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_iadd(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.avg_mode(),
        op.x(),
        op.write_cc(),
    );
}

pub fn iadd_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIadd32i>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, op.imm32() as i32, false);
    emit_iadd(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.avg_mode(),
        op.x(),
        op.write_cc(),
    );
}

// =======================================================================
// IADD3
// =======================================================================

pub fn iadd3_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIadd3R>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_iadd3(
        context,
        op.lrs(),
        src_a,
        src_b,
        src_c,
        op.apart(),
        op.bpart(),
        op.cpart(),
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.neg_c(),
    );
}

pub fn iadd3_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIadd3I>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_iadd3(
        context,
        Lrs::None,
        src_a,
        src_b,
        src_c,
        HalfSelect::B32,
        HalfSelect::B32,
        HalfSelect::B32,
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.neg_c(),
    );
}

pub fn iadd3_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIadd3C>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_iadd3(
        context,
        Lrs::None,
        src_a,
        src_b,
        src_c,
        HalfSelect::B32,
        HalfSelect::B32,
        HalfSelect::B32,
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.neg_c(),
    );
}

// =======================================================================
// IMAD
// =======================================================================

pub fn imad_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImadR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_imad(
        context,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.avg_mode(),
        op.a_signed(),
        op.b_signed(),
        op.hilo(),
    );
}

pub fn imad_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImadI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_imad(
        context,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.avg_mode(),
        op.a_signed(),
        op.b_signed(),
        op.hilo(),
    );
}

pub fn imad_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImadC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_imad(
        context,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.avg_mode(),
        op.a_signed(),
        op.b_signed(),
        op.hilo(),
    );
}

pub fn imad_rc(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImadRc>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_c() as i32, false);
    let src_c = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_imad(
        context,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.avg_mode(),
        op.a_signed(),
        op.b_signed(),
        op.hilo(),
    );
}

pub fn imad_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImad32i>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, op.imm32() as i32, false);
    let src_c = get_src_reg(context, op.dest() as i32, false);
    emit_imad(
        context,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.avg_mode(),
        op.a_signed(),
        op.b_signed(),
        op.hilo(),
    );
}

// =======================================================================
// IMUL
// =======================================================================

pub fn imul_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImulR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_imad(
        context,
        src_a,
        src_b,
        emitter_context::const_val(0),
        op.dest() as i32,
        AvgMode::NoNeg,
        op.a_signed(),
        op.b_signed(),
        op.hilo(),
    );
}

pub fn imul_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImulI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_imad(
        context,
        src_a,
        src_b,
        emitter_context::const_val(0),
        op.dest() as i32,
        AvgMode::NoNeg,
        op.a_signed(),
        op.b_signed(),
        op.hilo(),
    );
}

pub fn imul_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImulC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_imad(
        context,
        src_a,
        src_b,
        emitter_context::const_val(0),
        op.dest() as i32,
        AvgMode::NoNeg,
        op.a_signed(),
        op.b_signed(),
        op.hilo(),
    );
}

pub fn imul_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstImul32i>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, op.imm32() as i32, false);
    emit_imad(
        context,
        src_a,
        src_b,
        emitter_context::const_val(0),
        op.dest() as i32,
        AvgMode::NoNeg,
        op.a_signed(),
        op.b_signed(),
        op.hilo(),
    );
}

// =======================================================================
// ISCADD
// =======================================================================

pub fn iscadd_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIscaddR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_iscadd(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.imm5() as i32,
        op.avg_mode(),
        op.write_cc(),
    );
}

pub fn iscadd_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIscaddI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_iscadd(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.imm5() as i32,
        op.avg_mode(),
        op.write_cc(),
    );
}

pub fn iscadd_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIscaddC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_iscadd(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.imm5() as i32,
        op.avg_mode(),
        op.write_cc(),
    );
}

pub fn iscadd_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIscadd32i>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, op.imm32() as i32, false);
    emit_iscadd(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.imm5() as i32,
        AvgMode::NoNeg,
        op.write_cc(),
    );
}

// =======================================================================
// LEA
// =======================================================================

pub fn lea_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLeaR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_lea(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.imm_u5() as i32,
    );
}

pub fn lea_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLeaI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_lea(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.imm_u5() as i32,
    );
}

pub fn lea_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLeaC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_lea(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.imm_u5() as i32,
    );
}

pub fn lea_hi_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLeaHiR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_lea_hi(
        context,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.imm_u5() as i32,
    );
}

pub fn lea_hi_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLeaHiC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_lea_hi(
        context,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.imm_u5() as i32,
    );
}

// =======================================================================
// XMAD
// =======================================================================

pub fn xmad_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstXmadR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_xmad_cop(
        context,
        op.xmad_cop(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.a_signed(),
        op.b_signed(),
        op.hilo_a(),
        op.hilo_b(),
        op.psl(),
        op.mrg(),
        op.x(),
        op.write_cc(),
    );
}

pub fn xmad_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstXmadI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, op.imm16() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_xmad_cop(
        context,
        op.xmad_cop(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.a_signed(),
        op.b_signed(),
        op.hilo_a(),
        false,
        op.psl(),
        op.mrg(),
        op.x(),
        op.write_cc(),
    );
}

pub fn xmad_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstXmadC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_xmad_cop2(
        context,
        op.xmad_cop(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.a_signed(),
        op.b_signed(),
        op.hilo_a(),
        op.hilo_b(),
        op.psl(),
        op.mrg(),
        op.x(),
        op.write_cc(),
    );
}

pub fn xmad_rc(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstXmadRc>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_c() as i32, false);
    let src_c = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_xmad_cop2(
        context,
        op.xmad_cop(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.a_signed(),
        op.b_signed(),
        op.hilo_a(),
        op.hilo_b(),
        false,
        false,
        op.x(),
        op.write_cc(),
    );
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_iadd(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    rd: i32,
    avg_mode: AvgMode,
    extended: bool,
    write_cc: bool,
) {
    let res = add_cond_negated(context, src_a, src_b, avg_mode, extended, write_cc);

    // NOTE: [upstream] SAT.

    context.copy_to(get_dest(rd), res);
}

/// Adds two values of which `avg_mode` can negate one, and sets the flags.
///
/// A negated value is inverted, and the one that is then missing is added as carry. So
/// subtractions set CF if they do not borrow, and `extended` ones only add CF.
fn add_cond_negated(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    avg_mode: AvgMode,
    extended: bool,
    write_cc: bool,
) -> Operand {
    let (src_a, src_b, negate_b) = match avg_mode {
        AvgMode::NegA => (src_b, src_a, true),
        AvgMode::NegB => (src_a, src_b, true),
        _ => (src_a, src_b, false),
    };
    let inverted_b = if negate_b && (extended || write_cc) {
        context.bitwise_not(src_b)
    } else {
        src_b
    };

    let res = if extended {
        let sum = context.i_add(src_a, inverted_b);
        let cf = context.bitwise_and(get_cf(), emitter_context::const_val(1));
        context.i_add(sum, cf)
    } else {
        let src_b = context.i_negate_cond(src_b, negate_b);
        context.i_add(src_a, src_b)
    };

    set_iadd_flags(
        context, res, src_a, inverted_b, write_cc, extended, negate_b,
    );

    res
}

fn emit_iadd3(
    context: &mut EmitterContext,
    mode: Lrs,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    part_a: HalfSelect,
    part_b: HalfSelect,
    part_c: HalfSelect,
    rd: i32,
    negate_a: bool,
    negate_b: bool,
    negate_c: bool,
) {
    let sel_a = half_select(context, src_a, part_a);
    let src_a = context.i_negate_cond(sel_a, negate_a);
    let sel_b = half_select(context, src_b, part_b);
    let src_b = context.i_negate_cond(sel_b, negate_b);
    let sel_c = half_select(context, src_c, part_c);
    let src_c = context.i_negate_cond(sel_c, negate_c);

    let mut res = context.i_add(src_a, src_b);

    match mode {
        Lrs::None => {}
        Lrs::LeftShift => {
            res = context.shift_left(res, emitter_context::const_val(16));
        }
        Lrs::RightShift => {
            res = context.shift_right_u32(res, emitter_context::const_val(16));
        }
        Lrs::Unknown(v) => {
            context.log(&format!("Unsupported LRS mode {v:#x}."));
        }
    }

    res = context.i_add(res, src_c);

    context.copy_to(get_dest(rd), res);

    // NOTE: [upstream] CC, X, corner cases.
}

fn half_select(context: &mut EmitterContext, src: Operand, part: HalfSelect) -> Operand {
    match part {
        HalfSelect::B32 => src,
        HalfSelect::H0 => context.bitwise_and(src, emitter_context::const_val(0xffff)),
        HalfSelect::H1 => context.shift_right_u32(src, emitter_context::const_val(16)),
        HalfSelect::Unknown(v) => {
            context.log(&format!("Unsupported half-select {v:#x}."));
            src
        }
    }
}

fn emit_imad(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    rd: i32,
    avg_mode: AvgMode,
    signed_a: bool,
    signed_b: bool,
    high: bool,
) {
    let src_b = context.i_negate_cond(src_b, avg_mode == AvgMode::NegA);
    let src_c = context.i_negate_cond(src_c, avg_mode == AvgMode::NegB);

    let mut res = if high {
        if signed_a && signed_b {
            context.multiply_high_s32(src_a, src_b)
        } else {
            let mut r = context.multiply_high_u32(src_a, src_b);

            if signed_a {
                let sign_a = context.shift_right_s32(src_a, emitter_context::const_val(31));
                let adj = context.i_multiply(src_b, sign_a);
                r = context.i_add(r, adj);
            } else if signed_b {
                let sign_b = context.shift_right_s32(src_b, emitter_context::const_val(31));
                let adj = context.i_multiply(src_a, sign_b);
                r = context.i_add(r, adj);
            }

            r
        }
    } else {
        context.i_multiply(src_a, src_b)
    };

    if src_c.op_type != OperandType::Constant || src_c.value != 0 {
        res = context.i_add(res, src_c);
    }

    // NOTE: [upstream] CC, X, SAT, and more?

    context.copy_to(get_dest(rd), res);
}

fn emit_iscadd(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    rd: i32,
    shift: i32,
    avg_mode: AvgMode,
    write_cc: bool,
) {
    let src_a = context.shift_left(src_a, emitter_context::const_val(shift));

    let res = add_cond_negated(context, src_a, src_b, avg_mode, false, write_cc);

    context.copy_to(get_dest(rd), res);
}

fn emit_lea(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    rd: i32,
    negate_a: bool,
    shift: i32,
) {
    let src_a = context.shift_left(src_a, emitter_context::const_val(shift));
    let src_a = context.i_negate_cond(src_a, negate_a);

    let res = context.i_add(src_a, src_b);

    context.copy_to(get_dest(rd), res);

    // NOTE: [upstream] CC, X.
}

fn emit_lea_hi(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    rd: i32,
    negate_a: bool,
    shift: i32,
) {
    let a_low = context.shift_left(src_a, emitter_context::const_val(shift));
    let mut a_high = if shift == 0 {
        emitter_context::const_val(0)
    } else {
        context.shift_right_u32(src_a, emitter_context::const_val(32 - shift))
    };
    let shifted_c = context.shift_left(src_c, emitter_context::const_val(shift));
    a_high = context.bitwise_or(a_high, shifted_c);

    let a_high = if negate_a {
        // Perform 64-bit negation by doing bitwise not of the value,
        // then adding 1 and carrying over from low to high.
        let a_low = context.bitwise_not(a_low);
        let a_high = context.bitwise_not(a_high);

        let (_a_low, a_low_carry) = add_with_carry(context, a_low, emitter_context::const_val(1));
        context.i_add(a_high, a_low_carry)
    } else {
        a_high
    };

    let res = context.i_add(a_high, src_b);

    context.copy_to(get_dest(rd), res);

    // NOTE: [upstream] CC, X.
}

fn emit_xmad_cop2(
    context: &mut EmitterContext,
    mode: XmadCop2,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    rd: i32,
    signed_a: bool,
    signed_b: bool,
    high_a: bool,
    high_b: bool,
    product_shift_left: bool,
    merge: bool,
    extended: bool,
    write_cc: bool,
) {
    let mode_conv = match mode {
        XmadCop2::Cfull => XmadCop::Cfull,
        XmadCop2::Clo => XmadCop::Clo,
        XmadCop2::Chi => XmadCop::Chi,
        XmadCop2::Csfu => XmadCop::Csfu,
    };

    emit_xmad_cop(
        context,
        mode_conv,
        src_a,
        src_b,
        src_c,
        rd,
        signed_a,
        signed_b,
        high_a,
        high_b,
        product_shift_left,
        merge,
        extended,
        write_cc,
    );
}

fn emit_xmad_cop(
    context: &mut EmitterContext,
    mode: XmadCop,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    rd: i32,
    signed_a: bool,
    signed_b: bool,
    high_a: bool,
    high_b: bool,
    product_shift_left: bool,
    merge: bool,
    extended: bool,
    write_cc: bool,
) {
    let src_b_unmodified = src_b;

    let src_a = extend_16_to_32(context, src_a, high_a, signed_a);
    let src_b = extend_16_to_32(context, src_b, high_b, signed_b);

    let mut res = context.i_multiply(src_a, src_b);

    if product_shift_left {
        res = context.shift_left(res, emitter_context::const_val(16));
    }

    let src_c = match mode {
        XmadCop::Cfull => src_c,
        XmadCop::Clo => extend_16_to_32(context, src_c, false, false),
        XmadCop::Chi => extend_16_to_32(context, src_c, true, false),
        XmadCop::Cbcc => {
            let shifted = context.shift_left(src_b_unmodified, emitter_context::const_val(16));
            context.i_add(src_c, shifted)
        }
        XmadCop::Csfu => {
            let shr_a = context.shift_right_u32(src_a, emitter_context::const_val(31));
            let sign_adj_a = context.shift_left(shr_a, emitter_context::const_val(16));
            let shr_b = context.shift_right_u32(src_b, emitter_context::const_val(31));
            let sign_adj_b = context.shift_left(shr_b, emitter_context::const_val(16));
            let adj = context.i_add(sign_adj_a, sign_adj_b);
            context.i_subtract(src_c, adj)
        }
        XmadCop::Unknown(v) => {
            context.log(&format!("Unsupported XMAD C-operand encoding {v:#x}."));
            src_c
        }
    };

    let product = res;

    res = context.i_add(res, src_c);

    if extended {
        // Add with carry.
        let cf = context.bitwise_and(get_cf(), emitter_context::const_val(1));
        res = context.i_add(res, cf);
    }

    set_iadd_flags(context, res, product, src_c, write_cc, extended, false);

    if merge {
        res = context.bitwise_and(res, emitter_context::const_val(0xffff));
        let shifted = context.shift_left(src_b_unmodified, emitter_context::const_val(16));
        res = context.bitwise_or(res, shifted);
    }

    context.copy_to(get_dest(rd), res);
}

fn extend_16_to_32(
    context: &mut EmitterContext,
    src: Operand,
    high: bool,
    signed: bool,
) -> Operand {
    if signed && high {
        context.shift_right_s32(src, emitter_context::const_val(16))
    } else if signed {
        context.bitfield_extract_s32(
            src,
            emitter_context::const_val(0),
            emitter_context::const_val(16),
        )
    } else if high {
        context.shift_right_u32(src, emitter_context::const_val(16))
    } else {
        context.bitwise_and(src, emitter_context::const_val(0xffff))
    }
}

/// Sets the flags for the sum of `src_a`, `src_b` and the carry, which is CF if `extended`.
/// Otherwise it is one if `subtract`, for which `src_b` must be inverted.
fn set_iadd_flags(
    context: &mut EmitterContext,
    res: Operand,
    src_a: Operand,
    src_b: Operand,
    set_cc: bool,
    extended: bool,
    subtract: bool,
) {
    if !set_cc {
        return;
    }

    if extended {
        // C = (d == a && CIn) || d < a
        let temp_c0 = context.i_compare_equal(res, src_a);
        let temp_c1 = context.i_compare_less_unsigned(res, src_a);

        let temp_c0 = context.bitwise_and(temp_c0, get_cf());

        let cf = context.bitwise_or(temp_c0, temp_c1);
        context.copy_to(get_cf(), cf);
    } else if subtract {
        // C = d <= a
        let cf = context.i_compare_less_or_equal_unsigned(res, src_a);
        context.copy_to(get_cf(), cf);
    } else {
        // C = d < a
        let cf = context.i_compare_less_unsigned(res, src_a);
        context.copy_to(get_cf(), cf);
    }

    // V = (d ^ a) & ~(a ^ b) < 0
    let temp_v0 = context.bitwise_exclusive_or(res, src_a);
    let temp_v1 = context.bitwise_exclusive_or(src_a, src_b);

    let temp_v1 = context.bitwise_not(temp_v1);

    let temp_v = context.bitwise_and(temp_v0, temp_v1);

    let vf = context.i_compare_less(temp_v, emitter_context::const_val(0));
    context.copy_to(get_vf(), vf);

    set_zn_flags(context, res, true, extended);
}

// =======================================================================
// PRMT (byte permute — all 4 encoding forms and all 7 Maxwell modes)
// =======================================================================

/// Extracts byte `idx` (`0..=7`, where `0..=3` are bytes of `a` and `4..=7`
/// are bytes of `c`) as an unsigned 8-bit value in bits `0..8`.
fn prmt_select_byte(context: &mut EmitterContext, a: Operand, c: Operand, idx: Operand) -> Operand {
    let idx_mod4 = context.bitwise_and(idx, emitter_context::const_val(3));
    let shift = context.shift_left(idx_mod4, emitter_context::const_val(3));
    let bit4 = context.bitwise_and(idx, emitter_context::const_val(4));
    let from_c = context.i_compare_not_equal(bit4, emitter_context::const_val(0));
    let src = context.conditional_select(from_c, c, a);
    let shifted = context.shift_right_u32(src, shift);
    context.bitwise_and(shifted, emitter_context::const_val(0xFF))
}

pub fn prmt(context: &mut EmitterContext) {
    let raw = context.curr_op.raw_op_code;
    let top6 = (raw >> 58) & 0x3F;
    let (rd, src_a, sel, src_c, mode) = match top6 {
        0b01_0110 => {
            let op = unsafe { context.get_op::<InstPrmtR>() };
            (
                op.dest() as i32,
                get_src_reg(context, op.src_a() as i32, false),
                get_src_reg(context, op.src_b() as i32, false),
                get_src_reg(context, op.src_c() as i32, false),
                op.p_mode(),
            )
        }
        0b00_1101 => {
            let op = unsafe { context.get_op::<InstPrmtI>() };
            (
                op.dest() as i32,
                get_src_reg(context, op.src_a() as i32, false),
                get_src_imm(context, imm20_to_sint(op.imm20() as i32), false),
                get_src_reg(context, op.src_c() as i32, false),
                op.p_mode(),
            )
        }
        0b01_0010 => {
            let op = unsafe { context.get_op::<InstPrmtC>() };
            (
                op.dest() as i32,
                get_src_reg(context, op.src_a() as i32, false),
                get_src_cbuf(
                    context,
                    op.cbuf_slot() as i32,
                    op.cbuf_offset() as i32,
                    false,
                ),
                get_src_reg(context, op.src_c() as i32, false),
                op.p_mode(),
            )
        }
        _ => {
            let op = unsafe { context.get_op::<InstPrmtRc>() };
            (
                op.dest() as i32,
                get_src_reg(context, op.src_a() as i32, false),
                get_src_reg(context, op.src_c() as i32, false),
                get_src_cbuf(
                    context,
                    op.cbuf_slot() as i32,
                    op.cbuf_offset() as i32,
                    false,
                ),
                op.p_mode(),
            )
        }
    };

    let result = emit_prmt_value(context, src_a, sel, src_c, mode);
    context.copy_to(get_dest(rd), result);
}

pub(crate) fn emit_prmt_value(
    context: &mut EmitterContext,
    src_a: Operand,
    sel: Operand,
    src_c: Operand,
    mode: PMode,
) -> Operand {
    let s2 = context.bitwise_and(sel, emitter_context::const_val(3));
    let mut result = emitter_context::const_val(0);

    match mode {
        PMode::F4e => {
            for i in 0..4i32 {
                let idx = context.i_add(s2, emitter_context::const_val(i));
                let byte = prmt_select_byte(context, src_a, src_c, idx);
                let placed = context.shift_left(byte, emitter_context::const_val(i * 8));
                result = context.bitwise_or(result, placed);
            }
        }
        PMode::B4e => {
            for i in 0..4i32 {
                let sum = context.i_add(s2, emitter_context::const_val(8 - i));
                let idx = context.bitwise_and(sum, emitter_context::const_val(7));
                let byte = prmt_select_byte(context, src_a, src_c, idx);
                let placed = context.shift_left(byte, emitter_context::const_val(i * 8));
                result = context.bitwise_or(result, placed);
            }
        }
        PMode::Rc8 => {
            let byte = prmt_select_byte(context, src_a, src_c, s2);
            for i in 0..4i32 {
                let placed = context.shift_left(byte, emitter_context::const_val(i * 8));
                result = context.bitwise_or(result, placed);
            }
        }
        PMode::Ecl => {
            for i in 0..4i32 {
                let ci = emitter_context::const_val(i);
                let idx = context.i_maximum_s32(ci, s2);
                let byte = prmt_select_byte(context, src_a, src_c, idx);
                let placed = context.shift_left(byte, emitter_context::const_val(i * 8));
                result = context.bitwise_or(result, placed);
            }
        }
        PMode::Ecr => {
            for i in 0..4i32 {
                let ci = emitter_context::const_val(i);
                let idx = context.i_minimum_s32(ci, s2);
                let byte = prmt_select_byte(context, src_a, src_c, idx);
                let placed = context.shift_left(byte, emitter_context::const_val(i * 8));
                result = context.bitwise_or(result, placed);
            }
        }
        PMode::Rc16 => {
            let lo_bit = context.bitwise_and(s2, emitter_context::const_val(1));
            let is_hi = context.i_compare_not_equal(lo_bit, emitter_context::const_val(0));
            let lo16 = context.bitwise_and(src_a, emitter_context::const_val(0xFFFF));
            let hi16 = context.shift_right_u32(src_a, emitter_context::const_val(16));
            let half = context.conditional_select(is_hi, hi16, lo16);
            let upper = context.shift_left(half, emitter_context::const_val(16));
            result = context.bitwise_or(half, upper);
        }
        PMode::Unknown(_) => {
            // Default mode (0): 4 independent 4-bit selectors (bits 0..3 = byte idx 0..7, bit 3 = sign-fill).
            for i in 0..4i32 {
                let shifted_sel = context.shift_right_u32(sel, emitter_context::const_val(i * 4));
                let nib = context.bitwise_and(shifted_sel, emitter_context::const_val(0xF));
                let idx = context.bitwise_and(nib, emitter_context::const_val(7));
                let raw_byte = prmt_select_byte(context, src_a, src_c, idx);
                let sign_flag = context.bitwise_and(nib, emitter_context::const_val(8));
                let sign_mode =
                    context.i_compare_not_equal(sign_flag, emitter_context::const_val(0));
                let msb = context.bitwise_and(raw_byte, emitter_context::const_val(0x80));
                let sign_bit = context.i_compare_not_equal(msb, emitter_context::const_val(0));
                let sign_byte = context.conditional_select(
                    sign_bit,
                    emitter_context::const_val(0xFF),
                    emitter_context::const_val(0),
                );
                let byte = context.conditional_select(sign_mode, sign_byte, raw_byte);
                let placed = context.shift_left(byte, emitter_context::const_val(i * 8));
                result = context.bitwise_or(result, placed);
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoders::operand_enums::IComp;
    use crate::instructions::inst_emit_helper::{get_nf, get_zf};
    use crate::instructions::inst_emit_integer_comparison::get_int_comparison_ext;
    use crate::ir::RegisterType;
    use crate::ir::interpreter::{Values, run, truth};
    use crate::translation::emitter_context::{const_val, register};

    /// Words around the values that carry, borrow or overflow.
    const WORDS: [u32; 8] = [
        0,
        1,
        2,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        0xffff_fffe,
        0xffff_ffff,
    ];
    /// Words for the 64-bit tests, which take all combinations of four.
    const HALVES: [u32; 5] = [0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff];

    /// Runs the code that `emit` adds with the values of `R0` to `R3`. All flags are set
    /// before.
    fn run_on(registers: [u32; 4], emit: impl FnOnce(&mut EmitterContext, [Operand; 4])) -> Values {
        let gprs = [0, 1, 2, 3].map(|index| register(index, RegisterType::Gpr));
        let mut values: Values = gprs.into_iter().zip(registers).collect();
        for flag in [get_zf(), get_nf(), get_cf(), get_vf()] {
            values.insert(flag, truth(true));
        }
        let mut context = EmitterContext::new();
        emit(&mut context, gprs);
        run(&context.get_operations(), &mut values);
        values
    }

    #[test]
    fn additions_and_subtractions_set_the_flags() {
        for a in WORDS {
            for b in WORDS {
                for (avg_mode, x, y, negate) in [
                    (AvgMode::NoNeg, a, b, false),
                    (AvgMode::NegB, a, b, true),
                    (AvgMode::NegA, b, a, true),
                ] {
                    let check = |values: &Values, x: u32| {
                        let (res, carry, overflow) = if negate {
                            let overflow = (x as i32).overflowing_sub(y as i32).1;
                            (x.wrapping_sub(y), x >= y, overflow)
                        } else {
                            let overflow = (x as i32).overflowing_add(y as i32).1;
                            (x.wrapping_add(y), x.checked_add(y).is_none(), overflow)
                        };
                        let case = format!("{avg_mode:?} of {a:#x} and {b:#x}");
                        assert_eq!(values[&get_dest(4)], res, "{case}");
                        assert_eq!(values[&get_zf()], truth(res == 0), "{case}");
                        assert_eq!(values[&get_nf()], truth(res >> 31 != 0), "{case}");
                        assert_eq!(values[&get_cf()], truth(carry), "{case}");
                        assert_eq!(values[&get_vf()], truth(overflow), "{case}");
                    };
                    check(
                        &run_on([a, b, 0, 0], |context, [a, b, ..]| {
                            emit_iadd(context, a, b, 4, avg_mode, false, true);
                        }),
                        x,
                    );
                    // The shift is applied to the operand that is not negated here.
                    if avg_mode != AvgMode::NegA {
                        check(
                            &run_on([a, b, 0, 0], |context, [a, b, ..]| {
                                emit_iscadd(context, a, b, 4, 3, avg_mode, true);
                            }),
                            x << 3,
                        );
                    }
                }
            }
        }
    }

    /// Calls `check` with all pairs of values that have [`HALVES`].
    fn for_each_pair(mut check: impl FnMut([u32; 4], u64, u64)) {
        let wide = |low: u32, high: u32| u64::from(low) | (u64::from(high) << 32);
        for a_low in HALVES {
            for a_high in HALVES {
                for b_low in HALVES {
                    for b_high in HALVES {
                        check(
                            [a_low, a_high, b_low, b_high],
                            wide(a_low, a_high),
                            wide(b_low, b_high),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn extended_additions_and_subtractions_use_the_carry() {
        for_each_pair(|registers, a, b| {
            for (avg_mode, expected, carry) in [
                (
                    AvgMode::NoNeg,
                    a.wrapping_add(b),
                    a.checked_add(b).is_none(),
                ),
                (AvgMode::NegB, a.wrapping_sub(b), a >= b),
                (AvgMode::NegA, b.wrapping_sub(a), b >= a),
            ] {
                let values = run_on(registers, |context, [a_low, a_high, b_low, b_high]| {
                    emit_iadd(context, a_low, b_low, 4, avg_mode, false, true);
                    emit_iadd(context, a_high, b_high, 5, avg_mode, true, true);
                });
                let case = format!("{avg_mode:?} of {a:#x} and {b:#x}");
                assert_eq!(values[&get_dest(4)], expected as u32, "{case}");
                assert_eq!(values[&get_dest(5)], (expected >> 32) as u32, "{case}");
                assert_eq!(values[&get_cf()], truth(carry), "{case}");
                assert_eq!(values[&get_zf()], truth(expected == 0), "{case}");
            }
        });
    }

    #[test]
    fn extended_comparisons_use_the_flags_of_the_lower_words() {
        for_each_pair(|registers, a, b| {
            let (signed_a, signed_b) = (a as i64, b as i64);
            for (cond, unsigned, signed) in [
                (IComp::Lt, a < b, signed_a < signed_b),
                (IComp::Eq, a == b, a == b),
                (IComp::Le, a <= b, signed_a <= signed_b),
                (IComp::Gt, a > b, signed_a > signed_b),
                (IComp::Ne, a != b, a != b),
                (IComp::Ge, a >= b, signed_a >= signed_b),
            ] {
                for (is_signed, expected) in [(false, unsigned), (true, signed)] {
                    let values = run_on(registers, |context, [a_low, a_high, b_low, b_high]| {
                        emit_iadd(context, a_low, b_low, 255, AvgMode::NegB, false, true);
                        let res =
                            get_int_comparison_ext(context, cond, a_high, b_high, is_signed, true);
                        context.copy_to(get_dest(4), res);
                    });
                    assert_eq!(
                        values[&get_dest(4)],
                        truth(expected),
                        "{cond:?} of {a:#x} and {b:#x}, signed: {is_signed}"
                    );
                }
            }
        });
    }

    #[test]
    fn extended_multiply_adds_keep_the_addend() {
        let emit = |context: &mut EmitterContext, [a, b, c]: [Operand; 3], rd, extended| {
            emit_xmad_cop(
                context,
                XmadCop::Cfull,
                a,
                b,
                c,
                rd,
                false,
                false,
                false,
                false,
                false,
                false,
                extended,
                true,
            );
        };
        for_each_pair(|[c_low, c_high, a, b], c, _| {
            let values = run_on([a, b, c_low, c_high], |context, [a, b, c_low, c_high]| {
                let zero = const_val(0);
                emit(context, [a, b, c_low], 4, false);
                emit(context, [zero, zero, c_high], 5, true);
            });
            let product = u64::from((a & 0xffff) * (b & 0xffff));
            let expected = c.wrapping_add(product);
            let case = format!("{a:#x} * {b:#x} + {c:#x}");
            assert_eq!(values[&get_dest(4)], expected as u32, "{case}");
            assert_eq!(values[&get_dest(5)], (expected >> 32) as u32, "{case}");
            let carry = truth(c.checked_add(product).is_none());
            assert_eq!(values[&get_cf()], carry, "{case}");
        });
    }
}
