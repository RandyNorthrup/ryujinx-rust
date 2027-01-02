// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Floating-point arithmetic instruction emitters (FADD, FMUL, FFMA, DADD,
//! DMUL, DFMA, HADD2, HMUL2, HFMA2 and all encoding variants).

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
    InstDaddC, InstDaddI, InstDaddR, InstDfmaC, InstDfmaI, InstDfmaR, InstDfmaRc, InstDmulC,
    InstDmulI, InstDmulR, InstFadd32i, InstFaddC, InstFaddI, InstFaddR, InstFfma32i, InstFfmaC,
    InstFfmaI, InstFfmaR, InstFfmaRc, InstFmul32i, InstFmulC, InstFmulI, InstFmulR, InstHadd2C,
    InstHadd2I, InstHadd2R, InstHadd232i, InstHfma2C, InstHfma2I, InstHfma2R, InstHfma2Rc,
    InstHfma232i, InstHmul2C, InstHmul2I, InstHmul2R, InstHmul232i,
};
use crate::decoders::operand_enums::{FmzMode, HalfSwizzle, MultiplyScale, OFmt};
use crate::ir::{Instruction, Operand};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::{fp_multiply_zero_cond, set_fp_zn_flags};
use super::inst_emit_helper::{
    get_dest, get_half_packed, get_half_packed_operands, get_half_packed_src_imm10,
    get_half_packed_src_imm32, get_half_packed_src_reg, get_half_src_cbuf, get_half_src_imm10,
    get_half_src_imm32, get_half_src_reg, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_float,
    set_dest, set_half_packed_dest,
};

// =======================================================================
// DADD (FP64 add)
// =======================================================================

pub fn dadd_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDaddR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_reg(context, op.src_b() as i32, true);
    emit_fadd(
        context,
        Instruction::FP64,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.abs_a(),
        op.abs_b(),
        false,
        op.write_cc(),
    );
}

pub fn dadd_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDaddI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), true);
    emit_fadd(
        context,
        Instruction::FP64,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.abs_a(),
        op.abs_b(),
        false,
        op.write_cc(),
    );
}

pub fn dadd_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDaddC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        true,
    );
    emit_fadd(
        context,
        Instruction::FP64,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.abs_a(),
        op.abs_b(),
        false,
        op.write_cc(),
    );
}

// =======================================================================
// DFMA (FP64 fused multiply-add)
// =======================================================================

pub fn dfma_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDfmaR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_reg(context, op.src_b() as i32, true);
    let src_c = get_src_reg(context, op.src_c() as i32, true);
    emit_ffma(
        context,
        Instruction::FP64,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.neg_c(),
        false,
        op.write_cc(),
        false,
    );
}

pub fn dfma_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDfmaI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), true);
    let src_c = get_src_reg(context, op.src_c() as i32, true);
    emit_ffma(
        context,
        Instruction::FP64,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.neg_c(),
        false,
        op.write_cc(),
        false,
    );
}

pub fn dfma_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDfmaC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        true,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, true);
    emit_ffma(
        context,
        Instruction::FP64,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.neg_c(),
        false,
        op.write_cc(),
        false,
    );
}

pub fn dfma_rc(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDfmaRc>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_reg(context, op.src_c() as i32, true);
    let src_c = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        true,
    );
    emit_ffma(
        context,
        Instruction::FP64,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.neg_c(),
        false,
        op.write_cc(),
        false,
    );
}

// =======================================================================
// DMUL (FP64 multiply)
// =======================================================================

pub fn dmul_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDmulR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_reg(context, op.src_b() as i32, true);
    emit_fmul(
        context,
        Instruction::FP64,
        MultiplyScale::NoScale,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        false,
        op.write_cc(),
        false,
    );
}

pub fn dmul_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDmulI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), true);
    emit_fmul(
        context,
        Instruction::FP64,
        MultiplyScale::NoScale,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        false,
        op.write_cc(),
        false,
    );
}

pub fn dmul_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstDmulC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, true);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        true,
    );
    emit_fmul(
        context,
        Instruction::FP64,
        MultiplyScale::NoScale,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        false,
        op.write_cc(),
        false,
    );
}

// =======================================================================
// FADD (FP32 add)
// =======================================================================

pub fn fadd_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFaddR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_fadd(
        context,
        Instruction::FP32,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.abs_a(),
        op.abs_b(),
        op.sat(),
        op.write_cc(),
    );
}

pub fn fadd_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFaddI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), false);
    emit_fadd(
        context,
        Instruction::FP32,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.abs_a(),
        op.abs_b(),
        op.sat(),
        op.write_cc(),
    );
}

pub fn fadd_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFaddC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_fadd(
        context,
        Instruction::FP32,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.abs_a(),
        op.abs_b(),
        op.sat(),
        op.write_cc(),
    );
}

pub fn fadd_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFadd32i>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, op.imm32() as i32, false);
    emit_fadd(
        context,
        Instruction::FP32,
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.neg_b(),
        op.abs_a(),
        op.abs_b(),
        false,
        op.write_cc(),
    );
}

// =======================================================================
// FFMA (FP32 fused multiply-add)
// =======================================================================

pub fn ffma_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFfmaR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_ffma(
        context,
        Instruction::FP32,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.neg_c(),
        op.sat(),
        op.write_cc(),
        op.fmz() == FmzMode::Fmz,
    );
}

pub fn ffma_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFfmaI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_ffma(
        context,
        Instruction::FP32,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.neg_c(),
        op.sat(),
        op.write_cc(),
        op.fmz() == FmzMode::Fmz,
    );
}

pub fn ffma_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFfmaC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_ffma(
        context,
        Instruction::FP32,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.neg_c(),
        op.sat(),
        op.write_cc(),
        op.fmz() == FmzMode::Fmz,
    );
}

pub fn ffma_rc(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFfmaRc>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_c() as i32, false);
    let src_c = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_ffma(
        context,
        Instruction::FP32,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.neg_c(),
        op.sat(),
        op.write_cc(),
        op.fmz() == FmzMode::Fmz,
    );
}

pub fn ffma_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFfma32i>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, op.imm32() as i32, false);
    let src_c = get_src_reg(context, op.dest() as i32, false);
    emit_ffma(
        context,
        Instruction::FP32,
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.neg_a(),
        op.neg_c(),
        op.sat(),
        op.write_cc(),
        op.fmz() == FmzMode::Fmz,
    );
}

// =======================================================================
// FMUL (FP32 multiply)
// =======================================================================

pub fn fmul_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFmulR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_fmul(
        context,
        Instruction::FP32,
        op.scale(),
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.sat(),
        op.write_cc(),
        op.fmz() == FmzMode::Fmz,
    );
}

pub fn fmul_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFmulI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_float(op.imm20() as i32), false);
    emit_fmul(
        context,
        Instruction::FP32,
        op.scale(),
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.sat(),
        op.write_cc(),
        op.fmz() == FmzMode::Fmz,
    );
}

pub fn fmul_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFmulC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_fmul(
        context,
        Instruction::FP32,
        op.scale(),
        src_a,
        src_b,
        op.dest() as i32,
        op.neg_a(),
        op.sat(),
        op.write_cc(),
        op.fmz() == FmzMode::Fmz,
    );
}

pub fn fmul_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFmul32i>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, op.imm32() as i32, false);
    emit_fmul(
        context,
        Instruction::FP32,
        MultiplyScale::NoScale,
        src_a,
        src_b,
        op.dest() as i32,
        false,
        op.sat(),
        op.write_cc(),
        op.fmz() == FmzMode::Fmz,
    );
}

// =======================================================================
// HADD2 (FP16x2 add)
// =======================================================================

pub fn hadd2_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHadd2R>() };
    let packed = [
        get_half_packed_src_reg(op.a_swizzle(), op.src_a() as i32, op.neg_a(), op.abs_a()),
        get_half_packed_src_reg(op.b_swizzle(), op.src_b() as i32, op.neg_b(), op.abs_b()),
    ];
    if let Some(([a, b], flags)) =
        get_half_packed_operands(context, op.o_fmt(), packed, op.sat(), op.ftz())
    {
        let res = context.half2_add(a, b, flags);
        set_half_packed_dest(context, op.o_fmt(), res, op.dest() as i32);
        return;
    }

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
    emit_hadd2_hmul2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        true,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hadd2_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHadd2I>() };
    let packed = [
        get_half_packed_src_reg(op.a_swizzle(), op.src_a() as i32, op.neg_a(), op.abs_a()),
        get_half_packed_src_imm10(op.bimm_h0() as i32, op.bimm_h1() as i32),
    ];
    if let Some(([a, b], flags)) =
        get_half_packed_operands(context, op.o_fmt(), packed, op.sat(), op.ftz())
    {
        let res = context.half2_add(a, b, flags);
        set_half_packed_dest(context, op.o_fmt(), res, op.dest() as i32);
        return;
    }

    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        op.neg_a(),
        op.abs_a(),
    );
    let src_b = get_half_src_imm10(op.bimm_h0() as i32, op.bimm_h1() as i32);
    emit_hadd2_hmul2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        true,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hadd2_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHadd2C>() };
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
    emit_hadd2_hmul2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        true,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hadd2_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHadd232i>() };
    let packed = [
        get_half_packed_src_reg(op.a_swizzle(), op.src_a() as i32, op.neg_a(), false),
        get_half_packed_src_imm32(op.imm() as i32),
    ];
    if let Some(([a, b], flags)) =
        get_half_packed_operands(context, OFmt::F16, packed, op.sat(), op.ftz())
    {
        let res = context.half2_add(a, b, flags);
        set_half_packed_dest(context, OFmt::F16, res, op.dest() as i32);
        return;
    }

    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        op.neg_a(),
        false,
    );
    let src_b = get_half_src_imm32(op.imm() as i32);
    emit_hadd2_hmul2(
        context,
        OFmt::F16,
        &src_a,
        &src_b,
        true,
        op.dest() as i32,
        op.sat(),
    );
}

// =======================================================================
// HFMA2 (FP16x2 fused multiply-add)
// =======================================================================

pub fn hfma2_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHfma2R>() };
    let packed = [
        get_half_packed_src_reg(op.a_swizzle(), op.src_a() as i32, false, false),
        get_half_packed_src_reg(op.b_swizzle(), op.src_b() as i32, op.neg_a(), false),
        get_half_packed_src_reg(op.c_swizzle(), op.src_c() as i32, op.neg_c(), false),
    ];
    if let Some(([a, b, c], flags)) = get_half_packed_operands(
        context,
        op.o_fmt(),
        packed,
        op.sat(),
        flushes_subnormals(op.fmz()),
    ) {
        let res = context.half2_fma(a, b, c, flags);
        set_half_packed_dest(context, op.o_fmt(), res, op.dest() as i32);
        return;
    }

    let src_a = get_half_src_reg(context, op.a_swizzle(), op.src_a() as i32, false, false);
    let src_b = get_half_src_reg(
        context,
        op.b_swizzle(),
        op.src_b() as i32,
        op.neg_a(),
        false,
    );
    let src_c = get_half_src_reg(
        context,
        op.c_swizzle(),
        op.src_c() as i32,
        op.neg_c(),
        false,
    );
    emit_hfma2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        &src_c,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hfma2_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHfma2I>() };
    let packed = [
        get_half_packed_src_reg(op.a_swizzle(), op.src_a() as i32, false, false),
        get_half_packed_src_imm10(op.bimm_h0() as i32, op.bimm_h1() as i32),
        get_half_packed_src_reg(op.c_swizzle(), op.src_c() as i32, op.neg_c(), false),
    ];
    if let Some(([a, b, c], flags)) = get_half_packed_operands(
        context,
        op.o_fmt(),
        packed,
        op.sat(),
        flushes_subnormals(op.fmz()),
    ) {
        let res = context.half2_fma(a, b, c, flags);
        set_half_packed_dest(context, op.o_fmt(), res, op.dest() as i32);
        return;
    }

    let src_a = get_half_src_reg(context, op.a_swizzle(), op.src_a() as i32, false, false);
    let src_b = get_half_src_imm10(op.bimm_h0() as i32, op.bimm_h1() as i32);
    let src_c = get_half_src_reg(
        context,
        op.c_swizzle(),
        op.src_c() as i32,
        op.neg_c(),
        false,
    );
    emit_hfma2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        &src_c,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hfma2_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHfma2C>() };
    let src_a = get_half_src_reg(context, op.a_swizzle(), op.src_a() as i32, false, false);
    let src_b = get_half_src_cbuf(
        context,
        HalfSwizzle::F32,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        op.neg_a(),
        false,
    );
    let src_c = get_half_src_reg(
        context,
        op.c_swizzle(),
        op.src_c() as i32,
        op.neg_c(),
        false,
    );
    emit_hfma2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        &src_c,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hfma2_rc(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHfma2Rc>() };
    let src_a = get_half_src_reg(context, op.a_swizzle(), op.src_a() as i32, false, false);
    let src_b = get_half_src_reg(
        context,
        op.c_swizzle(),
        op.src_c() as i32,
        op.neg_a(),
        false,
    );
    let src_c = get_half_src_cbuf(
        context,
        HalfSwizzle::F32,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        op.neg_c(),
        false,
    );
    emit_hfma2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        &src_c,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hfma2_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHfma232i>() };
    let packed = [
        get_half_packed_src_reg(op.a_swizzle(), op.src_a() as i32, false, false),
        get_half_packed_src_imm32(op.imm() as i32),
        get_half_packed_src_reg(HalfSwizzle::F16, op.dest() as i32, op.neg_c(), false),
    ];
    if let Some(([a, b, c], flags)) = get_half_packed_operands(
        context,
        OFmt::F16,
        packed,
        false,
        flushes_subnormals(op.fmz()),
    ) {
        let res = context.half2_fma(a, b, c, flags);
        set_half_packed_dest(context, OFmt::F16, res, op.dest() as i32);
        return;
    }

    let src_a = get_half_src_reg(context, op.a_swizzle(), op.src_a() as i32, false, false);
    let src_b = get_half_src_imm32(op.imm() as i32);
    let src_c = get_half_src_reg(
        context,
        HalfSwizzle::F16,
        op.dest() as i32,
        op.neg_c(),
        false,
    );
    emit_hfma2(
        context,
        OFmt::F16,
        &src_a,
        &src_b,
        &src_c,
        op.dest() as i32,
        false,
    );
}

// =======================================================================
// HMUL2 (FP16x2 multiply)
// =======================================================================

pub fn hmul2_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHmul2R>() };
    let packed = [
        get_half_packed_src_reg(op.a_swizzle(), op.src_a() as i32, false, op.abs_a()),
        get_half_packed_src_reg(op.b_swizzle(), op.src_b() as i32, op.neg_a(), op.abs_b()),
    ];
    if let Some(([a, b], flags)) = get_half_packed_operands(
        context,
        op.o_fmt(),
        packed,
        op.sat(),
        flushes_subnormals(op.fmz()),
    ) {
        let res = context.half2_mul(a, b, flags);
        set_half_packed_dest(context, op.o_fmt(), res, op.dest() as i32);
        return;
    }

    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        false,
        op.abs_a(),
    );
    let src_b = get_half_src_reg(
        context,
        op.b_swizzle(),
        op.src_b() as i32,
        op.neg_a(),
        op.abs_b(),
    );
    emit_hadd2_hmul2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        false,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hmul2_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHmul2I>() };
    let packed = [
        get_half_packed_src_reg(op.a_swizzle(), op.src_a() as i32, op.neg_a(), op.abs_a()),
        get_half_packed_src_imm10(op.bimm_h0() as i32, op.bimm_h1() as i32),
    ];
    if let Some(([a, b], flags)) = get_half_packed_operands(
        context,
        op.o_fmt(),
        packed,
        op.sat(),
        flushes_subnormals(op.fmz()),
    ) {
        let res = context.half2_mul(a, b, flags);
        set_half_packed_dest(context, op.o_fmt(), res, op.dest() as i32);
        return;
    }

    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        op.neg_a(),
        op.abs_a(),
    );
    let src_b = get_half_src_imm10(op.bimm_h0() as i32, op.bimm_h1() as i32);
    emit_hadd2_hmul2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        false,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hmul2_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHmul2C>() };
    let src_a = get_half_src_reg(
        context,
        op.a_swizzle(),
        op.src_a() as i32,
        false,
        op.abs_a(),
    );
    let src_b = get_half_src_cbuf(
        context,
        HalfSwizzle::F32,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        op.neg_a(),
        op.abs_b(),
    );
    emit_hadd2_hmul2(
        context,
        op.o_fmt(),
        &src_a,
        &src_b,
        false,
        op.dest() as i32,
        op.sat(),
    );
}

pub fn hmul2_32i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHmul232i>() };
    let packed = [
        get_half_packed_src_reg(op.a_swizzle(), op.src_a() as i32, false, false),
        get_half_packed_src_imm32(op.imm32() as i32),
    ];
    if let Some(([a, b], flags)) = get_half_packed_operands(
        context,
        OFmt::F16,
        packed,
        op.sat(),
        flushes_subnormals(op.fmz()),
    ) {
        let res = context.half2_mul(a, b, flags);
        set_half_packed_dest(context, OFmt::F16, res, op.dest() as i32);
        return;
    }

    let src_a = get_half_src_reg(context, op.a_swizzle(), op.src_a() as i32, false, false);
    let src_b = get_half_src_imm32(op.imm32() as i32);
    emit_hadd2_hmul2(
        context,
        OFmt::F16,
        &src_a,
        &src_b,
        false,
        op.dest() as i32,
        op.sat(),
    );
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_fadd(
    context: &mut EmitterContext,
    fp_type: Instruction,
    src_a: Operand,
    src_b: Operand,
    rd: i32,
    negate_a: bool,
    negate_b: bool,
    absolute_a: bool,
    absolute_b: bool,
    saturate: bool,
    write_cc: bool,
) {
    let is_fp64 = fp_type == Instruction::FP64;
    let src_a = context.fp_abs_neg(src_a, absolute_a, negate_a, fp_type);
    let src_b = context.fp_abs_neg(src_b, absolute_b, negate_b, fp_type);
    let added = context.fp_add(src_a, src_b, fp_type);
    let res = context.fp_saturate_cond(added, saturate, fp_type);
    set_dest(context, res, rd, is_fp64);
    set_fp_zn_flags(context, res, write_cc, fp_type);
}

fn emit_ffma(
    context: &mut EmitterContext,
    fp_type: Instruction,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    rd: i32,
    negate_b: bool,
    negate_c: bool,
    saturate: bool,
    write_cc: bool,
    fmz: bool,
) {
    let is_fp64 = fp_type == Instruction::FP64;
    let factors = (src_a, src_b);
    let src_b = context.fp_negate_cond(src_b, negate_b, fp_type);
    let src_c = context.fp_negate_cond(src_c, negate_c, fp_type);
    let fma = context.fp_fused_multiply_add(src_a, src_b, src_c, fp_type);
    let fma = fp_multiply_zero_cond(context, factors.0, factors.1, fma, src_c, fmz);
    let res = context.fp_saturate_cond(fma, saturate, fp_type);
    set_dest(context, res, rd, is_fp64);
    set_fp_zn_flags(context, res, write_cc, fp_type);
}

fn emit_fmul(
    context: &mut EmitterContext,
    fp_type: Instruction,
    scale: MultiplyScale,
    mut src_a: Operand,
    src_b: Operand,
    rd: i32,
    negate_b: bool,
    saturate: bool,
    write_cc: bool,
    fmz: bool,
) {
    let is_fp64 = fp_type == Instruction::FP64;
    let factors = (src_a, src_b);
    let src_b = context.fp_negate_cond(src_b, negate_b, fp_type);

    if scale != MultiplyScale::NoScale {
        let scale_val = match scale {
            MultiplyScale::D2 => 0.5_f32,
            MultiplyScale::D4 => 0.25,
            MultiplyScale::D8 => 0.125,
            MultiplyScale::M2 => 2.0,
            MultiplyScale::M4 => 4.0,
            MultiplyScale::M8 => 8.0,
            MultiplyScale::NoScale => unreachable!(),
            MultiplyScale::Unknown(v) => {
                context.log(&format!("Unsupported multiply scale {v:#x}."));
                1.0
            }
        };

        let mut scale_const = emitter_context::const_f(scale_val);
        if is_fp64 {
            scale_const = context.fp32_convert_to_fp64(scale_const);
        }
        src_a = context.fp_multiply(src_a, scale_const, fp_type);
    }

    let mul = context.fp_multiply(src_a, src_b, fp_type);
    let zero = emitter_context::const_f(0.0);
    let mul = fp_multiply_zero_cond(context, factors.0, factors.1, mul, zero, fmz);
    let res = context.fp_saturate_cond(mul, saturate, fp_type);
    set_dest(context, res, rd, is_fp64);
    set_fp_zn_flags(context, res, write_cc, fp_type);
}

/// Whether `.FTZ` or `.FMZ` is set, which both flush subnormals.
const fn flushes_subnormals(mode: FmzMode) -> bool {
    matches!(mode, FmzMode::Ftz | FmzMode::Fmz)
}

fn emit_hadd2_hmul2(
    context: &mut EmitterContext,
    swizzle: OFmt,
    src_a: &[Operand; 2],
    src_b: &[Operand; 2],
    is_add: bool,
    rd: i32,
    saturate: bool,
) {
    let mut res = [emitter_context::const_val(0); 2];
    for i in 0..2 {
        res[i] = if is_add {
            context.fp_add(src_a[i], src_b[i], Instruction::FP32)
        } else {
            context.fp_multiply(src_a[i], src_b[i], Instruction::FP32)
        };
        res[i] = context.fp_saturate_cond(res[i], saturate, Instruction::FP32);
    }
    let packed = get_half_packed(context, swizzle, &res, rd);
    context.copy_to(get_dest(rd), packed);
}

pub fn emit_hfma2(
    context: &mut EmitterContext,
    swizzle: OFmt,
    src_a: &[Operand; 2],
    src_b: &[Operand; 2],
    src_c: &[Operand; 2],
    rd: i32,
    saturate: bool,
) {
    let mut res = [emitter_context::const_val(0); 2];
    for i in 0..2 {
        res[i] = context.fp_fused_multiply_add(src_a[i], src_b[i], src_c[i], Instruction::FP32);
        res[i] = context.fp_saturate_cond(res[i], saturate, Instruction::FP32);
    }
    let packed = get_half_packed(context, swizzle, &res, rd);
    context.copy_to(get_dest(rd), packed);
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::*;
    use crate::decoders::inst_table;
    use crate::descriptors::SetBindingPair;
    use crate::enums::TargetLanguage;
    use crate::gpu_accessor::{GpuAccessor, NullGpuAccessor};
    use crate::instructions::inst_emit;
    use crate::ir::interpreter::{self, Values};
    use crate::ir::{IrNode, Operation, RegisterType};
    use crate::program::ShaderProgram;
    use crate::translation::emitter_context::{Half2Flags, cbuf, const_val, register};
    use crate::translation::target::TranslationFlags;
    use crate::translation::translation_options::TranslationOptions;
    use crate::translation::translator;

    /// The guard `PT` and the destination `R3`. `A` is `R0`.
    const BASE: u64 = (7 << 16) | 3;
    const REG_B: u64 = 1 << 20;
    const REG_C: u64 = 2 << 39;
    /// `c[1][1]`, which is where the test shader loads `R1` from.
    const CBUF: u64 = (1 << 34) | (1 << 20);

    const HADD2_R: u64 = (0x5d10 << 48) | BASE | REG_B;
    const HADD2_I: u64 = (0x7a00 << 48) | BASE | IMM10;
    const HADD2_C: u64 = (0x7a80 << 48) | BASE | CBUF;
    const HADD2_32I: u64 = (0x2c00 << 48) | BASE | IMM32;
    const HFMA2_R: u64 = (0x5d00 << 48) | BASE | REG_B | REG_C;
    const HFMA2_I: u64 = (0x7000 << 48) | BASE | IMM10 | REG_C;
    const HFMA2_C: u64 = (0x7080 << 48) | BASE | CBUF | REG_C;
    const HFMA2_RC: u64 = (0x6080 << 48) | BASE | CBUF | REG_C;
    const HFMA2_32I: u64 = (0x2800 << 48) | BASE | IMM32;
    const HMUL2_R: u64 = (0x5d08 << 48) | BASE | REG_B;
    const HMUL2_I: u64 = (0x7800 << 48) | BASE | IMM10;
    const HMUL2_C: u64 = (0x7880 << 48) | BASE | CBUF;
    const HMUL2_32I: u64 = (0x2a00 << 48) | BASE | IMM32;

    /// `(1.0, -1.5)`.
    const IMM10: u64 = imm10(0x0f0, 0x2f8);
    /// `(4.0, 2.0)`. `HFMA2_32I` has the swizzle of `A` and the sign of `C` in the upper
    /// half, where this value is zero.
    const IMM32: u64 = 0x4000_4400 << 20;

    const FMT_F32: u64 = 1 << 49;
    const FMT_MRG_H0: u64 = 2 << 49;
    const FMT_MRG_H1: u64 = 3 << 49;

    /// The fields of two 10-bit immediates.
    const fn imm10(h0: u64, h1: u64) -> u64 {
        (h0 << 20) | ((h1 & 0x1ff) << 30) | ((h1 & 0x200) << 47)
    }

    const NONE: Half2Flags = Half2Flags::from_bits(0);
    const SAT: Half2Flags = NONE.with_saturate(true);
    const FLUSH: Half2Flags = NONE.with_flush(true);

    const fn neg(operand: usize) -> Half2Flags {
        NONE.with_operand(operand, [0, 0], false, true)
    }

    const fn abs(operand: usize) -> Half2Flags {
        NONE.with_operand(operand, [0, 0], true, false)
    }

    /// An instruction that has a packed form.
    struct Form {
        raw: u64,
        inst: Instruction,
        /// Whether the output format can be chosen.
        has_format: bool,
        /// Operands with a swizzle, and its lowest bit.
        swizzles: &'static [(usize, u32)],
        /// Bits that set a modifier, and the modifier.
        modifiers: &'static [(u32, Half2Flags)],
    }

    const FORMS: [Form; 9] = [
        Form {
            raw: HADD2_R,
            inst: Instruction::HALF2_ADD,
            has_format: true,
            swizzles: &[(0, 47), (1, 28)],
            modifiers: &[
                (43, neg(0)),
                (44, abs(0)),
                (31, neg(1)),
                (30, abs(1)),
                (32, SAT),
                (39, FLUSH),
            ],
        },
        Form {
            raw: HADD2_I,
            inst: Instruction::HALF2_ADD,
            has_format: true,
            swizzles: &[(0, 47)],
            modifiers: &[(43, neg(0)), (44, abs(0)), (52, SAT), (39, FLUSH)],
        },
        Form {
            raw: HADD2_32I,
            inst: Instruction::HALF2_ADD,
            has_format: false,
            swizzles: &[(0, 53)],
            modifiers: &[(56, neg(0)), (52, SAT), (55, FLUSH)],
        },
        Form {
            raw: HFMA2_R,
            inst: Instruction::HALF2_FMA,
            has_format: true,
            swizzles: &[(0, 47), (1, 28), (2, 35)],
            modifiers: &[
                (31, neg(1)),
                (30, neg(2)),
                (32, SAT),
                (37, FLUSH),
                (38, FLUSH),
            ],
        },
        Form {
            raw: HFMA2_I,
            inst: Instruction::HALF2_FMA,
            has_format: true,
            swizzles: &[(0, 47), (2, 53)],
            modifiers: &[(51, neg(2)), (52, SAT), (57, FLUSH), (58, FLUSH)],
        },
        Form {
            raw: HFMA2_32I,
            inst: Instruction::HALF2_FMA,
            has_format: false,
            swizzles: &[(0, 47)],
            modifiers: &[(51, neg(2)), (57, FLUSH), (58, FLUSH)],
        },
        Form {
            raw: HMUL2_R,
            inst: Instruction::HALF2_MUL,
            has_format: true,
            swizzles: &[(0, 47), (1, 28)],
            modifiers: &[
                (44, abs(0)),
                (31, neg(1)),
                (30, abs(1)),
                (32, SAT),
                (39, FLUSH),
                (40, FLUSH),
            ],
        },
        Form {
            raw: HMUL2_I,
            inst: Instruction::HALF2_MUL,
            has_format: true,
            swizzles: &[(0, 47)],
            modifiers: &[
                (43, neg(0)),
                (44, abs(0)),
                (52, SAT),
                (39, FLUSH),
                (40, FLUSH),
            ],
        },
        Form {
            raw: HMUL2_32I,
            inst: Instruction::HALF2_MUL,
            has_format: false,
            swizzles: &[(0, 53)],
            modifiers: &[(52, SAT), (55, FLUSH), (56, FLUSH)],
        },
    ];

    impl Form {
        /// The sources before the flags. The immediate forms have `B` as a constant.
        fn operands(&self, raw: u64) -> Vec<Operand> {
            let b = match self.raw {
                HADD2_R | HFMA2_R | HMUL2_R => get_dest(1),
                HADD2_I | HFMA2_I | HMUL2_I => const_val(0xbe00_3c00_u32 as i32),
                _ => const_val((raw >> 20) as i32),
            };
            let mut operands = vec![get_dest(0), b];
            match self.raw {
                HFMA2_R | HFMA2_I => operands.push(get_dest(2)),
                HFMA2_32I => operands.push(get_dest(3)),
                _ => {}
            }
            operands
        }

        /// The flags without modifiers, with the lanes of one operand replaced.
        fn flags(&self, replaced: Option<(usize, [u32; 2])>) -> Half2Flags {
            (0..self.operands(self.raw).len()).fold(NONE, |flags, index| {
                let lanes = replaced
                    .filter(|&(operand, _)| operand == index)
                    .map_or(Half2Flags::PACKED, |(_, lanes)| lanes);
                flags.with_operand(index, lanes, false, false)
            })
        }
    }

    /// Halves with a different behavior: zeros, subnormals, the smallest and the largest
    /// normal, values that round, infinities and NaN.
    const HALVES: [u32; 14] = [
        0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x8401, 0x1555, 0x3555, 0x3c00, 0xbe01, 0x7bff,
        0x7c00, 0xfc00, 0x7e00,
    ];
    /// A NaN with a payload, which a conversion to FP32 and back does not have to keep.
    const NAN: u32 = 0x7e2a;

    struct HalfAccessor {
        code: Vec<u64>,
        float16: bool,
    }

    impl GpuAccessor for HalfAccessor {
        fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
            self.code.get((address / 8) as usize..).unwrap_or(&[])
        }

        fn query_host_supports_shader_float16(&self) -> bool {
            self.float16
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            NullGpuAccessor.create_constant_buffer_binding(index)
        }

        fn create_image_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair {
            NullGpuAccessor.create_image_binding(count, is_buffer)
        }

        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            NullGpuAccessor.create_storage_buffer_binding(index)
        }

        fn create_texture_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair {
            NullGpuAccessor.create_texture_binding(count, is_buffer)
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            0
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            0
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            0
        }
    }

    /// The IR that an instruction emits.
    ///
    /// `bits` are set after decoding, as `HFMA2_32I` has its flush mode in bits that also
    /// belong to the opcode.
    fn emitted(
        raw: u64,
        bits: u64,
        float16: bool,
        target_language: TargetLanguage,
    ) -> Vec<Operation> {
        let mut context = EmitterContext::new();
        context.set_gpu_accessor(Arc::new(HalfAccessor {
            code: Vec::new(),
            float16,
        }));
        context.options.target_language = target_language;
        let mut op = inst_table::get_op(0, raw);
        op.raw_op_code |= bits;
        context.curr_op = op;
        inst_emit::dispatch(&mut context, &op);
        let operations = context.get_operations();
        let operations = operations.iter().filter_map(|node| node.as_operation());
        operations.cloned().collect()
    }

    fn opcodes(operations: &[Operation]) -> Vec<Instruction> {
        operations.iter().map(|op| op.inst).collect()
    }

    fn is_half2(inst: Instruction) -> bool {
        matches!(
            inst,
            Instruction::HALF2_ADD | Instruction::HALF2_MUL | Instruction::HALF2_FMA
        )
    }

    /// Translates a compute shader that loads `R0` to `R3` from the first words of `c[1]`,
    /// runs `raw`, and stores its destination in shared memory.
    fn translate(raw: u64, float16: bool, target_language: TargetLanguage) -> ShaderProgram {
        let mov = |rd: u64| (0x4c98 << 48) | (0xf << 39) | (1 << 34) | (rd << 20) | (7 << 16) | rd;
        let sts = (0xef5c << 48) | (7 << 16) | (0xff << 8) | (raw & 0xff);
        let exit = (0xe300 << 48) | (7 << 16) | 0xf;
        let insts = [mov(0), mov(1), mov(2), mov(3), raw, sts, exit, 0, 0];

        let accessor = HalfAccessor {
            // Each group of three instructions follows a scheduling word.
            code: insts
                .chunks(3)
                .flat_map(|group| [&[0], group].concat())
                .collect(),
            float16,
        };
        let options = TranslationOptions {
            target_language,
            flags: TranslationFlags::COMPUTE,
            ..Default::default()
        };
        translator::create_context(0, Box::new(accessor), options).translate(false)
    }

    fn compile(raw: u64, float16: bool) -> SpirvModule {
        let program = translate(raw, float16, TargetLanguage::Spirv);
        SpirvModule::new(&program.binary_code.expect("spirv"))
    }

    fn to_f64(width: u32, bits: u32) -> f64 {
        if width == 32 {
            return f64::from(f32::from_bits(bits));
        }
        let mantissa = f64::from(bits & 0x3ff);
        let magnitude = match (bits >> 10) & 0x1f {
            0 => mantissa * 2f64.powi(-24),
            31 if mantissa == 0.0 => f64::INFINITY,
            31 => f64::NAN,
            exponent => (1024.0 + mantissa) * 2f64.powi(exponent as i32 - 25),
        };
        if bits & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }

    /// Rounds to the nearest value of the width, or to the even one of two.
    fn from_f64(width: u32, value: f64) -> u32 {
        if width == 32 {
            return (value as f32).to_bits();
        }
        let sign = u32::from(value.is_sign_negative()) << 15;
        let magnitude = value.abs();
        if value.is_nan() {
            return 0x7e00;
        }
        if magnitude >= 65520.0 {
            return sign | 0x7c00;
        }
        // The top bit of the mantissa of a normal adds one to the exponent field.
        let exponent = ((magnitude.to_bits() >> 52) as i32 - 1023).max(-14);
        let mantissa = (magnitude * 2f64.powi(10 - exponent)).round_ties_even() as u32;
        sign | ((((exponent + 14) as u32) << 10) + mantissa)
    }

    /// Makes all NaNs of a packed pair the same, as arithmetic does not specify their bits.
    fn with_one_nan(packed: u32) -> u32 {
        let lane = |half: u32| {
            if half & 0x7fff > 0x7c00 { 0x7e00 } else { half }
        };
        lane(packed & 0xffff) | (lane(packed >> 16) << 16)
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Scalar {
        Bool,
        Int,
        Float(u32),
    }

    impl Scalar {
        fn width(self) -> u32 {
            match self {
                Self::Bool => panic!("bool has no width"),
                Self::Int => 32,
                Self::Float(width) => width,
            }
        }
    }

    /// The type of a value, with its number of lanes.
    type Type = (Scalar, usize);

    const U32: Type = (Scalar::Int, 1);
    const F32: Type = (Scalar::Float(32), 1);
    const F16X2: Type = (Scalar::Float(16), 2);
    const F32X2: Type = (Scalar::Float(32), 2);

    const OP_EXT_INST: u32 = 12;
    const OP_F_ADD: u32 = 129;
    const OP_F_MUL: u32 = 133;

    const GLSL_FMA: u32 = 50;
    const GLSL_PACK_HALF: u32 = 58;
    const GLSL_UNPACK_HALF: u32 = 62;

    /// A value, with one word per lane.
    #[derive(Debug, Clone)]
    struct Value {
        ty: Type,
        lanes: Vec<u32>,
    }

    impl Value {
        fn float(&self, lane: usize) -> f64 {
            let Scalar::Float(width) = self.ty.0 else {
                panic!("not a float: {self:?}");
            };
            to_f64(width, self.lanes[lane])
        }

        /// The bits of all lanes, the first one lowest.
        fn bits(&self) -> u64 {
            let width = self.ty.0.width();
            self.lanes
                .iter()
                .rev()
                .fold(0, |bits, &lane| (bits << width) | u64::from(lane))
        }
    }

    /// A module whose straight-line code can run, to compare what it computes.
    ///
    /// It keeps subnormals and rounds to the nearest even.
    struct SpirvModule {
        /// Words of each instruction, with only the opcode in the first one.
        insts: Vec<Vec<u32>>,
        types: HashMap<u32, Type>,
    }

    impl SpirvModule {
        fn new(spv: &[u8]) -> Self {
            let words: Vec<u32> = spv
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut insts = Vec::new();
            let mut types = HashMap::new();
            let mut rest = &words[5..];
            while let Some(&first) = rest.first() {
                let (inst, next) = rest.split_at((first >> 16) as usize);
                let mut inst = inst.to_vec();
                inst[0] &= 0xffff;
                match inst[..] {
                    [20, id] => {
                        types.insert(id, (Scalar::Bool, 1));
                    }
                    [21, id, 32, _] => {
                        types.insert(id, U32);
                    }
                    [22, id, width] => {
                        types.insert(id, (Scalar::Float(width), 1));
                    }
                    [23, id, component, count] => {
                        types.insert(id, (types[&component].0, count as usize));
                    }
                    _ => {}
                }
                insts.push(inst);
                rest = next;
            }
            Self { insts, types }
        }

        /// Counts the additions, multiplications and fused multiply-adds of a type.
        fn count_arithmetic(&self, ty: Type) -> usize {
            self.insts
                .iter()
                .filter(|i| {
                    matches!(i[0], OP_F_ADD | OP_F_MUL) || (i[0] == OP_EXT_INST && i[4] == GLSL_FMA)
                })
                .filter(|i| self.types.get(&i[1]) == Some(&ty))
                .count()
        }

        /// Counts `PackHalf2x16` and `UnpackHalf2x16`.
        fn count_conversions(&self) -> usize {
            self.insts
                .iter()
                .filter(|i| i[0] == OP_EXT_INST)
                .filter(|i| matches!(i[4], GLSL_PACK_HALF | GLSL_UNPACK_HALF))
                .count()
        }

        /// Whether there is an `OpCapability Float16`.
        fn declares_float16(&self) -> bool {
            self.insts.iter().any(|i| i[..] == [17, 9])
        }

        fn has_float16_type(&self) -> bool {
            self.types.values().any(|ty| ty.0 == Scalar::Float(16))
        }

        /// Runs the entry point and returns the word that it stores in shared memory.
        fn run(&self, inputs: [u32; 4]) -> u32 {
            let mut values: HashMap<u32, Value> = HashMap::new();
            // The last index of each access chain, which is the input word for `c[1]`.
            let mut pointers: HashMap<u32, usize> = HashMap::new();
            let mut locals: HashMap<u32, Value> = HashMap::new();
            let mut stored = None;

            for inst in &self.insts {
                match inst[..] {
                    // Debug information, modes and types, then functions, variables,
                    // decorations, labels and the return.
                    [
                        3 | 5 | 6 | 10 | 11 | 14..=33 | 54 | 56 | 59 | 71 | 72 | 248 | 253,
                        ..,
                    ] => {}
                    // OpStore
                    [62, pointer, value, ..] => {
                        let value = values[&value].clone();
                        if pointers.contains_key(&pointer) {
                            assert_eq!(value.ty, U32);
                            assert!(stored.replace(value.lanes[0]).is_none());
                        } else {
                            locals.insert(pointer, value);
                        }
                    }
                    // OpAccessChain
                    [65, _, id, _, .., last] => {
                        pointers.insert(id, values[&last].lanes[0] as usize);
                    }
                    // OpLoad
                    [61, ty, id, pointer, ..] => {
                        let value = locals.get(&pointer).cloned().unwrap_or_else(|| Value {
                            ty: self.types[&ty],
                            lanes: vec![inputs[pointers[&pointer]]],
                        });
                        assert_eq!(value.ty, self.types[&ty]);
                        values.insert(id, value);
                    }
                    [opcode, ty, id, ref args @ ..] => {
                        let ty = self.types[&ty];
                        let lanes = evaluate(opcode, ty, args, &values);
                        assert_eq!(lanes.len(), ty.1, "{inst:?}");
                        values.insert(id, Value { ty, lanes });
                    }
                    _ => panic!("unexpected instruction {inst:?}"),
                }
            }
            stored.expect("stored word")
        }
    }

    /// Computes the lanes of a result.
    fn evaluate(opcode: u32, ty: Type, args: &[u32], values: &HashMap<u32, Value>) -> Vec<u32> {
        let operand = |arg: usize| &values[&args[arg]];
        // An operand that must have the type of the result.
        let same = |arg: usize| {
            assert_eq!(operand(arg).ty, ty, "operand {arg} of opcode {opcode}");
            operand(arg)
        };
        // Arithmetic that rounds once, on the operands from `first`.
        let float = |first: usize, f: fn(&[f64]) -> f64| -> Vec<u32> {
            (0..ty.1)
                .map(|lane| {
                    let lane: Vec<f64> = (first..args.len()).map(|i| same(i).float(lane)).collect();
                    from_f64(ty.0.width(), f(&lane))
                })
                .collect()
        };
        // Changes to the sign, which keep the other bits.
        let sign = |arg: usize, f: fn(u32, u32) -> u32| -> Vec<u32> {
            let top = 1 << (ty.0.width() - 1);
            same(arg).lanes.iter().map(|&bits| f(bits, top)).collect()
        };

        match opcode {
            // OpConstantTrue, OpConstantFalse, OpConstant
            41 => vec![1],
            42 => vec![0],
            43 => vec![args[0]],
            // OpConstantComposite, OpCompositeConstruct
            44 | 80 => (0..args.len()).map(|i| operand(i).lanes[0]).collect(),
            // OpVectorShuffle
            79 => args[2..]
                .iter()
                .map(|&lane| same(0).lanes[lane as usize])
                .collect(),
            // OpCompositeExtract
            81 => vec![operand(0).lanes[args[1] as usize]],
            // OpBitcast
            124 => {
                let (bits, width) = (operand(0).bits(), ty.0.width());
                (0..ty.1)
                    .map(|lane| ((bits >> (lane as u32 * width)) & ((1 << width) - 1)) as u32)
                    .collect()
            }
            // OpFNegate
            127 => sign(0, |bits, top| bits ^ top),
            OP_F_ADD => float(0, |v| v[0] + v[1]),
            OP_F_MUL => float(0, |v| v[0] * v[1]),
            // OpSelect
            169 => (0..ty.1)
                .map(|i| same(if operand(0).lanes[i] == 0 { 2 } else { 1 }).lanes[i])
                .collect(),
            // OpFOrdLessThan
            184 => (0..ty.1)
                .map(|i| u32::from(operand(0).float(i) < operand(1).float(i)))
                .collect(),
            // OpBitwiseOr, OpBitwiseAnd
            197 => vec![same(0).lanes[0] | same(1).lanes[0]],
            199 => vec![same(0).lanes[0] & same(1).lanes[0]],
            // OpBitFieldInsert
            201 => {
                let [offset, count] = [2, 3].map(|i| operand(i).lanes[0]);
                let mask = ((1 << count) - 1) << offset;
                let insert = same(1).lanes[0] << offset;
                vec![(same(0).lanes[0] & !mask) | (insert & mask)]
            }
            OP_EXT_INST => match args[1] {
                // FAbs
                4 => sign(2, |bits, top| bits & !top),
                GLSL_FMA => float(2, |v| v[0].mul_add(v[1], v[2])),
                GLSL_PACK_HALF => {
                    assert_eq!(operand(2).ty, F32X2);
                    let half = |lane| from_f64(16, operand(2).float(lane));
                    vec![half(0) | (half(1) << 16)]
                }
                GLSL_UNPACK_HALF => {
                    let bits = operand(2).lanes[0];
                    [bits & 0xffff, bits >> 16]
                        .map(|half| from_f64(32, to_f64(16, half)))
                        .to_vec()
                }
                // NMin, NMax
                79 => float(2, |v| v[0].min(v[1])),
                80 => float(2, |v| v[0].max(v[1])),
                number => panic!("unexpected extended instruction {number}"),
            },
            _ => panic!("unexpected opcode {opcode}"),
        }
    }

    #[test]
    fn eligible_forms_use_native_f16_vectors() {
        for form in &FORMS {
            let formats: &[u64] = if form.has_format {
                &[0, FMT_MRG_H0, FMT_MRG_H1]
            } else {
                &[0]
            };
            for format in formats {
                let raw = form.raw | format;
                let module = compile(raw, true);
                assert!(module.declares_float16(), "{raw:#x}");
                assert_eq!(module.count_conversions(), 0, "{raw:#x}");
                assert_eq!(module.count_arithmetic(F16X2), 1, "{raw:#x}");
                assert_eq!(module.count_arithmetic(F32), 0, "{raw:#x}");
                assert_eq!(module.count_arithmetic(F32X2), 0, "{raw:#x}");
            }
        }
    }

    #[test]
    fn modifiers_apply_to_their_operands() {
        for form in &FORMS {
            let check = |bits: u64, flags: Half2Flags| {
                let raw = form.raw | bits;
                let operations = emitted(form.raw, bits, true, TargetLanguage::Spirv);
                assert_eq!(opcodes(&operations), [form.inst, Instruction::COPY]);
                let mut sources = form.operands(raw);
                sources.push(const_val(flags.bits() as i32));
                assert_eq!(operations[0].sources, sources, "{raw:#x}");
                assert_eq!(operations[1].dest().copied(), Some(get_dest(3)), "{raw:#x}");
                assert_eq!(
                    operations[1].sources[0],
                    *operations[0].dest().expect("dest")
                );
            };

            let base = form.flags(None);
            check(0, base);
            for &(operand, shift) in form.swizzles {
                check(2 << shift, form.flags(Some((operand, [0, 0]))));
                check(3 << shift, form.flags(Some((operand, [1, 1]))));
            }
            for &(bit, modifier) in form.modifiers {
                let flags = Half2Flags::from_bits(base.bits() | modifier.bits());
                check(1 << bit, flags);
            }
            let all = |f: fn(&(u32, Half2Flags)) -> u64| {
                form.modifiers.iter().fold(0, |bits, m| bits | f(m))
            };
            let flags = u64::from(base.bits()) | all(|m| u64::from(m.1.bits()));
            // Both bits of the flush mode together are not a mode.
            if form.modifiers.iter().filter(|m| m.1 == FLUSH).count() == 1 {
                check(all(|m| 1 << m.0), Half2Flags::from_bits(flags as u32));
            }
        }
    }

    #[test]
    fn other_forms_use_fp32_lanes() {
        let mut cases = vec![HADD2_C, HFMA2_C, HFMA2_RC, HMUL2_C];
        for form in &FORMS {
            cases.extend(
                form.swizzles
                    .iter()
                    .map(|(_, shift)| form.raw | (1 << shift)),
            );
            if form.has_format {
                cases.push(form.raw | FMT_F32);
            }
        }
        for raw in cases {
            let spirv = opcodes(&emitted(raw, 0, true, TargetLanguage::Spirv));
            assert!(!spirv.iter().copied().any(is_half2), "{raw:#x}");
            let legacy = opcodes(&emitted(raw, 0, false, TargetLanguage::Spirv));
            assert_eq!(spirv, legacy, "{raw:#x}");

            let module = compile(raw, true);
            assert!(!module.declares_float16(), "{raw:#x}");
            assert!(!module.has_float16_type(), "{raw:#x}");
        }
    }

    #[test]
    fn other_hosts_use_fp32_lanes() {
        for form in &FORMS {
            let raw = form.raw;
            let legacy = opcodes(&emitted(raw, 0, false, TargetLanguage::Spirv));
            assert!(!legacy.iter().copied().any(is_half2), "{raw:#x}");
            let packs = legacy.iter().filter(|&&i| i == Instruction::PACK_HALF_2X16);
            assert_eq!(packs.count(), 1, "{raw:#x}");
            let module = compile(raw, false);
            assert!(!module.declares_float16(), "{raw:#x}");
            assert!(!module.has_float16_type(), "{raw:#x}");
            assert!(module.count_conversions() > 0, "{raw:#x}");

            // The GLSL backend does not implement the packed operations.
            for float16 in [true, false] {
                let glsl = opcodes(&emitted(raw, 0, float16, TargetLanguage::Glsl));
                assert_eq!(glsl, legacy, "{raw:#x}");
            }
            let program = translate(raw, true, TargetLanguage::Glsl);
            let code = program.code.expect("glsl");
            assert!(code.contains("packHalf2x16"), "{raw:#x}");
        }

        // A context without an accessor has no host to ask.
        assert!(!EmitterContext::new().supports_shader_float16());
    }

    #[test]
    fn native_results_match_the_fp32_lanes() {
        for form in &FORMS {
            let mut variants = vec![0];
            for (_, shift) in form.swizzles {
                variants.extend([2 << shift, 3 << shift]);
            }
            // The FP32 lanes do not flush subnormals.
            let modifiers = form.modifiers.iter().filter(|m| m.1 != FLUSH);
            let modifiers: Vec<u64> = modifiers.map(|m| 1 << m.0).collect();
            variants.extend(&modifiers);
            let all = modifiers.iter().fold(0, |all, bits| all | bits);
            variants.push(all);
            if form.has_format {
                variants.extend([FMT_MRG_H0, FMT_MRG_H1, all | FMT_MRG_H0, all | FMT_MRG_H1]);
            }

            for bits in variants {
                let raw = form.raw | bits;
                let native = compile(raw, true);
                assert!(native.declares_float16(), "{raw:#x}");
                let legacy = compile(raw, false);
                for i in HALVES {
                    for j in HALVES {
                        let inputs = [
                            i | (j << 16),
                            j | (i << 16),
                            i | (0x3555 << 16),
                            0xbe01 | (j << 16),
                        ];
                        assert_eq!(
                            with_one_nan(native.run(inputs)),
                            with_one_nan(legacy.run(inputs)),
                            "{inputs:x?} with {raw:#x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn merges_take_their_half_of_the_result() {
        const LOW: u32 = 0xffff;
        for form in FORMS.iter().filter(|form| form.has_format) {
            // The destination is `R3`, then also `A`.
            for rd in [3, 0] {
                let run = |format: u64, inputs: [u32; 4]| {
                    compile((form.raw & !0xff) | rd | format, true).run(inputs)
                };
                // The kept half has a NaN, and the halves of the result differ.
                for (format, a, kept) in [
                    (FMT_MRG_H0, (NAN << 16) | 0x3c00, !LOW),
                    (FMT_MRG_H1, (0x3c00 << 16) | NAN, LOW),
                ] {
                    let old = NAN | (NAN << 16);
                    let inputs = [a, 0x4200_4000, 0x3800_4400, old];
                    let packed = run(0, inputs);
                    assert_ne!(packed & LOW, packed >> 16);
                    let merged = run(format, inputs);
                    let old = inputs[rd as usize];
                    assert_eq!(merged & kept, old & kept, "{:#x}", form.raw);
                    assert_eq!(merged & !kept, packed & !kept, "{:#x}", form.raw);
                }
            }
        }

        // `(1.0, 2.0) + (2.0, 3.0)` is `(3.0, 5.0)`.
        let inputs = [0x4000_3c00, 0x4200_4000, 0, 0x7e2a_7e2b];
        assert_eq!(compile(HADD2_R, true).run(inputs), 0x4500_4200);
        let merge_h0 = compile(HADD2_R | FMT_MRG_H0, true);
        assert_eq!(merge_h0.run(inputs), 0x7e2a_4200);
        let merge_h1 = compile(HADD2_R | FMT_MRG_H1, true);
        assert_eq!(merge_h1.run(inputs), 0x4500_7e2b);
    }

    #[test]
    fn merges_emit_no_conversions() {
        let emitted = |format| {
            let mut operations = emitted(HMUL2_R | format, 0, true, TargetLanguage::Spirv);
            operations.remove(0);
            opcodes(&operations)
        };
        assert_eq!(
            emitted(FMT_MRG_H0),
            [Instruction::BITFIELD_INSERT, Instruction::COPY]
        );
        assert_eq!(
            emitted(FMT_MRG_H1),
            [
                Instruction::BITWISE_AND,
                Instruction::BITWISE_AND,
                Instruction::BITWISE_OR,
                Instruction::COPY
            ]
        );
    }

    #[test]
    fn immediates_keep_their_bits() {
        for raw in [HADD2_I, HFMA2_I, HMUL2_I] {
            let raw = raw & !imm10(0x3ff, 0x3ff);
            for h0 in 0..0x400 {
                // Every value is once in each half.
                let h1 = (h0 * 5 + 1) & 0x3ff;
                let operations = emitted(raw | imm10(h0, h1), 0, true, TargetLanguage::Spirv);
                // The immediates lack the lowest six bits of the halves.
                let expected = ((h1 << 22) | (h0 << 6)) as u32;
                assert_eq!(operations[0].sources[1], const_val(expected as i32));
            }
        }
        for imm in [0x7e2a_0001_u32, 0xffff_83ff, 0x0400_fc00] {
            for raw in [HADD2_32I, HMUL2_32I] {
                let raw = (raw & !IMM32) | (u64::from(imm) << 20);
                let operations = emitted(raw, 0, true, TargetLanguage::Spirv);
                assert_eq!(operations[0].sources[1], const_val(imm as i32));
            }
        }

        let ones = [0x3c00_3c00, 0, 0x8000_8000, 0x8000_8000];
        // `(1.0, -1.5)`.
        assert_eq!(compile(HMUL2_I, true).run(ones), 0xbe00_3c00);
        assert_eq!(compile(HFMA2_I, true).run(ones), 0xbe00_3c00);
        // `1.0 + (1.0, -1.5)`.
        assert_eq!(compile(HADD2_I, true).run(ones), 0xb800_4000);
        // `(4.0, 2.0)`.
        assert_eq!(compile(HMUL2_32I, true).run(ones), 0x4000_4400);
        assert_eq!(compile(HFMA2_32I, true).run(ones), 0x4000_4400);
        // `1.0 + (4.0, 2.0)`.
        assert_eq!(compile(HADD2_32I, true).run(ones), 0x4200_4500);
    }

    #[test]
    fn flush_modes_clear_subnormals() {
        // `a + -0.0`, `a * 1.0` and `a * 1.0 + -0.0` keep the sign of `a`.
        let add = [0x83ff_0001, 0x8000_8000, 0, 0];
        let mul = [0x83ff_0001, 0x3c00_3c00, 0x8000_8000, 0];
        for (raw, flushes, inputs) in [
            (HADD2_R, &[1 << 39][..], add),
            (HFMA2_R, &[1 << 37, 2 << 37][..], mul),
            (HMUL2_R, &[1 << 39, 2 << 39][..], mul),
        ] {
            assert_eq!(compile(raw, true).run(inputs), 0x83ff_0001, "{raw:#x}");
            for flush in flushes {
                let module = compile(raw | flush, true);
                assert_eq!(module.run(inputs), 0x8000_0000, "{raw:#x} {flush:#x}");
            }
        }
        // `0.5` makes the smallest normals subnormal, so only the result is flushed.
        let halved = [0x0400_8400, 0x3800_3800, 0, 0];
        assert_eq!(compile(HMUL2_R, true).run(halved), 0x0200_8200);
        assert_eq!(compile(HMUL2_R | (1 << 39), true).run(halved), 0x0000_8000);
    }

    const FMUL_R: u64 = (0x5c68 << 48) | BASE | REG_B;
    const FMUL_I: u64 = (0x3868 << 48) | BASE;
    const FMUL_C: u64 = (0x4c68 << 48) | BASE | CBUF;
    const FMUL_32I: u64 = (0x1e00 << 48) | BASE;
    const FFMA_R: u64 = (0x5980 << 48) | BASE | REG_B | REG_C;
    const FFMA_I: u64 = (0x3280 << 48) | BASE | REG_C;
    const FFMA_C: u64 = (0x4980 << 48) | BASE | CBUF | REG_C;
    const FFMA_RC: u64 = (0x5180 << 48) | BASE | CBUF | REG_C;
    const FFMA_32I: u64 = (0x0c00 << 48) | BASE;

    /// Runs the IR of an instruction and returns `R3`.
    fn run_emitted(raw: u64, inputs: &[(Operand, f32)]) -> f32 {
        let operations = emitted(raw, 0, false, TargetLanguage::Spirv);
        let nodes: Vec<IrNode> = operations.into_iter().map(IrNode::Op).collect();
        let inputs = inputs.iter();
        let mut values: Values = inputs.map(|&(key, value)| (key, value.to_bits())).collect();
        interpreter::run(&nodes, &mut values);
        f32::from_bits(values[&get_dest(3)])
    }

    /// Checks that two values are equal, including the sign of zero, or both NaN.
    fn assert_same(value: f32, expected: f32, case: &str) {
        let is_same = value.to_bits() == expected.to_bits() || value.is_nan() && expected.is_nan();
        assert!(is_same, "{value} instead of {expected} for {case}");
    }

    #[test]
    fn fmz_makes_products_with_zero_zero() {
        const VALUES: [f32; 7] = [
            0.0,
            -0.0,
            1.5,
            -2.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let [a, b, c] = [0, 1, 2].map(|index| register(index, RegisterType::Gpr));
        let constant = cbuf(1, 1);
        let unused = get_dest(3);
        // The instruction, the lowest bit of `.FMZ`, the second factor and the addend.
        for (raw, shift, factor, addend) in [
            (FMUL_R, 44, b, None),
            (FMUL_C, 44, constant, None),
            (FFMA_R, 53, b, Some(c)),
            (FFMA_C, 53, constant, Some(c)),
            (FFMA_RC, 53, c, Some(constant)),
        ] {
            for (x, y) in VALUES.iter().flat_map(|&x| VALUES.map(|y| (x, y))) {
                let inputs = [(a, x), (factor, y), (addend.unwrap_or(unused), 3.0)];
                let case = format!("{x} * {y} with {raw:#x}");
                let product = addend.map_or(x * y, |_| x.mul_add(y, 3.0));
                for other_mode in [0, 1] {
                    let res = run_emitted(raw | (other_mode << shift), &inputs);
                    assert_same(res, product, &case);
                }
                let expected = match addend {
                    _ if x != 0.0 && y != 0.0 => product,
                    Some(_) => 3.0,
                    None => 0.0,
                };
                assert_same(run_emitted(raw | (2 << shift), &inputs), expected, &case);
            }
        }
    }

    #[test]
    fn fmz_needs_no_check_for_constant_factors() {
        let [a, c, rd] = [0, 2, 3].map(|index| register(index, RegisterType::Gpr));
        // The instruction, its immediate for `2.0`, the lowest bit of `.FMZ`, the addend.
        for (raw, two, shift, addend) in [
            (FMUL_I, 0x40000 << 20, 44, None),
            (FMUL_32I, 0x4000_0000 << 20, 53, None),
            (FFMA_I, 0x40000 << 20, 53, Some(c)),
            (FFMA_32I, 0x4000_0000 << 20, 53, Some(rd)),
        ] {
            let fmz = 2 << shift;
            let opcodes_of = |raw| opcodes(&emitted(raw, 0, false, TargetLanguage::Spirv));
            assert_eq!(opcodes_of(raw | two | fmz), opcodes_of(raw | two));
            for value in [0.0, 1.5, f32::INFINITY, f32::NAN] {
                let inputs = [(a, value), (addend.unwrap_or(rd), 3.0)];
                let sum = value.mul_add(2.0, addend.map_or(0.0, |_| 3.0));
                let case = format!("{value} with {raw:#x}");
                assert_same(run_emitted(raw | two | fmz, &inputs), sum, &case);

                // Zero is still checked.
                let sum = addend.map_or(0.0, |_| 3.0);
                assert_same(run_emitted(raw | fmz, &inputs), sum, &case);
            }
        }
    }
}
