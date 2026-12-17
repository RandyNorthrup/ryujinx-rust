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
use crate::decoders::operand_enums::{HalfSwizzle, MultiplyScale, OFmt};
use crate::ir::{Instruction, Operand};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::set_fp_zn_flags;
use super::inst_emit_helper::{
    get_dest, get_half_packed, get_half_src_cbuf, get_half_src_imm10, get_half_src_imm32,
    get_half_src_reg, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_float, set_dest,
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
    );
}

// =======================================================================
// HADD2 (FP16x2 add)
// =======================================================================

pub fn hadd2_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstHadd2R>() };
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
) {
    let is_fp64 = fp_type == Instruction::FP64;
    let src_b = context.fp_negate_cond(src_b, negate_b, fp_type);
    let src_c = context.fp_negate_cond(src_c, negate_c, fp_type);
    let fma = context.fp_fused_multiply_add(src_a, src_b, src_c, fp_type);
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
) {
    let is_fp64 = fp_type == Instruction::FP64;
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
    let res = context.fp_saturate_cond(mul, saturate, fp_type);
    set_dest(context, res, rd, is_fp64);
    set_fp_zn_flags(context, res, write_cc, fp_type);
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
