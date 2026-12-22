// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Conversion instruction emitters (F2F, F2I, I2F, I2I and encoding variants).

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
    InstF2fC, InstF2fI, InstF2fR, InstF2iC, InstF2iI, InstF2iR, InstI2fC, InstI2fI, InstI2fR,
    InstI2iC, InstI2iI, InstI2iR,
};
use crate::decoders::operand_enums::{
    ByteSel, DstFmt, IDstFmt, ISrcDstFmt, ISrcFmt, IntegerRound, RoundMode2,
};
use crate::ir::{Instruction, Operand};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::{
    get_int_max_dst, get_int_max_src_dst, get_int_min_dst, get_int_min_src_dst, set_zn_flags,
};
use super::inst_emit_helper::{
    get_dest, get_dest2, get_half_unpacked, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_float,
    imm20_to_sint,
};

// =======================================================================
// F2F (Float to Float)
// =======================================================================

pub fn f2f_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstF2fR>() };
    let src = unpack_reg(context, op.src_fmt(), op.sh(), op.src_b() as i32);
    emit_f2f(
        context,
        op.src_fmt(),
        op.dst_fmt(),
        op.round_mode(),
        src,
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
        op.sat(),
    );
}

pub fn f2f_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstF2fI>() };
    let src = unpack_imm(
        context,
        op.src_fmt(),
        op.sh(),
        imm20_to_float(op.imm20() as i32),
    );
    emit_f2f(
        context,
        op.src_fmt(),
        op.dst_fmt(),
        op.round_mode(),
        src,
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
        op.sat(),
    );
}

pub fn f2f_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstF2fC>() };
    let src = unpack_cbuf(
        context,
        op.src_fmt(),
        op.sh(),
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
    );
    emit_f2f(
        context,
        op.src_fmt(),
        op.dst_fmt(),
        op.round_mode(),
        src,
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
        op.sat(),
    );
}

// =======================================================================
// F2I (Float to Integer)
// =======================================================================

pub fn f2i_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstF2iR>() };
    let src = unpack_reg(context, op.src_fmt(), op.sh(), op.src_b() as i32);
    emit_f2i(
        context,
        op.src_fmt(),
        op.i_dst_fmt(),
        op.round_mode(),
        src,
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
    );
}

pub fn f2i_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstF2iI>() };
    let src = unpack_imm(
        context,
        op.src_fmt(),
        op.sh(),
        imm20_to_float(op.imm20() as i32),
    );
    emit_f2i(
        context,
        op.src_fmt(),
        op.i_dst_fmt(),
        op.round_mode(),
        src,
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
    );
}

pub fn f2i_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstF2iC>() };
    let src = unpack_cbuf(
        context,
        op.src_fmt(),
        op.sh(),
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
    );
    emit_f2i(
        context,
        op.src_fmt(),
        op.i_dst_fmt(),
        op.round_mode(),
        src,
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
    );
}

// =======================================================================
// I2F (Integer to Float)
// =======================================================================

pub fn i2f_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstI2fR>() };
    let src = get_src_reg(context, op.src_b() as i32, false);
    emit_i2f(
        context,
        op.i_src_fmt(),
        op.dst_fmt(),
        src,
        op.byte_sel(),
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
    );
}

pub fn i2f_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstI2fI>() };
    let src = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_i2f(
        context,
        op.i_src_fmt(),
        op.dst_fmt(),
        src,
        op.byte_sel(),
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
    );
}

pub fn i2f_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstI2fC>() };
    let src = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_i2f(
        context,
        op.i_src_fmt(),
        op.dst_fmt(),
        src,
        op.byte_sel(),
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
    );
}

// =======================================================================
// I2I (Integer to Integer)
// =======================================================================

pub fn i2i_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstI2iR>() };
    let src = get_src_reg(context, op.src_b() as i32, false);
    emit_i2i(
        context,
        op.i_src_fmt(),
        op.i_dst_fmt(),
        src,
        op.byte_sel(),
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
        op.sat(),
        op.write_cc(),
    );
}

pub fn i2i_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstI2iI>() };
    let src = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_i2i(
        context,
        op.i_src_fmt(),
        op.i_dst_fmt(),
        src,
        op.byte_sel(),
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
        op.sat(),
        op.write_cc(),
    );
}

pub fn i2i_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstI2iC>() };
    let src = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_i2i(
        context,
        op.i_src_fmt(),
        op.i_dst_fmt(),
        src,
        op.byte_sel(),
        op.dest() as i32,
        op.abs_b(),
        op.neg_b(),
        op.sat(),
        op.write_cc(),
    );
}

// =======================================================================
// Private helpers
// =======================================================================

pub(crate) fn emit_f2f(
    context: &mut EmitterContext,
    src_type: DstFmt,
    dst_type: DstFmt,
    rounding_mode: IntegerRound,
    src: Operand,
    rd: i32,
    absolute: bool,
    negate: bool,
    saturate: bool,
) {
    let fp_type = to_inst_fp_type(src_type);
    let mut src_b = context.fp_abs_neg(src, absolute, negate, fp_type);

    if src_type == dst_type {
        src_b = match rounding_mode {
            IntegerRound::Round => context.fp_round(src_b, fp_type),
            IntegerRound::Floor => context.fp_floor(src_b, fp_type),
            IntegerRound::Ceil => context.fp_ceiling(src_b, fp_type),
            IntegerRound::Trunc => context.fp_truncate(src_b, fp_type),
            IntegerRound::Pass | IntegerRound::Unknown(_) => src_b,
        };
    }

    // `read_fp` unpacks `F16` into `F32` and `write_fp` repacks `F32` to `F16`,
    // so both `F16` and `F32` have an effective IR width of FP32.
    let eff_src_f64 = src_type == DstFmt::F64;
    let eff_dst_f64 = dst_type == DstFmt::F64;
    if !eff_src_f64 && eff_dst_f64 {
        src_b = context.fp32_convert_to_fp64(src_b);
    } else if eff_src_f64 && !eff_dst_f64 {
        src_b = context.fp64_convert_to_fp32(src_b);
    }

    src_b = context.fp_saturate_cond(src_b, saturate, to_inst_fp_type(dst_type));

    write_fp(context, dst_type, src_b, rd);
}

pub(crate) fn emit_f2i(
    context: &mut EmitterContext,
    src_type: DstFmt,
    dst_type: IDstFmt,
    rounding_mode: RoundMode2,
    src: Operand,
    rd: i32,
    absolute: bool,
    negate: bool,
) {
    if matches!(dst_type, IDstFmt::U64) {
        context.log("Unimplemented 64-bits F2I.");
    }

    let fp_type = to_inst_fp_type(src_type);
    let is_signed_int = matches!(dst_type, IDstFmt::S16 | IDstFmt::S32 | IDstFmt::S64);
    let is_small_int = matches!(dst_type, IDstFmt::U16 | IDstFmt::S16);

    let mut src_b = context.fp_abs_neg(src, absolute, negate, fp_type);

    src_b = match rounding_mode {
        RoundMode2::Round => context.fp_round(src_b, fp_type),
        RoundMode2::Floor => context.fp_floor(src_b, fp_type),
        RoundMode2::Ceil => context.fp_ceiling(src_b, fp_type),
        RoundMode2::Trunc => context.fp_truncate(src_b, fp_type),
    };

    if !is_signed_int {
        let c0 = if src_type == DstFmt::F64 {
            context.pack_double_2x32_literal(0.0)
        } else {
            emitter_context::const_f(0.0)
        };
        src_b = context.fp_maximum(src_b, c0, fp_type);
    }

    src_b = if src_type == DstFmt::F64 {
        if is_signed_int {
            context.fp64_convert_to_s32(src_b)
        } else {
            context.fp64_convert_to_u32(src_b)
        }
    } else if is_signed_int {
        context.fp32_convert_to_s32(src_b)
    } else {
        context.fp32_convert_to_u32(src_b)
    };

    if is_small_int {
        #[allow(clippy::cast_possible_truncation)]
        let min = get_int_min_dst(dst_type) as i32;
        #[allow(clippy::cast_possible_truncation)]
        let max = get_int_max_dst(dst_type) as i32;

        src_b = if is_signed_int {
            context.i_clamp_s32(
                src_b,
                emitter_context::const_val(min),
                emitter_context::const_val(max),
            )
        } else {
            context.i_clamp_u32(
                src_b,
                emitter_context::const_val(min),
                emitter_context::const_val(max),
            )
        };
    }

    context.copy_to(get_dest(rd), src_b);
}

pub(crate) fn emit_i2f(
    context: &mut EmitterContext,
    src_type: ISrcFmt,
    dst_type: DstFmt,
    src: Operand,
    byte_sel: ByteSel,
    rd: i32,
    absolute: bool,
    negate: bool,
) {
    let is_signed_int = matches!(
        src_type,
        ISrcFmt::S8 | ISrcFmt::S16 | ISrcFmt::S32 | ISrcFmt::S64
    );
    let is_small_int = matches!(
        src_type,
        ISrcFmt::U16 | ISrcFmt::S16 | ISrcFmt::U8 | ISrcFmt::S8
    );

    let mut src_b = src;

    if is_small_int {
        let size = if matches!(src_type, ISrcFmt::U16 | ISrcFmt::S16) {
            16
        } else {
            8
        };
        let offset = emitter_context::const_val(byte_sel as i32 * 8);
        let sz = emitter_context::const_val(size);

        src_b = if is_signed_int {
            context.bitfield_extract_s32(src_b, offset, sz)
        } else {
            context.bitfield_extract_u32(src_b, offset, sz)
        };
    }

    src_b = context.i_abs_neg(src_b, absolute, negate);

    src_b = if dst_type == DstFmt::F64 {
        if is_signed_int {
            context.i_convert_s32_to_fp64(src_b)
        } else {
            context.i_convert_u32_to_fp64(src_b)
        }
    } else if is_signed_int {
        context.i_convert_s32_to_fp32(src_b)
    } else {
        context.i_convert_u32_to_fp32(src_b)
    };

    write_fp(context, dst_type, src_b, rd);
}

fn emit_i2i(
    context: &mut EmitterContext,
    src_type: ISrcDstFmt,
    dst_type: ISrcDstFmt,
    mut src: Operand,
    byte_sel: ByteSel,
    rd: i32,
    absolute: bool,
    negate: bool,
    saturate: bool,
    write_cc: bool,
) {
    // Validate encoding: reject 64-bit / unknown variants
    if matches!(src_type, ISrcDstFmt::Unknown(_)) || matches!(dst_type, ISrcDstFmt::Unknown(_)) {
        context.log("Invalid I2I encoding.");
        return;
    }

    let src_is_signed = matches!(src_type, ISrcDstFmt::S8 | ISrcDstFmt::S16 | ISrcDstFmt::S32);
    let dst_is_signed = matches!(dst_type, ISrcDstFmt::S8 | ISrcDstFmt::S16 | ISrcDstFmt::S32);
    let src_is_small = matches!(
        src_type,
        ISrcDstFmt::U16 | ISrcDstFmt::S16 | ISrcDstFmt::U8 | ISrcDstFmt::S8
    );

    if src_is_small {
        let size = if matches!(src_type, ISrcDstFmt::U16 | ISrcDstFmt::S16) {
            16
        } else {
            8
        };
        let offset = emitter_context::const_val(byte_sel as i32 * 8);
        let sz = emitter_context::const_val(size);

        src = if src_is_signed {
            context.bitfield_extract_s32(src, offset, sz)
        } else {
            context.bitfield_extract_u32(src, offset, sz)
        };
    }

    src = context.i_abs_neg(src, absolute, negate);

    if saturate {
        #[allow(clippy::cast_possible_truncation)]
        let min = get_int_min_src_dst(dst_type) as i32;
        #[allow(clippy::cast_possible_truncation)]
        let max = get_int_max_src_dst(dst_type) as i32;

        src = if dst_is_signed {
            context.i_clamp_s32(
                src,
                emitter_context::const_val(min),
                emitter_context::const_val(max),
            )
        } else {
            context.i_clamp_u32(
                src,
                emitter_context::const_val(min),
                emitter_context::const_val(max),
            )
        };
    }

    context.copy_to(get_dest(rd), src);

    set_zn_flags(context, src, write_cc, false);
}

// -----------------------------------------------------------------------
// Source unpacking helpers
// -----------------------------------------------------------------------

fn unpack_reg(context: &mut EmitterContext, float_type: DstFmt, h: bool, reg: i32) -> Operand {
    match float_type {
        DstFmt::F32 => get_src_reg(context, reg, false),
        DstFmt::F16 => {
            let src = get_src_reg(context, reg, false);
            let halves = get_half_unpacked(
                context,
                src,
                crate::decoders::operand_enums::HalfSwizzle::F16,
            );
            if h { halves[1] } else { halves[0] }
        }
        DstFmt::F64 => get_src_reg(context, reg, true),
        DstFmt::Unknown(v) => {
            context.log(&format!("Unsupported float format {v:#x}."));
            get_src_reg(context, reg, false)
        }
    }
}

fn unpack_cbuf(
    context: &mut EmitterContext,
    float_type: DstFmt,
    h: bool,
    cbuf_slot: i32,
    cbuf_offset: i32,
) -> Operand {
    match float_type {
        DstFmt::F32 => get_src_cbuf(context, cbuf_slot, cbuf_offset, false),
        DstFmt::F16 => {
            let src = get_src_cbuf(context, cbuf_slot, cbuf_offset, false);
            let halves = get_half_unpacked(
                context,
                src,
                crate::decoders::operand_enums::HalfSwizzle::F16,
            );
            if h { halves[1] } else { halves[0] }
        }
        DstFmt::F64 => get_src_cbuf(context, cbuf_slot, cbuf_offset, true),
        DstFmt::Unknown(v) => {
            context.log(&format!("Unsupported float format {v:#x}."));
            get_src_cbuf(context, cbuf_slot, cbuf_offset, false)
        }
    }
}

fn unpack_imm(context: &mut EmitterContext, float_type: DstFmt, h: bool, imm: i32) -> Operand {
    match float_type {
        DstFmt::F32 => get_src_imm(context, imm, false),
        DstFmt::F16 => {
            let src = get_src_imm(context, imm, false);
            let halves = get_half_unpacked(
                context,
                src,
                crate::decoders::operand_enums::HalfSwizzle::F16,
            );
            if h { halves[1] } else { halves[0] }
        }
        DstFmt::F64 => get_src_imm(context, imm, true),
        DstFmt::Unknown(v) => {
            context.log(&format!("Unsupported float format {v:#x}."));
            get_src_imm(context, imm, false)
        }
    }
}

fn write_fp(context: &mut EmitterContext, fp_type: DstFmt, src_b: Operand, rd: i32) {
    match fp_type {
        DstFmt::F32 => {
            context.copy_to(get_dest(rd), src_b);
        }
        DstFmt::F16 => {
            let packed = context.pack_half_2x16(src_b, emitter_context::const_f(0.0));
            context.copy_to(get_dest(rd), packed);
        }
        DstFmt::F64 => {
            let lo = context.unpack_double_2x32_low(src_b);
            context.copy_to(get_dest(rd), lo);
            let hi = context.unpack_double_2x32_high(src_b);
            context.copy_to(get_dest2(rd), hi);
        }
        DstFmt::Unknown(v) => {
            context.log(&format!("Unsupported float format {v:#x}."));
            context.copy_to(get_dest(rd), src_b);
        }
    }
}

fn to_inst_fp_type(fmt: DstFmt) -> Instruction {
    if fmt == DstFmt::F64 {
        Instruction::FP64
    } else {
        Instruction::FP32
    }
}
