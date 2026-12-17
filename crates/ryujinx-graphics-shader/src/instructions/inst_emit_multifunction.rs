// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Multi-function unit (MUFU) and range-reduction (RRO) instruction emitters.

#![allow(dead_code, unsafe_code, missing_docs, clippy::cast_possible_wrap)]

use crate::decoders::inst_decoders::{InstMufu, InstRroC, InstRroI, InstRroR};
use crate::decoders::operand_enums::MufuOp;
use crate::ir::{Instruction, Operand};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_helper::{get_dest, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_float};

// -----------------------------------------------------------------------
// RRO -- range reduction operator (translated as simple move)
// -----------------------------------------------------------------------

/// RRO (register source).
pub fn rro_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstRroR>() };
    let src = get_src_reg(context, op.src_b() as i32, false);
    emit_rro(context, src, op.dest() as i32, op.abs_b(), op.neg_b());
}

/// RRO (immediate source).
pub fn rro_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstRroI>() };
    let src = get_src_imm(context, imm20_to_float(op.imm20() as i32), false);
    emit_rro(context, src, op.dest() as i32, op.abs_b(), op.neg_b());
}

/// RRO (constant-buffer source).
pub fn rro_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstRroC>() };
    let src = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_rro(context, src, op.dest() as i32, op.abs_b(), op.neg_b());
}

/// MUFU -- multi-function unit operations (sin, cos, rcp, rsq, etc.).
pub fn mufu(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstMufu>() };

    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let mut res = context.fp_abs_neg(src_a, op.abs_a(), op.neg_a(), Instruction::FP32);

    match op.mufu_op() {
        MufuOp::Cos => res = context.fp_cosine(res),
        MufuOp::Sin => res = context.fp_sine(res),
        MufuOp::Ex2 => res = context.fp_exponent_b2(res),
        MufuOp::Lg2 => res = context.fp_logarithm_b2(res),
        MufuOp::Rcp => res = context.fp_reciprocal(res, Instruction::FP32),
        MufuOp::Rsq => res = context.fp_reciprocal_square_root(res, Instruction::FP32),
        MufuOp::Rcp64h => {
            res = context.pack_double_2x32(emitter_context::const_val(0), res);
            let recip = context.fp_reciprocal(res, Instruction::FP64);
            res = context.unpack_double_2x32_high(recip);
        }
        MufuOp::Rsq64h => {
            res = context.pack_double_2x32(emitter_context::const_val(0), res);
            let rsqrt = context.fp_reciprocal_square_root(res, Instruction::FP64);
            res = context.unpack_double_2x32_high(rsqrt);
        }
        MufuOp::Sqrt => res = context.fp_square_root(res),
        MufuOp::Unknown(v) => {
            context.log(&format!("Unsupported MUFU op encoding {v:#x}."));
        }
    }

    let saturated = context.fp_saturate_cond(res, op.sat(), Instruction::FP32);
    context.copy_to(get_dest(op.dest() as i32), saturated);
}

// -----------------------------------------------------------------------
// Private helpers
// -----------------------------------------------------------------------

fn emit_rro(context: &mut EmitterContext, src_b: Operand, rd: i32, abs_b: bool, neg_b: bool) {
    // Range Reduction Operator: translated as a simple move since it should
    // always be followed by a matching MUFU instruction.
    let src_b = context.fp_abs_neg(src_b, abs_b, neg_b, Instruction::FP32);
    context.copy_to(get_dest(rd), src_b);
}
