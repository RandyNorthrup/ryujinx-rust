// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Video arithmetic instruction emitters (VMAD).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::similar_names
)]

use crate::decoders::inst_decoders::InstVmad;
use crate::decoders::operand_enums::{AvgMode, VectorSelect, VideoScale};

use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::{add_with_carry, extend, negate_long};
use super::inst_emit_helper::{get_dest, get_src_reg};

pub fn vmad(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstVmad>() };

    let a_signed = (u8::from(op.a_select()) & u8::from(VectorSelect::S8B0)) != 0;
    let b_signed = (u8::from(op.b_select()) & u8::from(VectorSelect::S8B0)) != 0;

    let raw_a = get_src_reg(context, op.src_a() as i32, false);
    let src_a = extend(context, raw_a, op.a_select());

    let raw_c = get_src_reg(context, op.src_c() as i32, false);
    let src_c = context.i_negate_cond(raw_c, op.avg_mode() == AvgMode::NegB);

    let src_b = if op.b_video() {
        let raw_b = get_src_reg(context, op.src_b() as i32, false);
        extend(context, raw_b, op.b_select())
    } else {
        let mut imm = op.imm16() as i32;
        if b_signed {
            imm = (imm << 16) >> 16;
        }
        emitter_context::const_val(imm)
    };

    let product_low = context.i_multiply(src_a, src_b);
    let product_high = if a_signed == b_signed {
        if a_signed {
            context.multiply_high_s32(src_a, src_b)
        } else {
            context.multiply_high_u32(src_a, src_b)
        }
    } else {
        let sra = if a_signed {
            context.shift_right_s32(src_a, emitter_context::const_val(31))
        } else {
            context.shift_right_s32(src_b, emitter_context::const_val(31))
        };
        let temp = if a_signed {
            context.i_multiply(src_b, sra)
        } else {
            context.i_multiply(src_a, sra)
        };
        let mhu = context.multiply_high_u32(src_a, src_b);
        context.i_add(temp, mhu)
    };

    let (mut res_low, mut res_high) = if op.avg_mode() == AvgMode::NegA {
        negate_long(context, product_low, product_high)
    } else {
        (product_low, product_high)
    };

    let sum_carry = add_with_carry(context, res_low, src_c);
    res_low = sum_carry.0;
    res_high = context.i_add(res_high, sum_carry.1);

    if op.avg_mode() == AvgMode::PlusOne {
        let po_carry = add_with_carry(context, res_low, emitter_context::const_val(1));
        res_low = po_carry.0;
        res_high = context.i_add(res_high, po_carry.1);
    }

    let res_signed = op.a_select() == VectorSelect::S32
        || op.b_select() == VectorSelect::S32
        || op.avg_mode() == AvgMode::NegB
        || op.avg_mode() == AvgMode::NegA;

    let shift = match op.video_scale() {
        VideoScale::None => 0,
        VideoScale::Shr7 => 7,
        VideoScale::Shr15 => 15,
        VideoScale::Unknown(v) => {
            context.log(&format!("Unsupported video scale {v:#x}."));
            0
        }
    };

    if shift != 0 {
        res_low = context.shift_right_u32(res_low, emitter_context::const_val(shift));
        let hi_shifted = context.shift_left(res_high, emitter_context::const_val(32 - shift));
        res_low = context.bitwise_or(res_low, hi_shifted);
        res_high = if res_signed {
            context.shift_right_s32(res_high, emitter_context::const_val(shift))
        } else {
            context.shift_right_u32(res_high, emitter_context::const_val(shift))
        };
    }

    let mut res = res_low;

    if op.sat() {
        let sign = context.shift_right_s32(res_high, emitter_context::const_val(31));

        if res_signed {
            let sra_low = context.shift_right_s32(res_low, emitter_context::const_val(31));
            let overflow = context.i_compare_not_equal(res_high, sra_low);
            let clamp_value = context.conditional_select(
                sign,
                emitter_context::const_val(i32::MIN),
                emitter_context::const_val(i32::MAX),
            );
            res = context.conditional_select(overflow, clamp_value, res_low);
        } else {
            let overflow = context.i_compare_not_equal(res_high, emitter_context::const_val(0));
            let not_sign = context.bitwise_not(sign);
            res = context.conditional_select(overflow, not_sign, res_low);
        }
    }

    context.copy_to(get_dest(op.dest() as i32), res);
}
