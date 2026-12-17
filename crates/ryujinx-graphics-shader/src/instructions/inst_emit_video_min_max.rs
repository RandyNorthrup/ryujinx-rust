// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Video min/max instruction emitters (VMNMX, VSETP).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::similar_names
)]

use crate::decoders::inst_decoders::{InstVmnmx, InstVsetp};
use crate::decoders::operand_enums::{VectorSelect, VideoOp};
use crate::ir::RegisterType;
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::{extend, get_pred_logical_op};
use super::inst_emit_helper::{get_dest, get_predicate, get_src_reg};
use super::inst_emit_integer_comparison::get_int_comparison;

// =======================================================================
// VMNMX (Video Min/Max)
// =======================================================================

pub fn vmnmx(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstVmnmx>() };

    let raw_a = get_src_reg(context, op.src_a() as i32, false);
    let src_a = extend(context, raw_a, op.a_select());
    let src_c = get_src_reg(context, op.src_c() as i32, false);

    let src_b = if op.b_video() {
        let raw_b = get_src_reg(context, op.src_b() as i32, false);
        extend(context, raw_b, op.b_select())
    } else {
        let mut imm = op.imm16() as i32;
        if (u8::from(op.b_select()) & u8::from(VectorSelect::S8B0)) != 0 {
            imm = (imm << 16) >> 16;
        }
        emitter_context::const_val(imm)
    };

    let a_signed = (u8::from(op.a_select()) & u8::from(VectorSelect::S8B0)) != 0;
    let b_signed = (u8::from(op.b_select()) & u8::from(VectorSelect::S8B0)) != 0;

    let (mut res, res_signed) = if a_signed == b_signed {
        let rs = a_signed;

        let r = if op.mn() {
            if rs {
                context.i_maximum_s32(src_a, src_b)
            } else {
                context.i_maximum_u32(src_a, src_b)
            }
        } else if rs {
            context.i_minimum_s32(src_a, src_b)
        } else {
            context.i_minimum_u32(src_a, src_b)
        };

        (r, rs)
    } else {
        let rs = !op.mn();

        let r = if op.mn() {
            context.i_maximum_u32(src_a, src_b)
        } else {
            context.i_minimum_s32(src_a, src_b)
        };

        let r = if a_signed {
            let is_b_gt_int_max = context.i_compare_less(src_b, emitter_context::const_val(0));
            context.conditional_select(is_b_gt_int_max, src_b, r)
        } else {
            let is_a_gt_int_max = context.i_compare_less(src_a, emitter_context::const_val(0));
            context.conditional_select(is_a_gt_int_max, src_a, r)
        };

        (r, rs)
    };

    if op.sat() {
        if op.d_format() && !res_signed {
            res = context.i_minimum_u32(res, emitter_context::const_val(i32::MAX));
        } else if !op.d_format() && res_signed {
            res = context.i_maximum_s32(res, emitter_context::const_val(0));
        }
    }

    res = match op.video_op() {
        VideoOp::Acc => context.i_add(res, src_c),
        VideoOp::Max => {
            if op.d_format() {
                context.i_maximum_s32(res, src_c)
            } else {
                context.i_maximum_u32(res, src_c)
            }
        }
        VideoOp::Min => {
            if op.d_format() {
                context.i_minimum_s32(res, src_c)
            } else {
                context.i_minimum_u32(res, src_c)
            }
        }
        VideoOp::Mrg16h => context.bitfield_insert(
            src_c,
            res,
            emitter_context::const_val(16),
            emitter_context::const_val(16),
        ),
        VideoOp::Mrg16l => context.bitfield_insert(
            src_c,
            res,
            emitter_context::const_val(0),
            emitter_context::const_val(16),
        ),
        VideoOp::Mrg8b0 => context.bitfield_insert(
            src_c,
            res,
            emitter_context::const_val(0),
            emitter_context::const_val(8),
        ),
        VideoOp::Mrg8b2 => context.bitfield_insert(
            src_c,
            res,
            emitter_context::const_val(16),
            emitter_context::const_val(8),
        ),
        VideoOp::Unknown(v) => {
            context.log(&format!("Unsupported video op encoding {v:#x}."));
            res
        }
    };

    context.copy_to(get_dest(op.dest() as i32), res);
}

// =======================================================================
// VSETP (Video Set Predicate)
// =======================================================================

pub fn vsetp(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstVsetp>() };

    let raw_a = get_src_reg(context, op.src_a() as i32, false);
    let src_a = extend(context, raw_a, op.a_select());

    let src_b = if op.b_video() {
        let raw_b = get_src_reg(context, op.src_b() as i32, false);
        extend(context, raw_b, op.b_select())
    } else {
        let mut imm = op.imm16() as i32;
        if (u8::from(op.b_select()) & u8::from(VectorSelect::S8B0)) != 0 {
            imm = (imm << 16) >> 16;
        }
        emitter_context::const_val(imm)
    };

    let signed_a = (u8::from(op.a_select()) & u8::from(VectorSelect::S8B0)) != 0;
    let signed_b = (u8::from(op.b_select()) & u8::from(VectorSelect::S8B0)) != 0;

    let p0_res = if signed_a == signed_b {
        get_int_comparison(context, op.v_comp(), src_a, src_b, signed_a)
    } else {
        let a32 = (u8::from(op.a_select()) & !(u8::from(VectorSelect::S8B0)))
            == u8::from(VectorSelect::U32);
        let b32 = (u8::from(op.b_select()) & !(u8::from(VectorSelect::S8B0)))
            == u8::from(VectorSelect::U32);

        if !a32 && !b32 {
            get_int_comparison(context, op.v_comp(), src_a, src_b, true)
        } else {
            // NOTE: [upstream] Mismatching sign case.
            emitter_context::const_val(0)
        }
    };

    let p1_res = context.bitwise_not(p0_res);
    let pred = get_predicate(context, op.src_pred() as i32, op.src_pred_inv());

    let p0_res = get_pred_logical_op(context, op.bool_op(), p0_res, pred);
    let p1_res = get_pred_logical_op(context, op.bool_op(), p1_res, pred);

    context.copy_to(
        emitter_context::register(op.dest_pred() as i32, RegisterType::Predicate),
        p0_res,
    );
    context.copy_to(
        emitter_context::register(op.dest_pred_inv() as i32, RegisterType::Predicate),
        p1_res,
    );
}
