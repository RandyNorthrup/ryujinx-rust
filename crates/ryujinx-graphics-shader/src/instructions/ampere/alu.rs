// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ampere (`SM86`/`SM87`) ALU, conversion, move, predicate, and warp emitters.

#![allow(
    dead_code,
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::fn_params_excessive_bools,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use crate::decoders::ampere_op::AmpereOp;
use crate::decoders::operand_enums::{
    AtomOp, BoolOp, ByteSel, DstFmt, FComp, IComp, IDstFmt, ISrcFmt, IntegerRound, LsSize, PMode,
    RoundMode, RoundMode2, SReg, ShflMode, VoteMode,
};
use crate::enums::{ShaderStage, TargetLanguage};
use crate::instructions::inst_emit_alu_helper::{fp_multiply_zero_cond, get_pred_logical_op};
use crate::instructions::inst_emit_conversion::{emit_f2f, emit_f2i, emit_i2f};
use crate::instructions::inst_emit_float_comparison::get_fp_comparison;
use crate::instructions::inst_emit_helper::set_dest;
use crate::instructions::inst_emit_integer_arithmetic::emit_prmt_value;
use crate::instructions::inst_emit_integer_comparison::get_int_comparison;
use crate::instructions::inst_emit_memory::{
    emit_load_constant_banks, extract_small_int, get_bit_offset,
};
use crate::instructions::inst_emit_move::{emit_r2p, emit_sreg};
use crate::instructions::inst_emit_predicate::emit_p2r;
use crate::instructions::inst_emit_warp::{emit_ballot, emit_vote};
use crate::instructions::lop3_expression;
use crate::ir::{
    Instruction, IoVariable, Operand, OperandType, RegisterType, StorageKind, register_consts,
};
use crate::translation::emitter_context::{
    EmitterContext, Half2Flags, IR_FALSE, IR_TRUE, const_f, const_val, register,
};

use super::{
    AKind, ASrc, a_alu_srcs, a_bindless_constant_base, a_dest_reg, a_double, a_fail, a_float,
    a_get, a_get_high, a_int, a_load_bindless_constant, a_map_c0, a_one, a_pred, a_pred_reg,
    a_push_block, a_rd, a_second, a_set, a_set_pred, a_set_pred_pair, a_uniform,
    reads_constant_bank,
};

// ===========================================================================
// Enum decoding helpers
// ===========================================================================

const fn decode_round_mode(v: i32) -> RoundMode {
    match v & 3 {
        0 => RoundMode::Rn,
        1 => RoundMode::Rm,
        2 => RoundMode::Rp,
        _ => RoundMode::Rz,
    }
}

const fn decode_round_mode2(v: i32) -> RoundMode2 {
    match v & 3 {
        0 => RoundMode2::Round,
        1 => RoundMode2::Floor,
        2 => RoundMode2::Ceil,
        _ => RoundMode2::Trunc,
    }
}

pub(crate) const fn decode_fcomp(v: i32) -> FComp {
    match v & 15 {
        0 => FComp::F,
        1 => FComp::Lt,
        2 => FComp::Eq,
        3 => FComp::Le,
        4 => FComp::Gt,
        5 => FComp::Ne,
        6 => FComp::Ge,
        7 => FComp::Num,
        8 => FComp::Nan,
        9 => FComp::Ltu,
        10 => FComp::Equ,
        11 => FComp::Leu,
        12 => FComp::Gtu,
        13 => FComp::Neu,
        14 => FComp::Geu,
        _ => FComp::T,
    }
}

const fn decode_icomp(v: i32) -> IComp {
    match v & 7 {
        0 => IComp::F,
        1 => IComp::Lt,
        2 => IComp::Eq,
        3 => IComp::Le,
        4 => IComp::Gt,
        5 => IComp::Ne,
        6 => IComp::Ge,
        _ => IComp::T,
    }
}

pub(crate) fn decode_bool_op(v: i32) -> BoolOp {
    BoolOp::from((v & 3) as u8)
}

const fn decode_byte_sel(v: i32) -> ByteSel {
    match v & 3 {
        0 => ByteSel::B0,
        1 => ByteSel::B1,
        2 => ByteSel::B2,
        _ => ByteSel::B3,
    }
}

const fn decode_isrc_fmt(v: i32) -> ISrcFmt {
    match v & 7 {
        0 => ISrcFmt::U8,
        1 => ISrcFmt::U16,
        2 => ISrcFmt::U32,
        3 => ISrcFmt::U64,
        4 => ISrcFmt::S8,
        5 => ISrcFmt::S16,
        6 => ISrcFmt::S32,
        _ => ISrcFmt::S64,
    }
}

const fn decode_shfl_mode(v: i32) -> ShflMode {
    match v & 3 {
        0 => ShflMode::Idx,
        1 => ShflMode::Up,
        2 => ShflMode::Down,
        _ => ShflMode::Bfly,
    }
}

pub(crate) fn decode_atom_op(v: i32) -> AtomOp {
    AtomOp::from(v as u8)
}

// ===========================================================================
// Float helpers (FTZ, FMZ, min/max)
// ===========================================================================

fn fp_flush_signed(context: &mut EmitterContext, v: Operand, ftz: bool) -> Operand {
    if !ftz {
        return v;
    }
    if v.op_type == OperandType::Constant {
        let f = v.as_float();
        if f.abs() < f32::MIN_POSITIVE && f != 0.0 {
            return const_val(v.value & i32::MIN);
        }
        return v;
    }
    let abs_v = context.fp_absolute(v, Instruction::FP32);
    let is_denorm = context.fp_compare_less(abs_v, const_f(f32::MIN_POSITIVE), Instruction::FP32);
    let signed_zero = context.bitwise_and(v, const_val(i32::MIN));
    context.conditional_select(is_denorm, signed_zero, v)
}

fn flush_denormal_for_compare(
    context: &mut EmitterContext,
    a: Operand,
    b: Operand,
    ftz: bool,
) -> (Operand, Operand) {
    if !ftz {
        return (a, b);
    }
    let b_normal_const =
        b.op_type == OperandType::Constant && b.as_float().abs() >= f32::MIN_POSITIVE;
    let a_normal_const =
        a.op_type == OperandType::Constant && a.as_float().abs() >= f32::MIN_POSITIVE;
    if b_normal_const || a_normal_const {
        return (a, b);
    }
    (
        fp_flush_signed(context, a, true),
        fp_flush_signed(context, b, true),
    )
}

pub(crate) fn fp_min_max(
    context: &mut EmitterContext,
    pred: Operand,
    a: Operand,
    b: Operand,
) -> Operand {
    let mn = context.fp_minimum(a, b, Instruction::FP32);
    let mx = context.fp_maximum(a, b, Instruction::FP32);
    context.conditional_select(pred, mn, mx)
}

// ===========================================================================
// Float / Double ALU
// ===========================================================================

pub fn a_fadd(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b) = a_second(context, x, false, true, true);
    // Switch 2 Ampere shaders set `.FTZ` (bit 80) on nearly every `RoundMode::Rn`
    // FP32 ALU op; per-operand software `fp_flush_signed` expands each op by 12-16
    // instructions and regresses 4K GPU throughput ~3.6x. Keep software FTZ gated
    // to non-Rn rounding modes until FP32 FTZ uses SPIR-V `DenormFlushToZero`.
    let mode = decode_round_mode(x.bits(78, 80));
    let ftz = mode != RoundMode::Rn && x.bit(80);
    let fa = a_float(context, a, Instruction::FP32);
    let fa = fp_flush_signed(context, fa, ftz);
    let fb = a_float(context, b, Instruction::FP32);
    let fb = fp_flush_signed(context, fb, ftz);
    let sum = context.fp_add(fa, fb, Instruction::FP32);
    let res = fp_flush_signed(context, sum, ftz);
    let sat = context.fp_saturate_cond(res, x.bit(77), Instruction::FP32);
    a_set(context, x, sat, false);
}

pub fn a_fmul(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b) = a_second(context, x, false, true, true);
    let mut fa = a_float(context, a, Instruction::FP32);
    let mut fb = a_float(context, b, Instruction::FP32);
    let mode = decode_round_mode(x.bits(78, 80));

    let scale = x.bits(84, 87);
    let scale_f = if scale == 4 || scale == 0 {
        None
    } else if scale > 4 {
        Some(const_f((1u32 << (scale - 4)) as f32))
    } else {
        Some(const_f(1.0f32 / (1u32 << (4 - scale)) as f32))
    };

    let ftz = mode != RoundMode::Rn && x.bit(80);
    fa = fp_flush_signed(context, fa, ftz);
    fb = fp_flush_signed(context, fb, ftz);
    let prod = context.fp_multiply(fa, fb, Instruction::FP32);
    let mut res = fp_multiply_zero_cond(context, fa, fb, prod, const_f(0.0), x.bit(76));
    if let Some(sf) = scale_f {
        res = context.fp_multiply(res, sf, Instruction::FP32);
    }
    res = fp_flush_signed(context, res, ftz);
    let sat = context.fp_saturate_cond(res, x.bit(77), Instruction::FP32);
    a_set(context, x, sat, false);
}

pub fn a_ffma(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b, c) = a_alu_srcs(context, x, false, true, true);
    let mode = decode_round_mode(x.bits(78, 80));
    let ftz = mode != RoundMode::Rn && x.bit(80);
    let fa = a_float(context, a, Instruction::FP32);
    let fa = fp_flush_signed(context, fa, ftz);
    let fb = a_float(context, b, Instruction::FP32);
    let fb = fp_flush_signed(context, fb, ftz);
    let fc = a_float(context, c, Instruction::FP32);
    let fc = fp_flush_signed(context, fc, ftz);
    let fma = context.fp_fused_multiply_add(fa, fb, fc, Instruction::FP32);
    let res = fp_multiply_zero_cond(context, fa, fb, fma, fc, x.bit(76));
    let res = fp_flush_signed(context, res, ftz);
    let sat = context.fp_saturate_cond(res, x.bit(77), Instruction::FP32);
    a_set(context, x, sat, false);
}

pub fn a_dadd(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b, c) = a_alu_srcs(context, x, false, true, true);
    let rhs = if matches!(x.form(), 4..=6) { b } else { c };
    let da = a_double(context, a);
    let db = a_double(context, rhs);
    let res = context.fp_add(da, db, Instruction::FP64);
    set_dest(context, res, x.rd(), true);
}

pub fn a_dmul(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b) = a_second(context, x, false, true, true);
    let da = a_double(context, a);
    let db = a_double(context, b);
    let res = context.fp_multiply(da, db, Instruction::FP64);
    set_dest(context, res, x.rd(), true);
}

pub fn a_dfma(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b, c) = a_alu_srcs(context, x, false, true, true);
    let da = a_double(context, a);
    let db = a_double(context, b);
    let dc = a_double(context, c);
    let res = context.fp_fused_multiply_add(da, db, dc, Instruction::FP64);
    set_dest(context, res, x.rd(), true);
}

pub fn a_dsetp(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b) = a_second(context, x, false, true, true);
    let da = a_double(context, a);
    let db = a_double(context, b);
    let cmp = get_fp_comparison(
        context,
        decode_fcomp(x.bits(76, 80)),
        da,
        db,
        Instruction::FP64,
    );
    let not_cmp = context.bitwise_not(cmp);
    let p = a_pred(context, x, 87, 90, false);
    let bop = decode_bool_op(x.bits(74, 76));
    let r0 = get_pred_logical_op(context, bop, cmp, p);
    let r1 = get_pred_logical_op(context, bop, not_cmp, p);
    a_set_pred_pair(context, x, r0, r1, false);
}

pub fn a_fmnmx(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b) = a_second(context, x, false, true, true);
    let src_a = a_float(context, a, Instruction::FP32);
    let src_b = a_float(context, b, Instruction::FP32);
    let pred = a_pred(context, x, 87, 90, false);
    let res = fp_min_max(context, pred, src_a, src_b);
    a_set(context, x, res, false);
}

pub fn a_fset(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b) = a_second(context, x, false, true, true);
    let fa_raw = a_float(context, a, Instruction::FP32);
    let fb_raw = a_float(context, b, Instruction::FP32);
    let (fa, fb) = flush_denormal_for_compare(context, fa_raw, fb_raw, x.bit(80));
    let cmp = get_fp_comparison(
        context,
        decode_fcomp(x.bits(76, 80)),
        fa,
        fb,
        Instruction::FP32,
    );
    let p = a_pred(context, x, 87, 90, false);
    let res = get_pred_logical_op(context, decode_bool_op(x.bits(74, 76)), cmp, p);
    let out = context.conditional_select(res, const_f(1.0), const_val(0));
    a_set(context, x, out, false);
}

pub fn a_fsetp(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b) = a_second(context, x, false, true, true);
    let fa_raw = a_float(context, a, Instruction::FP32);
    let fb_raw = a_float(context, b, Instruction::FP32);
    let (fa, fb) = flush_denormal_for_compare(context, fa_raw, fb_raw, x.bit(80));
    let cmp = get_fp_comparison(
        context,
        decode_fcomp(x.bits(76, 80)),
        fa,
        fb,
        Instruction::FP32,
    );
    let not_cmp = context.bitwise_not(cmp);
    let p = a_pred(context, x, 87, 90, false);
    let bop = decode_bool_op(x.bits(74, 76));
    let r0 = get_pred_logical_op(context, bop, cmp, p);
    let r1 = get_pred_logical_op(context, bop, not_cmp, p);
    a_set_pred_pair(context, x, r0, r1, false);
}

pub fn a_fsel(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b) = a_second(context, x, false, true, true);
    let fa = a_float(context, a, Instruction::FP32);
    let fb = a_float(context, b, Instruction::FP32);
    let p = a_pred(context, x, 87, 90, false);
    let res = context.conditional_select(p, fa, fb);
    a_set(context, x, res, false);
}

fn a_turns_to_radians(context: &mut EmitterContext, turns: Operand) -> Operand {
    let rounded = context.fp_round(turns, Instruction::FP32);
    let frac = context.fp_subtract(turns, rounded, Instruction::FP32);
    context.fp_multiply(frac, const_f(core::f32::consts::TAU), Instruction::FP32)
}

pub fn a_mufu(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let half = x.bit(73);
    let s = a_one(context, x, false, true, true);
    let src = if half {
        a_half_lanes(
            context,
            s,
            if (x.bits(60, 62) & 1) != 0 { 3 } else { 2 },
            false,
        )[0]
    } else {
        a_float(context, s, Instruction::FP32)
    };

    let mufu_op = x.bits(74, 80);
    if half && matches!(mufu_op, 6 | 7) {
        a_fail(context, "MUFU.F16 RCP64H / RSQ64H");
        return;
    }

    let res = match mufu_op {
        0 => {
            let rad = a_turns_to_radians(context, src);
            context.fp_cosine(rad)
        }
        1 => {
            let rad = a_turns_to_radians(context, src);
            context.fp_sine(rad)
        }
        2 => context.fp_exponent_b2(src),
        3 => context.fp_logarithm_b2(src),
        4 => context.fp_reciprocal(src, Instruction::FP32),
        5 => context.fp_reciprocal_square_root(src, Instruction::FP32),
        6 => {
            let packed = context.pack_double_2x32(const_val(0), src);
            let rcp = context.fp_reciprocal(packed, Instruction::FP64);
            context.unpack_double_2x32_high(rcp)
        }
        7 => {
            let packed = context.pack_double_2x32(const_val(0), src);
            let rsq = context.fp_reciprocal_square_root(packed, Instruction::FP64);
            context.unpack_double_2x32_high(rsq)
        }
        8 => context.fp_square_root(src),
        9 => context.fp_hyperbolic_tangent(src),
        op => {
            a_fail(context, &format!("MUFU op {op}"));
            const_f(0.0)
        }
    };

    let out = if half {
        context.pack_half_2x16(res, const_f(0.0))
    } else {
        res
    };
    a_set(context, x, out, false);
}

// ===========================================================================
// Conversions
// ===========================================================================

fn a_directed(
    context: &mut EmitterContext,
    rnd: i32,
    mut r: Operand,
    gt: Operand,
    lt: Operand,
    neg: Option<Operand>,
) -> Operand {
    let pos = neg.map(|n| context.bitwise_not(n));
    let opt_and =
        |ctx: &mut EmitterContext, a: Option<Operand>, b: Option<Operand>| -> Option<Operand> {
            match (a, b) {
                (Some(x), Some(y)) => Some(ctx.bitwise_and(x, y)),
                _ => None,
            }
        };

    let (away, toward) = match rnd {
        2 => (
            if neg.is_none() {
                Some(lt)
            } else {
                opt_and(context, Some(lt), pos)
            },
            opt_and(context, Some(lt), neg),
        ),
        1 => (
            opt_and(context, Some(gt), neg),
            if neg.is_none() {
                Some(gt)
            } else {
                opt_and(context, Some(gt), pos)
            },
        ),
        _ => (
            None,
            if neg.is_none() {
                Some(gt)
            } else {
                let a = opt_and(context, Some(gt), pos);
                let b = opt_and(context, Some(lt), neg);
                match (a, b) {
                    (Some(x), Some(y)) => Some(context.bitwise_or(x, y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                }
            },
        ),
    };

    if let Some(aw) = away {
        let up = context.i_add(r, const_val(1));
        r = context.conditional_select(aw, up, r);
    }
    if let Some(tw) = toward {
        let dn = context.i_add(r, const_val(-1));
        r = context.conditional_select(tw, dn, r);
    }
    r
}

pub fn a_f2i(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let s = a_one(context, x, false, true, true);
    let src_size = x.bits(84, 86);
    if !matches!(src_size, 1 | 2) {
        a_fail(context, "F2I from non-16/32-bit float");
        return;
    }

    let size = x.bits(75, 77);
    let signed = x.bit(72);
    if size > 2 {
        a_fail(context, &format!("F2I to {}-bit integer", 8 << size));
        return;
    }

    let dst = IDstFmt::from(((if signed { 4 } else { 0 }) | size.max(1)) as u8);
    let mut src = a_get(context, s);
    if src_size == 1 {
        src = if matches!(x.bits(60, 62), 1 | 3) {
            context.unpack_half_2x16_high(src)
        } else {
            context.unpack_half_2x16_low(src)
        };
    }

    emit_f2i(
        context,
        DstFmt::F32,
        dst,
        decode_round_mode2(x.bits(78, 80)),
        src,
        x.rd(),
        s.abs,
        s.neg,
    );

    if size == 0 && x.rd() != register_consts::REGISTER_ZERO_INDEX {
        let r = register(x.rd(), RegisterType::Gpr);
        let clamped = if signed {
            context.i_clamp_s32(r, const_val(-128), const_val(127))
        } else {
            context.i_clamp_u32(r, const_val(0), const_val(255))
        };
        context.copy_to(r, clamped);
    }
}

pub fn a_i2f(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let src_size = x.bits(84, 86);
    let dst_size = x.bits(75, 77);

    if src_size > 2 || !matches!(dst_size, 1 | 2) {
        a_fail(context, "I2F size");
        return;
    }

    let select = if x.form() == 4 { 0 } else { x.bits(60, 62) };
    if select != 0 && src_size == 2 {
        a_fail(context, "I2F byte select of 32-bit source");
        return;
    }

    let src_fmt = decode_isrc_fmt((if x.bit(74) { 4 } else { 0 }) | src_size);
    let rnd = x.bits(78, 80);

    if src_size == 2 && dst_size == 2 && rnd != 0 {
        let signed = x.bit(74);
        let one = a_one(context, x, false, false, false);
        let v = a_get(context, one);
        let f = if signed {
            context.i_convert_s32_to_fp32(v)
        } else {
            context.i_convert_u32_to_fp32(v)
        };
        let limit = const_f(if signed {
            2_147_483_648.0f32
        } else {
            4_294_967_296.0f32
        });
        let lt_lim = context.fp_compare_less(f, limit, Instruction::FP32);
        let big = context.bitwise_not(lt_lim);
        let back = if signed {
            context.fp32_convert_to_s32(f)
        } else {
            context.fp32_convert_to_u32(f)
        };
        let cmp_gt = if signed {
            context.i_compare_greater(back, v)
        } else {
            context.i_compare_greater_unsigned(back, v)
        };
        let cmp_lt = if signed {
            context.i_compare_less(back, v)
        } else {
            context.i_compare_less_unsigned(back, v)
        };
        let gt = context.bitwise_or(big, cmp_gt);
        let not_big = context.bitwise_not(big);
        let lt = context.bitwise_and(not_big, cmp_lt);
        let neg = if signed {
            Some(context.i_compare_less(v, const_val(0)))
        } else {
            None
        };
        let res = a_directed(context, rnd, f, gt, lt, neg);
        a_set(context, x, res, false);
        return;
    }

    let one = a_one(context, x, false, false, false);
    let src_val = a_get(context, one);
    let byte_sel = decode_byte_sel(select * if src_size == 1 { 2 } else { 1 });
    emit_i2f(
        context,
        src_fmt,
        DstFmt::from(dst_size as u8),
        src_val,
        byte_sel,
        x.rd(),
        false,
        false,
    );
}

pub fn a_f2i64(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let s = a_one(context, x, false, true, true);
    let src_size = x.bits(84, 86);
    let dst_size = x.bits(75, 77);

    if src_size == 3 && dst_size <= 2 {
        let dst_signed = x.bit(72);
        let dst = IDstFmt::from(((if dst_signed { 4 } else { 0 }) | dst_size.max(1)) as u8);
        let dval = a_double(context, s);
        emit_f2i(
            context,
            DstFmt::F64,
            dst,
            decode_round_mode2(x.bits(78, 80)),
            dval,
            x.rd(),
            false,
            false,
        );
        if dst_size == 0 && x.rd() != register_consts::REGISTER_ZERO_INDEX {
            let r = register(x.rd(), RegisterType::Gpr);
            let clamped = if dst_signed {
                context.i_clamp_s32(r, const_val(-128), const_val(127))
            } else {
                context.i_clamp_u32(r, const_val(0), const_val(255))
            };
            context.copy_to(r, clamped);
        }
        return;
    }

    if !matches!(src_size, 2 | 3) || dst_size != 3 {
        a_fail(context, "F2I 64-bit size");
        return;
    }

    let signed = x.bit(72);
    let ntz = x.bit(77);
    let ftz = src_size == 2 && x.bit(80);
    let mode = decode_round_mode(x.bits(78, 80));

    let mut bits = if src_size == 3 {
        let d = a_double(context, s);
        context.fp64_convert_to_fp32(d)
    } else {
        let mut b = a_get(context, s);
        if s.abs {
            b = context.bitwise_and(b, const_val(0x7fff_ffff));
        }
        if s.neg {
            b = context.bitwise_exclusive_or(b, const_val(i32::MIN));
        }
        b
    };
    let _ = &mut bits;

    let neg = context.i_compare_less(bits, const_val(0));
    let shifted_e = context.shift_right_u32(bits, const_val(23));
    let e = context.bitwise_and(shifted_e, const_val(0xff));
    let m = context.bitwise_and(bits, const_val(0x7f_ffff));
    let zero_exp = context.i_compare_equal(e, const_val(0));
    let e_ff = context.i_compare_equal(e, const_val(0xff));
    let m_nz = context.i_compare_not_equal(m, const_val(0));
    let nan = context.bitwise_and(e_ff, m_nz);
    let norm_sig = context.bitwise_or(m, const_val(0x80_0000));
    let sig = context.conditional_select(zero_exp, if ftz { const_val(0) } else { m }, norm_sig);

    let e_sub = context.i_subtract(e, const_val(150));
    let left_pos = context.i_maximum_s32(e_sub, const_val(0));
    let left = context.i_minimum_s32(left_pos, const_val(40));
    let left_lo = context.i_minimum_s32(left, const_val(31));
    let wide = context.i_compare_greater_or_equal(left, const_val(32));
    let sig_shl_lo = context.shift_left(sig, left_lo);
    let big_lo = context.conditional_select(wide, const_val(0), sig_shl_lo);
    let left_m31 = context.bitwise_and(left, const_val(31));
    let big_hi_w = context.shift_left(sig, left_m31);
    let sig_r1 = context.shift_right_u32(sig, const_val(1));
    let inv_left = context.i_subtract(const_val(31), left_lo);
    let big_hi_n = context.shift_right_u32(sig_r1, inv_left);
    let big_hi = context.conditional_select(wide, big_hi_w, big_hi_n);

    let sub_150 = context.i_subtract(const_val(150), e);
    let right_pos = context.i_maximum_s32(sub_150, const_val(1));
    let right = context.i_minimum_s32(right_pos, const_val(31));
    let ip = context.shift_right_u32(sig, right);
    let small_lo = if mode == RoundMode::Rz {
        ip
    } else {
        let ip_shl = context.shift_left(ip, right);
        let rem = context.i_subtract(sig, ip_shl);
        let up = if mode == RoundMode::Rn {
            let r_m1 = context.i_subtract(right, const_val(1));
            let half = context.shift_left(const_val(1), r_m1);
            let gt_h = context.i_compare_greater_unsigned(rem, half);
            let eq_h = context.i_compare_equal(rem, half);
            let ip_odd_bit = context.bitwise_and(ip, const_val(1));
            let ip_odd = context.i_compare_not_equal(ip_odd_bit, const_val(0));
            let tie = context.bitwise_and(eq_h, ip_odd);
            context.bitwise_or(gt_h, tie)
        } else {
            let inexact = context.i_compare_not_equal(rem, const_val(0));
            let dir = if mode == RoundMode::Rm {
                neg
            } else {
                context.bitwise_not(neg)
            };
            context.bitwise_and(inexact, dir)
        };
        let inc = context.conditional_select(up, const_val(1), const_val(0));
        context.i_add(ip, inc)
    };

    let big = context.i_compare_greater_or_equal(e, const_val(150));
    let mut lo = context.conditional_select(big, big_lo, small_lo);
    let mut hi = context.conditional_select(big, big_hi, const_val(0));

    if signed {
        let nlo = context.i_negate(lo);
        let lo_z = context.i_compare_equal(lo, const_val(0));
        let neg_hi = context.i_negate(hi);
        let not_hi = context.bitwise_not(hi);
        let nhi = context.conditional_select(lo_z, neg_hi, not_hi);
        let over = context.i_compare_greater_or_equal(e, const_val(190));
        let over_lo = context.conditional_select(neg, const_val(0), const_val(-1));
        let norm_lo = context.conditional_select(neg, nlo, lo);
        lo = context.conditional_select(over, over_lo, norm_lo);
        let over_hi = context.conditional_select(neg, const_val(i32::MIN), const_val(i32::MAX));
        let norm_hi = context.conditional_select(neg, nhi, hi);
        hi = context.conditional_select(over, over_hi, norm_hi);
    } else {
        let over = context.i_compare_greater_or_equal(e, const_val(191));
        let lo_clamped = context.conditional_select(over, const_val(-1), lo);
        let hi_clamped = context.conditional_select(over, const_val(-1), hi);
        lo = context.conditional_select(neg, const_val(0), lo_clamped);
        hi = context.conditional_select(neg, const_val(0), hi_clamped);
    }

    lo = context.conditional_select(nan, const_val(0), lo);
    hi = context.conditional_select(
        nan,
        if ntz {
            const_val(0)
        } else {
            const_val(i32::MIN)
        },
        hi,
    );

    if x.rd() < register_consts::REGISTER_ZERO_INDEX {
        context.copy_to(register(x.rd(), RegisterType::Gpr), lo);
    }
    if x.rd() + 1 < register_consts::REGISTER_ZERO_INDEX {
        context.copy_to(register(x.rd() + 1, RegisterType::Gpr), hi);
    }
}

pub fn a_i2f64(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let src_size = x.bits(84, 86);
    let dst_size = x.bits(75, 77);

    if src_size <= 2 && dst_size == 3 {
        let select = if x.form() == 4 { 0 } else { x.bits(60, 62) };
        if select != 0 && src_size == 2 {
            a_fail(context, "I2F byte select of 32-bit source");
            return;
        }
        let src_fmt = decode_isrc_fmt((if x.bit(74) { 4 } else { 0 }) | src_size);
        let one = a_one(context, x, false, false, false);
        let src_val = a_get(context, one);
        let byte_sel = decode_byte_sel(select * if src_size == 1 { 2 } else { 1 });
        emit_i2f(
            context,
            src_fmt,
            DstFmt::F64,
            src_val,
            byte_sel,
            x.rd(),
            false,
            false,
        );
        return;
    }

    let mode = decode_round_mode(x.bits(78, 80));
    if src_size != 3 || !matches!(dst_size, 2 | 3) {
        a_fail(context, "I2F64 unsupported size");
        return;
    }

    let source = a_one(context, x, false, false, false);
    if matches!(source.kind, AKind::Imm) {
        a_fail(context, "I2F from 64-bit immediate");
        return;
    }

    let mut lo = a_get(context, source);
    let mut hi = a_get_high(context, source);
    let neg = if x.bit(74) {
        let is_neg = context.i_compare_less(hi, const_val(0));
        let lo_z = context.i_compare_equal(lo, const_val(0));
        let neg_hi = context.i_negate(hi);
        let not_hi = context.bitwise_not(hi);
        let nhi = context.conditional_select(lo_z, neg_hi, not_hi);
        hi = context.conditional_select(is_neg, nhi, hi);
        let nlo = context.i_negate(lo);
        lo = context.conditional_select(is_neg, nlo, lo);
        Some(is_neg)
    } else {
        None
    };

    let high_is_zero = context.i_compare_equal(hi, const_val(0));
    let top = context.conditional_select(high_is_zero, lo, hi);
    let bottom = context.conditional_select(high_is_zero, const_val(0), lo);

    let top_or_1 = context.bitwise_or(top, const_val(1));
    let leading_bit = context.find_msb_u32(top_or_1);
    let shift = context.i_subtract(const_val(31), leading_bit);
    let top_shl = context.shift_left(top, shift);
    let bot_r1 = context.shift_right_u32(bottom, const_val(1));
    let bot_shr = context.shift_right_u32(bot_r1, leading_bit);
    let normalized_high = context.bitwise_or(top_shl, bot_shr);
    let normalized_low = context.shift_left(bottom, shift);

    let bias = context.conditional_select(high_is_zero, const_val(126), const_val(126 + 32));
    let exponent = context.i_add(leading_bit, bias);
    let exp_shl = context.shift_left(exponent, const_val(23));
    let mant = context.shift_right_u32(normalized_high, const_val(8));
    let mut bits = context.i_add(exp_shl, mant);
    let low_is_nz = context.i_compare_not_equal(normalized_low, const_val(0));

    let increment: Option<Operand> = if mode == RoundMode::Rn {
        let rb_and = context.bitwise_and(normalized_high, const_val(0x80));
        let round_bit = context.i_compare_not_equal(rb_and, const_val(0));
        let rest_and = context.bitwise_and(normalized_high, const_val(0x17f));
        let rest_hi = context.i_compare_not_equal(rest_and, const_val(0));
        let rest = context.bitwise_or(rest_hi, low_is_nz);
        Some(context.bitwise_and(round_bit, rest))
    } else if mode != RoundMode::Rz {
        let in_and = context.bitwise_and(normalized_high, const_val(0xff));
        let in_hi = context.i_compare_not_equal(in_and, const_val(0));
        let inexact = context.bitwise_or(in_hi, low_is_nz);
        if mode == RoundMode::Rm {
            neg.map(|n| context.bitwise_and(inexact, n))
        } else {
            Some(neg.map_or(inexact, |n| {
                let not_n = context.bitwise_not(n);
                context.bitwise_and(inexact, not_n)
            }))
        }
    } else {
        None
    };

    if let Some(inc) = increment {
        let bits_p1 = context.i_add(bits, const_val(1));
        bits = context.conditional_select(inc, bits_p1, bits);
    }

    if let Some(n) = neg {
        let sign = context.conditional_select(n, const_val(i32::MIN), const_val(0));
        bits = context.bitwise_or(bits, sign);
    }

    let top_z = context.i_compare_equal(top, const_val(0));
    let result = context.conditional_select(top_z, const_val(0), bits);

    if dst_size == 3 {
        let d = context.fp32_convert_to_fp64(result);
        set_dest(context, d, x.rd(), true);
    } else {
        a_set(context, x, result, false);
    }
}

pub fn a_i2fp(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let one = a_one(context, x, false, false, false);
    let src = a_get(context, one);
    let res = if x.bit(74) {
        context.i_convert_s32_to_fp32(src)
    } else {
        context.i_convert_u32_to_fp32(src)
    };
    a_set(context, x, res, false);
}

pub fn a_frnd(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let size = x.bits(84, 86);
    if !matches!(size, 1..=3) || x.bits(75, 77) != size {
        a_fail(context, "FRND unsupported size");
        return;
    }

    let s = a_one(context, x, false, true, true);
    let fp_type = if size == 3 {
        Instruction::FP64
    } else {
        Instruction::FP32
    };

    let src = if size == 1 {
        let raw = a_get(context, s);
        let unpacked = if matches!(x.bits(60, 62), 1 | 3) {
            context.unpack_half_2x16_high(raw)
        } else {
            context.unpack_half_2x16_low(raw)
        };
        context.fp_abs_neg(unpacked, s.abs, s.neg, Instruction::FP32)
    } else if size == 3 {
        a_double(context, s)
    } else {
        a_float(context, s, Instruction::FP32)
    };

    let res = match x.bits(78, 80) {
        0 => context.fp_round(src, fp_type),
        1 => context.fp_floor(src, fp_type),
        2 => context.fp_ceiling(src, fp_type),
        _ => context.fp_truncate(src, fp_type),
    };

    if size == 3 {
        set_dest(context, res, x.rd(), true);
    } else if size == 1 {
        let packed = context.pack_half_2x16(res, const_f(0.0));
        a_set(context, x, packed, false);
    } else {
        a_set(context, x, res, false);
    }
}

pub fn a_f2f(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let s = a_one(context, x, false, true, true);
    let mut src_size = x.bits(84, 86);
    let dst_size = x.bits(75, 77);
    if !(1..=3).contains(&src_size) || !(1..=3).contains(&dst_size) {
        a_fail(context, "F2F size");
        return;
    }

    let mut abs = s.abs;
    let mut neg = s.neg;
    let src = if src_size == 1 {
        let raw = a_get(context, s);
        src_size = 2;
        if matches!(x.bits(60, 62), 1 | 3) {
            context.unpack_half_2x16_high(raw)
        } else {
            context.unpack_half_2x16_low(raw)
        }
    } else if src_size == 3 {
        let d = a_double(context, s);
        abs = false;
        neg = false;
        if dst_size == 1 {
            src_size = 2;
            context.fp64_convert_to_fp32(d)
        } else {
            d
        }
    } else {
        a_get(context, s)
    };

    emit_f2f(
        context,
        DstFmt::from(src_size as u8),
        DstFmt::from(dst_size as u8),
        IntegerRound::Pass,
        src,
        x.rd(),
        abs,
        neg,
        false,
    );

    let rnd = x.bits(78, 80);
    if src_size == 2 && dst_size == 1 && rnd != 0 && x.rd() != register_consts::REGISTER_ZERO_INDEX
    {
        let f = context.fp_abs_neg(src, abs, neg, Instruction::FP32);
        let rd = register(x.rd(), RegisterType::Gpr);
        let masked = context.bitwise_and(rd, const_val(0xffff));
        let back = context.unpack_half_2x16_low(masked);
        let gt = context.fp_compare_less(f, back, Instruction::FP32);
        let lt = context.fp_compare_less(back, f, Instruction::FP32);
        let is_neg = context.fp_compare_less(f, const_f(0.0), Instruction::FP32);
        let res = a_directed(context, rnd, rd, gt, lt, Some(is_neg));
        context.copy_to(rd, res);
    }
}

fn a_f2fp_relu(context: &mut EmitterContext, f: Operand) -> Operand {
    let neg = context.i_compare_greater_or_equal_unsigned(f, const_val(i32::MIN));
    let not_nan = context.i_compare_less_or_equal_unsigned(f, const_val(0xff80_0000u32 as i32));
    let clamp = context.bitwise_and(neg, not_nan);
    context.conditional_select(clamp, const_val(0), f)
}

fn a_f2fp_bf16(context: &mut EmitterContext, mut f: Operand, toward_zero: bool) -> Operand {
    let mag = context.bitwise_and(f, const_val(0x7fff_ffff));
    let nan = context.i_compare_greater_unsigned(mag, const_val(0x7f80_0000));
    if !toward_zero {
        let hi16 = context.shift_right_u32(f, const_val(16));
        let odd = context.bitwise_and(hi16, const_val(1));
        let round = context.i_add(odd, const_val(0x7fff));
        f = context.i_add(f, round);
    }
    let shifted = context.shift_right_u32(f, const_val(16));
    context.conditional_select(nan, const_val(0x7fff), shifted)
}

fn a_f2fp_half(
    context: &mut EmitterContext,
    f: Operand,
    mut half: Operand,
    toward_zero: bool,
    relu: bool,
) -> Operand {
    let magnitude = context.bitwise_and(f, const_val(0x7fff_ffff));
    if toward_zero {
        let h_mag = context.bitwise_and(half, const_val(0x7fff));
        let nearest = context.unpack_half_2x16_low(h_mag);
        let finite = context.i_compare_less_unsigned(magnitude, const_val(0x7f80_0000));
        let gt_mag = context.i_compare_greater_unsigned(nearest, magnitude);
        let away = context.bitwise_and(finite, gt_mag);
        let step_back = context.i_add(half, const_val(-1));
        half = context.conditional_select(away, step_back, half);
    }
    if relu {
        let nan = context.i_compare_greater_unsigned(magnitude, const_val(0x7f80_0000));
        half = context.conditional_select(nan, const_val(0x7fff), half);
    }
    half
}

pub fn a_f2fp(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    if x.bit(72) {
        a_fail(context, "F2FP bit 72");
        return;
    }

    let u = a_uniform(context);
    let (a, b) = a_second(context, x, false, true, false);

    if x.bit(78) {
        let fb = a_float(context, b, Instruction::FP32);
        let low = context.pack_half_2x16(fb, const_f(0.0));
        let high = context.shift_left(register(x.rc(), RegisterType::Gpr), const_val(16));
        let res = context.bitwise_or(high, low);
        a_set(context, x, res, u);
        return;
    }

    let mut fb = a_float(context, b, Instruction::FP32);
    let mut fa = a_float(context, a, Instruction::FP32);
    let relu = x.bit(75);
    let toward_zero = x.bits(79, 81) == RoundMode::Rz as i32;

    if relu {
        fb = a_f2fp_relu(context, fb);
        fa = a_f2fp_relu(context, fa);
    }

    if x.bit(76) {
        let bf_hi = a_f2fp_bf16(context, fa, toward_zero);
        let bf_lo = a_f2fp_bf16(context, fb, toward_zero);
        let high = context.shift_left(bf_hi, const_val(16));
        let res = context.bitwise_or(high, bf_lo);
        a_set(context, x, res, u);
        return;
    }

    let mut packed = context.pack_half_2x16(fb, fa);
    if toward_zero || relu {
        let lo_raw = context.bitwise_and(packed, const_val(0xffff));
        let hi_raw = context.shift_right_u32(packed, const_val(16));
        let low = a_f2fp_half(context, fb, lo_raw, toward_zero, relu);
        let high = a_f2fp_half(context, fa, hi_raw, toward_zero, relu);
        let hi_sh = context.shift_left(high, const_val(16));
        packed = context.bitwise_or(hi_sh, low);
    }
    a_set(context, x, packed, u);
}

pub fn a_f2ip(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    if x.bits(72, 78) != 4 || x.rc() != register_consts::REGISTER_ZERO_INDEX {
        a_fail(context, "F2IP form");
        return;
    }

    let u = a_uniform(context);
    let (a, b) = a_second(context, x, false, true, false);
    let mode = decode_round_mode2(x.bits(78, 80));

    let to_byte = |ctx: &mut EmitterContext, f: Operand| -> Operand {
        let r = match mode {
            RoundMode2::Round => ctx.fp_round(f, Instruction::FP32),
            RoundMode2::Floor => ctx.fp_floor(f, Instruction::FP32),
            RoundMode2::Ceil => ctx.fp_ceiling(f, Instruction::FP32),
            RoundMode2::Trunc => ctx.fp_truncate(f, Instruction::FP32),
        };
        let lo = ctx.fp_maximum(r, const_f(0.0), Instruction::FP32);
        let clamped = ctx.fp_minimum(lo, const_f(255.0), Instruction::FP32);
        ctx.fp32_convert_to_u32(clamped)
    };

    let fa = a_float(context, a, Instruction::FP32);
    let fb = a_float(context, b, Instruction::FP32);
    let ba = to_byte(context, fa);
    let bb = to_byte(context, fb);
    let hi = context.shift_left(ba, const_val(8));
    let res = context.bitwise_or(hi, bb);
    a_set(context, x, res, u);
}

// ===========================================================================
// Packed Halves (HADD2, HMUL2, HFMA2)
// ===========================================================================

pub(crate) fn a_half_lanes(
    context: &mut EmitterContext,
    s: ASrc,
    swizzle: i32,
    bf16: bool,
) -> [Operand; 2] {
    let v = a_get(context, s);

    let unpack_lo = |ctx: &mut EmitterContext| -> Operand {
        if bf16 {
            ctx.shift_left(v, const_val(16))
        } else {
            ctx.unpack_half_2x16_low(v)
        }
    };
    let unpack_hi = |ctx: &mut EmitterContext| -> Operand {
        if bf16 {
            ctx.bitwise_and(v, const_val(0xffff_0000u32 as i32))
        } else {
            ctx.unpack_half_2x16_high(v)
        }
    };

    let (lo, hi) = if matches!(s.kind, AKind::Imm) || swizzle == 0 {
        (unpack_lo(context), unpack_hi(context))
    } else if swizzle == 1 {
        if bf16 {
            a_fail(context, "BF16 .F32 source swizzle");
        }
        (v, v)
    } else if swizzle == 3 {
        let h = unpack_hi(context);
        (h, h)
    } else {
        let l = unpack_lo(context);
        (l, l)
    };

    if bf16 {
        let abs_neg = |ctx: &mut EmitterContext, lane: Operand| -> Operand {
            if s.abs && s.neg {
                ctx.bitwise_or(lane, const_val(i32::MIN))
            } else if s.abs {
                ctx.bitwise_and(lane, const_val(0x7fff_ffff))
            } else if s.neg {
                ctx.bitwise_exclusive_or(lane, const_val(i32::MIN))
            } else {
                lane
            }
        };
        return [abs_neg(context, lo), abs_neg(context, hi)];
    }

    [
        context.fp_abs_neg(lo, s.abs, s.neg, Instruction::FP32),
        context.fp_abs_neg(hi, s.abs, s.neg, Instruction::FP32),
    ]
}

/// A source of a packed half instruction, with its modifiers and its swizzle.
type HalfSrc = (ASrc, i32);

/// Whether the source at bit 32 is `B`, and the one at bit 64 `C`.
const fn a_half_b_in_32(x: AmpereOp) -> bool {
    matches!(x.form(), 1 | 4 | 5 | 6)
}

/// Decodes `A` and the sources at bits 32 and 64. `HADD2` and `HMUL2` have no third one.
fn a_half_slots(context: &EmitterContext, x: AmpereOp) -> (HalfSrc, HalfSrc, HalfSrc) {
    let (a, b, c) = a_alu_srcs(context, x, false, false, false);
    let (mut slot32, slot64) = if a_half_b_in_32(x) { (b, c) } else { (c, b) };
    if !matches!(slot32.kind, AKind::Imm) {
        slot32 = slot32.with_mods(x.bit(63), x.bit(62));
    }
    (
        (a.with_mods(x.bit(72), x.bit(73)), x.bits(74, 76)),
        (slot32, x.bits(60, 62)),
        (slot64.with_mods(x.bit(84), x.bit(83)), x.bits(81, 83)),
    )
}

fn a_half_srcs(
    context: &mut EmitterContext,
    x: AmpereOp,
) -> ([Operand; 2], [Operand; 2], [Operand; 2]) {
    let (a, slot32, slot64) = a_half_slots(context, x);
    let ha = a_half_lanes(context, a.0, a.1, false);
    let h32 = a_half_lanes(context, slot32.0, slot32.1, false);
    let h64 = a_half_lanes(context, slot64.0, slot64.1, false);

    if a_half_b_in_32(x) {
        (ha, h32, h64)
    } else {
        (ha, h64, h32)
    }
}

pub(crate) fn a_half_second(
    context: &mut EmitterContext,
    x: AmpereOp,
    bf16: bool,
) -> ([Operand; 2], [Operand; 2]) {
    let (a, slot32, _) = a_half_slots(context, x);
    (
        a_half_lanes(context, a.0, a.1, bf16),
        a_half_lanes(context, slot32.0, slot32.1, bf16),
    )
}

/// Whether the result goes through `max(x, 0.0)`, which `HADD2` does not have.
const fn a_half_relu(x: AmpereOp) -> bool {
    x.bit(79) && matches!(x.opcode() & 0x1ff, 0x031 | 0x032 | 0x035)
}

/// Returns the operands and the modifiers for a `HALF2` operation that does the same as
/// the instruction, or `None` if only the emulation with FP32 lanes does.
fn a_half_packed<const N: usize>(
    context: &mut EmitterContext,
    x: AmpereOp,
    srcs: [HalfSrc; N],
) -> Option<([Operand; N], Half2Flags)> {
    // Bit 85 selects BF16 and bit 78 a single FP32 result.
    if context.options.target_language != TargetLanguage::Spirv
        || x.bit(85)
        || x.bit(78)
        || a_half_relu(x)
    {
        return None;
    }

    let mut flags = Half2Flags::default()
        .with_saturate(x.bit(77))
        .with_flush(x.bit(80));
    for (index, (src, swizzle)) in srcs.into_iter().enumerate() {
        let lanes = if matches!(src.kind, AKind::Imm) || swizzle == 0 {
            Half2Flags::PACKED
        } else if swizzle == 1 {
            // `.F32`
            return None;
        } else {
            let half = u32::from(swizzle == 3);
            [half, half]
        };
        flags = flags.with_operand(index, lanes, src.abs, src.neg);
    }
    Some((srcs.map(|(src, _)| a_get(context, src)), flags))
}

pub(crate) fn a_half_flush(context: &mut EmitterContext, v: [Operand; 2]) -> [Operand; 2] {
    const HALF_MIN_NORMAL: f32 = 6.103_515_6e-5;
    let mut out = v;
    for l in &mut out {
        if l.op_type == OperandType::Constant {
            if l.as_float().abs() < HALF_MIN_NORMAL {
                *l = const_val(l.value & i32::MIN);
            }
        } else {
            let abs_l = context.fp_absolute(*l, Instruction::FP32);
            let is_sub =
                context.fp_compare_less(abs_l, const_f(HALF_MIN_NORMAL), Instruction::FP32);
            let s_zero = context.bitwise_and(*l, const_val(i32::MIN));
            *l = context.conditional_select(is_sub, s_zero, *l);
        }
    }
    out
}

pub(crate) fn a_half_ftz(
    context: &mut EmitterContext,
    x: AmpereOp,
    src: ([Operand; 2], [Operand; 2]),
) -> ([Operand; 2], [Operand; 2]) {
    if x.bit(80) {
        (a_half_flush(context, src.0), a_half_flush(context, src.1))
    } else {
        src
    }
}

fn a_half_result(context: &mut EmitterContext, x: AmpereOp, mut lo: Operand, mut hi: Operand) {
    let sat = x.bit(77);
    if x.bit(85) {
        a_fail(context, "BF16 half pair");
        return;
    }

    if a_half_relu(x) {
        let lo_nan = context.is_nan(lo, Instruction::FP32);
        let lo_max = context.fp_maximum(lo, const_f(0.0), Instruction::FP32);
        let lo_relu = context.conditional_select(lo_nan, lo, lo_max);

        let hi_nan = context.is_nan(hi, Instruction::FP32);
        let hi_max = context.fp_maximum(hi, const_f(0.0), Instruction::FP32);
        let hi_relu = context.conditional_select(hi_nan, hi, hi_max);

        let pred_idx = x.bits(87, 90);
        let pred_inv = x.bit(90);
        if pred_idx == register_consts::PREDICATE_TRUE_INDEX && !pred_inv {
            lo = lo_relu;
            hi = hi_relu;
        } else {
            let p = a_pred(context, x, 87, 90, false);
            lo = context.conditional_select(p, lo_relu, lo);
            hi = context.conditional_select(p, hi_relu, hi);
        }
    }

    if x.bit(78) {
        let out = context.fp_saturate_cond(lo, sat, Instruction::FP32);
        a_set(context, x, out, false);
        return;
    }

    let s_lo = context.fp_saturate_cond(lo, sat, Instruction::FP32);
    let s_hi = context.fp_saturate_cond(hi, sat, Instruction::FP32);
    let mut res = context.pack_half_2x16(s_lo, s_hi);

    if x.bit(80) {
        let lo_exp = context.bitwise_and(res, const_val(0x7c00));
        let lo_sub = context.i_compare_equal(lo_exp, const_val(0));
        let hi_exp = context.bitwise_and(res, const_val(0x7c00_0000));
        let hi_sub = context.i_compare_equal(hi_exp, const_val(0));
        let k_lo =
            context.conditional_select(lo_sub, const_val(0xffff_fc00u32 as i32), const_val(-1));
        let k_hi =
            context.conditional_select(hi_sub, const_val(0xfc00_ffffu32 as i32), const_val(-1));
        let keep = context.bitwise_and(k_lo, k_hi);
        res = context.bitwise_and(res, keep);
    }

    a_set(context, x, res, false);
}

pub fn a_hadd2(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b, _) = a_half_slots(context, x);
    if let Some(([a, b], flags)) = a_half_packed(context, x, [a, b]) {
        let res = context.half2_add(a, b, flags);
        a_set(context, x, res, false);
        return;
    }

    let raw = a_half_second(context, x, false);
    let (a, b) = a_half_ftz(context, x, raw);
    let r0 = context.fp_add(a[0], b[0], Instruction::FP32);
    let r1 = context.fp_add(a[1], b[1], Instruction::FP32);
    a_half_result(context, x, r0, r1);
}

pub fn a_hmul2(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b, _) = a_half_slots(context, x);
    if let Some(([a, b], flags)) = a_half_packed(context, x, [a, b]) {
        let res = context.half2_mul(a, b, flags);
        a_set(context, x, res, false);
        return;
    }

    let raw = a_half_second(context, x, false);
    let (a, b) = a_half_ftz(context, x, raw);
    let r0 = context.fp_multiply(a[0], b[0], Instruction::FP32);
    let r1 = context.fp_multiply(a[1], b[1], Instruction::FP32);
    a_half_result(context, x, r0, r1);
}

pub fn a_hfma2(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    // Bit 86 makes `B` the pair `[-b1, b0]`, which has no `HALF2` form.
    if !x.bit(86) {
        let (a, slot32, slot64) = a_half_slots(context, x);
        let (b, c) = if a_half_b_in_32(x) {
            (slot32, slot64)
        } else {
            (slot64, slot32)
        };
        if let Some(([a, b, c], flags)) = a_half_packed(context, x, [a, b, c]) {
            let res = context.half2_fma(a, b, c, flags);
            a_set(context, x, res, false);
            return;
        }
    }

    let (mut a, mut b, mut c) = a_half_srcs(context, x);
    if x.bit(80) {
        a = a_half_flush(context, a);
        b = a_half_flush(context, b);
        c = a_half_flush(context, c);
    }
    if x.bit(86) {
        let nb1 = context.fp_negate(b[1], Instruction::FP32);
        b = [nb1, b[0]];
    }
    let r0 = context.fp_fused_multiply_add(a[0], b[0], c[0], Instruction::FP32);
    let r1 = context.fp_fused_multiply_add(a[1], b[1], c[1], Instruction::FP32);
    a_half_result(context, x, r0, r1);
}

// ===========================================================================
// Moves / Special Registers / Constant Loads
// ===========================================================================

pub fn a_mov(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let one = a_one(context, x, false, false, false);
    let src = a_get(context, one);
    a_set(context, x, src, false);
}

pub fn a_umov(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let src = if x.form() == 4 {
        const_val(x.imm32() as i32)
    } else {
        register(x.bits(32, 38), RegisterType::Uniform)
    };
    a_set(context, x, src, true);
}

pub fn a_r2ur(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    a_set(context, x, register(x.ra(), RegisterType::Gpr), true);
}

pub fn a_sel(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b) = a_second(context, x, u, false, false);
    let va = a_get(context, a);
    let vb = a_get(context, b);
    let p = a_pred(context, x, 87, 90, u);
    let res = context.conditional_select(p, va, vb);
    a_set(context, x, res, u);
}

pub fn a_cs2r(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let sr = x.bits(72, 80);
    let count = if x.bit(80) { 2 } else { 1 };
    for k in 0..count {
        if x.rd() + k >= register_consts::REGISTER_ZERO_INDEX {
            break;
        }
        let val = if sr == 255 {
            const_val(0)
        } else {
            emit_sreg(context, SReg::from((sr + k) as u8))
        };
        context.copy_to(register(x.rd() + k, RegisterType::Gpr), val);
    }
}

pub fn a_s2r(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let val = emit_sreg(context, SReg::from(x.bits(72, 80) as u8));
    a_set(context, x, val, u);
}

fn a_indexed_bank(bank: i32, offset: i32) -> (i32, i32) {
    if bank > 24 {
        (24, a_push_block(bank) * 0x100 + offset)
    } else {
        (bank, offset)
    }
}

fn a_runtime_banks(context: &mut EmitterContext, bank: i32) -> u32 {
    let function_banks = context.function_constant_banks().unwrap_or_else(|| {
        let banks = a_function_banks(context);
        context.set_function_constant_banks(banks);
        banks
    });
    (function_banks | (1u32 << 1) | (1u32 << (bank & 31))) & !1u32
}

/// Constant buffers that the instructions of the current function name.
fn a_function_banks(context: &EmitterContext) -> u32 {
    context
        .function_blocks()
        .iter()
        .flat_map(|b| b.op_codes.iter())
        .map(AmpereOp::from_inst)
        .filter(|&y| reads_constant_bank(y) && !y.bit(91))
        .fold(0, |banks, y| {
            let (bank, _) = a_map_c0(context, y.bits(54, 59), y.signed_field(38, 54) as i32);
            banks | (1u32 << (bank & 31))
        })
}

fn a_load_constant(
    context: &mut EmitterContext,
    x: AmpereOp,
    slot: Operand,
    index: Operand,
    offset: i32,
    uniform: bool,
    banks: Option<u32>,
) {
    let size = x.bits(73, 76);
    if size > 5 {
        a_fail(context, &format!("constant load size {size}"));
        return;
    }

    let addr = context.i_add(index, const_val(offset));
    let word_offset = context.shift_right_u32(addr, const_val(2));
    let rd = a_rd(x, uniform);
    let zero = if uniform {
        register_consts::UNIFORM_ZERO_INDEX
    } else {
        register_consts::REGISTER_ZERO_INDEX
    };
    let count = if size == 5 { 2 } else { 1 };

    for k in 0..count {
        if rd + k >= zero {
            break;
        }
        let off = context.i_add(word_offset, const_val(k));
        let mut value = emit_load_constant_banks(context, slot, off, banks);
        if size < 4 {
            let bit_off = get_bit_offset(context, addr);
            value = extract_small_int(context, size as u8, bit_off, value);
        }
        context.copy_to(a_dest_reg(rd + k, uniform), value);
    }
}

pub fn a_uldc(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);

    if x.opcode() == 0xab9 && x.bit(91) {
        let size = x.bits(73, 76);
        if size > 5 {
            a_fail(context, &format!("ULDC bindless size {size}"));
            return;
        }
        let offset = x.signed_field(38, 54) as i32;
        let rd = a_rd(x, true);
        let count = if size == 5 { 2 } else { 1 };
        // The first word might replace the handle.
        let base = a_bindless_constant_base(context, x.bits(24, 30));
        for k in 0..count {
            if rd + k >= register_consts::UNIFORM_ZERO_INDEX {
                break;
            }
            let mut value =
                a_load_bindless_constant(context, base, const_val(0), (offset & !3) + 4 * k);
            if size < 4 {
                value = extract_small_int(context, size as u8, const_val((offset & 3) * 8), value);
            }
            context.copy_to(a_dest_reg(rd + k, true), value);
        }
        return;
    }

    if x.opcode() == 0xabb {
        let (bank, offset) = a_indexed_bank(x.bits(54, 59), x.signed_field(38, 54) as i32);
        a_load_constant(
            context,
            x,
            const_val(bank),
            register(x.bits(24, 30), RegisterType::Uniform),
            offset,
            true,
            None,
        );
    } else {
        let (bank, offset) = a_map_c0(context, x.bits(54, 59), x.bits(38, 54));
        a_load_constant(
            context,
            x,
            const_val(bank),
            const_val(0),
            offset,
            true,
            None,
        );
    }
}

pub fn a_ldc_bindless(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let size = x.bits(73, 76);
    if !x.bit(91) || size > 5 {
        a_fail(context, &format!("0x582 bindless LDC size {size}"));
        return;
    }

    let rb = x.bits(64, 72);
    let index = if rb == register_consts::REGISTER_ZERO_INDEX {
        const_val(0)
    } else {
        register(rb, RegisterType::Gpr)
    };
    let addr = context.i_add(index, const_val(x.signed_field(38, 54) as i32));
    let word = context.bitwise_and(addr, const_val(!3));
    let count = if size == 5 { 2 } else { 1 };
    let base = a_bindless_constant_base(context, x.bits(24, 30));

    for k in 0..count {
        if x.rd() + k >= register_consts::REGISTER_ZERO_INDEX {
            break;
        }
        let mut value = a_load_bindless_constant(context, base, word, 4 * k);
        if size < 4 {
            let bit_off = get_bit_offset(context, addr);
            value = extract_small_int(context, size as u8, bit_off, value);
        }
        context.copy_to(register(x.rd() + k, RegisterType::Gpr), value);
    }
}

pub fn a_ldc(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let mode = x.bits(78, 80);

    if x.bit(91) || mode == 1 {
        a_fail(context, "LDC with bindless bank or .IL address mode");
        return;
    }

    if mode != 0 {
        let ra = register(x.ra(), RegisterType::Gpr);
        let bank_hi = context.shift_right_u32(ra, const_val(16));
        let slot = context.i_add(const_val(x.bits(54, 59)), bank_hi);
        let low16 = context.bitwise_and(ra, const_val(0xffff));
        let banks = a_runtime_banks(context, x.bits(54, 59));
        a_load_constant(
            context,
            x,
            slot,
            low16,
            x.signed_field(38, 54) as i32,
            false,
            Some(banks),
        );
        return;
    }

    if x.ra() == register_consts::REGISTER_ZERO_INDEX {
        let (bank, offset) = a_map_c0(context, x.bits(54, 59), x.bits(38, 54));
        a_load_constant(
            context,
            x,
            const_val(bank),
            const_val(0),
            offset,
            false,
            None,
        );
    } else {
        let (bank, offset) = a_indexed_bank(x.bits(54, 59), x.signed_field(38, 54) as i32);
        a_load_constant(
            context,
            x,
            const_val(bank),
            register(x.ra(), RegisterType::Gpr),
            offset,
            false,
            None,
        );
    }
}

pub fn a_fswzadd(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let res = context.fp_swizzle_add(
        register(x.ra(), RegisterType::Gpr),
        register(x.rc(), RegisterType::Gpr),
        x.bits(32, 40),
    );
    a_set(context, x, res, false);
}

// ===========================================================================
// Integer ALU
// ===========================================================================

pub fn a_isetp(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b) = a_second(context, x, u, false, false);

    let cmp_op = decode_icomp(x.bits(76, 79));
    let signed = x.bit(73);
    let src_a = a_get(context, a);
    let src_b = a_get(context, b);

    let cmp = if x.bit(72) {
        let low = a_pred(context, x, 68, 71, u);
        let eq = context.i_compare_equal(src_a, src_b);
        match cmp_op {
            IComp::F => const_val(IR_FALSE),
            IComp::T => const_val(IR_TRUE),
            IComp::Eq => context.bitwise_and(eq, low),
            IComp::Ne => {
                let ne = context.i_compare_not_equal(src_a, src_b);
                context.bitwise_or(ne, low)
            }
            IComp::Lt | IComp::Le => {
                let lt = get_int_comparison(context, IComp::Lt, src_a, src_b, signed);
                let eq_low = context.bitwise_and(eq, low);
                context.bitwise_or(lt, eq_low)
            }
            IComp::Gt | IComp::Ge => {
                let gt = get_int_comparison(context, IComp::Gt, src_a, src_b, signed);
                let eq_low = context.bitwise_and(eq, low);
                context.bitwise_or(gt, eq_low)
            }
        }
    } else {
        get_int_comparison(context, cmp_op, src_a, src_b, signed)
    };

    let not_cmp = context.bitwise_not(cmp);
    let p = a_pred(context, x, 87, 90, u);
    let bop = decode_bool_op(x.bits(74, 76));
    let r0 = get_pred_logical_op(context, bop, cmp, p);
    let r1 = get_pred_logical_op(context, bop, not_cmp, p);
    a_set_pred_pair(context, x, r0, r1, u);
}

pub fn a_guard_cull(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let imm = x.imm32();
    let pd = x.bits(81, 84);
    let pd2 = x.bits(84, 87);
    let ps = x.bits(87, 90);
    let cmp = x.bits(76, 79);
    let plain =
        pd2 == register_consts::PREDICATE_TRUE_INDEX && ps == register_consts::PREDICATE_TRUE_INDEX;

    if plain && pd == register_consts::PREDICATE_TRUE_INDEX {
        return;
    }
    if !plain
        || context.definitions.stage != ShaderStage::Vertex
        || !(imm == 0x8000_0000 && cmp == 6)
    {
        a_fail(context, "0x80d non-guard-band cull");
    }
    a_set_pred(context, pd, const_val(IR_FALSE), false);
}

pub fn a_iadd3(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let srcs: [ASrc; 3] = a_alu_srcs(context, x, u, true, false).into();
    let ex = x.bit(74);

    let mut terms: Vec<Operand> = Vec::with_capacity(6);
    let mut plus_one = 0i32;

    for s in srcs {
        let mut v = a_get(context, s);
        if s.neg {
            v = context.bitwise_not(v);
            if !ex {
                plus_one += 1;
            }
        }
        terms.push(v);
    }

    if ex {
        for (lo, not_bit) in [(87u32, 90u32), (77, 80)] {
            if x.bits(lo, lo + 3) == register_consts::PREDICATE_TRUE_INDEX && x.bit(not_bit) {
                continue;
            }
            let p = a_pred(context, x, lo, not_bit, u);
            terms.push(context.conditional_select(p, const_val(1), const_val(0)));
        }
    }

    if plus_one != 0 {
        terms.push(const_val(plus_one));
    }

    let o0 = x.bits(81, 84);
    let o1 = x.bits(84, 87);
    let carries =
        o0 != register_consts::PREDICATE_TRUE_INDEX || o1 != register_consts::PREDICATE_TRUE_INDEX;

    let mut sum = terms[0];
    let mut carry_count = const_val(0);

    for &t in &terms[1..] {
        let next = context.i_add(sum, t);
        if carries {
            let lt = context.i_compare_less_unsigned(next, sum);
            let inc = context.conditional_select(lt, const_val(1), const_val(0));
            carry_count = context.i_add(carry_count, inc);
        }
        sum = next;
    }

    a_set(context, x, sum, u);

    if carries {
        let c0 = context.i_compare_not_equal(carry_count, const_val(0));
        let c1 = context.i_compare_less_unsigned(const_val(1), carry_count);
        a_set_pred(context, o0, c0, u);
        a_set_pred(context, o1, c1, u);
    }
}

fn a_imad_carry_in(context: &mut EmitterContext, x: AmpereOp, u: bool) -> Option<Operand> {
    if !x.bit(74) || (x.bits(87, 90) == register_consts::PREDICATE_TRUE_INDEX && x.bit(90)) {
        return None;
    }
    let p = a_pred(context, x, 87, 90, u);
    Some(context.conditional_select(p, const_val(1), const_val(0)))
}

fn a_imad_srcs(context: &EmitterContext, x: AmpereOp, u: bool) -> (ASrc, ASrc, ASrc) {
    let (a, b, c) = a_alu_srcs(context, x, u, true, false);
    (a.with_mods(false, false), b.with_mods(false, false), c)
}

pub fn a_imad(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b, c) = a_imad_srcs(context, x, u);

    if x.bits(81, 84) != register_consts::PREDICATE_TRUE_INDEX {
        a_fail(context, "IMAD predicate output");
    }

    let va = a_get(context, a);
    let vb = a_int(context, b);
    let mut res = context.i_multiply(va, vb);

    if x.bit(74) && c.neg {
        let vc = a_get(context, c);
        let not_c = context.bitwise_not(vc);
        res = context.i_add(res, not_c);
    } else if !c.is_zero_reg() {
        let vc = a_int(context, c);
        res = context.i_add(res, vc);
    }

    if let Some(carry_in) = a_imad_carry_in(context, x, u) {
        res = context.i_add(res, carry_in);
    }

    a_set(context, x, res, u);
}

pub fn a_idp(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b, c) = a_alu_srcs(context, x, false, false, false);

    if x.bit(72) || x.bit(75) || x.bits(78, 81) != 0 || (!x.bit(76) && x.bit(77)) {
        a_fail(context, "IDP modifiers");
    }

    let signed_a = x.bit(73);
    let signed_b = x.bit(74);
    let two = x.bit(76);
    let a_bits = if two { 16 } else { 8 };
    let b_first = if x.bit(77) { 2 } else { 0 };
    let va = a_get(context, a);
    let vb = a_get(context, b);
    let mut res = a_get(context, c);

    for i in 0..(if two { 2 } else { 4 }) {
        let pa = if signed_a {
            context.bitfield_extract_s32(va, const_val(i * a_bits), const_val(a_bits))
        } else {
            context.bitfield_extract_u32(va, const_val(i * a_bits), const_val(a_bits))
        };
        let pb = if signed_b {
            context.bitfield_extract_s32(vb, const_val((b_first + i) * 8), const_val(8))
        } else {
            context.bitfield_extract_u32(vb, const_val((b_first + i) * 8), const_val(8))
        };
        let prod = context.i_multiply(pa, pb);
        res = context.i_add(res, prod);
    }

    a_set(context, x, res, false);
}

pub fn a_imad_wide(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b, c) = a_imad_srcs(context, x, u);

    if c.neg {
        a_fail(context, "IMAD.WIDE negation");
    }

    let src_a = a_get(context, a);
    let src_b = a_get(context, b);
    let signed = x.bit(73);

    let mut lo = context.i_multiply(src_a, src_b);
    let mut hi = if signed {
        context.multiply_high_s32(src_a, src_b)
    } else {
        context.multiply_high_u32(src_a, src_b)
    };
    let mut carry_out = const_val(0);
    let carry_in = a_imad_carry_in(context, x, u);

    if !c.is_zero_reg() || carry_in.is_some() {
        let c_lo = a_get(context, c);
        let mut sum = context.i_add(lo, c_lo);
        let lt1 = context.i_compare_less_unsigned(sum, lo);
        let mut carry = context.conditional_select(lt1, const_val(1), const_val(0));

        if let Some(ci) = carry_in {
            let next = context.i_add(sum, ci);
            let lt2 = context.i_compare_less_unsigned(next, sum);
            let c2 = context.conditional_select(lt2, const_val(1), const_val(0));
            carry = context.bitwise_or(carry, c2);
            sum = next;
        }

        let c_hi = a_get_high(context, c);
        let hi1 = context.i_add(hi, c_hi);
        let hi2 = context.i_add(hi1, carry);
        let ov1 = context.i_compare_less_unsigned(hi1, hi);
        let ov2 = context.i_compare_less_unsigned(hi2, hi1);
        let co1 = context.conditional_select(ov1, const_val(1), const_val(0));
        let co2 = context.conditional_select(ov2, const_val(1), const_val(0));
        carry_out = context.bitwise_or(co1, co2);
        hi = hi2;
        lo = sum;
    }

    let co_pred = context.i_compare_not_equal(carry_out, const_val(0));
    a_set_pred(context, x.bits(81, 84), co_pred, u);

    let rd = a_rd(x, u);
    let zero = if u {
        register_consts::UNIFORM_ZERO_INDEX
    } else {
        register_consts::REGISTER_ZERO_INDEX
    };
    if rd < zero {
        context.copy_to(a_dest_reg(rd, u), lo);
        if rd + 1 < zero {
            context.copy_to(a_dest_reg(rd + 1, u), hi);
        }
    }
}

pub fn a_imad_hi(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b, c) = a_imad_srcs(context, x, false);

    if c.neg {
        a_fail(context, "IMAD.HI negation");
    }

    let src_a = a_get(context, a);
    let src_b = a_int(context, b);
    let mut res = if x.bit(73) {
        context.multiply_high_s32(src_a, src_b)
    } else {
        context.multiply_high_u32(src_a, src_b)
    };
    let mut carry_out = const_val(0);
    let carry_in = a_imad_carry_in(context, x, false);

    if !c.is_zero_reg() || carry_in.is_some() {
        let lo = context.i_multiply(src_a, src_b);
        let c_lo = a_get(context, c);
        let sum = context.i_add(lo, c_lo);
        let lt1 = context.i_compare_less_unsigned(sum, lo);
        let mut carry = context.conditional_select(lt1, const_val(1), const_val(0));

        if let Some(ci) = carry_in {
            let next = context.i_add(sum, ci);
            let lt2 = context.i_compare_less_unsigned(next, sum);
            let c2 = context.conditional_select(lt2, const_val(1), const_val(0));
            carry = context.bitwise_or(carry, c2);
            let _ = next;
        }

        let c_hi = a_get_high(context, c);
        let hi1 = context.i_add(res, c_hi);
        let hi2 = context.i_add(hi1, carry);
        let ov1 = context.i_compare_less_unsigned(hi1, res);
        let ov2 = context.i_compare_less_unsigned(hi2, hi1);
        let co1 = context.conditional_select(ov1, const_val(1), const_val(0));
        let co2 = context.conditional_select(ov2, const_val(1), const_val(0));
        carry_out = context.bitwise_or(co1, co2);
        res = hi2;
    }

    let co_pred = context.i_compare_not_equal(carry_out, const_val(0));
    a_set_pred(context, x.bits(81, 84), co_pred, false);
    a_set(context, x, res, false);
}

pub fn a_lop3(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b, c) = a_alu_srcs(context, x, u, false, false);
    let va = a_get(context, a);
    let vb = a_get(context, b);
    let vc = a_get(context, c);
    let res = lop3_expression::get_from_truth_table(context, va, vb, vc, x.bits(72, 80))
        .unwrap_or_else(|| const_val(0));

    a_set(context, x, res, u);

    let pd = x.bits(81, 84);
    if pd != register_consts::PREDICATE_TRUE_INDEX {
        let nz = context.i_compare_not_equal(res, const_val(0));
        let q = a_pred(context, x, 87, 90, u);
        let pv = if x.bit(80) {
            context.bitwise_and(nz, q)
        } else {
            context.bitwise_or(nz, q)
        };
        a_set_pred(context, pd, pv, u);
    }
}

pub fn a_shf(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b, c) = a_alu_srcs(context, x, u, false, false);

    let sh_type = x.bits(73, 75);
    let wide = sh_type <= 1;
    let signed = matches!(sh_type, 0 | 2);
    let wrap = x.bit(75);
    let right = x.bit(76);
    let high = x.bit(80);
    let max_sh = if wide { 64 } else { 32 };

    let lo = a_get(context, a);
    let sh_raw = a_get(context, b);
    let hi = a_get(context, c);

    let sh = if wrap {
        context.bitwise_and(sh_raw, const_val(max_sh - 1))
    } else {
        context.i_minimum_u32(sh_raw, const_val(max_sh))
    };

    let res = if !right && !high {
        let lt32 = context.i_compare_less_unsigned(sh, const_val(32));
        let shifted = context.shift_left(lo, sh);
        context.conditional_select(lt32, shifted, const_val(0))
    } else if right && high {
        let shr = if signed {
            let clamped = context.i_minimum_u32(sh, const_val(31));
            context.shift_right_s32(hi, clamped)
        } else {
            context.shift_right_u32(hi, sh)
        };
        if signed {
            shr
        } else {
            let lt32 = context.i_compare_less_unsigned(sh, const_val(32));
            context.conditional_select(lt32, shr, const_val(0))
        }
    } else {
        let inner = context.i_compare_equal(sh, const_val(0));
        let under32 = context.i_compare_less_unsigned(sh, const_val(32));
        let back = context.i_subtract(const_val(32), sh);
        let over = context.i_subtract(sh, const_val(32));

        if right {
            let lo_shr = context.shift_right_u32(lo, sh);
            let hi_shl = context.shift_left(hi, back);
            let combined = context.bitwise_or(lo_shr, hi_shl);
            let v = context.conditional_select(inner, lo, combined);
            let shifted_hi = if signed {
                let c_over = context.i_minimum_u32(over, const_val(31));
                context.shift_right_s32(hi, c_over)
            } else {
                context.shift_right_u32(hi, over)
            };
            let big = if signed {
                shifted_hi
            } else {
                let over_lt32 = context.i_compare_less_unsigned(over, const_val(32));
                context.conditional_select(over_lt32, shifted_hi, const_val(0))
            };
            context.conditional_select(under32, v, big)
        } else {
            let hi_shl = context.shift_left(hi, sh);
            let lo_shr = context.shift_right_u32(lo, back);
            let combined = context.bitwise_or(hi_shl, lo_shr);
            let v = context.conditional_select(inner, hi, combined);
            let over_lt32 = context.i_compare_less_unsigned(over, const_val(32));
            let lo_shl_over = context.shift_left(lo, over);
            let big = context.conditional_select(over_lt32, lo_shl_over, const_val(0));
            context.conditional_select(under32, v, big)
        }
    };

    a_set(context, x, res, u);
}

pub fn a_lea(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b, c) = a_alu_srcs(context, x, u, false, false);

    let shift = x.bits(75, 80);
    let high = x.bit(80);
    let ex = x.bit(74);
    let neg_inter = x.bit(72);

    let mut src_b = a_get(context, b);
    let neg_b = matches!(x.form(), 1 | 5 | 6) && x.bit(63);
    if neg_b {
        src_b = context.bitwise_not(src_b);
    }

    let lo = a_get(context, a);
    let mut t = if high {
        let hi = if x.bit(73) {
            context.shift_right_s32(lo, const_val(31))
        } else {
            a_get(context, c)
        };
        if shift == 0 {
            hi
        } else {
            let h_shl = context.shift_left(hi, const_val(shift));
            let l_shr = context.shift_right_u32(lo, const_val(32 - shift));
            context.bitwise_or(h_shl, l_shr)
        }
    } else {
        context.shift_left(lo, const_val(shift))
    };

    let mut plus_one = i32::from(neg_b && !ex);
    if neg_inter {
        t = context.bitwise_not(t);
        if !ex {
            plus_one += 1;
        }
    }

    let mut sum = context.i_add(t, src_b);
    let mut carry = context.i_compare_less_unsigned(sum, t);

    for _ in 0..plus_one {
        let next = context.i_add(sum, const_val(1));
        let ov = context.i_compare_less_unsigned(next, sum);
        carry = context.bitwise_or(carry, ov);
        sum = next;
    }

    if ex && !(x.bits(87, 90) == register_consts::PREDICATE_TRUE_INDEX && x.bit(90)) {
        let p = a_pred(context, x, 87, 90, u);
        let inc = context.conditional_select(p, const_val(1), const_val(0));
        let next = context.i_add(sum, inc);
        let ov = context.i_compare_less_unsigned(next, sum);
        carry = context.bitwise_or(carry, ov);
        sum = next;
    }

    a_set(context, x, sum, u);
    a_set_pred(context, x.bits(81, 84), carry, u);
}

pub fn a_imnmx(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b) = a_second(context, x, u, false, false);
    let src_a = a_get(context, a);
    let src_b = a_get(context, b);
    let signed = x.bit(73);

    let mn = if signed {
        context.i_minimum_s32(src_a, src_b)
    } else {
        context.i_minimum_u32(src_a, src_b)
    };
    let mx = if signed {
        context.i_maximum_s32(src_a, src_b)
    } else {
        context.i_maximum_u32(src_a, src_b)
    };
    let p = a_pred(context, x, 87, 90, u);
    let res = context.conditional_select(p, mn, mx);
    a_set(context, x, res, u);
}

pub fn a_vabsdiff(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (a, b, c) = a_alu_srcs(context, x, false, false, false);
    let src_a = a_get(context, a);
    let src_b = a_get(context, b);
    let src_c = a_get(context, c);
    let signed = x.bit(73);

    let mn = if signed {
        context.i_minimum_s32(src_a, src_b)
    } else {
        context.i_minimum_u32(src_a, src_b)
    };
    let mx = if signed {
        context.i_maximum_s32(src_a, src_b)
    } else {
        context.i_maximum_u32(src_a, src_b)
    };
    let diff = context.i_subtract(mx, mn);
    let res = context.i_add(diff, src_c);
    a_set(context, x, res, false);
}

pub fn a_iabs(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let one = a_one(context, x, false, false, false);
    let v = a_get(context, one);
    let res = context.i_absolute(v);
    a_set(context, x, res, false);
}

pub fn a_i2i(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let one = a_one(context, x, false, false, false);
    let src = a_get(context, one);
    let res = match x.bits(76, 78) {
        0 => context.i_clamp_s32(src, const_val(0), const_val(i32::from(u8::MAX))),
        1 => context.i_clamp_s32(
            src,
            const_val(i32::from(i8::MIN)),
            const_val(i32::from(i8::MAX)),
        ),
        2 => context.i_clamp_s32(src, const_val(0), const_val(i32::from(u16::MAX))),
        _ => context.i_clamp_s32(
            src,
            const_val(i32::from(i16::MIN)),
            const_val(i32::from(i16::MAX)),
        ),
    };
    a_set(context, x, res, false);
}

pub fn a_prmt(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b, c) = a_alu_srcs(context, x, u, false, false);
    let va = a_get(context, a);
    let vb = a_get(context, b);
    let vc = a_get(context, c);
    let mode = PMode::from(x.bits(72, 75) as u8);
    let res = emit_prmt_value(context, va, vb, vc, mode);
    a_set(context, x, res, u);
}

pub fn a_popc(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let one = a_one(context, x, u, false, false);
    let mut src = a_get(context, one);
    if x.bit(63) && matches!(x.form(), 1 | 5 | 6) {
        src = context.bitwise_not(src);
    }
    let res = context.bit_count(src);
    a_set(context, x, res, u);
}

pub fn a_flo(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let one = a_one(context, x, u, false, false);
    let mut src = a_get(context, one);
    if x.bit(63) && matches!(x.form(), 1 | 5 | 6) {
        src = context.bitwise_not(src);
    }

    let mut res = if x.bit(73) {
        context.find_msb_s32(src)
    } else {
        context.find_msb_u32(src)
    };
    if x.bit(74) {
        let is_valid = context.i_compare_not_equal(res, const_val(-1));
        let flipped = context.bitwise_exclusive_or(res, const_val(31));
        res = context.conditional_select(is_valid, flipped, res);
    }
    a_set(context, x, res, u);
}

pub fn a_brev(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let one = a_one(context, x, u, false, false);
    let src = a_get(context, one);
    let res = context.bitfield_reverse(src);
    a_set(context, x, res, u);
}

pub fn a_sgxt(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (a, b) = a_second(context, x, u, false, false);
    let n_raw = a_get(context, b);
    let n = if x.bit(75) {
        context.bitwise_and(n_raw, const_val(31))
    } else {
        context.i_minimum_u32(n_raw, const_val(32))
    };
    let src = a_get(context, a);
    let extracted = if x.bit(73) {
        context.bitfield_extract_s32(src, const_val(0), n)
    } else {
        context.bitfield_extract_u32(src, const_val(0), n)
    };
    let is_zero = context.i_compare_equal(n, const_val(0));
    let res = context.conditional_select(is_zero, const_val(0), extracted);
    a_set(context, x, res, u);
}

pub fn a_bmsk(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let (sa, sb) = a_second(context, x, u, false, false);

    let a = a_get(context, sa);
    let b = a_get(context, sb);
    let a1 = context.bitwise_and(a, const_val(31));
    let b1 = context.bitwise_and(b, const_val(31));
    let sum = context.i_add(a1, b1);
    let mut mask0 = context.shift_left(const_val(-1), a1);
    let mut reaches_top = context.i_compare_greater_or_equal_unsigned(sum, const_val(32));

    if !x.bit(75) {
        let a_over = context.i_compare_greater_or_equal_unsigned(a, const_val(32));
        mask0 = context.conditional_select(a_over, const_val(0), mask0);
        let b_over = context.i_compare_greater_or_equal_unsigned(b, const_val(32));
        let ab_over = context.bitwise_or(a_over, b_over);
        reaches_top = context.bitwise_or(reaches_top, ab_over);
    }

    let b1_zero = context.i_compare_equal(b1, const_val(0));
    let sum_m31 = context.bitwise_and(sum, const_val(31));
    let sh_above = context.shift_left(const_val(-1), sum_m31);
    let mut above = context.conditional_select(b1_zero, const_val(-1), sh_above);
    above = context.conditional_select(reaches_top, const_val(0), above);

    let not_above = context.bitwise_not(above);
    let res = context.bitwise_and(mask0, not_above);
    a_set(context, x, res, u);
}

pub fn a_pixel_covered(context: &mut EmitterContext) {
    // The modes are not numbered like `PixMode` on Maxwell. They are the sample count, the
    // coverage mask, the centroid offset, the sample index and the inner coverage.
    const COVERAGE_MASK: i32 = 1;
    const MY_INDEX: i32 = 3;

    let x = AmpereOp::from_inst(&context.curr_op);
    let form = x.bits(78, 81);
    let io_variable = match form {
        COVERAGE_MASK => IoVariable::SampleMask,
        MY_INDEX => IoVariable::SampleId,
        _ => IoVariable::Invalid,
    };
    if io_variable == IoVariable::Invalid || context.definitions.stage != ShaderStage::Fragment {
        a_fail(context, &format!("0x925 form {form}"));
        a_set(context, x, const_val(1), false);
        return;
    }
    let mut sources = vec![const_val(io_variable as i32)];
    if io_variable == IoVariable::SampleMask {
        // The first word, which has the 32 lowest samples.
        sources.push(const_val(0));
    }
    let value = context.load_io_indexed(StorageKind::Input, &sources);
    a_set(context, x, value, false);
}

// ===========================================================================
// Predicates / Warp Vote & Shuffle
// ===========================================================================

pub fn a_r2p(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let mask = if x.opcode() == 0x804 {
        const_val(x.imm32() as i32)
    } else {
        register(x.rb(), RegisterType::Gpr)
    };
    emit_r2p(
        context,
        register(x.ra(), RegisterType::Gpr),
        mask,
        decode_byte_sel(x.bits(76, 78)),
        false,
    );
}

pub fn a_p2r(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let mask = if x.opcode() == 0x803 {
        const_val(x.imm32() as i32)
    } else {
        register(x.rb(), RegisterType::Gpr)
    };
    emit_p2r(
        context,
        register(x.ra(), RegisterType::Gpr),
        x.rd(),
        mask,
        decode_byte_sel(x.bits(76, 78)),
        false,
    );
}

pub fn a_up2ur(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let imm = x.imm32();
    let mut res = if x.bits(24, 30) == register_consts::UNIFORM_ZERO_INDEX {
        const_val(0)
    } else {
        let ra = register(x.bits(24, 30), RegisterType::Uniform);
        let clear = const_val(!(imm as i32 & 0xff));
        context.bitwise_and(ra, clear)
    };

    for k in 0..8i32 {
        if ((imm >> k) & 1) != 0 {
            let p = a_pred_reg(k, true);
            let bit = context.conditional_select(p, const_val(1 << k), const_val(0));
            res = context.bitwise_or(res, bit);
        }
    }
    a_set(context, x, res, true);
}

fn a_pred_lut(
    context: &mut EmitterContext,
    a: Operand,
    b: Operand,
    c: Operand,
    lut: i32,
) -> Operand {
    let lut = lut & 0xff;
    if lut == 0 {
        return const_val(IR_FALSE);
    }
    if lut == 0xff {
        return const_val(IR_TRUE);
    }

    let mut res: Option<Operand> = None;
    for m in 0..8 {
        let bit = (if (m & 4) != 0 { 0xf0 } else { 0x0f })
            & (if (m & 2) != 0 { 0xcc } else { 0x33 })
            & (if (m & 1) != 0 { 0xaa } else { 0x55 });
        if (lut & bit) == 0 {
            continue;
        }
        let ta = if (m & 4) != 0 {
            a
        } else {
            context.bitwise_not(a)
        };
        let tb = if (m & 2) != 0 {
            b
        } else {
            context.bitwise_not(b)
        };
        let tc = if (m & 1) != 0 {
            c
        } else {
            context.bitwise_not(c)
        };
        let ab = context.bitwise_and(ta, tb);
        let term = context.bitwise_and(ab, tc);
        res = Some(res.map_or(term, |prev| context.bitwise_or(prev, term)));
    }
    res.unwrap_or_else(|| const_val(IR_FALSE))
}

pub fn a_plop3(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u = a_uniform(context);
    let a = a_pred(context, x, 87, 90, u);
    let b = a_pred(context, x, 77, 80, u);
    let c = a_pred(context, x, 68, 71, u || x.bit(67));

    let lut0 = x.bits(64, 67) | (x.bits(72, 77) << 3);
    let lut1 = x.bits(16, 24);

    let r0 = a_pred_lut(context, a, b, c, lut0);
    let r1 = a_pred_lut(context, a, b, c, lut1);
    a_set_pred(context, x.bits(81, 84), r0, u);
    a_set_pred(context, x.bits(84, 87), r1, u);
}

pub fn a_plop3_sign(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let pd0 = x.bits(81, 84);
    if pd0 == register_consts::PREDICATE_TRUE_INDEX {
        return;
    }

    let (ra, rb, rc) = a_alu_srcs(context, x, false, false, false);
    let va = a_get(context, ra);
    let vb = a_get(context, rb);
    let vc = a_get(context, rc);
    let a = context.i_compare_less(va, const_val(0));
    let b = context.i_compare_less(vb, const_val(0));
    let c = context.i_compare_less(vc, const_val(0));
    let res = a_pred_lut(context, a, b, c, x.bits(72, 80));
    a_set_pred(context, pd0, res, false);
}

pub fn a_vote(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let to_uniform = x.opcode() == 0x886;
    let pred = a_pred(context, x, 87, 90, false);

    let mode = VoteMode::from(x.bits(72, 74) as u8);
    let vote = emit_vote(context, mode, pred);
    a_set_pred(context, x.bits(81, 84), vote, to_uniform);

    let rd = a_rd(x, to_uniform);
    let zero = if to_uniform {
        register_consts::UNIFORM_ZERO_INDEX
    } else {
        register_consts::REGISTER_ZERO_INDEX
    };
    if rd != zero {
        let ballot = emit_ballot(context, pred);
        context.copy_to(a_dest_reg(rd, to_uniform), ballot);
    }
}

pub fn a_shfl(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let lane_imm = matches!(x.opcode(), 0x989 | 0xf89);
    let c_imm = matches!(x.opcode(), 0x589 | 0xf89);

    let src_a = register(x.ra(), RegisterType::Gpr);
    let lane = if lane_imm {
        const_val(x.bits(53, 58))
    } else {
        register(x.rb(), RegisterType::Gpr)
    };
    let c = if c_imm {
        const_val(x.bits(40, 53))
    } else {
        register(x.rc(), RegisterType::Gpr)
    };

    let (res, valid) = match decode_shfl_mode(x.bits(58, 60)) {
        ShflMode::Idx => context.shuffle_valid(src_a, lane, c),
        ShflMode::Up => context.shuffle_up_valid(src_a, lane, c),
        ShflMode::Down => context.shuffle_down_valid(src_a, lane, c),
        ShflMode::Bfly => context.shuffle_xor_valid(src_a, lane, c),
    };

    a_set(context, x, res, false);
    a_set_pred(context, x.bits(81, 84), valid, false);
}

#[allow(dead_code)]
fn _keep_lssize_import(_: LsSize) {}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::*;
    use crate::decoders::block::Block;
    use crate::descriptors::SetBindingPair;
    use crate::gpu_accessor::{GpuAccessor, NullGpuAccessor};
    use crate::ir::IrNode;
    use crate::ir::interpreter::{self, Values};
    use crate::translation::target::TranslationFlags;
    use crate::translation::translation_options::TranslationOptions;
    use crate::translation::translator;

    // Register forms (`R, R, R`), with `B` at bit 32 and `C` at bit 64.
    const HADD2: u128 = 0x230;
    const HMUL2: u128 = 0x232;
    const HFMA2: u128 = 0x231;

    const NEG_A: u128 = 1 << 72;
    const ABS_A: u128 = 1 << 73;
    const F32_A: u128 = 1 << 74;
    const H0_A: u128 = 2 << 74;
    const H1_A: u128 = 3 << 74;
    const F32_B: u128 = 1 << 60;
    const H0_B: u128 = 2 << 60;
    const H1_B: u128 = 3 << 60;
    const ABS_B: u128 = 1 << 62;
    const NEG_B: u128 = 1 << 63;
    const F32_C: u128 = 1 << 81;
    const H0_C: u128 = 2 << 81;
    const H1_C: u128 = 3 << 81;
    const ABS_C: u128 = 1 << 83;
    const NEG_C: u128 = 1 << 84;
    const SAT: u128 = 1 << 77;
    const F32_OUT: u128 = 1 << 78;
    const FTZ: u128 = 1 << 80;
    const BF16: u128 = 1 << 85;
    const SWAP_B: u128 = 1 << 86;
    /// `.RELU` with the predicate `PT`.
    const RELU: u128 = (1 << 79) | (7 << 87);
    /// `.RELU` with the predicate `!PT`. It takes the emulation without another effect.
    const LEGACY: u128 = RELU | (1 << 90);

    /// The guard `PT` and no write barrier, which would delay the result.
    const ALWAYS: u128 = (7 << 12) | (7 << 110);

    /// Stores `R3` in shared memory.
    const STS_R3: u128 = 0x388 | ALWAYS | (255 << 24) | (3 << 32) | (4 << 73);
    const EXIT: u128 = 0x94d | ALWAYS | (7 << 87);

    /// Modifiers of `A`, `B` and the result.
    const MODIFIERS: [u128; 11] = [
        0,
        H0_A | H1_B,
        H1_A | H0_B,
        H1_A,
        NEG_A | ABS_B,
        ABS_A | NEG_A | NEG_B,
        SAT,
        SAT | NEG_A | H0_B,
        FTZ,
        FTZ | SAT | NEG_B,
        FTZ | NEG_A | ABS_B | H1_A | H0_B,
    ];
    /// Modifiers of `C`.
    const MODIFIERS_C: [u128; 4] = [0, H0_C | NEG_C, H1_C | ABS_C, ABS_C | NEG_C];

    /// Halves with a different behavior: zeros, subnormals, the smallest and the largest
    /// normal, values that round, infinities and NaN.
    const HALVES: [u32; 14] = [
        0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x8401, 0x1555, 0x3555, 0x3c00, 0xbe01, 0x7bff,
        0x7c00, 0xfc00, 0x7e00,
    ];
    /// `1.0` in both halves.
    const ONES: u32 = 0x3c00_3c00;

    const OP_EXT_INST: u32 = 12;
    const OP_CAPABILITY: u32 = 17;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_VECTOR_SHUFFLE: u32 = 79;
    const OP_BITCAST: u32 = 124;
    const OP_F_NEGATE: u32 = 127;
    const OP_F_ADD: u32 = 129;
    const OP_F_MUL: u32 = 133;
    const OP_SELECT: u32 = 169;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
    const OP_GROUP_NON_UNIFORM_BALLOT: u32 = 339;
    const OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
    const OP_GROUP_NON_UNIFORM_I_ADD: u32 = 349;
    const CAPABILITY_FLOAT16: u32 = 9;

    const GLSL_F_ABS: u32 = 4;
    const GLSL_FMA: u32 = 50;
    const GLSL_PACK_HALF: u32 = 58;
    const GLSL_UNPACK_HALF: u32 = 62;
    const GLSL_N_MIN: u32 = 79;
    const GLSL_N_MAX: u32 = 80;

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

        fn query_host_supports_subgroup_arithmetic(&self) -> bool {
            true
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

    /// `R3 = inst(R0, R1, R2)`, which always executes.
    const fn on_registers(inst: u128) -> u128 {
        inst | ALWAYS | (3 << 16) | (1 << 32) | (2 << 64)
    }

    /// Compiles a compute shader that runs `inst` on the first three words of `c[1]` and
    /// stores the result in shared memory.
    fn compile(inst: u128, float16: bool) -> SpirvModule {
        let mov = |rd: u128| 0xa02 | ALWAYS | (rd << 16) | ((rd * 4) << 38) | (1 << 54);
        let insts = [mov(0), mov(1), mov(2), on_registers(inst), STS_R3, EXIT];
        compile_all(&insts, float16)
    }

    /// Compiles a compute shader with the instructions `insts`.
    fn compile_all(insts: &[u128], float16: bool) -> SpirvModule {
        let accessor = HalfAccessor {
            code: insts
                .iter()
                .flat_map(|&inst| [inst as u64, (inst >> 64) as u64])
                .collect(),
            float16,
        };
        let options = TranslationOptions {
            flags: TranslationFlags::COMPUTE | TranslationFlags::AMPERE,
            ..Default::default()
        };
        let program = translator::create_context(0, Box::new(accessor), options).translate(false);
        SpirvModule::new(&program.binary_code.expect("spirv"))
    }

    #[test]
    fn constant_banks_are_collected_once_per_function() {
        // `LDC R3, c[bank][0]`.
        let block = |banks: &[u128]| {
            let mut block = Block::new(0);
            block.op_codes.extend(banks.iter().map(|bank| {
                let inst = 0xb82 | ALWAYS | (3 << 16) | (255 << 24) | (bank << 54) | (4 << 73);
                super::super::get_op(0, inst as u64, (inst >> 64) as u64)
            }));
            block
        };

        let mut context = EmitterContext::new();
        context.set_gpu_accessor(Arc::new(NullGpuAccessor));
        context.set_function_blocks(vec![block(&[0, 3]), block(&[5, 3])]);
        assert_eq!(context.function_constant_banks(), None);
        for bank in [3, 7, 0, 3] {
            // `c[0]` is not in the mask, and `c[1]` always is.
            let expected = (1 << 1) | (1 << 3) | (1 << 5) | ((1 << bank) & !1);
            assert_eq!(a_runtime_banks(&mut context, bank), expected);
            // The bank of one instruction is not used for the other ones.
            let cached = context.function_constant_banks();
            assert_eq!(cached, Some((1 << 0) | (1 << 3) | (1 << 5)));
            assert_eq!(cached, Some(a_function_banks(&context)));
        }

        context.set_function_blocks(vec![block(&[9])]);
        assert_eq!(
            a_runtime_banks(&mut context, 2),
            (1 << 1) | (1 << 2) | (1 << 9)
        );
    }

    #[test]
    fn dynamic_banks_are_loaded_by_a_shared_function() {
        // `LDC R3, c[bank][0]`, and `LDC.IS.64 R4, c[1][R3]` with the bank in the high half.
        let ldc = |bank: u128| 0xb82 | ALWAYS | (3 << 16) | (255 << 24) | (bank << 54) | (4 << 73);
        let ldc_is = 0xb82 | ALWAYS | (4 << 16) | (3 << 24) | (1 << 54) | (5 << 73) | (2 << 78);
        // Uses both words.
        let iadd3 = 0x210 | ALWAYS | (3 << 16) | (4 << 24) | (5 << 32) | (255 << 64) | (63 << 81);
        let mut insts: Vec<u128> = (2..10).map(ldc).collect();
        insts.extend([ldc_is, iadd3, STS_R3, EXIT]);
        let module = compile_all(&insts, false);

        let functions = module.opcodes_by_function();
        let count = |function: &[u32], opcode| function.iter().filter(|&&o| o == opcode).count();
        let (main, helpers): (Vec<_>, Vec<_>) = functions
            .iter()
            .partition(|function| count(function, OP_FUNCTION_CALL) > 0);
        assert_eq!((main.len(), helpers.len()), (1, 1));
        assert_eq!(count(main[0], OP_FUNCTION_CALL), 2);
        // The only other load is the slot.
        assert_eq!(count(main[0], OP_ACCESS_CHAIN), 2);
        assert_eq!(count(main[0], OP_SELECT), 0);
        // `c[1]` to `c[9]`.
        assert_eq!(count(helpers[0], OP_ACCESS_CHAIN), 9);
        assert_eq!(count(helpers[0], OP_SELECT), 0);
    }

    #[test]
    fn warp_reductions_and_matches_are_subgroup_operations() {
        // `S2R R3, SR_LANEID`, `MATCH.ANY R3, R3`, `REDUX.SUM UR5, R3` and `MOV R3, UR5`.
        let s2r = 0x919 | ALWAYS | (3 << 16);
        let match_any = 0x3a1 | ALWAYS | (3 << 16) | (3 << 24) | (1 << 79) | (7 << 81);
        let redux = 0x3c4 | ALWAYS | (5 << 16) | (3 << 24) | (3 << 78);
        let mov = 0xc02 | ALWAYS | (3 << 16) | (5 << 32) | (0xf << 72);
        let module = compile_all(&[s2r, match_any, redux, mov, STS_R3, EXIT], false);

        let functions = module.opcodes_by_function();
        assert_eq!(functions.len(), 1);
        for (opcode, expected) in [
            (OP_LOOP_MERGE, 1),
            (OP_GROUP_NON_UNIFORM_SHUFFLE, 1),
            (OP_GROUP_NON_UNIFORM_BROADCAST, 0),
            (OP_GROUP_NON_UNIFORM_BALLOT, 2),
            (OP_GROUP_NON_UNIFORM_I_ADD, 1),
        ] {
            let count = functions[0].iter().filter(|&&o| o == opcode).count();
            assert_eq!(count, expected, "opcode {opcode}");
        }
    }

    type Emitter = fn(&mut EmitterContext);

    /// The IR that an emitter adds for `inst` in a fragment shader.
    fn emitted_nodes(emitter: Emitter, inst: u128, target_language: TargetLanguage) -> Vec<IrNode> {
        let inst = on_registers(inst);
        let mut context = EmitterContext::new();
        context.set_gpu_accessor(Arc::new(NullGpuAccessor));
        context.options.target_language = target_language;
        context.definitions.stage = ShaderStage::Fragment;
        context.curr_op = super::super::get_op(0, inst as u64, (inst >> 64) as u64);
        emitter(&mut context);
        context.get_operations()
    }

    /// The IR instructions that an emitter adds for `inst`.
    fn emitted(emitter: Emitter, inst: u128, target_language: TargetLanguage) -> Vec<Instruction> {
        emitted_nodes(emitter, inst, target_language)
            .iter()
            .filter_map(|node| node.as_operation().map(|op| op.inst))
            .collect()
    }

    /// Runs the IR of an emitter and returns the result for values of `R0` to `R2`.
    fn run_emitted(emitter: Emitter, inst: u128, inputs: [u32; 3]) -> u32 {
        let nodes = emitted_nodes(emitter, inst, TargetLanguage::Spirv);
        let gpr = |index| register(index, RegisterType::Gpr);
        let mut values: Values = [gpr(0), gpr(1), gpr(2)].into_iter().zip(inputs).collect();
        interpreter::run(&nodes, &mut values);
        values[&gpr(3)]
    }

    fn is_half2(inst: Instruction) -> bool {
        matches!(
            inst,
            Instruction::HALF2_ADD | Instruction::HALF2_MUL | Instruction::HALF2_FMA
        )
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

    /// Makes all NaNs of a packed pair the same, as their bits are not specified.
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

    const F16X2: Type = (Scalar::Float(16), 2);
    const F32X2: Type = (Scalar::Float(32), 2);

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
                        types.insert(id, (Scalar::Int, 1));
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

        /// The opcodes of the instructions in each function.
        fn opcodes_by_function(&self) -> Vec<Vec<u32>> {
            let opcodes: Vec<u32> = self.insts.iter().map(|inst| inst[0]).collect();
            opcodes
                .split(|&opcode| opcode == OP_FUNCTION)
                .skip(1)
                .map(<[u32]>::to_vec)
                .collect()
        }

        /// Counts the instructions with an opcode and a result type.
        fn count(&self, opcode: u32, ty: Type) -> usize {
            self.insts
                .iter()
                .filter(|i| i[0] == opcode && self.types.get(&i[1]) == Some(&ty))
                .count()
        }

        /// Counts the extended instructions with a number and a result type.
        fn count_glsl(&self, number: u32, ty: Type) -> usize {
            self.insts
                .iter()
                .filter(|i| i[0] == OP_EXT_INST && i[4] == number)
                .filter(|i| self.types.get(&i[1]) == Some(&ty))
                .count()
        }

        /// Counts `PackHalf2x16` and `UnpackHalf2x16`.
        fn count_conversions(&self) -> usize {
            self.count_glsl(GLSL_PACK_HALF, (Scalar::Int, 1))
                + self.count_glsl(GLSL_UNPACK_HALF, F32X2)
        }

        fn declares_float16(&self) -> bool {
            self.insts
                .iter()
                .any(|i| i[..] == [OP_CAPABILITY, CAPABILITY_FLOAT16])
        }

        fn has_float16_type(&self) -> bool {
            self.types.values().any(|ty| ty.0 == Scalar::Float(16))
        }

        /// Runs the entry point and returns the word that it stores in shared memory.
        fn run(&self, inputs: [u32; 3]) -> u32 {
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
                            assert_eq!(value.ty, (Scalar::Int, 1));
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
        let int = |f: fn(u32, u32) -> u32| -> Vec<u32> {
            let (a, b) = (same(0), same(1));
            assert_eq!(ty.0, Scalar::Int);
            (0..ty.1).map(|i| f(a.lanes[i], b.lanes[i])).collect()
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
        let from_bits = |bits: u64| -> Vec<u32> {
            let width = ty.0.width();
            (0..ty.1)
                .map(|lane| ((bits >> (lane as u32 * width)) & ((1 << width) - 1)) as u32)
                .collect()
        };

        match opcode {
            // OpConstantTrue, OpConstantFalse, OpConstant
            41 => vec![1],
            42 => vec![0],
            43 => vec![args[0]],
            // OpConstantComposite, OpCompositeConstruct
            44 | 80 => (0..args.len()).map(|i| operand(i).lanes[0]).collect(),
            OP_VECTOR_SHUFFLE => args[2..]
                .iter()
                .map(|&lane| same(0).lanes[lane as usize])
                .collect(),
            // OpCompositeExtract
            81 => vec![operand(0).lanes[args[1] as usize]],
            OP_BITCAST => from_bits(operand(0).bits()),
            OP_F_NEGATE => sign(0, |bits, top| bits ^ top),
            // OpIAdd, OpISub, OpShiftRightLogical, OpBitwiseOr, OpBitwiseAnd
            128 => int(u32::wrapping_add),
            130 => int(u32::wrapping_sub),
            194 => int(|a, b| a >> b),
            197 => int(|a, b| a | b),
            199 => int(|a, b| a & b),
            OP_F_ADD => float(0, |v| v[0] + v[1]),
            OP_F_MUL => float(0, |v| v[0] * v[1]),
            OP_SELECT => {
                assert_eq!(operand(0).ty, (Scalar::Bool, ty.1));
                (0..ty.1)
                    .map(|i| same(if operand(0).lanes[i] == 0 { 2 } else { 1 }).lanes[i])
                    .collect()
            }
            // OpIEqual
            170 => vec![u32::from(operand(0).lanes == operand(1).lanes)],
            // OpFOrdLessThan
            184 => (0..ty.1)
                .map(|i| u32::from(operand(0).float(i) < operand(1).float(i)))
                .collect(),
            OP_EXT_INST => match args[1] {
                GLSL_F_ABS => sign(2, |bits, top| bits & !top),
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
                GLSL_N_MIN => float(2, |v| v[0].min(v[1])),
                GLSL_N_MAX => float(2, |v| v[0].max(v[1])),
                number => panic!("unexpected extended instruction {number}"),
            },
            _ => panic!("unexpected opcode {opcode}"),
        }
    }

    /// All instructions to test, with their number of operands.
    fn instructions() -> Vec<(u128, usize)> {
        let mut all = Vec::new();
        for modifiers in MODIFIERS {
            all.push((HADD2 | modifiers, 2));
            all.push((HMUL2 | modifiers, 2));
            all.extend(MODIFIERS_C.map(|c| (HFMA2 | modifiers | c, 3)));
        }
        all
    }

    /// Counts the arithmetic of an instruction on lanes of a type.
    fn count_arithmetic(module: &SpirvModule, inst: u128, ty: Type) -> usize {
        match inst & 0xfff {
            HADD2 => module.count(OP_F_ADD, ty),
            HMUL2 => module.count(OP_F_MUL, ty),
            _ => module.count_glsl(GLSL_FMA, ty),
        }
    }

    /// Checks the modifiers that both forms implement on a `vec2` of floats.
    fn assert_modifiers(module: &SpirvModule, inst: u128, ty: Type, flushes: usize) {
        let has = |bits: u128| usize::from(inst & bits == bits);
        // `H0_H0` and `H1_H1` have the upper bit.
        let swizzles = has(H0_A) + has(H0_B) + has(H0_C);
        assert_eq!(module.count(OP_VECTOR_SHUFFLE, ty), swizzles, "{inst:#x}");
        let absolutes = has(ABS_A) + has(ABS_B) + has(ABS_C);
        assert_eq!(
            module.count_glsl(GLSL_F_ABS, ty),
            absolutes + flushes,
            "{inst:#x}"
        );
        let negations = has(NEG_A) + has(NEG_B) + has(NEG_C);
        assert_eq!(module.count(OP_F_NEGATE, ty), negations, "{inst:#x}");
        assert_eq!(module.count_glsl(GLSL_N_MAX, ty), has(SAT), "{inst:#x}");
        assert_eq!(module.count_glsl(GLSL_N_MIN, ty), has(SAT), "{inst:#x}");
    }

    #[test]
    fn packed_half_uses_native_f16_vectors() {
        for (inst, operands) in instructions() {
            let module = compile(inst, true);
            assert!(module.declares_float16(), "{inst:#x}");
            assert_eq!(module.count_conversions(), 0, "{inst:#x}");
            assert_eq!(count_arithmetic(&module, inst, F16X2), 1, "{inst:#x}");
            assert_eq!(count_arithmetic(&module, inst, F32X2), 0, "{inst:#x}");

            // `.FTZ` replaces the operands and the result.
            let flushes = if inst & FTZ == 0 { 0 } else { operands + 1 };
            assert_eq!(module.count(OP_SELECT, F16X2), flushes, "{inst:#x}");
            assert_eq!(
                module.count(OP_BITCAST, F16X2),
                operands + flushes,
                "{inst:#x}"
            );
            assert_modifiers(&module, inst, F16X2, flushes);
        }
    }

    #[test]
    fn packed_half_falls_back_to_f32_vectors() {
        for (inst, operands) in instructions() {
            let module = compile(inst, false);
            assert!(!module.declares_float16(), "{inst:#x}");
            assert!(!module.has_float16_type(), "{inst:#x}");
            assert_eq!(module.count_conversions(), operands + 1, "{inst:#x}");
            assert_eq!(count_arithmetic(&module, inst, F32X2), 1, "{inst:#x}");
            assert_modifiers(&module, inst, F32X2, 0);
        }
    }

    /// The emulated `HFMA2` that computes `a * 1.0 + b` for `HADD2`.
    ///
    /// The modifiers of `C` are 21 bits above those of `B`.
    const fn hadd2_as_legacy_hfma2(modifiers: u128) -> u128 {
        const SLOT_B: u128 = 0xf << 60;
        HFMA2 | LEGACY | (modifiers & !SLOT_B) | ((modifiers & SLOT_B) << 21)
    }

    #[test]
    fn hadd2_and_hmul2_match_the_emulation() {
        for modifiers in MODIFIERS {
            let add_legacy = compile(hadd2_as_legacy_hfma2(modifiers), true);
            let mul_legacy = compile(HMUL2 | LEGACY | modifiers, true);
            assert!(!add_legacy.declares_float16() && !mul_legacy.declares_float16());

            for float16 in [true, false] {
                let add = compile(HADD2 | modifiers, float16);
                let mul = compile(HMUL2 | modifiers, float16);
                for i in HALVES {
                    for j in HALVES {
                        let (a, b) = (i | (j << 16), j | (i << 16));
                        assert_eq!(
                            with_one_nan(add.run([a, b, 0])),
                            with_one_nan(add_legacy.run([a, ONES, b])),
                            "{a:#x} + {b:#x} with {modifiers:#x}, native {float16}"
                        );
                        assert_eq!(
                            with_one_nan(mul.run([a, b, 0])),
                            with_one_nan(mul_legacy.run([a, b, 0])),
                            "{a:#x} * {b:#x} with {modifiers:#x}, native {float16}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn hfma2_matches_the_emulation() {
        for (index, modifiers) in MODIFIERS.into_iter().enumerate() {
            let inst = HFMA2 | modifiers | MODIFIERS_C[index % MODIFIERS_C.len()];
            let legacy = compile(inst | LEGACY, true);
            assert!(!legacy.declares_float16());
            let native = compile(inst, true);
            let fallback = compile(inst, false);

            for i in HALVES {
                for j in HALVES {
                    for k in HALVES {
                        let inputs = [i | (j << 16), j | (k << 16), k | (i << 16)];
                        let expected = with_one_nan(legacy.run(inputs));
                        for module in [&native, &fallback] {
                            assert_eq!(
                                with_one_nan(module.run(inputs)),
                                expected,
                                "{inputs:x?} with {inst:#x}, native {}",
                                module.declares_float16()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_half_flushes_subnormals_to_signed_zeros() {
        // The smallest and the largest subnormal, and the smallest normals.
        let subnormals = 0x83ff_0001;
        let normals = 0x0400_8400;
        for float16 in [true, false] {
            // `a + -0.0` and `a * 1.0` keep the sign of a flushed operand.
            let add = compile(HADD2 | FTZ, float16);
            assert_eq!(add.run([subnormals, 0x8000_8000, 0]), 0x8000_0000);
            assert_eq!(add.run([normals, 0x8000_8000, 0]), normals);
            let mul = compile(HMUL2 | FTZ, float16);
            assert_eq!(mul.run([subnormals, ONES, 0]), 0x8000_0000);
            // `0.5` makes the normals subnormal, which only the flush of the result sees.
            assert_eq!(mul.run([normals, 0x3800_3800, 0]), 0x0000_8000);

            let kept = compile(HMUL2, float16);
            assert_eq!(kept.run([subnormals, ONES, 0]), subnormals);
            assert_eq!(kept.run([normals, 0x3800_3800, 0]), 0x0200_8200);
        }
    }

    #[test]
    fn uncovered_half_forms_take_the_emulation() {
        let hadd2 = [BF16, F32_A, F32_B, F32_OUT, F32_OUT | SAT, F32_A | FTZ];
        let hmul2 = [BF16, F32_A, F32_B, F32_OUT, RELU, LEGACY, RELU | FTZ];
        let hfma2 = [BF16, F32_A, F32_B, F32_C, F32_OUT, RELU, LEGACY, SWAP_B];
        let mut cases: Vec<(Emitter, u128)> = Vec::new();
        cases.extend(hadd2.map(|m| (a_hadd2 as _, HADD2 | m)));
        cases.extend(hmul2.map(|m| (a_hmul2 as _, HMUL2 | m)));
        cases.extend(hfma2.map(|m| (a_hfma2 as _, HFMA2 | m)));

        for (emitter, inst) in cases {
            // GLSL always takes the emulation.
            let legacy = emitted(emitter, inst, TargetLanguage::Glsl);
            assert!(!legacy.iter().copied().any(is_half2), "{inst:#x}");
            assert_eq!(emitted(emitter, inst, TargetLanguage::Spirv), legacy);

            if inst & BF16 == 0 {
                let module = compile(inst, true);
                assert!(!module.declares_float16(), "{inst:#x}");
                assert!(!module.has_float16_type(), "{inst:#x}");
            }
        }
    }

    #[test]
    fn covered_half_forms_emit_one_operation() {
        let cases: [(Emitter, u128, Instruction); 3] = [
            (a_hadd2, HADD2 | FTZ, Instruction::HALF2_ADD),
            (a_hmul2, HMUL2 | H1_A | SAT, Instruction::HALF2_MUL),
            (a_hfma2, HFMA2 | FTZ | NEG_C, Instruction::HALF2_FMA),
        ];
        for (emitter, inst, expected) in cases {
            let mut spirv = emitted(emitter, inst, TargetLanguage::Spirv);
            spirv.retain(|&inst| inst != Instruction::COPY);
            assert_eq!(spirv, [expected]);

            // The GLSL backend does not implement the operations.
            let glsl = emitted(emitter, inst, TargetLanguage::Glsl);
            assert!(!glsl.iter().copied().any(is_half2));
        }
    }

    const FADD: u128 = 0x221;
    const FMUL: u128 = 0x220;
    const FFMA: u128 = 0x223;
    /// The minimum, as the predicate is `PT`.
    const FMNMX: u128 = 0x209 | (7 << 87);
    const FMZ: u128 = 1 << 76;

    #[test]
    fn ftz_avoids_software_flush_bloat_on_rn_and_flushes_non_rn() {
        const SUBNORMAL: u32 = 0x0000_0001;
        const NEG_SUBNORMAL: u32 = 0x807f_ffff;
        const NEG_ZERO: u32 = 0x8000_0000;
        let one = 1.0_f32.to_bits();
        let half = 0.5_f32.to_bits();
        let min_normal = f32::MIN_POSITIVE.to_bits();
        // `(1.5 - 1.0) * 2^-126`.
        let above_min_normal = (1.5 * f32::MIN_POSITIVE).to_bits();

        // Guard against 3.6x GPU ALU bloat: `RoundMode::Rn` (0) with `.FTZ` must
        // not emit per-operand software `fp_flush_signed` compares/selects.
        for (emitter, inst) in [
            (a_fadd as Emitter, FADD),
            (a_fmul as Emitter, FMUL),
            (a_ffma as Emitter, FFMA),
            (a_fmnmx as Emitter, FMNMX),
        ] {
            let without_ftz = emitted(emitter, inst, TargetLanguage::Spirv);
            let with_ftz_rn = emitted(emitter, inst | FTZ, TargetLanguage::Spirv);
            assert_eq!(with_ftz_rn, without_ftz, "Rn FTZ bloated {inst:#x}");
        }

        // Non-Rn rounding modes still apply software FTZ accurately on FADD/FMUL/FFMA.
        let cases: [(Emitter, u128, [u32; 3], u32, u32); 8] = [
            (a_fadd, FADD, [SUBNORMAL, 0, 0], SUBNORMAL, 0),
            (
                a_fadd,
                FADD,
                [NEG_ZERO, NEG_SUBNORMAL, 0],
                NEG_SUBNORMAL,
                NEG_ZERO,
            ),
            (
                a_fadd,
                FADD | NEG_A,
                [above_min_normal, min_normal, 0],
                0x8040_0000,
                NEG_ZERO,
            ),
            (
                a_fmul,
                FMUL,
                [NEG_SUBNORMAL, one, 0],
                NEG_SUBNORMAL,
                NEG_ZERO,
            ),
            (a_fmul, FMUL, [min_normal, half, 0], 0x0040_0000, 0),
            (a_ffma, FFMA, [SUBNORMAL, one, 0], SUBNORMAL, 0),
            (
                a_ffma,
                FFMA,
                [NEG_ZERO, one, NEG_SUBNORMAL],
                NEG_SUBNORMAL,
                NEG_ZERO,
            ),
            (a_ffma, FFMA, [min_normal, half, 0], 0x0040_0000, 0),
        ];
        for (emitter, inst, inputs, kept, flushed) in cases {
            for round_mode in 1..4 {
                let inst = inst | (round_mode << 78);
                let case = format!("{inst:#x} on {inputs:x?}");
                assert_eq!(run_emitted(emitter, inst, inputs), kept, "{case}");
                assert_eq!(run_emitted(emitter, inst | FTZ, inputs), flushed, "{case}");
            }
        }
    }

    #[test]
    fn fmz_only_checks_factors_that_can_be_zero() {
        let infinity = f32::INFINITY.to_bits();
        let three = 3.0_f32.to_bits();
        for (emitter, inst, expected) in [
            (a_fmul as Emitter, FMUL, 0),
            (a_ffma as Emitter, FFMA, three),
        ] {
            for inputs in [[0, infinity, three], [infinity, 0, three]] {
                let res = f32::from_bits(run_emitted(emitter, inst, inputs));
                assert!(res.is_nan(), "{inst:#x}");
                assert_eq!(run_emitted(emitter, inst | FMZ, inputs), expected);
            }

            // With an immediate as `B`, which takes the place of its register.
            let with_immediate = |value: u32| {
                let inst = (inst & !0xe00) | 0x800;
                (inst | (u128::from(value) << 32)) & !(1 << 32)
            };
            let opcodes = |inst| emitted(emitter, inst, TargetLanguage::Spirv);
            for value in [2.0, -0.75, f32::MIN_POSITIVE, f32::MAX] {
                let inst = with_immediate(value.to_bits());
                assert_eq!(opcodes(inst | FMZ), opcodes(inst), "{value:e}");
            }
            // Hosts might flush subnormals to zero, and infinity times zero is not zero.
            for value in [0, 1 << 31, 1, infinity] {
                let inst = with_immediate(value);
                assert_eq!(opcodes(inst | FMZ).len(), opcodes(inst).len() + 4);
                assert_eq!(run_emitted(emitter, inst | FMZ, [0, 0, three]), expected);
            }
        }
    }

    #[test]
    fn pixel_queries_load_their_input() {
        const PIXLD: u128 = 0x925;
        for form in 0..8 {
            let inst = PIXLD | (form << 78);
            let nodes = emitted_nodes(a_pixel_covered, inst, TargetLanguage::Spirv);
            let operations: Vec<_> = nodes.iter().filter_map(IrNode::as_operation).collect();
            let result = operations.last().unwrap();
            assert_eq!(result.inst, Instruction::COPY);
            assert_eq!(result.dests, [register(3, RegisterType::Gpr)]);

            let expected = match form {
                1 => vec![IoVariable::SampleMask as i32, 0],
                3 => vec![IoVariable::SampleId as i32],
                _ => {
                    assert_eq!(result.sources, [const_val(1)]);
                    continue;
                }
            };
            let load = operations[0];
            assert_eq!(load.inst, Instruction::LOAD);
            assert_eq!(load.storage_kind, StorageKind::Input);
            let sources: Vec<i32> = load.sources.iter().map(|source| source.value).collect();
            assert_eq!(sources, expected);
            assert_eq!(result.sources, load.dests);
        }
    }
}
