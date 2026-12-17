// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 bitfield manipulation instruction emitters (BFM, SBFM, UBFM).
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (Bfm portion).

use crate::decoders::OpCode;
use crate::intermediate_repr::OperandId;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_or_zr, set_int_or_zr};

// ---------------------------------------------------------------------------
// BFM
// ---------------------------------------------------------------------------

/// `BFM` -- bitfield move (bit insert / extract depending on pos vs shift).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a `Bfm` variant.
pub fn emit_bfm(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Bfm(v) = op else {
        panic!("emit_bfm: expected Bfm opcode");
    };
    let rd = v.rd;
    let rn = v.rn;
    let pos = v.pos;
    let shift = v.shift;
    let bits_count = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .as_a64()
        .get_bits_count();
    let op_type = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .operand_type();

    #[allow(clippy::cast_possible_wrap)]
    let d = get_int_or_zr(ctx, rd as i32);
    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);

    let res = if pos < shift {
        // BFI
        let shift_amt = bits_count - shift;
        let width = pos + 1;
        #[allow(clippy::cast_possible_wrap)]
        let mask = (u64::MAX >> (64 - width)) as i64;

        let mask_op = ctx.ctx.const_typed(op_type, mask);
        let masked_n = ctx.ctx.bitwise_and(n, mask_op);
        #[allow(clippy::cast_possible_wrap)]
        let shift_op = ctx.ctx.const_i32(shift_amt as i32);
        let shifted = ctx.ctx.shift_left(masked_n, shift_op);

        let inv_mask = !(mask << shift_amt);
        let inv_mask_op = ctx.ctx.const_typed(op_type, inv_mask);
        let masked_d = ctx.ctx.bitwise_and(d, inv_mask_op);
        ctx.ctx.bitwise_or(shifted, masked_d)
    } else {
        // BFXIL
        let width = pos - shift + 1;
        #[allow(clippy::cast_possible_wrap)]
        let mask = (u64::MAX >> (64 - width)) as i64;

        #[allow(clippy::cast_possible_wrap)]
        let shift_op = ctx.ctx.const_i32(shift as i32);
        let shifted_n = ctx.ctx.shift_right_ui(n, shift_op);
        let mask_op = ctx.ctx.const_typed(op_type, mask);
        let masked = ctx.ctx.bitwise_and(shifted_n, mask_op);

        let inv_mask_op = ctx.ctx.const_typed(op_type, !mask);
        let masked_d = ctx.ctx.bitwise_and(d, inv_mask_op);
        ctx.ctx.bitwise_or(masked, masked_d)
    };

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, res);
}

// ---------------------------------------------------------------------------
// SBFM
// ---------------------------------------------------------------------------

/// `SBFM` -- signed bitfield move (ASR, SXTB, SXTH, SXTW, SBFIZ, or
/// general signed bitfield extract).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a `Bfm` variant.
pub fn emit_sbfm(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Bfm(v) = op else {
        panic!("emit_sbfm: expected Bfm opcode");
    };
    let pos = v.pos;
    let shift = v.shift;
    let rd = v.rd;
    let rn = v.rn;
    let tmask = v.tmask;
    let bits_count = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .as_a64()
        .get_bits_count();
    let op_type = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .operand_type();

    if pos + 1 == bits_count {
        // ASR (shift right signed).
        emit_bfm_shift(ctx, true);
    } else if pos < shift {
        // SBFIZ (signed bitfield insert in zeros).
        emit_bfiz(ctx, true);
    } else if pos == 7 && shift == 0 {
        // SXTB
        #[allow(clippy::cast_possible_wrap)]
        let n = get_int_or_zr(ctx, rn as i32);
        let ext = ctx.ctx.sign_extend8(op_type, n);
        #[allow(clippy::cast_possible_wrap)]
        set_int_or_zr(ctx, rd as i32, ext);
    } else if pos == 15 && shift == 0 {
        // SXTH
        #[allow(clippy::cast_possible_wrap)]
        let n = get_int_or_zr(ctx, rn as i32);
        let ext = ctx.ctx.sign_extend16(op_type, n);
        #[allow(clippy::cast_possible_wrap)]
        set_int_or_zr(ctx, rd as i32, ext);
    } else if pos == 31 && shift == 0 {
        // SXTW
        #[allow(clippy::cast_possible_wrap)]
        let n = get_int_or_zr(ctx, rn as i32);
        let ext = ctx.ctx.sign_extend32(op_type, n);
        #[allow(clippy::cast_possible_wrap)]
        set_int_or_zr(ctx, rd as i32, ext);
    } else {
        // General case: rotate + sign-extend + mask + merge.
        #[allow(clippy::cast_possible_wrap)]
        let mut res = get_int_or_zr(ctx, rn as i32);

        #[allow(clippy::cast_possible_wrap)]
        let shl_amt = ctx.ctx.const_i32((bits_count - 1 - pos) as i32);
        res = ctx.ctx.shift_left(res, shl_amt);

        #[allow(clippy::cast_possible_wrap)]
        let sar_amt = ctx.ctx.const_i32((bits_count - 1) as i32);
        res = ctx.ctx.shift_right_si(res, sar_amt);

        let inv_tmask = ctx.ctx.const_typed(op_type, !tmask);
        res = ctx.ctx.bitwise_and(res, inv_tmask);

        let n2 = get_bfm_n(ctx);

        let result = ctx.ctx.bitwise_or(res, n2);
        #[allow(clippy::cast_possible_wrap)]
        set_int_or_zr(ctx, rd as i32, result);
    }
}

// ---------------------------------------------------------------------------
// UBFM
// ---------------------------------------------------------------------------

/// `UBFM` -- unsigned bitfield move (LSR, LSL, UXTB, UXTH, UBFIZ, or
/// general unsigned bitfield extract).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a `Bfm` variant.
pub fn emit_ubfm(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Bfm(v) = op else {
        panic!("emit_ubfm: expected Bfm opcode");
    };
    let pos = v.pos;
    let shift = v.shift;
    let rd = v.rd;
    let rn = v.rn;
    let bits_count = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .as_a64()
        .get_bits_count();
    let op_type = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .operand_type();

    if pos + 1 == bits_count {
        // LSR (shift right unsigned).
        emit_bfm_shift(ctx, false);
    } else if pos < shift {
        // UBFIZ (unsigned bitfield insert in zeros).
        emit_bfiz(ctx, false);
    } else if pos + 1 == shift {
        // LSL
        emit_bfm_lsl(ctx);
    } else if pos == 7 && shift == 0 {
        // UXTB
        #[allow(clippy::cast_possible_wrap)]
        let n = get_int_or_zr(ctx, rn as i32);
        let mask = ctx.ctx.const_typed(op_type, 0xFF);
        let result = ctx.ctx.bitwise_and(n, mask);
        #[allow(clippy::cast_possible_wrap)]
        set_int_or_zr(ctx, rd as i32, result);
    } else if pos == 15 && shift == 0 {
        // UXTH
        #[allow(clippy::cast_possible_wrap)]
        let n = get_int_or_zr(ctx, rn as i32);
        let mask = ctx.ctx.const_typed(op_type, 0xFFFF);
        let result = ctx.ctx.bitwise_and(n, mask);
        #[allow(clippy::cast_possible_wrap)]
        set_int_or_zr(ctx, rd as i32, result);
    } else {
        // General case.
        let result = get_bfm_n(ctx);
        #[allow(clippy::cast_possible_wrap)]
        set_int_or_zr(ctx, rd as i32, result);
    }
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// SBFIZ / UBFIZ -- bitfield insert in zeros.
fn emit_bfiz(ctx: &mut ArmEmitterContext, signed: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Bfm(v) = op else {
        panic!("emit_bfiz: expected Bfm opcode");
    };
    let rd = v.rd;
    let rn = v.rn;
    let pos = v.pos;
    let shift = v.shift;
    let bits_count = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .as_a64()
        .get_bits_count();

    let width = pos + 1;

    #[allow(clippy::cast_possible_wrap)]
    let mut res = get_int_or_zr(ctx, rn as i32);

    #[allow(clippy::cast_possible_wrap)]
    let shl = ctx.ctx.const_i32((bits_count - width) as i32);
    res = ctx.ctx.shift_left(res, shl);

    #[allow(clippy::cast_possible_wrap)]
    let shr = ctx.ctx.const_i32((shift - width) as i32);
    res = if signed {
        ctx.ctx.shift_right_si(res, shr)
    } else {
        ctx.ctx.shift_right_ui(res, shr)
    };

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, res);
}

/// ASR / LSR -- simple shift right.
fn emit_bfm_shift(ctx: &mut ArmEmitterContext, signed: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Bfm(v) = op else {
        panic!("emit_bfm_shift: expected Bfm opcode");
    };
    let rd = v.rd;
    let rn = v.rn;
    let shift = v.shift;

    #[allow(clippy::cast_possible_wrap)]
    let mut res = get_int_or_zr(ctx, rn as i32);

    #[allow(clippy::cast_possible_wrap)]
    let shr = ctx.ctx.const_i32(shift as i32);
    res = if signed {
        ctx.ctx.shift_right_si(res, shr)
    } else {
        ctx.ctx.shift_right_ui(res, shr)
    };

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, res);
}

/// LSL via UBFM encoding -- shift left by (`bits_count` - `shift`).
fn emit_bfm_lsl(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Bfm(v) = op else {
        panic!("emit_bfm_lsl: expected Bfm opcode");
    };
    let rd = v.rd;
    let rn = v.rn;
    let shift = v.shift;
    let bits_count = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .as_a64()
        .get_bits_count();

    #[allow(clippy::cast_possible_wrap)]
    let res = get_int_or_zr(ctx, rn as i32);

    let shift_amt = bits_count - shift;
    #[allow(clippy::cast_possible_wrap)]
    let shl = ctx.ctx.const_i32(shift_amt as i32);
    let result = ctx.ctx.shift_left(res, shl);

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, result);
}

/// Rotate-and-mask helper for general BFM/SBFM/UBFM cases.
fn get_bfm_n(ctx: &mut ArmEmitterContext) -> OperandId {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::Bfm(v) = op else {
        panic!("get_bfm_n: expected Bfm opcode");
    };
    let rn = v.rn;
    let wmask = v.wmask;
    let tmask = v.tmask;
    let shift = v.shift;
    let op_type = ctx
        .curr_op
        .as_ref()
        .expect("no current opcode")
        .operand_type();

    #[allow(clippy::cast_possible_wrap)]
    let res = get_int_or_zr(ctx, rn as i32);

    #[allow(clippy::cast_possible_wrap)]
    let rot = ctx.ctx.const_i32(shift as i32);
    let rotated = ctx.ctx.rotate_right(res, rot);

    let mask = wmask & tmask;
    let mask_op = ctx.ctx.const_typed(op_type, mask);
    ctx.ctx.bitwise_and(rotated, mask_op)
}
