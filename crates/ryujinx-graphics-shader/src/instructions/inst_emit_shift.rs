// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shift instruction emitters (SHF, SHL, SHR and encoding variants).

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
    InstShfLI, InstShfLR, InstShfRI, InstShfRR, InstShlC, InstShlI, InstShlR, InstShrC, InstShrI,
    InstShrR,
};
use crate::decoders::operand_enums::MaxShift;
use crate::ir::Operand;
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_alu_helper::set_zn_flags;
use super::inst_emit_helper::{get_dest, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_sint};

// =======================================================================
// SHF (Funnel Shift)
// =======================================================================

pub fn shf_lr(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShfLR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_shf(
        context,
        op.max_shift(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.m(),
        true,
        op.write_cc(),
    );
}

pub fn shf_rr(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShfRR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_shf(
        context,
        op.max_shift(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.m(),
        false,
        op.write_cc(),
    );
}

pub fn shf_li(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShfLI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = emitter_context::const_val(op.imm6() as i32);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_shf(
        context,
        op.max_shift(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.m(),
        true,
        op.write_cc(),
    );
}

pub fn shf_ri(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShfRI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = emitter_context::const_val(op.imm6() as i32);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_shf(
        context,
        op.max_shift(),
        src_a,
        src_b,
        src_c,
        op.dest() as i32,
        op.m(),
        false,
        op.write_cc(),
    );
}

// =======================================================================
// SHL (Shift Left)
// =======================================================================

pub fn shl_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShlR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_shl(context, src_a, src_b, op.dest() as i32, op.m());
}

pub fn shl_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShlI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_shl(context, src_a, src_b, op.dest() as i32, op.m());
}

pub fn shl_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShlC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_shl(context, src_a, src_b, op.dest() as i32, op.m());
}

// =======================================================================
// SHR (Shift Right)
// =======================================================================

pub fn shr_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShrR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_shr(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.m(),
        op.brev(),
        op.signed(),
    );
}

pub fn shr_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShrI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_shr(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.m(),
        op.brev(),
        op.signed(),
    );
}

pub fn shr_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstShrC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_shr(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.m(),
        op.brev(),
        op.signed(),
    );
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_shf(
    context: &mut EmitterContext,
    max_shift: MaxShift,
    src_a: Operand,
    mut src_b: Operand,
    src_c: Operand,
    rd: i32,
    mask: bool,
    left: bool,
    write_cc: bool,
) {
    let is_long_shift = matches!(max_shift, MaxShift::U64 | MaxShift::S64);
    let signed_shift = max_shift == MaxShift::S64;
    let max_shift_const = if is_long_shift { 64 } else { 32 };

    if mask {
        src_b = context.bitwise_and(src_b, emitter_context::const_val(max_shift_const - 1));
    }

    // The other word must not be used then, as its shift count would be 32.
    let is_zero_shift = context.i_compare_equal(src_b, emitter_context::const_val(0));

    let mut res = if left {
        // res = B == 0 ? C : (C << B) | (A >> (32 - B))
        let shifted_c = context.shift_left(src_c, src_b);
        let complement = context.i_subtract(emitter_context::const_val(32), src_b);
        let shifted_a = context.shift_right_u32(src_a, complement);
        let r = context.bitwise_or(shifted_c, shifted_a);
        let r = context.conditional_select(is_zero_shift, src_c, r);

        if is_long_shift {
            // res = B >= 32 ? A << (B - 32) : res
            let offset = context.i_subtract(src_b, emitter_context::const_val(32));
            let lower_shift = context.shift_left(src_a, offset);
            let shift_ge_32 =
                context.i_compare_greater_or_equal_unsigned(src_b, emitter_context::const_val(32));
            context.conditional_select(shift_ge_32, lower_shift, r)
        } else {
            r
        }
    } else {
        // res = B == 0 ? A : (A >> B) | (C << (32 - B))
        let shifted_a = context.shift_right_u32(src_a, src_b);
        let complement = context.i_subtract(emitter_context::const_val(32), src_b);
        let shifted_c = context.shift_left(src_c, complement);
        let r = context.bitwise_or(shifted_a, shifted_c);
        let r = context.conditional_select(is_zero_shift, src_a, r);

        if is_long_shift {
            // res = B >= 32 ? C >> (B - 32) : res
            let offset = context.i_subtract(src_b, emitter_context::const_val(32));
            let upper_shift = if signed_shift {
                context.shift_right_s32(src_c, offset)
            } else {
                context.shift_right_u32(src_c, offset)
            };
            let shift_ge_32 =
                context.i_compare_greater_or_equal_unsigned(src_b, emitter_context::const_val(32));
            context.conditional_select(shift_ge_32, upper_shift, r)
        } else {
            r
        }
    };

    if !mask {
        // Clamped shift value.
        let is_less_than_max =
            context.i_compare_less_unsigned(src_b, emitter_context::const_val(max_shift_const));
        res = context.conditional_select(is_less_than_max, res, emitter_context::const_val(0));
    }

    context.copy_to(get_dest(rd), res);

    if write_cc {
        set_zn_flags(context, res, true, false);
    }

    // NOTE: [upstream] X.
}

fn emit_shl(context: &mut EmitterContext, src_a: Operand, mut src_b: Operand, rd: i32, mask: bool) {
    if mask {
        src_b = context.bitwise_and(src_b, emitter_context::const_val(0x1f));
    }

    let mut res = context.shift_left(src_a, src_b);

    if !mask {
        // Clamped shift value.
        let is_less_than_32 =
            context.i_compare_less_unsigned(src_b, emitter_context::const_val(32));
        res = context.conditional_select(is_less_than_32, res, emitter_context::const_val(0));
    }

    // NOTE: [upstream] X, CC.

    context.copy_to(get_dest(rd), res);
}

fn emit_shr(
    context: &mut EmitterContext,
    mut src_a: Operand,
    mut src_b: Operand,
    rd: i32,
    mask: bool,
    bit_reverse: bool,
    is_signed: bool,
) {
    if bit_reverse {
        src_a = context.bitfield_reverse(src_a);
    }

    if mask {
        src_b = context.bitwise_and(src_b, emitter_context::const_val(0x1f));
    }

    let mut res = if is_signed {
        context.shift_right_s32(src_a, src_b)
    } else {
        context.shift_right_u32(src_a, src_b)
    };

    if !mask {
        // Clamped shift value.
        let res_shift_by_32 = if is_signed {
            context.shift_right_s32(src_a, emitter_context::const_val(31))
        } else {
            emitter_context::const_val(0)
        };

        let is_less_than_32 =
            context.i_compare_less_unsigned(src_b, emitter_context::const_val(32));
        res = context.conditional_select(is_less_than_32, res, res_shift_by_32);
    }

    // NOTE: [upstream] X, CC.

    context.copy_to(get_dest(rd), res);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::RegisterType;
    use crate::ir::interpreter::{Values, run};
    use crate::translation::emitter_context::{const_val, register};

    #[test]
    fn funnel_shifts_match_64_bit_shifts() {
        const LOW: u32 = 0x8123_4567;
        const HIGH: u32 = 0x89ab_cdef;
        // Any value other than the 64-bit ones.
        const WORD: MaxShift = MaxShift::Unknown(0);
        let value = u64::from(LOW) | (u64::from(HIGH) << 32);
        let [a, b, c] = [0, 1, 2].map(|index| register(index, RegisterType::Gpr));

        for shift in 0..64 {
            for (max_shift, left, expected) in [
                (MaxShift::U64, true, (value << shift) >> 32),
                (MaxShift::U64, false, value >> shift),
                (MaxShift::S64, false, ((value as i64) >> shift) as u64),
                (WORD, true, (value << (shift % 32)) >> 32),
                (WORD, false, value >> (shift % 32)),
            ] {
                let is_long = max_shift != WORD;
                for mask in [false, true] {
                    if !mask && !is_long && shift >= 32 {
                        continue;
                    }
                    for count in [const_val(shift), b] {
                        let mut context = EmitterContext::new();
                        emit_shf(&mut context, max_shift, a, count, c, 3, mask, left, false);
                        let mut values = Values::from([(a, LOW), (b, shift as u32), (c, HIGH)]);
                        run(&context.get_operations(), &mut values);
                        assert_eq!(
                            values[&get_dest(3)],
                            expected as u32,
                            "{max_shift:?} by {shift}, left: {left}, mask: {mask}"
                        );
                    }
                }
            }
        }
    }
}
