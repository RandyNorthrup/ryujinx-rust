// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32 ALU instruction emitters.
//!
//! Each public function implements a single A32 ALU instruction by
//! emitting IR operations into the [`ArmEmitterContext`].
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit32` (ALU portion).

use crate::decoders::{OpCode32, ShiftType};
use crate::intermediate_repr::{BasicBlockFrequency, Comparison, OperandId, OperandType};
use crate::state::{PState, RegisterAlias};
use crate::translation::{ArmEmitterContext, CurrOp};

use super::inst_emit_alu_helper::{
    decode_imm_shift, emit_adcs_c_check, emit_adds_c_check, emit_adds_v_check,
    emit_generic_alu_store_a32, emit_nz_flags_check, emit_reverse_bits_32,
    emit_reverse_bytes_16_32, emit_sbcs_c_check, emit_subs_c_check, emit_subs_v_check, get_alu_m,
    get_alu_n, should_set_flags,
};
use super::inst_emit_helper::{get_flag, get_int_a32, set_flag, set_int_a32};

// =========================================================================
// Public emitters -- basic ALU operations
// =========================================================================

/// `ADD` -- add without carry (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_add_32(ctx: &mut ArmEmitterContext) {
    let mut n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    // ADR: when Rn == PC and opcode is T32 AluImm12, align PC.
    if is_adr_case(ctx) {
        let mask = ctx.ctx.const_i32(!3);
        n = ctx.ctx.bitwise_and(n, mask);
    }

    let res = ctx.ctx.add(n, m);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
        emit_adds_c_check(ctx, n, res);
        emit_adds_v_check(ctx, n, m, res);
    }

    emit_alu_store(ctx, res);
}

/// `ADC` -- add with carry (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_adc_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    let res = ctx.ctx.add(n, m);
    let carry = get_flag(ctx, PState::CFlag);
    let res = ctx.ctx.add(res, carry);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
        emit_adcs_c_check(ctx, n, res);
        emit_adds_v_check(ctx, n, m, res);
    }

    emit_alu_store(ctx, res);
}

/// `AND` -- bitwise AND (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_and_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, true);

    let res = ctx.ctx.bitwise_and(n, m);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    emit_alu_store(ctx, res);
}

/// `BFC` -- bit field clear (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a bitfield type.
pub fn emit_bfc_32(ctx: &mut ArmEmitterContext) {
    let (rd, _rn, lsb, msb) = get_bf_fields(ctx);
    let dest_mask = bf_dest_mask(lsb, msb);

    let d = get_int_a32(ctx, rd);
    let mask = ctx.ctx.const_i32(!dest_mask);
    let res = ctx.ctx.bitwise_and(d, mask);

    set_int_a32(ctx, rd, res);
}

/// `BFI` -- bit field insert (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a bitfield type.
#[allow(clippy::cast_possible_wrap)]
pub fn emit_bfi_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, lsb, msb) = get_bf_fields(ctx);
    let source_mask = bf_source_mask(lsb, msb);
    let dest_mask = bf_dest_mask(lsb, msb);

    let n = get_int_a32(ctx, rn);
    let d = get_int_a32(ctx, rd);

    let src_mask = ctx.ctx.const_i32(source_mask);
    let mut part = ctx.ctx.bitwise_and(n, src_mask);

    if lsb != 0 {
        let s = ctx.ctx.const_i32(lsb);
        part = ctx.ctx.shift_left(part, s);
    }

    let not_dest = ctx.ctx.const_i32(!dest_mask);
    let res = ctx.ctx.bitwise_and(d, not_dest);
    let dest_const = ctx.ctx.const_i32(dest_mask);
    let masked_part = ctx.ctx.bitwise_and(part, dest_const);
    let res = ctx.ctx.bitwise_or(res, masked_part);

    set_int_a32(ctx, rd, res);
}

/// `BIC` -- bit clear (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_bic_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, true);

    let not_m = ctx.ctx.bitwise_not(m);
    let res = ctx.ctx.bitwise_and(n, not_m);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    emit_alu_store(ctx, res);
}

/// `CLZ` -- count leading zeros (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_clz_32(ctx: &mut ArmEmitterContext) {
    let m = get_alu_m(ctx, false);
    let res = ctx.ctx.count_leading_zeros(m);
    emit_alu_store(ctx, res);
}

/// `CMP` -- compare (subtract without storing result) (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_cmp_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    let res = ctx.ctx.subtract(n, m);

    emit_nz_flags_check(ctx, res);
    emit_subs_c_check(ctx, n, res);
    emit_subs_v_check(ctx, n, m, res);
}

/// `CMN` -- compare negative (add without storing result) (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_cmn_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    let res = ctx.ctx.add(n, m);

    emit_nz_flags_check(ctx, res);
    emit_adds_c_check(ctx, n, res);
    emit_adds_v_check(ctx, n, m, res);
}

/// `EOR` -- bitwise exclusive OR (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_eor_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, true);

    let res = ctx.ctx.bitwise_exclusive_or(n, m);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    emit_alu_store(ctx, res);
}

/// `MOV` -- move (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_mov_32(ctx: &mut ArmEmitterContext) {
    let m = get_alu_m(ctx, true);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, m);
    }

    emit_alu_store(ctx, m);
}

/// `MOVT` -- move top halfword (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `AluImm16`.
#[allow(clippy::cast_possible_wrap)]
pub fn emit_movt_32(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.expect("no current opcode");
    let (rd, immediate) = match op {
        CurrOp::A32(OpCode32::AluImm16(ref v)) => (v.alu.rd as i32, v.immediate),
        CurrOp::T32(crate::decoders::OpCodeT32::MovImm16(ref v)) => (v.alu.rd as i32, v.immediate),
        _ => panic!("emit_movt_32: expected A32 AluImm16 or T32 MovImm16 opcode"),
    };

    let d = get_int_a32(ctx, rd);
    let imm = ctx.ctx.const_i32((immediate << 16) as i32);
    let mask = ctx.ctx.const_i32(0x0000_ffff_u32 as i32);
    let res = ctx.ctx.bitwise_and(d, mask);
    let res = ctx.ctx.bitwise_or(res, imm);

    emit_alu_store(ctx, res);
}

/// `MUL` -- multiply (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_mul_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, true);

    let res = ctx.ctx.multiply(n, m);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    emit_alu_store(ctx, res);
}

/// `MVN` -- bitwise NOT (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_mvn_32(ctx: &mut ArmEmitterContext) {
    let m = get_alu_m(ctx, true);
    let res = ctx.ctx.bitwise_not(m);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    emit_alu_store(ctx, res);
}

/// `ORR` -- bitwise OR (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_orr_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, true);

    let res = ctx.ctx.bitwise_or(n, m);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    emit_alu_store(ctx, res);
}

/// `ORN` -- bitwise OR NOT (Thumb-2 only) (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_orn_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, true);

    let not_m = ctx.ctx.bitwise_not(m);
    let res = ctx.ctx.bitwise_or(n, not_m);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    emit_alu_store(ctx, res);
}

/// `PKH` -- pack halfword (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `AluRsImm`.
#[allow(clippy::cast_possible_wrap)]
pub fn emit_pkh_32(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.expect("no current opcode");
    let shift_type = match op {
        CurrOp::A32(OpCode32::AluRsImm(ref v)) => v.shift_type,
        _ => panic!("emit_pkh_32: expected A32 AluRsImm opcode"),
    };

    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, true);

    let tb_form = shift_type == ShiftType::Asr;

    let upper_mask = ctx.ctx.const_i32(0xFFFF_0000_u32 as i32);
    let lower_mask = ctx.ctx.const_i32(0x0000_FFFF_u32 as i32);

    let res = if tb_form {
        // PKHTB: top from N, bottom from M
        let top = ctx.ctx.bitwise_and(n, upper_mask);
        let bot = ctx.ctx.bitwise_and(m, lower_mask);
        ctx.ctx.bitwise_or(top, bot)
    } else {
        // PKHBT: top from M, bottom from N
        let top = ctx.ctx.bitwise_and(m, upper_mask);
        let bot = ctx.ctx.bitwise_and(n, lower_mask);
        ctx.ctx.bitwise_or(top, bot)
    };

    emit_alu_store(ctx, res);
}

/// `RBIT` -- reverse bits (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_rbit_32(ctx: &mut ArmEmitterContext) {
    let m = get_alu_m(ctx, false);
    let res = emit_reverse_bits_32(ctx, m);
    emit_alu_store(ctx, res);
}

/// `REV` -- reverse bytes in word (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_rev_32(ctx: &mut ArmEmitterContext) {
    let m = get_alu_m(ctx, false);
    let res = ctx.ctx.byte_swap(m);
    emit_alu_store(ctx, res);
}

/// `REV16` -- reverse bytes in each halfword (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_rev16_32(ctx: &mut ArmEmitterContext) {
    let m = get_alu_m(ctx, false);
    let res = emit_reverse_bytes_16_32(ctx, m);
    emit_alu_store(ctx, res);
}

/// `REVSH` -- reverse bytes in halfword and sign-extend (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_revsh_32(ctx: &mut ArmEmitterContext) {
    let m = get_alu_m(ctx, false);
    let res = emit_reverse_bytes_16_32(ctx, m);
    let res = ctx.ctx.sign_extend16(OperandType::I32, res);
    emit_alu_store(ctx, res);
}

/// `RSC` -- reverse subtract with carry (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_rsc_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    // res = m - n - !C
    let res = ctx.ctx.subtract(m, n);
    let c_flag = get_flag(ctx, PState::CFlag);
    let one = ctx.ctx.const_i32(1);
    let borrow = ctx.ctx.bitwise_exclusive_or(c_flag, one);
    let res = ctx.ctx.subtract(res, borrow);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
        // Note: carry/overflow checks use reversed operands (m, n)
        emit_sbcs_c_check(ctx, m, n);
        emit_subs_v_check(ctx, m, n, res);
    }

    emit_alu_store(ctx, res);
}

/// `RSB` -- reverse subtract (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_rsb_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    let res = ctx.ctx.subtract(m, n);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
        emit_subs_c_check(ctx, m, res);
        emit_subs_v_check(ctx, m, n, res);
    }

    emit_alu_store(ctx, res);
}

/// `SBC` -- subtract with carry (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_sbc_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    let res = ctx.ctx.subtract(n, m);
    let c_flag = get_flag(ctx, PState::CFlag);
    let one = ctx.ctx.const_i32(1);
    let borrow = ctx.ctx.bitwise_exclusive_or(c_flag, one);
    let res = ctx.ctx.subtract(res, borrow);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
        emit_sbcs_c_check(ctx, n, m);
        emit_subs_v_check(ctx, n, m, res);
    }

    emit_alu_store(ctx, res);
}

/// `SBFX` -- signed bit field extract (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a bitfield type.
pub fn emit_sbfx_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, lsb, msb) = get_bf_fields(ctx);
    // For SBFX, msb field is actually width.
    let msb_pos = lsb + msb;

    let n = get_int_a32(ctx, rn);
    let left_shift = ctx.ctx.const_i32(31 - msb_pos);
    let right_shift = ctx.ctx.const_i32(31 - msb);
    let shifted = ctx.ctx.shift_left(n, left_shift);
    let res = ctx.ctx.shift_right_si(shifted, right_shift);

    set_int_a32(ctx, rd, res);
}

/// `SDIV` -- signed divide (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_sdiv_32(ctx: &mut ArmEmitterContext) {
    emit_div(ctx, false);
}

/// `SUB` -- subtract (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_sub_32(ctx: &mut ArmEmitterContext) {
    let mut n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    // ADR: when Rn == PC and opcode is T32 AluImm12, align PC.
    if is_adr_case(ctx) {
        let mask = ctx.ctx.const_i32(!3);
        n = ctx.ctx.bitwise_and(n, mask);
    }

    let res = ctx.ctx.subtract(n, m);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
        emit_subs_c_check(ctx, n, res);
        emit_subs_v_check(ctx, n, m, res);
    }

    emit_alu_store(ctx, res);
}

/// `TEQ` -- test equivalence (XOR, set flags, discard) (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_teq_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, true);

    let res = ctx.ctx.bitwise_exclusive_or(n, m);
    emit_nz_flags_check(ctx, res);
}

/// `TST` -- test (AND, set flags, discard) (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_tst_32(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, true);

    let res = ctx.ctx.bitwise_and(n, m);
    emit_nz_flags_check(ctx, res);
}

/// `UBFX` -- unsigned bit field extract (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a bitfield type.
pub fn emit_ubfx_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, lsb, msb) = get_bf_fields(ctx);
    // For UBFX, msb field is actually width.
    let msb_pos = lsb + msb;

    let n = get_int_a32(ctx, rn);
    let left_shift = ctx.ctx.const_i32(31 - msb_pos);
    let right_shift = ctx.ctx.const_i32(31 - msb);
    let shifted = ctx.ctx.shift_left(n, left_shift);
    let res = ctx.ctx.shift_right_ui(shifted, right_shift);

    set_int_a32(ctx, rd, res);
}

/// `UDIV` -- unsigned divide (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_udiv_32(ctx: &mut ArmEmitterContext) {
    emit_div(ctx, true);
}

// =========================================================================
// Public emitters -- byte extend operations
// =========================================================================

/// `SXTB` -- signed extend byte (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_sxtb_32(ctx: &mut ArmEmitterContext) {
    emit_sign_extend(ctx, true, 8);
}

/// `SXTB16` -- signed extend byte to halfword pair (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_sxtb16_32(ctx: &mut ArmEmitterContext) {
    emit_extend16(ctx, true);
}

/// `SXTH` -- signed extend halfword (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_sxth_32(ctx: &mut ArmEmitterContext) {
    emit_sign_extend(ctx, true, 16);
}

/// `UXTB` -- unsigned extend byte (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uxtb_32(ctx: &mut ArmEmitterContext) {
    emit_sign_extend(ctx, false, 8);
}

/// `UXTB16` -- unsigned extend byte to halfword pair (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uxtb16_32(ctx: &mut ArmEmitterContext) {
    emit_extend16(ctx, false);
}

/// `UXTH` -- unsigned extend halfword (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uxth_32(ctx: &mut ArmEmitterContext) {
    emit_sign_extend(ctx, false, 16);
}

// =========================================================================
// Public emitters -- saturating operations
// =========================================================================

/// `SSAT` -- signed saturate (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a saturation type.
pub fn emit_ssat_32(ctx: &mut ArmEmitterContext) {
    let (rn, rd, sat_imm, shift_type, imm5) = get_sat_fields(ctx);
    let lo = 1_i32.wrapping_shl(sat_imm).wrapping_neg();
    let hi = 1_i32.wrapping_shl(sat_imm).wrapping_sub(1);
    emit_sat(ctx, rn, rd, shift_type, imm5, lo, hi);
}

/// `SSAT16` -- signed saturate 16-bit (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `Sat16`.
pub fn emit_ssat16_32(ctx: &mut ArmEmitterContext) {
    let (rn, rd, sat_imm) = get_sat16_fields(ctx);
    let lo = -(1_i32 << sat_imm);
    let hi = (1_i32 << sat_imm) - 1;
    emit_sat16(ctx, rn, rd, lo, hi);
}

/// `USAT` -- unsigned saturate (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a saturation type.
#[allow(clippy::cast_possible_wrap)]
pub fn emit_usat_32(ctx: &mut ArmEmitterContext) {
    let (rn, rd, sat_imm, shift_type, imm5) = get_sat_fields(ctx);
    let hi = if sat_imm == 32 {
        !0_i32
    } else {
        1_i32.wrapping_shl(sat_imm).wrapping_sub(1)
    };
    emit_sat(ctx, rn, rd, shift_type, imm5, 0, hi);
}

/// `USAT16` -- unsigned saturate 16-bit (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `Sat16`.
pub fn emit_usat16_32(ctx: &mut ArmEmitterContext) {
    let (rn, rd, sat_imm) = get_sat16_fields(ctx);
    let hi = (1_i32 << sat_imm) - 1;
    emit_sat16(ctx, rn, rd, 0, hi);
}

// =========================================================================
// Public emitters -- packed byte/halfword operations
// =========================================================================

/// `SADD8` -- signed add bytes (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_sadd8_32(ctx: &mut ArmEmitterContext) {
    emit_add_sub8(ctx, true, false);
}

/// `SSUB8` -- signed subtract bytes (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_ssub8_32(ctx: &mut ArmEmitterContext) {
    emit_add_sub8(ctx, false, false);
}

/// `UADD8` -- unsigned add bytes (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uadd8_32(ctx: &mut ArmEmitterContext) {
    emit_add_sub8(ctx, true, true);
}

/// `USUB8` -- unsigned subtract bytes (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_usub8_32(ctx: &mut ArmEmitterContext) {
    emit_add_sub8(ctx, false, true);
}

/// `SHADD8` -- signed halving add bytes (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_shadd8_32(ctx: &mut ArmEmitterContext) {
    emit_hadd8(ctx, false);
}

/// `SHSUB8` -- signed halving subtract bytes (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_shsub8_32(ctx: &mut ArmEmitterContext) {
    emit_hsub8(ctx, false);
}

/// `UHADD8` -- unsigned halving add bytes (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uhadd8_32(ctx: &mut ArmEmitterContext) {
    emit_hadd8(ctx, true);
}

/// `UHSUB8` -- unsigned halving subtract bytes (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uhsub8_32(ctx: &mut ArmEmitterContext) {
    emit_hsub8(ctx, true);
}

/// `SEL` -- select bytes based on GE flags (A32).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an ALU register type.
#[allow(clippy::cast_possible_wrap)]
pub fn emit_sel_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm) = get_alu_reg_fields(ctx);

    let n = get_int_a32(ctx, rn);
    let m = get_int_a32(ctx, rm);

    let ge0 = get_flag(ctx, PState::Ge0Flag);
    let ge0_neg = ctx.ctx.negate(ge0);
    let ge0_ext = ctx.ctx.zero_extend8(OperandType::I32, ge0_neg);

    let ge1 = get_flag(ctx, PState::Ge1Flag);
    let ge1_neg = ctx.ctx.negate(ge1);
    let ge1_ext = ctx.ctx.zero_extend8(OperandType::I32, ge1_neg);

    let ge2 = get_flag(ctx, PState::Ge2Flag);
    let ge2_neg = ctx.ctx.negate(ge2);
    let ge2_ext = ctx.ctx.zero_extend8(OperandType::I32, ge2_neg);

    let ge3 = get_flag(ctx, PState::Ge3Flag);
    let ge3_neg = ctx.ctx.negate(ge3);

    let eight = ctx.ctx.const_i32(8);
    let sixteen = ctx.ctx.const_i32(16);
    let twenty_four = ctx.ctx.const_i32(24);

    let ge1_shifted = ctx.ctx.shift_left(ge1_ext, eight);
    let mask = ctx.ctx.bitwise_or(ge0_ext, ge1_shifted);
    let shifted_ge2 = ctx.ctx.shift_left(ge2_ext, sixteen);
    let mask = ctx.ctx.bitwise_or(mask, shifted_ge2);
    let shifted_ge3 = ctx.ctx.shift_left(ge3_neg, twenty_four);
    let mask = ctx.ctx.bitwise_or(mask, shifted_ge3);

    let n_masked = ctx.ctx.bitwise_and(n, mask);
    let not_mask = ctx.ctx.bitwise_not(mask);
    let m_masked = ctx.ctx.bitwise_and(m, not_mask);
    let res = ctx.ctx.bitwise_or(n_masked, m_masked);

    set_int_a32(ctx, rd, res);
}

/// `QADD16` -- signed saturating add 16-bit pair (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_qadd16_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm) = get_alu_reg_fields(ctx);

    let n_op = get_int_a32(ctx, rn);
    let m_op = get_int_a32(ctx, rm);

    let result = emit_signed_16_bit_pair(&mut ctx.ctx, n_op, m_op, |ectx, d, n, m| {
        let sum = ectx.add(n, m);
        emit_saturate_range_inner(ectx, d, sum, 16, false, false);
    });

    set_int_a32(ctx, rd, result);
}

/// `UQADD16` -- unsigned saturating add 16-bit pair (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uqadd16_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm) = get_alu_reg_fields(ctx);

    let n_op = get_int_a32(ctx, rn);
    let m_op = get_int_a32(ctx, rm);

    let result = emit_unsigned_16_bit_pair(&mut ctx.ctx, n_op, m_op, |ectx, d, n, m| {
        let sum = ectx.add(n, m);
        emit_saturate_uqadd_inner(ectx, d, sum, 16);
    });

    set_int_a32(ctx, rd, result);
}

/// `UQADD8` -- unsigned saturating add 8-bit (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uqadd8_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm) = get_alu_reg_fields(ctx);

    let n_op = get_int_a32(ctx, rn);
    let m_op = get_int_a32(ctx, rm);

    let result = emit_unsigned_8_bit_pair(&mut ctx.ctx, n_op, m_op, |ectx, d, n, m| {
        let sum = ectx.add(n, m);
        emit_saturate_uqadd_inner(ectx, d, sum, 8);
    });

    set_int_a32(ctx, rd, result);
}

/// `UQSUB16` -- unsigned saturating subtract 16-bit pair (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uqsub16_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm) = get_alu_reg_fields(ctx);

    let n_op = get_int_a32(ctx, rn);
    let m_op = get_int_a32(ctx, rm);

    let result = emit_unsigned_16_bit_pair(&mut ctx.ctx, n_op, m_op, |ectx, d, n, m| {
        let diff = ectx.subtract(n, m);
        emit_saturate_uqsub_inner(ectx, d, diff, 16);
    });

    set_int_a32(ctx, rd, result);
}

/// `UQSUB8` -- unsigned saturating subtract 8-bit (A32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_uqsub8_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm) = get_alu_reg_fields(ctx);

    let n_op = get_int_a32(ctx, rn);
    let m_op = get_int_a32(ctx, rm);

    let result = emit_unsigned_8_bit_pair(&mut ctx.ctx, n_op, m_op, |ectx, d, n, m| {
        let diff = ectx.subtract(n, m);
        emit_saturate_uqsub_inner(ectx, d, diff, 8);
    });

    set_int_a32(ctx, rd, result);
}

// =========================================================================
// Private helpers -- ALU store
// =========================================================================

/// Store the result via `emit_generic_alu_store_a32` using the current
/// opcode's Rd and flag state.
#[allow(clippy::cast_possible_wrap)]
fn emit_alu_store(ctx: &mut ArmEmitterContext, value: OperandId) {
    let op = ctx.curr_op.expect("no current opcode");
    let rd = match op {
        CurrOp::A32(ref a32) => a32.alu_rd().expect("emit_alu_store: not an ALU opcode") as i32,
        CurrOp::T16(ref t16) => t16.alu_rd().expect("emit_alu_store: not a T16 ALU opcode") as i32,
        CurrOp::T32(ref t32) => t32.alu_rd().expect("emit_alu_store: not a T32 ALU opcode") as i32,
        CurrOp::A64(_) | CurrOp::A32Simd(_) => panic!("emit_alu_store: expected A32/Thumb opcode"),
    };
    let set_flags = should_set_flags(ctx);
    emit_generic_alu_store_a32(ctx, rd, set_flags, value);
}

// =========================================================================
// Private helpers -- ADR detection
// =========================================================================

/// Check if the current instruction is a Thumb-2 ADR (ADD/SUB with PC and
/// T32 `AluImm12`), which requires 4-byte PC alignment.
const fn is_adr_case(ctx: &ArmEmitterContext) -> bool {
    let op = ctx.curr_op.expect("no current opcode");
    matches!(
        op,
        CurrOp::T32(crate::decoders::OpCodeT32::AluImm12(ref v))
            if v.alu.rn == RegisterAlias::AARCH32_PC as u32
    )
}

// =========================================================================
// Private helpers -- bitfield extraction
// =========================================================================

/// Extract `(rd, rn, lsb, msb)` from a bitfield opcode (A32 or T32).
#[allow(clippy::cast_possible_wrap)]
fn get_bf_fields(ctx: &ArmEmitterContext) -> (i32, i32, i32, i32) {
    let op = ctx.curr_op.expect("no current opcode");
    match op {
        CurrOp::A32(OpCode32::AluBf(ref v)) => {
            (v.rd as i32, v.rn as i32, v.lsb as i32, v.msb as i32)
        }
        CurrOp::T32(crate::decoders::OpCodeT32::AluBf(ref v)) => {
            (v.rd as i32, v.rn as i32, v.lsb as i32, v.msb as i32)
        }
        _ => panic!("get_bf_fields: expected bitfield opcode"),
    }
}

/// Compute the destination mask for bit field operations.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
const fn bf_dest_mask(lsb: i32, msb: i32) -> i32 {
    let width = msb - lsb + 1;
    if width <= 0 {
        0
    } else if width >= 32 {
        !0
    } else {
        (((1u32 << (width as u32)) - 1).wrapping_shl(lsb as u32)) as i32
    }
}

/// Compute the source mask for bit field insert operations.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
const fn bf_source_mask(lsb: i32, msb: i32) -> i32 {
    let width = msb - lsb + 1;
    if width <= 0 {
        0
    } else if width >= 32 {
        !0
    } else {
        ((1u32 << (width as u32)) - 1) as i32
    }
}

// =========================================================================
// Private helpers -- ALU register field extraction
// =========================================================================

/// Extract `(rd, rn, rm)` from an ALU register opcode (A32 or T32).
#[allow(clippy::cast_possible_wrap)]
fn get_alu_reg_fields(ctx: &ArmEmitterContext) -> (i32, i32, i32) {
    let op = ctx.curr_op.expect("no current opcode");
    match op {
        CurrOp::A32(OpCode32::AluReg(ref v)) => (v.alu.rd as i32, v.alu.rn as i32, v.rm as i32),
        CurrOp::T32(crate::decoders::OpCodeT32::AluReg(ref v)) => {
            (v.alu.rd as i32, v.alu.rn as i32, v.rm as i32)
        }
        _ => panic!("get_alu_reg_fields: expected ALU register opcode"),
    }
}

/// Extract `(rotate_bits, add)` from a UX-type extend opcode (A32, T16, or T32).
fn get_ux_fields(ctx: &ArmEmitterContext) -> (u32, bool) {
    let op = ctx.curr_op.expect("no current opcode");
    match op {
        CurrOp::A32(OpCode32::AluUx(ref v)) => (v.rotate_bits(), v.add()),
        CurrOp::T16(crate::decoders::OpCodeT16::AluUx(ref v)) => (v.rotate_bits(), v.add()),
        CurrOp::T32(crate::decoders::OpCodeT32::AluUx(ref v)) => {
            let rn = v.alu_reg.alu.rn;
            (v.rotate_bits(), rn != RegisterAlias::AARCH32_PC as u32)
        }
        _ => panic!("get_ux_fields: expected extend opcode"),
    }
}

// =========================================================================
// Private helpers -- saturation field extraction
// =========================================================================

/// Extract fields from a SAT opcode: `(rn, rd, sat_imm, shift_type, imm5)`.
#[allow(clippy::cast_possible_wrap)]
fn get_sat_fields(ctx: &ArmEmitterContext) -> (i32, i32, u32, ShiftType, u32) {
    let op = ctx.curr_op.expect("no current opcode");
    match op {
        CurrOp::A32(OpCode32::Sat(ref v)) => {
            (v.rn as i32, v.rd as i32, v.sat_imm, v.shift_type, v.imm5)
        }
        _ => panic!("get_sat_fields: expected Sat opcode"),
    }
}

/// Extract fields from a SAT16 opcode: `(rn, rd, sat_imm)`.
#[allow(clippy::cast_possible_wrap)]
fn get_sat16_fields(ctx: &ArmEmitterContext) -> (i32, i32, u32) {
    let op = ctx.curr_op.expect("no current opcode");
    match op {
        CurrOp::A32(OpCode32::Sat16(ref v)) => (v.rn as i32, v.rd as i32, v.sat_imm),
        _ => panic!("get_sat16_fields: expected Sat16 opcode"),
    }
}

// =========================================================================
// Private helpers -- division
// =========================================================================

/// Emit division with divide-by-zero and overflow checks.
#[allow(clippy::cast_possible_wrap)]
fn emit_div(ctx: &mut ArmEmitterContext, unsigned: bool) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);
    let zero = ctx.ctx.const_i32(0);

    let divisor_is_zero = ctx.ctx.i_compare_equal(m, zero);

    let lbl_bad_div = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    ctx.ctx
        .branch_if_true(lbl_bad_div, divisor_is_zero, BasicBlockFrequency::Default);

    if !unsigned {
        // ARM behaviour: INT_MIN / -1 = INT_MIN (overflow wraps).
        let int_min = ctx.ctx.const_i32(i32::MIN);
        let minus1 = ctx.ctx.const_i32(-1);

        let n_is_int_min = ctx.ctx.i_compare_equal(n, int_min);
        let m_is_minus1 = ctx.ctx.i_compare_equal(m, minus1);

        let lbl_good_div = ctx.ctx.label();
        let overflow = ctx.ctx.bitwise_and(n_is_int_min, m_is_minus1);

        ctx.ctx
            .branch_if_false(lbl_good_div, overflow, BasicBlockFrequency::Default);

        emit_alu_store(ctx, int_min);
        ctx.ctx.branch(lbl_end);

        ctx.ctx
            .mark_label(lbl_good_div, BasicBlockFrequency::Default);
    }

    let res = if unsigned {
        ctx.ctx.divide_ui(n, m)
    } else {
        ctx.ctx.divide(n, m)
    };

    emit_alu_store(ctx, res);
    ctx.ctx.branch(lbl_end);

    ctx.ctx
        .mark_label(lbl_bad_div, BasicBlockFrequency::Default);
    emit_alu_store(ctx, zero);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}

// =========================================================================
// Private helpers -- sign/zero extend
// =========================================================================

/// Emit byte/halfword sign or zero extension with optional rotation and add.
#[allow(clippy::cast_possible_wrap)]
fn emit_sign_extend(ctx: &mut ArmEmitterContext, signed: bool, bits: u32) {
    let (rotate_bits, add) = get_ux_fields(ctx);
    let m = get_alu_m(ctx, false);

    let mut res = if rotate_bits == 0 {
        m
    } else {
        let rotate = ctx.ctx.const_i32(rotate_bits as i32);
        ctx.ctx.rotate_right(m, rotate)
    };

    res = match (bits, signed) {
        (8, true) => ctx.ctx.sign_extend8(OperandType::I32, res),
        (8, false) => ctx.ctx.zero_extend8(OperandType::I32, res),
        (16, true) => ctx.ctx.sign_extend16(OperandType::I32, res),
        (16, false) => ctx.ctx.zero_extend16(OperandType::I32, res),
        _ => res,
    };

    if add {
        let n = get_alu_n(ctx);
        res = ctx.ctx.add(res, n);
    }

    emit_alu_store(ctx, res);
}

/// Emit byte-to-halfword pair extension with optional rotation and per-lane add.
#[allow(clippy::cast_possible_wrap)]
fn emit_extend16(ctx: &mut ArmEmitterContext, signed: bool) {
    let (rotate_bits, add) = get_ux_fields(ctx);
    let m = get_alu_m(ctx, false);

    let mut res = if rotate_bits == 0 {
        m
    } else {
        let rotate = ctx.ctx.const_i32(rotate_bits as i32);
        ctx.ctx.rotate_right(m, rotate)
    };

    let sixteen = ctx.ctx.const_i32(16);

    let (mut low16, mut high16) = if signed {
        let lo = ctx.ctx.sign_extend8(OperandType::I32, res);
        let hi_shifted = ctx.ctx.shift_right_ui(res, sixteen);
        let hi = ctx.ctx.sign_extend8(OperandType::I32, hi_shifted);
        (lo, hi)
    } else {
        let lo = ctx.ctx.zero_extend8(OperandType::I32, res);
        let hi_shifted = ctx.ctx.shift_right_ui(res, sixteen);
        let hi = ctx.ctx.zero_extend8(OperandType::I32, hi_shifted);
        (lo, hi)
    };

    if add {
        let n = get_alu_n(ctx);
        let (low_add, high_add) = if signed {
            let lo_n = ctx.ctx.sign_extend16(OperandType::I32, n);
            let hi_n = ctx.ctx.shift_right_ui(n, sixteen);
            let hi_n = ctx.ctx.sign_extend16(OperandType::I32, hi_n);
            (lo_n, hi_n)
        } else {
            let lo_n = ctx.ctx.zero_extend16(OperandType::I32, n);
            let hi_n = ctx.ctx.shift_right_ui(n, sixteen);
            let hi_n = ctx.ctx.zero_extend16(OperandType::I32, hi_n);
            (lo_n, hi_n)
        };

        low16 = ctx.ctx.add(low16, low_add);
        high16 = ctx.ctx.add(high16, high_add);
    }

    let low_ext = ctx.ctx.zero_extend16(OperandType::I32, low16);
    let high_ext = ctx.ctx.zero_extend16(OperandType::I32, high16);
    let high_shifted = ctx.ctx.shift_left(high_ext, sixteen);
    res = ctx.ctx.bitwise_or(low_ext, high_shifted);

    emit_alu_store(ctx, res);
}

// =========================================================================
// Private helpers -- byte-wise add/subtract
// =========================================================================

/// Emit per-byte add or subtract with GE flag setting.
#[allow(clippy::cast_possible_wrap)]
fn emit_add_sub8(ctx: &mut ArmEmitterContext, add: bool, unsigned: bool) {
    let (rd, rn, rm) = get_alu_reg_fields(ctx);

    let n = get_int_a32(ctx, rn);
    let m = get_int_a32(ctx, rm);

    let mut res = ctx.ctx.const_i32(0);

    for byte_sel in 0..4_i32 {
        let shift = ctx.ctx.const_i32(byte_sel * 8);

        let n_byte = ctx.ctx.shift_right_ui(n, shift);
        let m_byte = ctx.ctx.shift_right_ui(m, shift);

        let n_byte = if unsigned {
            ctx.ctx.zero_extend8(OperandType::I32, n_byte)
        } else {
            ctx.ctx.sign_extend8(OperandType::I32, n_byte)
        };
        let m_byte = if unsigned {
            ctx.ctx.zero_extend8(OperandType::I32, m_byte)
        } else {
            ctx.ctx.sign_extend8(OperandType::I32, m_byte)
        };

        let res_byte = if add {
            ctx.ctx.add(n_byte, m_byte)
        } else {
            ctx.ctx.subtract(n_byte, m_byte)
        };

        let masked = ctx.ctx.zero_extend8(OperandType::I32, res_byte);
        let shifted = ctx.ctx.shift_left(masked, shift);
        res = ctx.ctx.bitwise_or(res, shifted);

        // Set GE flag for this byte lane.
        let ge_flag = if unsigned && add {
            let eight = ctx.ctx.const_i32(8);
            ctx.ctx.shift_right_ui(res_byte, eight)
        } else {
            let thirty_one = ctx.ctx.const_i32(31);
            let not_res = ctx.ctx.bitwise_not(res_byte);
            ctx.ctx.shift_right_ui(not_res, thirty_one)
        };

        let ge_state = match byte_sel {
            0 => PState::Ge0Flag,
            1 => PState::Ge1Flag,
            2 => PState::Ge2Flag,
            3 => PState::Ge3Flag,
            _ => unreachable!(),
        };
        set_flag(ctx, ge_state, ge_flag);
    }

    set_int_a32(ctx, rd, res);
}

/// Emit per-byte halving add.
#[allow(clippy::cast_possible_wrap, clippy::similar_names)]
fn emit_hadd8(ctx: &mut ArmEmitterContext, unsigned: bool) {
    let (rd, rn, rm) = get_alu_reg_fields(ctx);

    let m = get_int_a32(ctx, rm);
    let n = get_int_a32(ctx, rn);

    // x+y == ((x&y)<<1) + (x^y), so (x+y)/2 == (x&y) + ((x^y)>>1)
    let bit_and = ctx.ctx.bitwise_and(m, n);
    let bit_xor = ctx.ctx.bitwise_exclusive_or(m, n);
    let one = ctx.ctx.const_i32(1);
    let half_xor = ctx.ctx.shift_right_ui(bit_xor, one);
    let mask_7f = ctx.ctx.const_i32(0x7F7F_7F7F_u32 as i32);
    let half_xor_clean = ctx.ctx.bitwise_and(half_xor, mask_7f);
    let mut res = ctx.ctx.add(bit_and, half_xor_clean);

    if !unsigned {
        // Propagate sign bit from (x^y)>>1.
        let mask_80 = ctx.ctx.const_i32(0x8080_8080_u32 as i32);
        let carry = ctx.ctx.bitwise_and(bit_xor, mask_80);
        res = ctx.ctx.bitwise_exclusive_or(res, carry);
    }

    set_int_a32(ctx, rd, res);
}

/// Emit per-byte halving subtract.
#[allow(clippy::cast_possible_wrap)]
fn emit_hsub8(ctx: &mut ArmEmitterContext, unsigned: bool) {
    let (rd, rn, rm) = get_alu_reg_fields(ctx);

    let m = get_int_a32(ctx, rm);
    let n = get_int_a32(ctx, rn);

    // x-y == (x^y) - (((x^y)&y)<<1), so (x-y)/2 == ((x^y)>>1) - ((x^y)&y)
    let xor_mn = ctx.ctx.bitwise_exclusive_or(m, n);
    let one = ctx.ctx.const_i32(1);
    let left = ctx.ctx.shift_right_ui(xor_mn, one);
    let right = ctx.ctx.bitwise_and(xor_mn, m);

    // Partitioned subtraction: set borrow bit, subtract, flip borrow bit.
    let mask_80 = ctx.ctx.const_i32(0x8080_8080_u32 as i32);
    let mut res = ctx.ctx.bitwise_or(left, mask_80);
    res = ctx.ctx.subtract(res, right);
    res = ctx.ctx.bitwise_exclusive_or(res, mask_80);

    if !unsigned {
        let carry = ctx.ctx.bitwise_and(xor_mn, mask_80);
        res = ctx.ctx.bitwise_exclusive_or(res, carry);
    }

    set_int_a32(ctx, rd, res);
}

// =========================================================================
// Private helpers -- saturation
// =========================================================================

/// Emit SSAT/USAT with shift pre-processing.
#[allow(clippy::cast_possible_wrap)]
fn emit_sat(
    ctx: &mut ArmEmitterContext,
    rn: i32,
    rd: i32,
    shift_type: ShiftType,
    imm5: u32,
    int_min: i32,
    int_max: i32,
) {
    let mut n = get_int_a32(ctx, rn);
    let shift = decode_imm_shift(shift_type, imm5 as i32);

    match shift_type {
        ShiftType::Lsl => {
            if shift == 32 {
                n = ctx.ctx.const_i32(0);
            } else {
                let s = ctx.ctx.const_i32(shift);
                n = ctx.ctx.shift_left(n, s);
            }
        }
        ShiftType::Asr => {
            let s = ctx.ctx.const_i32(if shift == 32 { 31 } else { shift });
            n = ctx.ctx.shift_right_si(n, s);
        }
        _ => {}
    }

    let max_const = ctx.ctx.const_i32(int_max);
    let min_const = ctx.ctx.const_i32(int_min);

    let lbl_check_lt = ctx.ctx.label();
    let lbl_no_sat = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let gt_max = ctx.ctx.i_compare_greater(n, max_const);
    ctx.ctx
        .branch_if_false(lbl_check_lt, gt_max, BasicBlockFrequency::Default);

    let one = ctx.ctx.const_i32(1);
    set_flag(ctx, PState::QFlag, one);
    set_int_a32(ctx, rd, max_const);
    ctx.ctx.branch(lbl_end);

    ctx.ctx
        .mark_label(lbl_check_lt, BasicBlockFrequency::Default);
    let lt_min = ctx.ctx.i_compare_less(n, min_const);
    ctx.ctx
        .branch_if_false(lbl_no_sat, lt_min, BasicBlockFrequency::Default);

    let one = ctx.ctx.const_i32(1);
    set_flag(ctx, PState::QFlag, one);
    set_int_a32(ctx, rd, min_const);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_no_sat, BasicBlockFrequency::Default);
    set_int_a32(ctx, rd, n);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}

/// Emit SSAT16/USAT16 per-halfword saturation.
#[allow(clippy::cast_possible_wrap)]
fn emit_sat16(ctx: &mut ArmEmitterContext, rn: i32, rd: i32, int_min: i32, int_max: i32) {
    let n = get_int_a32(ctx, rn);

    let sixteen = ctx.ctx.const_i32(16);
    let n_low = ctx.ctx.sign_extend16(OperandType::I32, n);
    let n_high = ctx.ctx.shift_right_si(n, sixteen);

    for part in 0..2 {
        let n_part = if part == 0 { n_low } else { n_high };

        let max_const = ctx.ctx.const_i32(int_max);
        let min_const = ctx.ctx.const_i32(int_min);

        let lbl_check_lt = ctx.ctx.label();
        let lbl_no_sat = ctx.ctx.label();
        let lbl_end = ctx.ctx.label();

        let gt_max = ctx.ctx.i_compare_greater(n_part, max_const);
        ctx.ctx
            .branch_if_false(lbl_check_lt, gt_max, BasicBlockFrequency::Default);

        let one = ctx.ctx.const_i32(1);
        set_flag(ctx, PState::QFlag, one);
        emit_set_d16(ctx, rd, part, max_const);
        ctx.ctx.branch(lbl_end);

        ctx.ctx
            .mark_label(lbl_check_lt, BasicBlockFrequency::Default);
        let lt_min = ctx.ctx.i_compare_less(n_part, min_const);
        ctx.ctx
            .branch_if_false(lbl_no_sat, lt_min, BasicBlockFrequency::Default);

        let one = ctx.ctx.const_i32(1);
        set_flag(ctx, PState::QFlag, one);
        emit_set_d16(ctx, rd, part, min_const);
        ctx.ctx.branch(lbl_end);

        ctx.ctx.mark_label(lbl_no_sat, BasicBlockFrequency::Default);
        emit_set_d16(ctx, rd, part, n_part);

        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    }
}

/// Set the low or high halfword of Rd for SAT16.
fn emit_set_d16(ctx: &mut ArmEmitterContext, rd: i32, part: i32, value: OperandId) {
    if part == 0 {
        let ext = ctx.ctx.zero_extend16(OperandType::I32, value);
        set_int_a32(ctx, rd, ext);
    } else {
        let d = get_int_a32(ctx, rd);
        let sixteen = ctx.ctx.const_i32(16);
        let shifted = ctx.ctx.shift_left(value, sixteen);
        let res = ctx.ctx.bitwise_or(d, shifted);
        set_int_a32(ctx, rd, res);
    }
}

// =========================================================================
// Private helpers -- 16/8 bit pair operations (work on EmitterContext)
// =========================================================================

use crate::translation::EmitterContext;

/// Apply an element action on each halfword of two operands (signed).
fn emit_signed_16_bit_pair(
    ctx: &mut EmitterContext,
    rn: OperandId,
    rm: OperandId,
    mut element_action: impl FnMut(&mut EmitterContext, OperandId, OperandId, OperandId),
) -> OperandId {
    let temp_d = ctx.allocate_local(OperandType::I32);
    let sixteen = ctx.const_i32(16);

    let temp_n = ctx.sign_extend16(OperandType::I32, rn);
    let temp_m = ctx.sign_extend16(OperandType::I32, rm);
    element_action(ctx, temp_d, temp_n, temp_m);
    let temp_d2 = ctx.zero_extend16(OperandType::I32, temp_d);

    let temp_n = ctx.shift_right_si(rn, sixteen);
    let temp_m = ctx.shift_right_si(rm, sixteen);
    element_action(ctx, temp_d, temp_n, temp_m);
    let shifted = ctx.shift_left(temp_d, sixteen);
    ctx.bitwise_or(temp_d2, shifted)
}

/// Apply an element action on each halfword of two operands (unsigned).
fn emit_unsigned_16_bit_pair(
    ctx: &mut EmitterContext,
    rn: OperandId,
    rm: OperandId,
    mut element_action: impl FnMut(&mut EmitterContext, OperandId, OperandId, OperandId),
) -> OperandId {
    let temp_d = ctx.allocate_local(OperandType::I32);
    let sixteen = ctx.const_i32(16);

    let temp_n = ctx.zero_extend16(OperandType::I32, rn);
    let temp_m = ctx.zero_extend16(OperandType::I32, rm);
    element_action(ctx, temp_d, temp_n, temp_m);
    let temp_d2 = ctx.zero_extend16(OperandType::I32, temp_d);

    let temp_n = ctx.shift_right_ui(rn, sixteen);
    let temp_m = ctx.shift_right_ui(rm, sixteen);
    element_action(ctx, temp_d, temp_n, temp_m);
    let shifted = ctx.shift_left(temp_d, sixteen);
    ctx.bitwise_or(temp_d2, shifted)
}

/// Apply an element action on each byte of two operands (unsigned).
fn emit_unsigned_8_bit_pair(
    ctx: &mut EmitterContext,
    rn: OperandId,
    rm: OperandId,
    mut element_action: impl FnMut(&mut EmitterContext, OperandId, OperandId, OperandId),
) -> OperandId {
    let temp_d = ctx.allocate_local(OperandType::I32);
    let mut result = OperandId::NONE;

    for b in 0..4_i32 {
        let n_byte = if b != 0 {
            let shift = ctx.const_i32(b * 8);
            ctx.shift_right_ui(rn, shift)
        } else {
            rn
        };
        let m_byte = if b != 0 {
            let shift = ctx.const_i32(b * 8);
            ctx.shift_right_ui(rm, shift)
        } else {
            rm
        };

        let n_ext = ctx.zero_extend8(OperandType::I32, n_byte);
        let m_ext = ctx.zero_extend8(OperandType::I32, m_byte);

        element_action(ctx, temp_d, n_ext, m_ext);

        if b == 0 {
            result = ctx.zero_extend8(OperandType::I32, temp_d);
        } else if b < 3 {
            let shift = ctx.const_i32(b * 8);
            let byte_ext = ctx.zero_extend8(OperandType::I32, temp_d);
            let shifted = ctx.shift_left(byte_ext, shift);
            result = ctx.bitwise_or(result, shifted);
        } else {
            let shift = ctx.const_i32(24);
            let shifted = ctx.shift_left(temp_d, shift);
            result = ctx.bitwise_or(result, shifted);
        }
    }

    result
}

// =========================================================================
// Private helpers -- inner saturation (on EmitterContext)
// =========================================================================

/// Saturate a value into a signed or unsigned range, operating on
/// [`EmitterContext`] directly so it can be used inside pair callbacks.
///
/// `result` is the destination local, `value` is the unsaturated value.
#[allow(clippy::cast_possible_wrap)]
fn emit_saturate_range_inner(
    ctx: &mut EmitterContext,
    result: OperandId,
    value: OperandId,
    saturate_to: u32,
    unsigned: bool,
    set_q: bool,
) {
    if !unsigned && saturate_to == 32 {
        ctx.copy_to(result, value);
        return;
    }
    if saturate_to == 0 {
        let z = ctx.const_i32(0);
        ctx.copy_to(result, z);
        return;
    }

    let sat_value = if unsigned {
        let mask = ctx.const_i32((u32::MAX >> (32 - saturate_to)) as i32);
        ctx.bitwise_and(value, mask)
    } else {
        let s = ctx.const_i32(32 - saturate_to as i32);
        let shifted = ctx.shift_left(value, s);
        ctx.shift_right_si(shifted, s)
    };

    let lbl_no_sat = ctx.label();
    let diff = ctx.subtract(value, sat_value);
    ctx.branch_if_false(lbl_no_sat, diff, BasicBlockFrequency::Default);

    // Saturate.
    let clamped = if unsigned {
        if saturate_to == 31 {
            ctx.const_i32(0)
        } else {
            let thirty_one = ctx.const_i32(31);
            let sign = ctx.shift_right_si(value, thirty_one);
            let not_sign = ctx.bitwise_not(sign);
            let s = ctx.const_i32(32 - saturate_to as i32);
            ctx.shift_right_ui(not_sign, s)
        }
    } else if saturate_to == 1 {
        let thirty_one = ctx.const_i32(31);
        ctx.shift_right_si(value, thirty_one)
    } else {
        let mask = ctx.const_i32((u32::MAX >> (33 - saturate_to)) as i32);
        let thirty_one = ctx.const_i32(31);
        let sign = ctx.shift_right_si(value, thirty_one);
        ctx.bitwise_exclusive_or(mask, sign)
    };

    if set_q {
        // Set QFlag via register write (same as set_flag but on EmitterContext).
        let one = ctx.const_i32(1);
        let qc_reg = ctx.register(
            PState::QFlag as i32,
            crate::intermediate_repr::RegisterType::Flag,
            OperandType::I32,
        );
        ctx.copy_to(qc_reg, one);
    }

    ctx.copy_to(result, clamped);

    let lbl_exit = ctx.label();
    ctx.branch(lbl_exit);

    ctx.mark_label(lbl_no_sat, BasicBlockFrequency::Default);
    ctx.copy_to(result, value);
    ctx.mark_label(lbl_exit, BasicBlockFrequency::Default);
}

/// Unsigned saturating add clamp (on [`EmitterContext`]).
#[allow(clippy::cast_possible_wrap)]
fn emit_saturate_uqadd_inner(
    ctx: &mut EmitterContext,
    result: OperandId,
    value: OperandId,
    saturate_to: u32,
) {
    if saturate_to == 32 {
        ctx.copy_to(result, value);
        return;
    }
    if saturate_to == 0 {
        let z = ctx.const_i32(0);
        ctx.copy_to(result, z);
        return;
    }

    let lbl_no_sat = ctx.label();
    let s = ctx.const_i32(saturate_to as i32);
    let shifted = ctx.shift_right_ui(value, s);
    ctx.branch_if_false(lbl_no_sat, shifted, BasicBlockFrequency::Default);

    // Saturate.
    #[allow(clippy::cast_possible_wrap)]
    let max = ctx.const_i32((u32::MAX >> (32 - saturate_to)) as i32);
    ctx.copy_to(result, max);

    let lbl_exit = ctx.label();
    ctx.branch(lbl_exit);

    ctx.mark_label(lbl_no_sat, BasicBlockFrequency::Default);
    ctx.copy_to(result, value);
    ctx.mark_label(lbl_exit, BasicBlockFrequency::Default);
}

/// Unsigned saturating subtract clamp (on [`EmitterContext`]).
fn emit_saturate_uqsub_inner(
    ctx: &mut EmitterContext,
    result: OperandId,
    value: OperandId,
    _saturate_to: u32,
) {
    let lbl_no_sat = ctx.label();
    let zero = ctx.const_i32(0);
    ctx.branch_if(
        lbl_no_sat,
        value,
        zero,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );

    // Saturate to zero (underflow).
    ctx.copy_to(result, zero);

    let lbl_exit = ctx.label();
    ctx.branch(lbl_exit);

    ctx.mark_label(lbl_no_sat, BasicBlockFrequency::Default);
    ctx.copy_to(result, value);
    ctx.mark_label(lbl_exit, BasicBlockFrequency::Default);
}
