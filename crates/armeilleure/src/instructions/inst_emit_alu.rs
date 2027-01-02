// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 ALU instruction emitters.
//!
//! Each public function implements a single A64 ALU instruction by
//! emitting IR operations into the [`ArmEmitterContext`].
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (ALU portion).

use crate::decoders::RegisterSize;
use crate::intermediate_repr::{OperandId, OperandType};
use crate::state::{PState, RegisterConsts};
use crate::translation::ArmEmitterContext;

use super::inst_emit_alu_helper::{
    emit_adcs_c_check, emit_adds_c_check, emit_adds_v_check, emit_nz_flags_check,
    emit_reverse_bits_32, emit_reverse_bytes_16_32, emit_reverse_bytes_16_64, emit_sbcs_c_check,
    emit_subs_c_check, emit_subs_v_check, get_alu_m, get_alu_n,
};
use super::inst_emit_helper::{get_flag, get_int_or_zr, set_flag, set_int_or_sp};

// ---------------------------------------------------------------------------
// ADC / ADCS
// ---------------------------------------------------------------------------

/// `ADC` -- add with carry (no flag set).
pub fn emit_adc(ctx: &mut ArmEmitterContext) {
    emit_adc_inner(ctx, false);
}

/// `ADCS` -- add with carry, setting flags.
pub fn emit_adcs(ctx: &mut ArmEmitterContext) {
    emit_adc_inner(ctx, true);
}

fn emit_adc_inner(ctx: &mut ArmEmitterContext, set_flags: bool) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    let d = ctx.ctx.add(n, m);

    let carry = get_flag(ctx, PState::CFlag);
    let carry = widen_carry(ctx, carry);

    let d = ctx.ctx.add(d, carry);

    if set_flags {
        emit_nz_flags_check(ctx, d);
        emit_adcs_c_check(ctx, n, d);
        emit_adds_v_check(ctx, n, m, d);
    }

    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// ADD / ADDS
// ---------------------------------------------------------------------------

/// `ADD` -- addition (no flag set).
pub fn emit_add(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);
    let d = ctx.ctx.add(n, m);
    set_alu_d(ctx, d);
}

/// `ADDS` -- addition, setting flags.
pub fn emit_adds(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    ctx.mark_comparison(n, m);

    let d = ctx.ctx.add(n, m);

    emit_nz_flags_check(ctx, d);
    emit_adds_c_check(ctx, n, d);
    emit_adds_v_check(ctx, n, m, d);

    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// AND / ANDS
// ---------------------------------------------------------------------------

/// `AND` -- bitwise AND (no flag set).
pub fn emit_and(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);
    let d = ctx.ctx.bitwise_and(n, m);
    set_alu_d(ctx, d);
}

/// `ANDS` -- bitwise AND, setting flags.
pub fn emit_ands(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);
    let d = ctx.ctx.bitwise_and(n, m);

    emit_nz_flags_check(ctx, d);
    emit_cv_flags_clear(ctx);

    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// ASRV
// ---------------------------------------------------------------------------

/// `ASRV` -- arithmetic shift right variable.
pub fn emit_asrv(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let shift = get_alu_m_shift(ctx);
    let d = ctx.ctx.shift_right_si(n, shift);
    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// BIC / BICS
// ---------------------------------------------------------------------------

/// `BIC` -- bit clear (no flag set).
pub fn emit_bic(ctx: &mut ArmEmitterContext) {
    emit_bic_inner(ctx, false);
}

/// `BICS` -- bit clear, setting flags.
pub fn emit_bics(ctx: &mut ArmEmitterContext) {
    emit_bic_inner(ctx, true);
}

fn emit_bic_inner(ctx: &mut ArmEmitterContext, set_flags: bool) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    let not_m = ctx.ctx.bitwise_not(m);
    let d = ctx.ctx.bitwise_and(n, not_m);

    if set_flags {
        emit_nz_flags_check(ctx, d);
        emit_cv_flags_clear(ctx);
    }

    set_alu_d_x31(ctx, d, set_flags);
}

// ---------------------------------------------------------------------------
// CLS
// ---------------------------------------------------------------------------

/// `CLS` -- count leading sign bits.
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_cls(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rn = op.alu_rn();
    let reg_size = op.register_size();

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);

    let one = ctx.ctx.const_i32(1);
    let n_high = ctx.ctx.shift_right_ui(n, one);

    let is_32 = reg_size == RegisterSize::Int32;
    let mask = if is_32 {
        ctx.ctx.const_i32(i32::MAX)
    } else {
        ctx.ctx.const_i64(i64::MAX)
    };

    let n_low = ctx.ctx.bitwise_and(n, mask);

    let xor = ctx.ctx.bitwise_exclusive_or(n_high, n_low);
    let res = ctx.ctx.count_leading_zeros(xor);

    let res_ty = ctx.ctx.operand(res).ty;
    let one_typed = ctx.ctx.const_typed(res_ty, 1);
    let res = ctx.ctx.subtract(res, one_typed);

    set_alu_d_or_zr(ctx, res);
}

// ---------------------------------------------------------------------------
// CLZ
// ---------------------------------------------------------------------------

/// `CLZ` -- count leading zeros.
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_clz(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rn = op.alu_rn();

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);

    let d = ctx.ctx.count_leading_zeros(n);

    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// EON
// ---------------------------------------------------------------------------

/// `EON` -- bitwise exclusive OR NOT.
pub fn emit_eon(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);
    let not_m = ctx.ctx.bitwise_not(m);
    let d = ctx.ctx.bitwise_exclusive_or(n, not_m);
    set_alu_d(ctx, d);
}

// ---------------------------------------------------------------------------
// EOR
// ---------------------------------------------------------------------------

/// `EOR` -- bitwise exclusive OR.
pub fn emit_eor(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);
    let d = ctx.ctx.bitwise_exclusive_or(n, m);
    set_alu_d(ctx, d);
}

// ---------------------------------------------------------------------------
// EXTR
// ---------------------------------------------------------------------------

/// `EXTR` -- extract register (bit-field move across pair of registers).
///
/// # Panics
///
/// Panics if no current opcode is set.
#[allow(clippy::similar_names)]
pub fn emit_extr(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    // EXTR is always AluRs
    let rm_idx = op.alu_rm();
    let rn_idx = op.alu_rn();
    let shift = op.alu_shift();
    let bits_count = op.get_bits_count();

    #[allow(clippy::cast_possible_wrap)]
    let mut res = get_int_or_zr(ctx, rm_idx as i32);

    if shift != 0 {
        #[allow(clippy::cast_possible_wrap)]
        let s = ctx.ctx.const_i32(shift as i32);

        if rn_idx == rm_idx {
            // ROR case
            res = ctx.ctx.rotate_right(res, s);
        } else {
            res = ctx.ctx.shift_right_ui(res, s);

            #[allow(clippy::cast_possible_wrap)]
            let n = get_int_or_zr(ctx, rn_idx as i32);

            let inv_shift = bits_count - shift;
            #[allow(clippy::cast_possible_wrap)]
            let inv_s = ctx.ctx.const_i32(inv_shift as i32);
            let shifted_n = ctx.ctx.shift_left(n, inv_s);
            res = ctx.ctx.bitwise_or(res, shifted_n);
        }
    }

    set_alu_d_or_zr(ctx, res);
}

// ---------------------------------------------------------------------------
// LSLV / LSRV
// ---------------------------------------------------------------------------

/// `LSLV` -- logical shift left variable.
pub fn emit_lslv(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let shift = get_alu_m_shift(ctx);
    let d = ctx.ctx.shift_left(n, shift);
    set_alu_d_or_zr(ctx, d);
}

/// `LSRV` -- logical shift right variable.
pub fn emit_lsrv(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let shift = get_alu_m_shift(ctx);
    let d = ctx.ctx.shift_right_ui(n, shift);
    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// SBC / SBCS
// ---------------------------------------------------------------------------

/// `SBC` -- subtract with carry (no flag set).
pub fn emit_sbc(ctx: &mut ArmEmitterContext) {
    emit_sbc_inner(ctx, false);
}

/// `SBCS` -- subtract with carry, setting flags.
pub fn emit_sbcs(ctx: &mut ArmEmitterContext) {
    emit_sbc_inner(ctx, true);
}

fn emit_sbc_inner(ctx: &mut ArmEmitterContext, set_flags: bool) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    let d = ctx.ctx.subtract(n, m);

    let one = ctx.ctx.const_i32(1);
    let c_flag = get_flag(ctx, PState::CFlag);
    let borrow = ctx.ctx.bitwise_exclusive_or(c_flag, one);
    let borrow = widen_carry(ctx, borrow);

    let d = ctx.ctx.subtract(d, borrow);

    if set_flags {
        emit_nz_flags_check(ctx, d);
        emit_sbcs_c_check(ctx, n, m);
        emit_subs_v_check(ctx, n, m, d);
    }

    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// SUB / SUBS
// ---------------------------------------------------------------------------

/// `SUB` -- subtraction (no flag set).
pub fn emit_sub(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);
    let d = ctx.ctx.subtract(n, m);
    set_alu_d(ctx, d);
}

/// `SUBS` -- subtraction, setting flags.
pub fn emit_subs(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);

    ctx.mark_comparison(n, m);

    let d = ctx.ctx.subtract(n, m);

    emit_nz_flags_check(ctx, d);
    emit_subs_c_check(ctx, n, m);
    emit_subs_v_check(ctx, n, m, d);

    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// ORN / ORR
// ---------------------------------------------------------------------------

/// `ORN` -- bitwise OR NOT.
pub fn emit_orn(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);
    let not_m = ctx.ctx.bitwise_not(m);
    let d = ctx.ctx.bitwise_or(n, not_m);
    set_alu_d(ctx, d);
}

/// `ORR` -- bitwise OR.
pub fn emit_orr(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    if op.alu_rn() == RegisterConsts::ZERO_INDEX as u32 {
        // `MOV Rd, Rm` / `MOV Rd, #bimm`: ORR with the zero register.
        let m = get_alu_m(ctx, false);
        set_alu_d(ctx, m);
        return;
    }

    let n = get_alu_n(ctx);
    let m = get_alu_m(ctx, false);
    let d = ctx.ctx.bitwise_or(n, m);
    set_alu_d(ctx, d);
}

// ---------------------------------------------------------------------------
// RBIT
// ---------------------------------------------------------------------------

/// `RBIT` -- reverse bits.
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_rbit(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rn = op.alu_rn();
    let reg_size = op.register_size();

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);

    let d = if reg_size == RegisterSize::Int32 {
        emit_reverse_bits_32(ctx, n)
    } else {
        emit_reverse_bits_64(ctx, n)
    };

    set_alu_d_or_zr(ctx, d);
}

/// Reverse all bits in a 64-bit value.
#[allow(clippy::cast_possible_wrap)]
fn emit_reverse_bits_64(ctx: &mut ArmEmitterContext, op: OperandId) -> OperandId {
    // Swap adjacent bits
    let mask_a = ctx.ctx.const_i64(0x5555_5555_5555_5555_u64 as i64);
    let mask_b = ctx.ctx.const_i64(0xAAAA_AAAA_AAAA_AAAA_u64 as i64);
    let one = ctx.ctx.const_i32(1);
    let hi = ctx.ctx.bitwise_and(op, mask_b);
    let hi = ctx.ctx.shift_right_ui(hi, one);
    let lo = ctx.ctx.bitwise_and(op, mask_a);
    let lo = ctx.ctx.shift_left(lo, one);
    let val = ctx.ctx.bitwise_or(hi, lo);

    // Swap adjacent pairs
    let mask_c = ctx.ctx.const_i64(0x3333_3333_3333_3333_u64 as i64);
    let mask_d = ctx.ctx.const_i64(0xCCCC_CCCC_CCCC_CCCC_u64 as i64);
    let two = ctx.ctx.const_i32(2);
    let hi = ctx.ctx.bitwise_and(val, mask_d);
    let hi = ctx.ctx.shift_right_ui(hi, two);
    let lo = ctx.ctx.bitwise_and(val, mask_c);
    let lo = ctx.ctx.shift_left(lo, two);
    let val = ctx.ctx.bitwise_or(hi, lo);

    // Swap adjacent nibbles
    let mask_e = ctx.ctx.const_i64(0x0F0F_0F0F_0F0F_0F0F_u64 as i64);
    let mask_f = ctx.ctx.const_i64(0xF0F0_F0F0_F0F0_F0F0_u64 as i64);
    let four = ctx.ctx.const_i32(4);
    let hi = ctx.ctx.bitwise_and(val, mask_f);
    let hi = ctx.ctx.shift_right_ui(hi, four);
    let lo = ctx.ctx.bitwise_and(val, mask_e);
    let lo = ctx.ctx.shift_left(lo, four);
    let val = ctx.ctx.bitwise_or(hi, lo);

    // Swap adjacent bytes
    let mask_g = ctx.ctx.const_i64(0x00FF_00FF_00FF_00FF_u64 as i64);
    let mask_h = ctx.ctx.const_i64(0xFF00_FF00_FF00_FF00_u64 as i64);
    let eight = ctx.ctx.const_i32(8);
    let hi = ctx.ctx.bitwise_and(val, mask_h);
    let hi = ctx.ctx.shift_right_ui(hi, eight);
    let lo = ctx.ctx.bitwise_and(val, mask_g);
    let lo = ctx.ctx.shift_left(lo, eight);
    let val = ctx.ctx.bitwise_or(hi, lo);

    // Swap adjacent 16-bit halfwords
    let mask_i = ctx.ctx.const_i64(0x0000_FFFF_0000_FFFF_u64 as i64);
    let mask_j = ctx.ctx.const_i64(0xFFFF_0000_FFFF_0000_u64 as i64);
    let sixteen = ctx.ctx.const_i32(16);
    let hi = ctx.ctx.bitwise_and(val, mask_j);
    let hi = ctx.ctx.shift_right_ui(hi, sixteen);
    let lo = ctx.ctx.bitwise_and(val, mask_i);
    let lo = ctx.ctx.shift_left(lo, sixteen);
    let val = ctx.ctx.bitwise_or(hi, lo);

    // Swap 32-bit halves
    let thirty_two = ctx.ctx.const_i32(32);
    let hi = ctx.ctx.shift_right_ui(val, thirty_two);
    let lo = ctx.ctx.shift_left(val, thirty_two);
    ctx.ctx.bitwise_or(hi, lo)
}

// ---------------------------------------------------------------------------
// REV16 / REV32 / REV64
// ---------------------------------------------------------------------------

/// `REV16` -- reverse bytes in each 16-bit halfword.
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_rev16(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rn = op.alu_rn();
    let reg_size = op.register_size();

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);

    let d = if reg_size == RegisterSize::Int32 {
        emit_reverse_bytes_16_32(ctx, n)
    } else {
        emit_reverse_bytes_16_64(ctx, n)
    };

    set_alu_d_or_zr(ctx, d);
}

/// `REV32` -- reverse bytes in each 32-bit word.
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_rev32(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rn = op.alu_rn();
    let reg_size = op.register_size();

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);

    let d = if reg_size == RegisterSize::Int32 {
        ctx.ctx.byte_swap(n)
    } else {
        emit_reverse_bytes_32_64(ctx, n)
    };

    set_alu_d_or_zr(ctx, d);
}

/// Reverse bytes within each 32-bit word of a 64-bit value.
#[allow(clippy::cast_possible_wrap)]
fn emit_reverse_bytes_32_64(ctx: &mut ArmEmitterContext, op: OperandId) -> OperandId {
    let val = emit_reverse_bytes_16_64(ctx, op);

    let mask_lo = ctx.ctx.const_i64(0x0000_FFFF_0000_FFFF_u64 as i64);
    let mask_hi = ctx.ctx.const_i64(0xFFFF_0000_FFFF_0000_u64 as i64);
    let sixteen = ctx.ctx.const_i32(16);

    let hi = ctx.ctx.bitwise_and(val, mask_hi);
    let hi = ctx.ctx.shift_right_ui(hi, sixteen);
    let lo = ctx.ctx.bitwise_and(val, mask_lo);
    let lo = ctx.ctx.shift_left(lo, sixteen);
    ctx.ctx.bitwise_or(hi, lo)
}

/// `REV64` (`REV` in A64) -- full 64-bit byte swap.
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_rev64(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rn = op.alu_rn();

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    let d = ctx.ctx.byte_swap(n);

    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// RORV
// ---------------------------------------------------------------------------

/// `RORV` -- rotate right variable.
pub fn emit_rorv(ctx: &mut ArmEmitterContext) {
    let n = get_alu_n(ctx);
    let shift = get_alu_m_shift(ctx);
    let d = ctx.ctx.rotate_right(n, shift);
    set_alu_d_or_zr(ctx, d);
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Get the shift amount for variable-shift ALU instructions (ASRV/LSLV/LSRV/RORV).
///
/// Reads Rm, truncates to I32 if 64-bit, then masks by (`bit_count` - 1).
fn get_alu_m_shift(ctx: &mut ArmEmitterContext) -> OperandId {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rm_idx = op.alu_rm();
    let reg_size = op.register_size();
    let bits_count = op.get_bits_count();

    #[allow(clippy::cast_possible_wrap)]
    let m = get_int_or_zr(ctx, rm_idx as i32);

    let m = if reg_size == RegisterSize::Int64 {
        ctx.ctx.convert_i64_to_i32(m)
    } else {
        m
    };

    #[allow(clippy::cast_possible_wrap)]
    let mask = ctx.ctx.const_i32(bits_count as i32 - 1);
    ctx.ctx.bitwise_and(m, mask)
}

/// Clear C and V flags (used after logical instructions like ANDS/BICS).
fn emit_cv_flags_clear(ctx: &mut ArmEmitterContext) {
    let zero = ctx.ctx.const_i32(0);
    set_flag(ctx, PState::CFlag, zero);
    let zero2 = ctx.ctx.const_i32(0);
    set_flag(ctx, PState::VFlag, zero2);
}

/// Zero-extend carry/borrow from I32 to I64 if needed.
fn widen_carry(ctx: &mut ArmEmitterContext, carry: OperandId) -> OperandId {
    let op = ctx.curr_op.as_ref().expect("no current opcode");
    if op.register_size() == RegisterSize::Int64 {
        ctx.ctx.zero_extend32(OperandType::I64, carry)
    } else {
        carry
    }
}

/// Store ALU result to Rd, using SP semantics (x31 = SP, not ZR).
pub fn set_alu_d(ctx: &mut ArmEmitterContext, d: OperandId) {
    set_alu_d_x31(ctx, d, false);
}

/// Store ALU result to Rd, using ZR semantics (x31 = ZR, writes discarded).
pub fn set_alu_d_or_zr(ctx: &mut ArmEmitterContext, d: OperandId) {
    set_alu_d_x31(ctx, d, true);
}

/// Store ALU result to Rd.
///
/// If `x31_is_zr` is true, writes to register 31 are discarded (zero register).
/// If false, or if the opcode is `AluRs` (shifted register), register 31 maps to SP.
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn set_alu_d_x31(ctx: &mut ArmEmitterContext, d: OperandId, x31_is_zr: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rd = op.alu_rd();

    if (x31_is_zr || op.is_alu_rs()) && rd == RegisterConsts::ZERO_INDEX as u32 {
        return;
    }

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_sp(ctx, rd as i32, d);
}
