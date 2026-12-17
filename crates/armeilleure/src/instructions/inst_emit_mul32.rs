// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32 multiply instruction emitters (MLA, MLS, SMMLA, SMMLS, SMMUL,
//! SMLA__, SMLAL, SMLAL__, SMLAW_, SMUL__, SMULL, SMULW_,
//! UMAAL, UMLAL, UMULL).
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit32` (Mul portion).

use crate::decoders::OpCode32;
use crate::intermediate_repr::{BasicBlockFrequency, OperandId, OperandType};
use crate::state::PState;
use crate::translation::{ArmEmitterContext, CurrOp};

use super::inst_emit_alu_helper::{
    emit_generic_alu_store_a32, emit_nz_flags_check, should_set_flags,
};
use super::inst_emit_helper::{get_int_a32, set_flag};

// =========================================================================
// MLA / MLS
// =========================================================================

/// `MLA` -- multiply-accumulate (Rd = Rn * Rm + Ra).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluMla` variant.
pub fn emit_mla_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm, ra) = read_mla_regs(ctx);

    let n = get_int_a32(ctx, rn);
    let m = get_int_a32(ctx, rm);
    let a = get_int_a32(ctx, ra);

    let product = ctx.ctx.multiply(n, m);
    let res = ctx.ctx.add(a, product);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    emit_generic_alu_store_a32(ctx, rd, should_set_flags(ctx), res);
}

/// `MLS` -- multiply-subtract (Rd = Ra - Rn * Rm).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluMla` variant.
pub fn emit_mls_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm, ra) = read_mla_regs(ctx);

    let n = get_int_a32(ctx, rn);
    let m = get_int_a32(ctx, rm);
    let a = get_int_a32(ctx, ra);

    let product = ctx.ctx.multiply(n, m);
    let res = ctx.ctx.subtract(a, product);

    emit_generic_alu_store_a32(ctx, rd, false, res);
}

// =========================================================================
// SMMLA / SMMLS / SMMUL
// =========================================================================

bitflags::bitflags! {
    /// Flags for the signed-most-significant-word multiply family.
    struct SmmulFlags: u32 {
        const SUBTRACT = 1;
        const ADD      = 1 << 1;
        const SIGNED   = 1 << 2;
    }
}

/// `SMMLA` -- signed most-significant-word multiply-accumulate.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluMla` variant.
pub fn emit_smmla_32(ctx: &mut ArmEmitterContext) {
    emit_smmul_inner(ctx, &(SmmulFlags::SIGNED | SmmulFlags::ADD));
}

/// `SMMLS` -- signed most-significant-word multiply-subtract.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluMla` variant.
pub fn emit_smmls_32(ctx: &mut ArmEmitterContext) {
    emit_smmul_inner(ctx, &(SmmulFlags::SIGNED | SmmulFlags::SUBTRACT));
}

/// `SMMUL` -- signed most-significant-word multiply.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluMla` variant.
pub fn emit_smmul_32(ctx: &mut ArmEmitterContext) {
    emit_smmul_inner(ctx, &SmmulFlags::SIGNED);
}

fn emit_smmul_inner(ctx: &mut ArmEmitterContext, flags: &SmmulFlags) {
    let (rd, rn, rm, ra, rounding) = read_mla_regs_ext(ctx);

    let n = get_int_a32(ctx, rn);
    let n = ctx.ctx.sign_extend32(OperandType::I64, n);
    let m = get_int_a32(ctx, rm);
    let m = ctx.ctx.sign_extend32(OperandType::I64, m);

    let mut res = ctx.ctx.multiply(n, m);

    if flags.contains(SmmulFlags::ADD) && ra != 0xF {
        let a = get_int_a32(ctx, ra);
        let a_ext = ctx.ctx.zero_extend32(OperandType::I64, a);
        let shift = ctx.ctx.const_i32(32);
        let a_shifted = ctx.ctx.shift_left(a_ext, shift);
        res = ctx.ctx.add(a_shifted, res);
    } else if flags.contains(SmmulFlags::SUBTRACT) {
        let a = get_int_a32(ctx, ra);
        let a_ext = ctx.ctx.zero_extend32(OperandType::I64, a);
        let shift = ctx.ctx.const_i32(32);
        let a_shifted = ctx.ctx.shift_left(a_ext, shift);
        res = ctx.ctx.subtract(a_shifted, res);
    }

    if rounding {
        let round_val = ctx.ctx.const_i64(0x8000_0000);
        res = ctx.ctx.add(res, round_val);
    }

    let shift = ctx.ctx.const_i32(32);
    let hi = ctx.ctx.shift_right_si(res, shift);
    let hi = ctx.ctx.convert_i64_to_i32(hi);

    emit_generic_alu_store_a32(ctx, rd, false, hi);
}

// =========================================================================
// SMLA__ (signed halfword multiply-accumulate)
// =========================================================================

/// `SMLA__` -- signed 16x16 multiply-accumulate with Q flag.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluMla` variant.
pub fn emit_smla_hh_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm, ra, n_high, m_high) = read_mla_halfword(ctx);

    let mut n = get_int_a32(ctx, rn);
    let mut m = get_int_a32(ctx, rm);
    let a = get_int_a32(ctx, ra);

    if n_high {
        let shift = ctx.ctx.const_i32(16);
        n = ctx.ctx.shift_right_ui(n, shift);
    }
    n = ctx.ctx.sign_extend16(OperandType::I64, n);

    if m_high {
        let shift = ctx.ctx.const_i32(16);
        m = ctx.ctx.shift_right_ui(m, shift);
    }
    m = ctx.ctx.sign_extend16(OperandType::I64, m);

    let mut res = ctx.ctx.multiply(n, m);

    let to_add = ctx.ctx.sign_extend32(OperandType::I64, a);
    res = ctx.ctx.add(res, to_add);

    let res32_sext = ctx.ctx.sign_extend32(OperandType::I64, res);
    let q = ctx.ctx.i_compare_not_equal(res, res32_sext);
    let res = ctx.ctx.convert_i64_to_i32(res);

    update_q_flag(ctx, q);
    emit_generic_alu_store_a32(ctx, rd, false, res);
}

// =========================================================================
// SMLAL / UMLAL
// =========================================================================

/// `SMLAL` -- signed long multiply-accumulate.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluUmull` variant.
pub fn emit_smlal_32(ctx: &mut ArmEmitterContext) {
    emit_mlal_inner(ctx, true);
}

/// `UMLAL` -- unsigned long multiply-accumulate.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluUmull` variant.
pub fn emit_umlal_32(ctx: &mut ArmEmitterContext) {
    emit_mlal_inner(ctx, false);
}

fn emit_mlal_inner(ctx: &mut ArmEmitterContext, signed: bool) {
    let (rd_hi, rd_lo, rn, rm) = read_umull_regs(ctx);

    let mut n = get_int_a32(ctx, rn);
    let mut m = get_int_a32(ctx, rm);

    if signed {
        n = ctx.ctx.sign_extend32(OperandType::I64, n);
        m = ctx.ctx.sign_extend32(OperandType::I64, m);
    } else {
        n = ctx.ctx.zero_extend32(OperandType::I64, n);
        m = ctx.ctx.zero_extend32(OperandType::I64, m);
    }

    let mut res = ctx.ctx.multiply(n, m);

    // Add existing RdHi:RdLo pair.
    let hi_raw = get_int_a32(ctx, rd_hi);
    let hi_ext = ctx.ctx.zero_extend32(OperandType::I64, hi_raw);
    let shift = ctx.ctx.const_i32(32);
    let mut to_add = ctx.ctx.shift_left(hi_ext, shift);

    let lo_raw = get_int_a32(ctx, rd_lo);
    let lo_ext = ctx.ctx.zero_extend32(OperandType::I64, lo_raw);
    to_add = ctx.ctx.bitwise_or(to_add, lo_ext);
    res = ctx.ctx.add(res, to_add);

    let hi = emit_split_hi(ctx, res);
    let lo = ctx.ctx.convert_i64_to_i32(res);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    let sf = should_set_flags(ctx);
    emit_generic_alu_store_a32(ctx, rd_hi, sf, hi);
    emit_generic_alu_store_a32(ctx, rd_lo, sf, lo);
}

// =========================================================================
// SMLAL__ (signed halfword long multiply-accumulate)
// =========================================================================

/// `SMLAL__` -- signed 16x16 long multiply-accumulate.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluUmull` variant.
pub fn emit_smlal_hh_32(ctx: &mut ArmEmitterContext) {
    let (rd_hi, rd_lo, rn, rm) = read_umull_regs(ctx);
    let (n_high, m_high) = read_umull_half_flags(ctx);

    let mut n = get_int_a32(ctx, rn);
    let mut m = get_int_a32(ctx, rm);

    if n_high {
        let shift = ctx.ctx.const_i32(16);
        n = ctx.ctx.shift_right_ui(n, shift);
    }
    n = ctx.ctx.sign_extend16(OperandType::I64, n);

    if m_high {
        let shift = ctx.ctx.const_i32(16);
        m = ctx.ctx.shift_right_ui(m, shift);
    }
    m = ctx.ctx.sign_extend16(OperandType::I64, m);

    let mut res = ctx.ctx.multiply(n, m);

    let hi_raw = get_int_a32(ctx, rd_hi);
    let hi_ext = ctx.ctx.zero_extend32(OperandType::I64, hi_raw);
    let shift = ctx.ctx.const_i32(32);
    let mut to_add = ctx.ctx.shift_left(hi_ext, shift);

    let lo_raw = get_int_a32(ctx, rd_lo);
    let lo_ext = ctx.ctx.zero_extend32(OperandType::I64, lo_raw);
    to_add = ctx.ctx.bitwise_or(to_add, lo_ext);
    res = ctx.ctx.add(res, to_add);

    let hi = emit_split_hi(ctx, res);
    let lo = ctx.ctx.convert_i64_to_i32(res);

    emit_generic_alu_store_a32(ctx, rd_hi, false, hi);
    emit_generic_alu_store_a32(ctx, rd_lo, false, lo);
}

// =========================================================================
// SMLAW_ (signed multiply-accumulate word by halfword)
// =========================================================================

/// `SMLAW_` -- signed multiply-accumulate word by halfword with Q flag.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluMla` variant.
pub fn emit_smlaw_h_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm, ra, _n_high, m_high) = read_mla_halfword(ctx);

    let n = get_int_a32(ctx, rn);
    let mut m = get_int_a32(ctx, rm);
    let a = get_int_a32(ctx, ra);

    if m_high {
        let shift = ctx.ctx.const_i32(16);
        m = ctx.ctx.shift_right_ui(m, shift);
    }
    m = ctx.ctx.sign_extend16(OperandType::I64, m);

    let n_ext = ctx.ctx.sign_extend32(OperandType::I64, n);
    let mut res = ctx.ctx.multiply(n_ext, m);

    let a_ext = ctx.ctx.sign_extend32(OperandType::I64, a);
    let shift16 = ctx.ctx.const_i32(16);
    let to_add = ctx.ctx.shift_left(a_ext, shift16);
    res = ctx.ctx.add(res, to_add);
    let shift16b = ctx.ctx.const_i32(16);
    res = ctx.ctx.shift_right_si(res, shift16b);

    let res32_sext = ctx.ctx.sign_extend32(OperandType::I64, res);
    let q = ctx.ctx.i_compare_not_equal(res, res32_sext);
    let res = ctx.ctx.convert_i64_to_i32(res);

    update_q_flag(ctx, q);
    emit_generic_alu_store_a32(ctx, rd, false, res);
}

// =========================================================================
// SMUL__ (signed 16x16 multiply)
// =========================================================================

/// `SMUL__` -- signed 16x16 multiply.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluMla` variant.
pub fn emit_smul_hh_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm, _ra, n_high, m_high) = read_mla_halfword(ctx);

    let mut n = get_int_a32(ctx, rn);
    let mut m = get_int_a32(ctx, rm);

    if n_high {
        let shift = ctx.ctx.const_i32(16);
        n = ctx.ctx.shift_right_si(n, shift);
    } else {
        n = ctx.ctx.sign_extend16(OperandType::I32, n);
    }

    if m_high {
        let shift = ctx.ctx.const_i32(16);
        m = ctx.ctx.shift_right_si(m, shift);
    } else {
        m = ctx.ctx.sign_extend16(OperandType::I32, m);
    }

    let res = ctx.ctx.multiply(n, m);

    emit_generic_alu_store_a32(ctx, rd, false, res);
}

// =========================================================================
// SMULL / UMULL
// =========================================================================

/// `SMULL` -- signed long multiply.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluUmull` variant.
pub fn emit_smull_32(ctx: &mut ArmEmitterContext) {
    let (rd_hi, rd_lo, rn, rm) = read_umull_regs(ctx);

    let n = get_int_a32(ctx, rn);
    let n = ctx.ctx.sign_extend32(OperandType::I64, n);
    let m = get_int_a32(ctx, rm);
    let m = ctx.ctx.sign_extend32(OperandType::I64, m);

    let res = ctx.ctx.multiply(n, m);

    let hi = emit_split_hi(ctx, res);
    let lo = ctx.ctx.convert_i64_to_i32(res);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    let sf = should_set_flags(ctx);
    emit_generic_alu_store_a32(ctx, rd_hi, sf, hi);
    emit_generic_alu_store_a32(ctx, rd_lo, sf, lo);
}

/// `UMULL` -- unsigned long multiply.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluUmull` variant.
pub fn emit_umull_32(ctx: &mut ArmEmitterContext) {
    let (rd_hi, rd_lo, rn, rm) = read_umull_regs(ctx);

    let n = get_int_a32(ctx, rn);
    let n = ctx.ctx.zero_extend32(OperandType::I64, n);
    let m = get_int_a32(ctx, rm);
    let m = ctx.ctx.zero_extend32(OperandType::I64, m);

    let res = ctx.ctx.multiply(n, m);

    let hi = emit_split_hi(ctx, res);
    let lo = ctx.ctx.convert_i64_to_i32(res);

    if should_set_flags(ctx) {
        emit_nz_flags_check(ctx, res);
    }

    let sf = should_set_flags(ctx);
    emit_generic_alu_store_a32(ctx, rd_hi, sf, hi);
    emit_generic_alu_store_a32(ctx, rd_lo, sf, lo);
}

// =========================================================================
// SMULW_ (signed multiply word by halfword)
// =========================================================================

/// `SMULW_` -- signed multiply word by halfword (upper 32 bits >> 16).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluMla` variant.
pub fn emit_smulw_h_32(ctx: &mut ArmEmitterContext) {
    let (rd, rn, rm, _ra, _n_high, m_high) = read_mla_halfword(ctx);

    let n = get_int_a32(ctx, rn);
    let mut m = get_int_a32(ctx, rm);

    if m_high {
        let shift = ctx.ctx.const_i32(16);
        m = ctx.ctx.shift_right_ui(m, shift);
    }
    m = ctx.ctx.sign_extend16(OperandType::I64, m);

    let n_ext = ctx.ctx.sign_extend32(OperandType::I64, n);
    let res = ctx.ctx.multiply(n_ext, m);

    let shift = ctx.ctx.const_i32(16);
    let res = ctx.ctx.shift_right_ui(res, shift);
    let res = ctx.ctx.convert_i64_to_i32(res);

    emit_generic_alu_store_a32(ctx, rd, false, res);
}

// =========================================================================
// UMAAL
// =========================================================================

/// `UMAAL` -- unsigned multiply-accumulate-accumulate long.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not an `AluUmull` variant.
pub fn emit_umaal_32(ctx: &mut ArmEmitterContext) {
    let (rd_hi, rd_lo, rn, rm) = read_umull_regs(ctx);

    let n = get_int_a32(ctx, rn);
    let n = ctx.ctx.zero_extend32(OperandType::I64, n);
    let m = get_int_a32(ctx, rm);
    let m = ctx.ctx.zero_extend32(OperandType::I64, m);

    let d_hi = get_int_a32(ctx, rd_hi);
    let d_hi = ctx.ctx.zero_extend32(OperandType::I64, d_hi);
    let d_lo = get_int_a32(ctx, rd_lo);
    let d_lo = ctx.ctx.zero_extend32(OperandType::I64, d_lo);

    let mut res = ctx.ctx.multiply(n, m);
    res = ctx.ctx.add(res, d_hi);
    res = ctx.ctx.add(res, d_lo);

    let hi = emit_split_hi(ctx, res);
    let lo = ctx.ctx.convert_i64_to_i32(res);

    emit_generic_alu_store_a32(ctx, rd_hi, false, hi);
    emit_generic_alu_store_a32(ctx, rd_lo, false, lo);
}

// =========================================================================
// Private helpers
// =========================================================================

/// Read `(rd, rn, rm, ra)` register indices from an A32 or T32 `AluMla` opcode.
fn read_mla_regs(ctx: &ArmEmitterContext) -> (i32, i32, i32, i32) {
    let op = ctx.curr_op.expect("no current opcode");
    #[allow(clippy::cast_possible_wrap)]
    match op {
        CurrOp::A32(OpCode32::AluMla(v)) => (v.rd as i32, v.rn as i32, v.rm as i32, v.ra as i32),
        CurrOp::T32(crate::decoders::OpCodeT32::AluMla(v)) => {
            (v.rd as i32, v.rn as i32, v.rm as i32, v.ra as i32)
        }
        _ => panic!("read_mla_regs: expected A32 or T32 AluMla opcode"),
    }
}

/// Read `(rd, rn, rm, ra, rounding)` from an A32 or T32 `AluMla` opcode.
fn read_mla_regs_ext(ctx: &ArmEmitterContext) -> (i32, i32, i32, i32, bool) {
    let op = ctx.curr_op.expect("no current opcode");
    #[allow(clippy::cast_possible_wrap)]
    match op {
        CurrOp::A32(OpCode32::AluMla(v)) => {
            (v.rd as i32, v.rn as i32, v.rm as i32, v.ra as i32, v.r)
        }
        CurrOp::T32(crate::decoders::OpCodeT32::AluMla(v)) => {
            (v.rd as i32, v.rn as i32, v.rm as i32, v.ra as i32, v.r)
        }
        _ => panic!("read_mla_regs_ext: expected A32 or T32 AluMla opcode"),
    }
}

/// Read `(rd, rn, rm, ra, n_high, m_high)` from an A32 or T32 `AluMla` opcode.
fn read_mla_halfword(ctx: &ArmEmitterContext) -> (i32, i32, i32, i32, bool, bool) {
    let op = ctx.curr_op.expect("no current opcode");
    #[allow(clippy::cast_possible_wrap)]
    match op {
        CurrOp::A32(OpCode32::AluMla(v)) => (
            v.rd as i32,
            v.rn as i32,
            v.rm as i32,
            v.ra as i32,
            v.n_high,
            v.m_high,
        ),
        CurrOp::T32(crate::decoders::OpCodeT32::AluMla(v)) => (
            v.rd as i32,
            v.rn as i32,
            v.rm as i32,
            v.ra as i32,
            v.n_high,
            v.m_high,
        ),
        _ => panic!("read_mla_halfword: expected A32 or T32 AluMla opcode"),
    }
}

/// Read `(rd_hi, rd_lo, rn, rm)` from an A32 or T32 `AluUmull` opcode.
fn read_umull_regs(ctx: &ArmEmitterContext) -> (i32, i32, i32, i32) {
    let op = ctx.curr_op.expect("no current opcode");
    #[allow(clippy::cast_possible_wrap)]
    match op {
        CurrOp::A32(OpCode32::AluUmull(v)) => {
            (v.rd_hi as i32, v.rd_lo as i32, v.rn as i32, v.rm as i32)
        }
        CurrOp::T32(crate::decoders::OpCodeT32::AluUmull(v)) => {
            (v.rd_hi as i32, v.rd_lo as i32, v.rn as i32, v.rm as i32)
        }
        _ => panic!("read_umull_regs: expected A32 or T32 AluUmull opcode"),
    }
}

/// Read `(n_high, m_high)` half-select flags from an A32 or T32 `AluUmull` opcode.
fn read_umull_half_flags(ctx: &ArmEmitterContext) -> (bool, bool) {
    let op = ctx.curr_op.expect("no current opcode");
    match op {
        CurrOp::A32(OpCode32::AluUmull(v)) => (v.n_high, v.m_high),
        CurrOp::T32(crate::decoders::OpCodeT32::AluUmull(v)) => (v.n_high, v.m_high),
        _ => panic!("read_umull_half_flags: expected A32 or T32 AluUmull opcode"),
    }
}

/// Extract the upper 32 bits of a 64-bit value as I32.
fn emit_split_hi(ctx: &mut ArmEmitterContext, val: OperandId) -> OperandId {
    let shift = ctx.ctx.const_i32(32);
    let hi = ctx.ctx.shift_right_ui(val, shift);
    ctx.ctx.convert_i64_to_i32(hi)
}

/// Set Q flag if `cond` is true.
fn update_q_flag(ctx: &mut ArmEmitterContext, cond: OperandId) {
    let lbl_skip = ctx.ctx.label();
    ctx.ctx
        .branch_if_false(lbl_skip, cond, BasicBlockFrequency::Default);

    let one = ctx.ctx.const_i32(1);
    set_flag(ctx, PState::QFlag, one);

    ctx.ctx.mark_label(lbl_skip, BasicBlockFrequency::Default);
}
