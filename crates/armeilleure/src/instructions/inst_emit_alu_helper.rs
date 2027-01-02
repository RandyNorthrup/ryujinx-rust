// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ALU emitter helper functions.
//!
//! Flag computation, bit manipulation, and ALU operand decoding helpers
//! used by all ALU instruction emitters.
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmitAluHelper` class.

use crate::decoders::ShiftType;
use crate::intermediate_repr::{BasicBlockFrequency, OperandId, OperandType};
use crate::state::PState;
use crate::translation::{ArmEmitterContext, CurrOp};

use super::inst_emit_helper::{
    get_extended_m, get_flag, get_int_a32, get_int_or_sp, get_int_or_zr, set_flag, set_int_a32,
};

// ---------------------------------------------------------------------------
// Flag query
// ---------------------------------------------------------------------------

/// Whether the current A32 instruction should set flags.
///
/// Respects the IT-block: inside an IT block, flags are never set unless
/// the opcode explicitly carries `set_flags = true`.
///
/// # Panics
///
/// Panics if there is no current opcode.
#[must_use]
pub fn should_set_flags(ctx: &ArmEmitterContext) -> bool {
    let op = ctx.curr_op.as_ref().expect("no current opcode");
    match op {
        CurrOp::A32(op32) => op32
            .set_flags()
            .unwrap_or_else(|| !ctx.is_in_if_then_block()),
        CurrOp::T16(op16) => op16
            .set_flags()
            .unwrap_or_else(|| !ctx.is_in_if_then_block()),
        CurrOp::T32(op32) => op32
            .set_flags()
            .unwrap_or_else(|| !ctx.is_in_if_then_block()),
        CurrOp::A64(_) | CurrOp::A32Simd(_) => true,
    }
}

// ---------------------------------------------------------------------------
// NZCV flag computation
// ---------------------------------------------------------------------------

/// Set N and Z flags from a result value.
pub fn emit_nz_flags_check(ctx: &mut ArmEmitterContext, d: OperandId) {
    let d_ty = ctx.ctx.operand(d).ty;
    let zero = typed_const(ctx, d_ty, 0);

    let n = ctx.ctx.i_compare_less(d, zero);
    set_flag(ctx, PState::NFlag, n);

    let z = ctx.ctx.i_compare_equal(d, zero);
    set_flag(ctx, PState::ZFlag, z);
}

/// C flag for ADC: `(Rd == Rn && CIn) || Rd < Rn`.
pub fn emit_adcs_c_check(ctx: &mut ArmEmitterContext, n: OperandId, d: OperandId) {
    let c_in = get_flag(ctx, PState::CFlag);
    let eq = ctx.ctx.i_compare_equal(d, n);
    let c_out = ctx.ctx.bitwise_and(eq, c_in);
    let lt = ctx.ctx.i_compare_less_ui(d, n);
    let c_out = ctx.ctx.bitwise_or(c_out, lt);
    set_flag(ctx, PState::CFlag, c_out);
}

/// C flag for ADD: `Rd < Rn`.
pub fn emit_adds_c_check(ctx: &mut ArmEmitterContext, n: OperandId, d: OperandId) {
    let c = ctx.ctx.i_compare_less_ui(d, n);
    set_flag(ctx, PState::CFlag, c);
}

/// V flag for ADD: overflow = `(Rd ^ Rn) & ~(Rn ^ Rm) < 0`.
pub fn emit_adds_v_check(ctx: &mut ArmEmitterContext, n: OperandId, m: OperandId, d: OperandId) {
    let v_out = ctx.ctx.bitwise_exclusive_or(d, n);
    let n_xor_m = ctx.ctx.bitwise_exclusive_or(n, m);
    let not_n_xor_m = ctx.ctx.bitwise_not(n_xor_m);
    let v_out = ctx.ctx.bitwise_and(v_out, not_n_xor_m);
    let v_ty = ctx.ctx.operand(v_out).ty;
    let zero = typed_const(ctx, v_ty, 0);
    let v_out = ctx.ctx.i_compare_less(v_out, zero);
    set_flag(ctx, PState::VFlag, v_out);
}

/// C flag for SBC: `(Rn == Rm && CIn) || Rn > Rm`.
pub fn emit_sbcs_c_check(ctx: &mut ArmEmitterContext, n: OperandId, m: OperandId) {
    let c_in = get_flag(ctx, PState::CFlag);
    let eq = ctx.ctx.i_compare_equal(n, m);
    let c_out = ctx.ctx.bitwise_and(eq, c_in);
    let gt = ctx.ctx.i_compare_greater_ui(n, m);
    let c_out = ctx.ctx.bitwise_or(c_out, gt);
    set_flag(ctx, PState::CFlag, c_out);
}

/// C flag for SUB: `Rn >= Rm`.
pub fn emit_subs_c_check(ctx: &mut ArmEmitterContext, n: OperandId, m: OperandId) {
    let c = ctx.ctx.i_compare_greater_or_equal_ui(n, m);
    set_flag(ctx, PState::CFlag, c);
}

/// V flag for SUB: overflow = `(Rd ^ Rn) & (Rn ^ Rm) < 0`.
pub fn emit_subs_v_check(ctx: &mut ArmEmitterContext, n: OperandId, m: OperandId, d: OperandId) {
    let v_out = ctx.ctx.bitwise_exclusive_or(d, n);
    let n_xor_m = ctx.ctx.bitwise_exclusive_or(n, m);
    let v_out = ctx.ctx.bitwise_and(v_out, n_xor_m);
    let v_ty = ctx.ctx.operand(v_out).ty;
    let zero = typed_const(ctx, v_ty, 0);
    let v_out = ctx.ctx.i_compare_less(v_out, zero);
    set_flag(ctx, PState::VFlag, v_out);
}

// ---------------------------------------------------------------------------
// Division
// ---------------------------------------------------------------------------

/// Divide `n` by `m` as `SDIV` / `UDIV` do and pass the quotient to `store`, which is
/// emitted once per path. Dividing by zero gives 0, and `INT_MIN / -1` is `INT_MIN`.
pub fn emit_division(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    m: OperandId,
    unsigned: bool,
    store: fn(&mut ArmEmitterContext, OperandId),
) {
    let ty = ctx.ctx.operand(n).ty;
    let zero = typed_const(ctx, ty, 0);

    let lbl_special = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    // The divisors the host cannot divide by: 0 and, if signed, -1. One comparison
    // finds both.
    let is_special = if unsigned {
        ctx.ctx.i_compare_equal(m, zero)
    } else {
        let one = typed_const(ctx, ty, 1);
        let m_plus_1 = ctx.ctx.add(m, one);
        ctx.ctx.i_compare_less_or_equal_ui(m_plus_1, one)
    };
    ctx.ctx
        .branch_if_true(lbl_special, is_special, BasicBlockFrequency::Default);

    // A 64-bit divide takes several times as long as a 32-bit one on many x86-64
    // CPUs, even if its operands, neither of them negative, would fit the latter.
    if cfg!(target_arch = "x86_64") && ctx.high_cq && ty == OperandType::I64 {
        let lbl_wide = ctx.ctx.label();

        let n_or_m = ctx.ctx.bitwise_or(n, m);
        let shift = ctx.ctx.const_i32(32);
        let high_half = ctx.ctx.shift_right_ui(n_or_m, shift);
        ctx.ctx
            .branch_if_true(lbl_wide, high_half, BasicBlockFrequency::Default);

        let n_low = ctx.ctx.convert_i64_to_i32(n);
        let m_low = ctx.ctx.convert_i64_to_i32(m);
        let d = ctx.ctx.divide_ui(n_low, m_low);
        let d = ctx.ctx.zero_extend32(ty, d);
        store(ctx, d);
        ctx.ctx.branch(lbl_end);

        ctx.ctx.mark_label(lbl_wide, BasicBlockFrequency::Default);
    }

    let d = if unsigned {
        ctx.ctx.divide_ui(n, m)
    } else {
        ctx.ctx.divide(n, m)
    };
    store(ctx, d);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_special, BasicBlockFrequency::Cold);
    let d = if unsigned {
        zero
    } else {
        // `m` is its own mask: -n for -1, which wraps for `INT_MIN`, or 0 for 0.
        let negated = ctx.ctx.negate(n);
        ctx.ctx.bitwise_and(negated, m)
    };
    store(ctx, d);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}

// ---------------------------------------------------------------------------
// Bit manipulation
// ---------------------------------------------------------------------------

/// Reverse all 32 bits of an I32 value.
#[allow(clippy::unreadable_literal, clippy::cast_possible_wrap)]
pub fn emit_reverse_bits_32(ctx: &mut ArmEmitterContext, op: OperandId) -> OperandId {
    // Step 1: swap odd/even bits
    let mask_a = ctx.ctx.const_i32(0xAAAAAAAAu32 as i32);
    let mask_5 = ctx.ctx.const_i32(0x55555555u32 as i32);
    let one = ctx.ctx.const_i32(1);
    let hi = ctx.ctx.bitwise_and(op, mask_a);
    let hi = ctx.ctx.shift_right_ui(hi, one);
    let lo = ctx.ctx.bitwise_and(op, mask_5);
    let one2 = ctx.ctx.const_i32(1);
    let lo = ctx.ctx.shift_left(lo, one2);
    let v = ctx.ctx.bitwise_or(hi, lo);

    // Step 2: swap pairs
    let mask_c = ctx.ctx.const_i32(0xCCCCCCCCu32 as i32);
    let mask_3 = ctx.ctx.const_i32(0x33333333u32 as i32);
    let two = ctx.ctx.const_i32(2);
    let hi = ctx.ctx.bitwise_and(v, mask_c);
    let hi = ctx.ctx.shift_right_ui(hi, two);
    let lo = ctx.ctx.bitwise_and(v, mask_3);
    let two2 = ctx.ctx.const_i32(2);
    let lo = ctx.ctx.shift_left(lo, two2);
    let v = ctx.ctx.bitwise_or(hi, lo);

    // Step 3: swap nibbles
    let mask_f0 = ctx.ctx.const_i32(0xF0F0F0F0u32 as i32);
    let mask_0f = ctx.ctx.const_i32(0x0F0F0F0Fu32 as i32);
    let four = ctx.ctx.const_i32(4);
    let hi = ctx.ctx.bitwise_and(v, mask_f0);
    let hi = ctx.ctx.shift_right_ui(hi, four);
    let lo = ctx.ctx.bitwise_and(v, mask_0f);
    let four2 = ctx.ctx.const_i32(4);
    let lo = ctx.ctx.shift_left(lo, four2);
    let v = ctx.ctx.bitwise_or(hi, lo);

    // Step 4: swap bytes within halfwords
    let mask_ff00 = ctx.ctx.const_i32(0xFF00FF00u32 as i32);
    let mask_00ff = ctx.ctx.const_i32(0x00FF00FFu32 as i32);
    let eight = ctx.ctx.const_i32(8);
    let hi = ctx.ctx.bitwise_and(v, mask_ff00);
    let hi = ctx.ctx.shift_right_ui(hi, eight);
    let lo = ctx.ctx.bitwise_and(v, mask_00ff);
    let eight2 = ctx.ctx.const_i32(8);
    let lo = ctx.ctx.shift_left(lo, eight2);
    let v = ctx.ctx.bitwise_or(hi, lo);

    // Step 5: swap halfwords
    let sixteen = ctx.ctx.const_i32(16);
    let hi = ctx.ctx.shift_right_ui(v, sixteen);
    let sixteen2 = ctx.ctx.const_i32(16);
    let lo = ctx.ctx.shift_left(v, sixteen2);
    ctx.ctx.bitwise_or(hi, lo)
}

/// Byte-swap within 16-bit halves of an I64 value.
#[allow(clippy::cast_possible_wrap, clippy::unreadable_literal)]
pub fn emit_reverse_bytes_16_64(ctx: &mut ArmEmitterContext, op: OperandId) -> OperandId {
    let mask_hi = ctx.ctx.const_i64(0xFF00_FF00_FF00_FF00u64 as i64);
    let mask_lo = ctx.ctx.const_i64(0x00FF_00FF_00FF_00FFu64 as i64);
    let eight = ctx.ctx.const_i32(8);
    let hi = ctx.ctx.bitwise_and(op, mask_hi);
    let hi = ctx.ctx.shift_right_ui(hi, eight);
    let lo = ctx.ctx.bitwise_and(op, mask_lo);
    let eight2 = ctx.ctx.const_i32(8);
    let lo = ctx.ctx.shift_left(lo, eight2);
    ctx.ctx.bitwise_or(hi, lo)
}

/// Byte-swap within 16-bit halves of an I32 value.
pub fn emit_reverse_bytes_16_32(ctx: &mut ArmEmitterContext, op: OperandId) -> OperandId {
    let ext = ctx.ctx.zero_extend32(OperandType::I64, op);
    let rev = emit_reverse_bytes_16_64(ctx, ext);
    ctx.ctx.convert_i64_to_i32(rev)
}

// ---------------------------------------------------------------------------
// A32 ALU store helper
// ---------------------------------------------------------------------------

/// Store an A32 ALU result.
///
/// Mirrors C# `EmitGenericAluStoreA32`. A flag-setting write to PC (the
/// `SUBS PC, LR, #imm` exception-return idiom) is a BX-style write to PC;
/// [`set_int_a32`] already performs the BX-style write for PC targets, so every
/// store routes through it. Restoring SPSR on that path (an upstream TODO too)
/// is likewise not yet implemented here.
pub fn emit_generic_alu_store_a32(
    ctx: &mut ArmEmitterContext,
    rd: i32,
    set_flags: bool,
    value: OperandId,
) {
    if rd == crate::state::RegisterAlias::AARCH32_PC
        && !set_flags
        && ctx.curr_op.is_some_and(|op| op.is_thumb())
    {
        // ARMv7 Thumb ALUWritePC -> BranchWritePC: stay in Thumb mode,
        // clear bit 0 without touching TFlag.
        let is_return = super::inst_emit_flow_helper::is_a32_return(ctx);
        if !is_return {
            ctx.ctx.store_to_context();
        }
        let mask_thumb = ctx.ctx.const_i32(!1);
        let target = ctx.ctx.bitwise_and(value, mask_thumb);
        super::inst_emit_flow_helper::emit_virtual_jump(ctx, target, is_return);
        return;
    }
    set_int_a32(ctx, rd, value);
}

// ---------------------------------------------------------------------------
// ALU N operand (first source)
// ---------------------------------------------------------------------------

/// Get the N (first source) operand for an ALU instruction.
///
/// For A64: uses ZR for logical/shifted-register, SP otherwise.
/// For A32: reads from the banked register file.
///
/// # Panics
///
/// Panics if the current opcode is not an ALU type.
#[allow(clippy::cast_possible_wrap)]
pub fn get_alu_n(ctx: &mut ArmEmitterContext) -> OperandId {
    let op = ctx.curr_op.expect("no current opcode");
    match op {
        CurrOp::A64(a64) => {
            let (rn, use_zr) = match &a64 {
                crate::decoders::OpCode::Alu(v) => {
                    let is_logical = v.data_op == crate::decoders::DataOp::Logical;
                    (v.rn as i32, is_logical)
                }
                crate::decoders::OpCode::AluImm(v) => {
                    let is_logical = v.alu.data_op == crate::decoders::DataOp::Logical;
                    (v.alu.rn as i32, is_logical)
                }
                crate::decoders::OpCode::AluRs(v) => (v.alu.rn as i32, true),
                crate::decoders::OpCode::AluRx(v) => (v.alu.rn as i32, false),
                // Two-source data processing (LSLV/LSRV/ASRV/RORV, ...) has no
                // SP-using form: `Rn == 31` is the zero register.
                crate::decoders::OpCode::AluBinary(v) => (v.alu.rn as i32, true),
                // CCMP/CCMN mirror C# `GetAluN`'s `DataOp == Logical || IOpCodeAluRs`
                // rule: `OpCodeCcmp`/`OpCodeCcmpImm` carry `DataOp::Logical` (encoding
                // bits 24-25 == 2) and `OpCodeCcmpReg` is the `IOpCodeAluRs` analogue,
                // so all three read the zero register -- `Rn == 31` is XZR, not SP
                // (CCMP has no SP-using form). Previously these read SP, so
                // `CCMP X31, ...` compared the stack pointer instead of 0.
                crate::decoders::OpCode::Ccmp(v) => {
                    let is_logical = v.alu.data_op == crate::decoders::DataOp::Logical;
                    (v.alu.rn as i32, is_logical)
                }
                crate::decoders::OpCode::CcmpImm(v) => {
                    let is_logical = v.ccmp.alu.data_op == crate::decoders::DataOp::Logical;
                    (v.ccmp.alu.rn as i32, is_logical)
                }
                crate::decoders::OpCode::CcmpReg(v) => (v.ccmp.alu.rn as i32, true),
                _ => panic!("get_alu_n: not an ALU opcode"),
            };
            if use_zr {
                get_int_or_zr(ctx, rn)
            } else {
                get_int_or_sp(ctx, rn)
            }
        }
        CurrOp::A32(a32) => {
            let rn = a32.alu_rn().expect("get_alu_n: not an A32 ALU opcode");
            get_int_a32(ctx, rn as i32)
        }
        CurrOp::T16(t16) => {
            let rn = t16.alu_rn().expect("get_alu_n: not a T16 ALU opcode");
            get_int_a32(ctx, rn as i32)
        }
        CurrOp::T32(t32) => {
            let rn = t32.alu_rn().expect("get_alu_n: not a T32 ALU opcode");
            get_int_a32(ctx, rn as i32)
        }
        CurrOp::A32Simd(_) => {
            panic!("get_alu_n: unexpected A32Simd opcode")
        }
    }
}

// ---------------------------------------------------------------------------
// ALU M operand (second source)
// ---------------------------------------------------------------------------

/// Get the M (second source/immediate) operand for an ALU instruction.
///
/// Dispatches based on opcode variant to decode immediates, shifted
/// registers, or extended registers.
///
/// # Panics
///
/// Panics if the current opcode is not an ALU type.
pub fn get_alu_m(ctx: &mut ArmEmitterContext, set_carry: bool) -> OperandId {
    let op = ctx.curr_op.expect("no current opcode");
    match op {
        CurrOp::A32(a32) => get_alu_m_a32(ctx, &a32, set_carry),
        CurrOp::T16(t16) => get_alu_m_t16(ctx, &t16, set_carry),
        CurrOp::T32(t32) => get_alu_m_t32(ctx, &t32, set_carry),
        CurrOp::A64(a64) => get_alu_m_a64(ctx, &a64),
        CurrOp::A32Simd(_) => {
            panic!("get_alu_m: unexpected A32Simd opcode")
        }
    }
}

#[allow(clippy::cast_possible_wrap)]
fn get_alu_m_a32(
    ctx: &mut ArmEmitterContext,
    op: &crate::decoders::OpCode32,
    set_carry: bool,
) -> OperandId {
    match op {
        crate::decoders::OpCode32::AluImm(v) => {
            if should_set_flags(ctx) && v.is_rotated && set_carry {
                let c_val = ctx.ctx.const_i32((v.immediate >> 31) as i32);
                set_flag(ctx, PState::CFlag, c_val);
            }
            ctx.ctx.const_i32(v.immediate as i32)
        }
        crate::decoders::OpCode32::AluImm16(v) => ctx.ctx.const_i32(v.immediate as i32),
        crate::decoders::OpCode32::AluRsImm(v) => {
            get_m_shifted_by_immediate_raw(ctx, v.rm, v.shift_type, v.immediate, set_carry)
        }
        crate::decoders::OpCode32::AluRsReg(v) => {
            get_m_shifted_by_reg_raw(ctx, v.rm, v.rs, v.shift_type, set_carry)
        }
        crate::decoders::OpCode32::AluReg(v) => get_int_a32(ctx, v.rm as i32),
        crate::decoders::OpCode32::AluMla(v) => get_int_a32(ctx, v.rm as i32),
        crate::decoders::OpCode32::AluUx(v) => get_int_a32(ctx, v.alu.rm as i32),
        _ => panic!("get_alu_m_a32: not an A32 ALU opcode"),
    }
}

#[allow(clippy::cast_possible_wrap)]
fn get_alu_m_t16(
    ctx: &mut ArmEmitterContext,
    op: &crate::decoders::OpCodeT16,
    set_carry: bool,
) -> OperandId {
    use crate::decoders::OpCodeT16;
    match op {
        OpCodeT16::AddSubImm3(v) => {
            if should_set_flags(ctx) && v.is_rotated && set_carry {
                let c_val = ctx.ctx.const_i32((v.immediate >> 31) as i32);
                set_flag(ctx, PState::CFlag, c_val);
            }
            ctx.ctx.const_i32(v.immediate as i32)
        }
        OpCodeT16::AddSubSp(v) => ctx.ctx.const_i32(v.immediate as i32),
        OpCodeT16::AluImm8(v) => {
            if should_set_flags(ctx) && v.is_rotated && set_carry {
                let c_val = ctx.ctx.const_i32((v.immediate >> 31) as i32);
                set_flag(ctx, PState::CFlag, c_val);
            }
            ctx.ctx.const_i32(v.immediate as i32)
        }
        OpCodeT16::AluImmZero(v) => ctx.ctx.const_i32(v.immediate as i32),
        OpCodeT16::SpRel(v) => ctx.ctx.const_i32(v.immediate as i32),
        OpCodeT16::AddSubReg(v) => get_int_a32(ctx, v.rm as i32),
        OpCodeT16::AluRegHigh(v) => get_int_a32(ctx, v.rm as i32),
        OpCodeT16::AluRegLow(v) => get_int_a32(ctx, v.rm as i32),
        OpCodeT16::AluUx(v) => get_int_a32(ctx, v.rm as i32),
        OpCodeT16::ShiftImm(v) => {
            get_m_shifted_by_immediate_raw(ctx, v.rm, v.shift_type, v.immediate, set_carry)
        }
        OpCodeT16::ShiftReg(v) => {
            get_m_shifted_by_reg_raw(ctx, v.rm, v.rs, v.shift_type, set_carry)
        }
        _ => panic!("get_alu_m_t16: not a T16 ALU opcode"),
    }
}

#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn get_alu_m_t32(
    ctx: &mut ArmEmitterContext,
    op: &crate::decoders::OpCodeT32,
    set_carry: bool,
) -> OperandId {
    use crate::decoders::OpCodeT32;
    match op {
        OpCodeT32::AluImm(v) => {
            if should_set_flags(ctx) && v.is_rotated && set_carry {
                let c_val = ctx.ctx.const_i32(((v.immediate as u32) >> 31) as i32);
                set_flag(ctx, PState::CFlag, c_val);
            }
            ctx.ctx.const_i32(v.immediate)
        }
        OpCodeT32::AluImm12(v) => ctx.ctx.const_i32(v.immediate as i32),
        OpCodeT32::MovImm16(v) => ctx.ctx.const_i32(v.immediate as i32),
        OpCodeT32::AluRsImm(v) => {
            get_m_shifted_by_immediate_raw(ctx, v.rm, v.shift_type, v.immediate, set_carry)
        }
        OpCodeT32::ShiftReg(v) => {
            get_m_shifted_by_reg_raw(ctx, v.rm(), v.rs, v.shift_type, set_carry)
        }
        OpCodeT32::AluReg(v) => get_int_a32(ctx, v.rm as i32),
        OpCodeT32::AluMla(v) => get_int_a32(ctx, v.rm as i32),
        OpCodeT32::AluUx(v) => get_int_a32(ctx, v.alu_reg.rm as i32),
        _ => panic!("get_alu_m_t32: not a T32 ALU opcode"),
    }
}

#[allow(clippy::cast_possible_wrap)]
fn get_alu_m_a64(ctx: &mut ArmEmitterContext, op: &crate::decoders::OpCode) -> OperandId {
    match op {
        crate::decoders::OpCode::AluImm(v) => {
            if v.alu.base.register_size == crate::decoders::RegisterSize::Int32 {
                #[allow(clippy::cast_possible_truncation)]
                ctx.ctx.const_i32(v.immediate as i32)
            } else {
                ctx.ctx.const_i64(v.immediate)
            }
        }
        crate::decoders::OpCode::AluRs(v) => {
            let mut value = get_int_or_zr(ctx, v.rm as i32);
            if v.shift == 0 {
                return value;
            }
            let shift_amount = ctx.ctx.const_i32(v.shift as i32);
            match v.shift_type {
                ShiftType::Lsl => value = ctx.ctx.shift_left(value, shift_amount),
                ShiftType::Lsr => value = ctx.ctx.shift_right_ui(value, shift_amount),
                ShiftType::Asr => value = ctx.ctx.shift_right_si(value, shift_amount),
                ShiftType::Ror => value = ctx.ctx.rotate_right(value, shift_amount),
            }
            value
        }
        crate::decoders::OpCode::AluRx(v) => {
            let mut value = get_extended_m(ctx, v.rm as i32, v.int_type);
            if v.shift > 0 {
                let shift_amount = ctx.ctx.const_i32(v.shift as i32);
                value = ctx.ctx.shift_left(value, shift_amount);
            }
            value
        }
        crate::decoders::OpCode::CcmpImm(v) => {
            // The 5-bit `imm5` operand must match the comparison width: a 32-bit
            // `CCMP Wn, #imm` needs an I32 constant (an I64 one would mismatch the
            // I32 SUBS the flag computation emits). `imm5` is 0..=31, so the I32
            // conversion is lossless.
            if v.ccmp.alu.base.register_size == crate::decoders::RegisterSize::Int32 {
                ctx.ctx
                    .const_i32(i32::try_from(v.ccmp.rm_imm).expect("imm5 fits i32"))
            } else {
                ctx.ctx.const_i64(i64::from(v.ccmp.rm_imm))
            }
        }
        crate::decoders::OpCode::CcmpReg(v) => get_int_or_zr(ctx, v.rm() as i32),
        _ => panic!("get_alu_m: not an A64 ALU opcode"),
    }
}

// ---------------------------------------------------------------------------
// A32 shift-by-immediate helpers
// ---------------------------------------------------------------------------

/// Canonicalize shift amount: shift=0 means 32 for LSR/ASR, 1 for ROR.
#[must_use]
pub const fn decode_imm_shift(shift_type: ShiftType, shift: i32) -> i32 {
    if shift == 0 {
        match shift_type {
            ShiftType::Lsr | ShiftType::Asr => 32,
            ShiftType::Ror => 1,
            ShiftType::Lsl => 0,
        }
    } else {
        shift
    }
}

/// Shift register M by an immediate amount, optionally updating the carry flag.
#[allow(clippy::cast_possible_wrap)]
fn get_m_shifted_by_immediate_raw(
    ctx: &mut ArmEmitterContext,
    rm: u32,
    shift_type: ShiftType,
    immediate: u32,
    set_carry: bool,
) -> OperandId {
    let mut m = get_int_a32(ctx, rm as i32);
    let shift = decode_imm_shift(shift_type, immediate as i32);

    if shift != 0 {
        let do_carry = set_carry && should_set_flags(ctx);
        match shift_type {
            ShiftType::Lsl => m = get_lsl_c(ctx, m, do_carry, shift),
            ShiftType::Lsr => m = get_lsr_c(ctx, m, do_carry, shift),
            ShiftType::Asr => m = get_asr_c(ctx, m, do_carry, shift),
            ShiftType::Ror => {
                if immediate != 0 {
                    m = get_ror_c(ctx, m, do_carry, shift);
                } else {
                    m = get_rrx_c(ctx, m, do_carry);
                }
            }
        }
    }

    m
}

/// Shift register M by a register amount, optionally updating the carry flag.
#[allow(clippy::cast_possible_wrap)]
fn get_m_shifted_by_reg_raw(
    ctx: &mut ArmEmitterContext,
    rm: u32,
    rs: u32,
    shift_type: ShiftType,
    set_carry: bool,
) -> OperandId {
    let m = get_int_a32(ctx, rm as i32);
    let raw_s = get_int_a32(ctx, rs as i32);
    let s = ctx.ctx.zero_extend8(OperandType::I32, raw_s);
    let zero = ctx.ctx.const_i32(0);
    let shift_is_zero = ctx.ctx.i_compare_equal(s, zero);

    let zero_result = m;

    let do_carry = set_carry && should_set_flags(ctx);
    let shift_result = match shift_type {
        ShiftType::Lsl => emit_lsl_c(ctx, m, do_carry, s, shift_is_zero),
        ShiftType::Lsr => emit_lsr_c(ctx, m, do_carry, s, shift_is_zero),
        ShiftType::Asr => emit_asr_c(ctx, m, do_carry, s, shift_is_zero),
        ShiftType::Ror => emit_ror_c(ctx, m, do_carry, s, shift_is_zero),
    };

    ctx.ctx
        .conditional_select(shift_is_zero, zero_result, shift_result)
}

// ---------------------------------------------------------------------------
// Conditional helper
// ---------------------------------------------------------------------------

/// Emit a conditional block: runs `action()` only when `bool_value` matches
/// `expected`.
pub fn emit_if_helper(
    ctx: &mut ArmEmitterContext,
    bool_value: OperandId,
    expected: bool,
    action: impl FnOnce(&mut ArmEmitterContext),
) {
    let end_label = ctx.ctx.label();
    if expected {
        ctx.ctx
            .branch_if_false(end_label, bool_value, BasicBlockFrequency::Default);
    } else {
        ctx.ctx
            .branch_if_true(end_label, bool_value, BasicBlockFrequency::Default);
    }
    action(ctx);
    ctx.ctx.mark_label(end_label, BasicBlockFrequency::Default);
}

// ---------------------------------------------------------------------------
// Static (immediate) shift-with-carry helpers
// ---------------------------------------------------------------------------

/// LSL by immediate with optional carry update.
pub fn get_lsl_c(
    ctx: &mut ArmEmitterContext,
    m: OperandId,
    set_carry: bool,
    shift: i32,
) -> OperandId {
    #[allow(clippy::cast_sign_loss)]
    if (shift as u32) > 32 {
        return get_shift_by_more_than_32(ctx, set_carry);
    }

    if shift == 32 {
        if set_carry {
            set_carry_m_lsb(ctx, m);
        }
        return ctx.ctx.const_i32(0);
    }

    if set_carry {
        let sh = ctx.ctx.const_i32(32 - shift);
        let c_out = ctx.ctx.shift_right_ui(m, sh);
        let one = ctx.ctx.const_i32(1);
        let c_out = ctx.ctx.bitwise_and(c_out, one);
        set_flag(ctx, PState::CFlag, c_out);
    }
    let sh = ctx.ctx.const_i32(shift);
    ctx.ctx.shift_left(m, sh)
}

/// LSR by immediate with optional carry update.
pub fn get_lsr_c(
    ctx: &mut ArmEmitterContext,
    m: OperandId,
    set_carry: bool,
    shift: i32,
) -> OperandId {
    #[allow(clippy::cast_sign_loss)]
    if (shift as u32) > 32 {
        return get_shift_by_more_than_32(ctx, set_carry);
    }

    if shift == 32 {
        if set_carry {
            set_carry_m_msb(ctx, m);
        }
        return ctx.ctx.const_i32(0);
    }

    if set_carry {
        set_carry_m_shr_out(ctx, m, shift);
    }
    let sh = ctx.ctx.const_i32(shift);
    ctx.ctx.shift_right_ui(m, sh)
}

/// ASR by immediate with optional carry update.
pub fn get_asr_c(
    ctx: &mut ArmEmitterContext,
    m: OperandId,
    set_carry: bool,
    shift: i32,
) -> OperandId {
    #[allow(clippy::cast_sign_loss)]
    if (shift as u32) >= 32 {
        let sh = ctx.ctx.const_i32(31);
        let m = ctx.ctx.shift_right_si(m, sh);
        if set_carry {
            set_carry_m_lsb(ctx, m);
        }
        return m;
    }

    if set_carry {
        set_carry_m_shr_out(ctx, m, shift);
    }
    let sh = ctx.ctx.const_i32(shift);
    ctx.ctx.shift_right_si(m, sh)
}

/// ROR by immediate with optional carry update.
pub fn get_ror_c(
    ctx: &mut ArmEmitterContext,
    m: OperandId,
    set_carry: bool,
    shift: i32,
) -> OperandId {
    let shift = shift & 0x1F;
    let sh = ctx.ctx.const_i32(shift);
    let m = ctx.ctx.rotate_right(m, sh);
    if set_carry {
        set_carry_m_msb(ctx, m);
    }
    m
}

/// RRX (rotate right extend through carry) with optional carry update.
pub fn get_rrx_c(ctx: &mut ArmEmitterContext, m: OperandId, set_carry: bool) -> OperandId {
    let c_flag = get_flag(ctx, PState::CFlag);
    let c_in = ctx.ctx.copy(c_flag);

    if set_carry {
        set_carry_m_lsb(ctx, m);
    }

    let one = ctx.ctx.const_i32(1);
    let m = ctx.ctx.shift_right_ui(m, one);
    let thirty_one = ctx.ctx.const_i32(31);
    let c_shifted = ctx.ctx.shift_left(c_in, thirty_one);
    ctx.ctx.bitwise_or(m, c_shifted)
}

fn get_shift_by_more_than_32(ctx: &mut ArmEmitterContext, set_carry: bool) -> OperandId {
    if set_carry {
        let zero = ctx.ctx.const_i32(0);
        set_flag(ctx, PState::CFlag, zero);
    }
    ctx.ctx.const_i32(0)
}

// ---------------------------------------------------------------------------
// Dynamic (register) shift-with-carry helpers
// ---------------------------------------------------------------------------

/// Dynamic LSL with optional carry (used for register-shifted operands).
fn emit_lsl_c(
    ctx: &mut ArmEmitterContext,
    m: OperandId,
    set_carry: bool,
    shift: OperandId,
    shift_is_zero: OperandId,
) -> OperandId {
    let thirty_two = ctx.ctx.const_i32(32);
    let shift_large = ctx.ctx.i_compare_greater_or_equal(shift, thirty_two);
    let result = ctx.ctx.shift_left(m, shift);

    if set_carry {
        emit_if_helper(ctx, shift_is_zero, false, |ctx| {
            let c32 = ctx.ctx.const_i32(32);
            let sub = ctx.ctx.subtract(c32, shift);
            let c_out = ctx.ctx.shift_right_ui(m, sub);
            let one = ctx.ctx.const_i32(1);
            let c_out = ctx.ctx.bitwise_and(c_out, one);
            let c32b = ctx.ctx.const_i32(32);
            let gt32 = ctx.ctx.i_compare_greater(shift, c32b);
            let zero = ctx.ctx.const_i32(0);
            let c_out = ctx.ctx.conditional_select(gt32, zero, c_out);
            set_flag(ctx, PState::CFlag, c_out);
        });
    }

    let zero = ctx.ctx.const_i32(0);
    ctx.ctx.conditional_select(shift_large, zero, result)
}

/// Dynamic LSR with optional carry.
fn emit_lsr_c(
    ctx: &mut ArmEmitterContext,
    m: OperandId,
    set_carry: bool,
    shift: OperandId,
    shift_is_zero: OperandId,
) -> OperandId {
    let thirty_two = ctx.ctx.const_i32(32);
    let shift_large = ctx.ctx.i_compare_greater_or_equal(shift, thirty_two);
    let result = ctx.ctx.shift_right_ui(m, shift);

    if set_carry {
        emit_if_helper(ctx, shift_is_zero, false, |ctx| {
            let one = ctx.ctx.const_i32(1);
            let sub = ctx.ctx.subtract(shift, one);
            let c_out = ctx.ctx.shift_right_ui(m, sub);
            let one2 = ctx.ctx.const_i32(1);
            let c_out = ctx.ctx.bitwise_and(c_out, one2);
            let c32 = ctx.ctx.const_i32(32);
            let gt32 = ctx.ctx.i_compare_greater(shift, c32);
            let zero = ctx.ctx.const_i32(0);
            let c_out = ctx.ctx.conditional_select(gt32, zero, c_out);
            set_flag(ctx, PState::CFlag, c_out);
        });
    }

    let zero = ctx.ctx.const_i32(0);
    ctx.ctx.conditional_select(shift_large, zero, result)
}

/// Dynamic ASR with optional carry.
fn emit_asr_c(
    ctx: &mut ArmEmitterContext,
    m: OperandId,
    set_carry: bool,
    shift: OperandId,
    shift_is_zero: OperandId,
) -> OperandId {
    let thirty_two = ctx.ctx.const_i32(32);
    let less_32 = ctx.ctx.i_compare_less(shift, thirty_two);

    let sh31 = ctx.ctx.const_i32(31);
    let ge32_result = ctx.ctx.shift_right_si(m, sh31);

    if set_carry {
        let not_less32_or_zero = ctx.ctx.bitwise_or(less_32, shift_is_zero);
        emit_if_helper(ctx, not_less32_or_zero, false, |ctx| {
            set_carry_m_lsb(ctx, ge32_result);
        });
    }

    let l32_result = ctx.ctx.shift_right_si(m, shift);

    if set_carry {
        let not_siz = ctx.ctx.bitwise_not(shift_is_zero);
        let less32_and_not_zero = ctx.ctx.bitwise_and(less_32, not_siz);
        emit_if_helper(ctx, less32_and_not_zero, true, |ctx| {
            let one = ctx.ctx.const_i32(1);
            let sub = ctx.ctx.subtract(shift, one);
            let c_out = ctx.ctx.shift_right_ui(m, sub);
            let one2 = ctx.ctx.const_i32(1);
            let c_out = ctx.ctx.bitwise_and(c_out, one2);
            set_flag(ctx, PState::CFlag, c_out);
        });
    }

    ctx.ctx.conditional_select(less_32, l32_result, ge32_result)
}

/// Dynamic ROR with optional carry.
fn emit_ror_c(
    ctx: &mut ArmEmitterContext,
    m: OperandId,
    set_carry: bool,
    shift: OperandId,
    shift_is_zero: OperandId,
) -> OperandId {
    let mask = ctx.ctx.const_i32(0x1F);
    let masked = ctx.ctx.bitwise_and(shift, mask);
    let m = ctx.ctx.rotate_right(m, masked);

    if set_carry {
        emit_if_helper(ctx, shift_is_zero, false, |ctx| {
            set_carry_m_msb(ctx, m);
        });
    }

    m
}

// ---------------------------------------------------------------------------
// Carry flag helpers
// ---------------------------------------------------------------------------

fn set_carry_m_lsb(ctx: &mut ArmEmitterContext, m: OperandId) {
    let one = ctx.ctx.const_i32(1);
    let lsb = ctx.ctx.bitwise_and(m, one);
    set_flag(ctx, PState::CFlag, lsb);
}

fn set_carry_m_msb(ctx: &mut ArmEmitterContext, m: OperandId) {
    let sh = ctx.ctx.const_i32(31);
    let msb = ctx.ctx.shift_right_ui(m, sh);
    set_flag(ctx, PState::CFlag, msb);
}

fn set_carry_m_shr_out(ctx: &mut ArmEmitterContext, m: OperandId, shift: i32) {
    let sh = ctx.ctx.const_i32(shift - 1);
    let c_out = ctx.ctx.shift_right_ui(m, sh);
    let one = ctx.ctx.const_i32(1);
    let c_out = ctx.ctx.bitwise_and(c_out, one);
    set_flag(ctx, PState::CFlag, c_out);
}

// ---------------------------------------------------------------------------
// Helper: typed constant
// ---------------------------------------------------------------------------

/// Create a constant of the given type.
fn typed_const(ctx: &mut ArmEmitterContext, ty: OperandType, value: i64) -> OperandId {
    match ty {
        OperandType::I32 =>
        {
            #[allow(clippy::cast_possible_truncation)]
            ctx.ctx.const_i32(value as i32)
        }
        OperandType::I64 | OperandType::V128 | OperandType::FP32 | OperandType::FP64 => {
            ctx.ctx.const_i64(value)
        }
        OperandType::None => ctx.ctx.const_i64(value),
    }
}
