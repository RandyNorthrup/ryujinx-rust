// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD logical instruction emitters (A64).
//!
//! Mirrors the C# `InstEmitSimdLogical` class.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::decimal_bitwise_operands,
    clippy::identity_op,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::zero_prefixed_literal
)]

use crate::decoders::{OpCode, RegisterSize};
use crate::intermediate_repr::{Intrinsic, OperandId};
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::get_vec;
use super::inst_emit_simd_helper::{
    emit_vector_extract_zx, emit_vector_insert, x86_get_all_elements_i64, x86_get_scalar_i64,
};

// =========================================================================
// AND (vector)
// =========================================================================

/// Emits the `AND` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_and_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[n, m]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// BIC (vector, register)
// =========================================================================

/// Emits the `BIC` (vector, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_bic_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    // PANDN(m, n) = n AND NOT(m) = BIC
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[m, n]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// BIC (vector, immediate)
// =========================================================================

/// Emits the `BIC` (vector, immediate) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdImm` opcode.
pub fn emit_bic_vi(ctx: &mut ArmEmitterContext) {
    let (rd, size, immediate, is_simd64) = read_simd_imm_op(ctx);
    let e_size = 8 << size;

    let d = get_vec(ctx, rd as i32);
    let imm = match e_size {
        16 => {
            let val = !(immediate as u16);
            let wide = i64::from(val).wrapping_mul(0x0001_0001_0001_0001);
            x86_get_all_elements_i64(ctx, wide)
        }
        32 => {
            let val = !(immediate as i32);
            let w = i64::from(val) & 0xFFFF_FFFF;
            let wide = w | (w << 32);
            x86_get_all_elements_i64(ctx, wide)
        }
        _ => panic!("invalid element size {e_size}"),
    };
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[d, imm]);
    if is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d2 = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d2, res);
}

// =========================================================================
// BIF / BIT (vector)
// =========================================================================

/// Emits the `BIF` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_bif_v(ctx: &mut ArmEmitterContext) {
    emit_bif_bit(ctx, true);
}

/// Emits the `BIT` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_bit_v(ctx: &mut ArmEmitterContext) {
    emit_bif_bit(ctx, false);
}

fn emit_bif_bit(ctx: &mut ArmEmitterContext, not_rm: bool) {
    let op = read_simd_reg_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    // res = (n XOR d), then AND/ANDN with m, then XOR with d
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, d]);
    if not_rm {
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[m, res]);
    } else {
        res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[m, res]);
    }
    res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[d, res]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d2 = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d2, res);
}

// =========================================================================
// BSL (vector)
// =========================================================================

/// Emits the `BSL` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_bsl_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let d = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);

    // BSL: Rd = (Rn AND Rd) OR (Rm AND NOT(Rd))
    // = ((Rn XOR Rm) AND Rd) XOR Rm
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, m]);
    res = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[res, d]);
    res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[res, m]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d2 = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d2, res);
}

// =========================================================================
// EOR (vector)
// =========================================================================

/// Emits the `EOR` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_eor_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, m]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// NOT (vector)
// =========================================================================

/// Emits the `NOT` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_not_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let mask = x86_get_all_elements_i64(ctx, -1_i64);
    // PANDN(n, mask) = mask AND NOT(n) = NOT(n)
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[n, mask]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// ORN (vector)
// =========================================================================

/// Emits the `ORN` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_orn_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let mask = x86_get_all_elements_i64(ctx, -1_i64);
    // NOT(m) = PANDN(m, all-ones); then OR with n
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[m, mask]);
    res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[res, n]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// ORR (vector, register)
// =========================================================================

/// Emits the `ORR` (vector, register) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_orr_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_reg_op(ctx);

    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[n, m]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// ORR (vector, immediate)
// =========================================================================

/// Emits the `ORR` (vector, immediate) instruction.
///
/// # Panics
///
/// Panics if there is no current `SimdImm` opcode.
pub fn emit_orr_vi(ctx: &mut ArmEmitterContext) {
    let (rd, size, immediate, is_simd64) = read_simd_imm_op(ctx);
    let e_size = 8 << size;

    let d = get_vec(ctx, rd as i32);
    let imm = match e_size {
        16 => {
            let val = immediate as u16;
            let wide = i64::from(val).wrapping_mul(0x0001_0001_0001_0001);
            x86_get_all_elements_i64(ctx, wide)
        }
        32 => {
            let val = immediate as i32;
            let w = i64::from(val) & 0xFFFF_FFFF;
            let wide = w | (w << 32);
            x86_get_all_elements_i64(ctx, wide)
        }
        _ => panic!("invalid element size {e_size}"),
    };
    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[d, imm]);
    if is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d2 = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d2, res);
}

// =========================================================================
// RBIT (vector)
// =========================================================================

/// Emits the `RBIT` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_rbit_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);

    let elems = if op.is_simd128 { 16_u32 } else { 8_u32 };

    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract_zx(ctx, op.rn, index, 0);
        let de = emit_reverse_bits_8(ctx, ne);
        res = emit_vector_insert(ctx, res, de, index, 0);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

fn emit_reverse_bits_8(ctx: &mut ArmEmitterContext, op: OperandId) -> OperandId {
    let c_aa = ctx.ctx.const_i64(0xAA);
    let c_55 = ctx.ctx.const_i64(0x55);
    let c_cc = ctx.ctx.const_i64(0xCC);
    let c_33 = ctx.ctx.const_i64(0x33);
    let c_0f = ctx.ctx.const_i64(0x0F);
    let c1 = ctx.ctx.const_i64(1);
    let c2 = ctx.ctx.const_i64(2);
    let c4 = ctx.ctx.const_i64(4);

    // swap adjacent bits
    let t1 = ctx.ctx.bitwise_and(op, c_aa);
    let t1 = ctx.ctx.shift_right_ui(t1, c1);
    let t2 = ctx.ctx.bitwise_and(op, c_55);
    let t2 = ctx.ctx.shift_left(t2, c1);
    let val = ctx.ctx.bitwise_or(t1, t2);

    // swap adjacent pairs
    let t1 = ctx.ctx.bitwise_and(val, c_cc);
    let t1 = ctx.ctx.shift_right_ui(t1, c2);
    let t2 = ctx.ctx.bitwise_and(val, c_33);
    let t2 = ctx.ctx.shift_left(t2, c2);
    let val = ctx.ctx.bitwise_or(t1, t2);

    // swap nibbles
    let t1 = ctx.ctx.shift_right_ui(val, c4);
    let t2 = ctx.ctx.bitwise_and(val, c_0f);
    let t2 = ctx.ctx.shift_left(t2, c4);
    ctx.ctx.bitwise_or(t1, t2)
}

// =========================================================================
// REV16 / REV32 / REV64 (vector)
// =========================================================================

/// Emits the `REV16` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_rev16_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);

    let n = get_vec(ctx, op.rn as i32);

    let mask_e0: i64 =
        06 << 56 | 07 << 48 | 04 << 40 | 05 << 32 | 02 << 24 | 03 << 16 | 00 << 8 | 01;
    let mask_e1: i64 =
        14 << 56 | 15 << 48 | 12 << 40 | 13 << 32 | 10 << 24 | 11 << 16 | 08 << 8 | 09;

    let mask = x86_get_scalar_i64(ctx, mask_e0);
    let c_mask_e1 = ctx.ctx.const_i64(mask_e1);
    let mask = emit_vector_insert(ctx, mask, c_mask_e1, 1, 3);

    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[n, mask]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emits the `REV32` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_rev32_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);

    let (mask_e0, mask_e1) = if op.size == 0 {
        (
            04 << 56 | 05 << 48 | 06 << 40 | 07 << 32 | 00 << 24 | 01 << 16 | 02 << 8 | 03,
            12 << 56 | 13 << 48 | 14 << 40 | 15 << 32 | 08 << 24 | 09 << 16 | 10 << 8 | 11,
        )
    } else {
        // size == 1
        (
            05 << 56 | 04 << 48 | 07 << 40 | 06 << 32 | 01 << 24 | 00 << 16 | 03 << 8 | 02,
            13 << 56 | 12 << 48 | 15 << 40 | 14 << 32 | 09 << 24 | 08 << 16 | 11 << 8 | 10,
        )
    };

    let mask = x86_get_scalar_i64(ctx, mask_e0);
    let c_mask_e1 = ctx.ctx.const_i64(mask_e1);
    let mask = emit_vector_insert(ctx, mask, c_mask_e1, 1, 3);

    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[n, mask]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emits the `REV64` (vector) instruction.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_rev64_v(ctx: &mut ArmEmitterContext) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);

    let (mask_e0, mask_e1): (i64, i64) = if op.size == 0 {
        (
            00 << 56 | 01 << 48 | 02 << 40 | 03 << 32 | 04 << 24 | 05 << 16 | 06 << 8 | 07,
            08 << 56 | 09 << 48 | 10 << 40 | 11 << 32 | 12 << 24 | 13 << 16 | 14 << 8 | 15,
        )
    } else if op.size == 1 {
        (
            01 << 56 | 00 << 48 | 03 << 40 | 02 << 32 | 05 << 24 | 04 << 16 | 07 << 8 | 06,
            09 << 56 | 08 << 48 | 11 << 40 | 10 << 32 | 13 << 24 | 12 << 16 | 15 << 8 | 14,
        )
    } else {
        // size == 2
        (
            03 << 56 | 02 << 48 | 01 << 40 | 00 << 32 | 07 << 24 | 06 << 16 | 05 << 8 | 04,
            11 << 56 | 10 << 48 | 09 << 40 | 08 << 32 | 15 << 24 | 14 << 16 | 13 << 8 | 12,
        )
    };

    let mask = x86_get_scalar_i64(ctx, mask_e0);
    let c_mask_e1 = ctx.ctx.const_i64(mask_e1);
    let mask = emit_vector_insert(ctx, mask, c_mask_e1, 1, 3);

    let mut res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSHUFB, &[n, mask]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Private opcode-reading helpers
// =========================================================================

struct SimdOp {
    rn: u32,
    rd: u32,
    size: u32,
    is_simd64: bool,
    is_simd128: bool,
}

struct SimdRegOp {
    rd: u32,
    rn: u32,
    rm: u32,
    is_simd64: bool,
}

fn read_simd_op(ctx: &ArmEmitterContext) -> SimdOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    SimdOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        size: op.simd_size(),
        is_simd64: op.register_size() == RegisterSize::Simd64,
        is_simd128: op.register_size() == RegisterSize::Simd128,
    }
}

fn read_simd_reg_op(ctx: &ArmEmitterContext) -> SimdRegOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    SimdRegOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        rm: op.simd_rm(),
        is_simd64: op.register_size() == RegisterSize::Simd64,
    }
}

fn read_simd_imm_op(ctx: &ArmEmitterContext) -> (u32, u32, i64, bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    let immediate = match op {
        OpCode::SimdImm(v) => v.immediate,
        _ => panic!("read_simd_imm_op: expected SimdImm"),
    };
    (
        op.simd_rd(),
        op.simd_size(),
        immediate,
        op.register_size() == RegisterSize::Simd64,
    )
}
