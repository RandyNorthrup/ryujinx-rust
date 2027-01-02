// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD/FP instruction emitter helpers.
//!
//! Provides reusable patterns for scalar and vector operations including:
//! - Element extract/insert with sign/zero extension
//! - Callback-based scalar/vector unary/binary/ternary operations
//! - Intrinsic-based scalar/vector operations (X86 SSE/AVX)
//! - Vector widen, pairwise, and across-vector patterns
//! - Masks and intrinsic lookup tables
//!
//! Mirrors the C# `InstEmitSimdHelper` class.

// Many items here are infrastructure for SIMD emitter files not yet ported.
#![allow(dead_code)]
// Pervasive i32<->u32 casts for register indices and element sizes.
#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::eq_op,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::manual_is_variant_and,
    clippy::match_single_binding,
    clippy::needless_pass_by_value,
    clippy::redundant_else,
    clippy::redundant_pub_crate,
    clippy::similar_names,
    clippy::single_match_else,
    clippy::too_many_lines,
    clippy::unnecessary_wraps,
    clippy::unnested_or_patterns,
    clippy::missing_const_for_fn,
    clippy::branches_sharing_code
)]

use crate::decoders::{OpCode, RegisterSize};
use crate::intermediate_repr::{
    BasicBlockFrequency, Comparison, Intrinsic, OperandId, OperandType,
};
use crate::state::FpState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_fp_flag, get_vec, set_fp_flag};
use super::math_helper::{
    math_abs, math_abs_f, math_ceiling, math_ceiling_f, math_floor, math_floor_f, math_round,
    math_round_f, math_truncate, math_truncate_f,
};

// =========================================================================
// Masks
// =========================================================================

/// Even-element shuffle masks for byte (B), half (H), word (S) sizes.
pub static EVEN_MASKS: [i64; 3] = [
    14 << 56 | 12 << 48 | 10 << 40 | 8 << 32 | 6 << 24 | 4 << 16 | 2 << 8, // B
    13 << 56 | 12 << 48 | 9 << 40 | 8 << 32 | 5 << 24 | 4 << 16 | 1 << 8,  // H
    11 << 56 | 10 << 48 | 9 << 40 | 8 << 32 | 3 << 24 | 2 << 16 | 1 << 8,  // S
];

/// Odd-element shuffle masks for byte (B), half (H), word (S) sizes.
pub static ODD_MASKS: [i64; 3] = [
    15 << 56 | 13 << 48 | 11 << 40 | 9 << 32 | 7 << 24 | 5 << 16 | 3 << 8 | 1, // B
    15 << 56 | 14 << 48 | 11 << 40 | 10 << 32 | 7 << 24 | 6 << 16 | 3 << 8 | 2, // H
    15 << 56 | 14 << 48 | 13 << 40 | 12 << 32 | 7 << 24 | 6 << 16 | 5 << 8 | 4, // S
];

/// Zero-lane shuffle mask (128 in each byte lane).
pub const ZERO_MASK: i64 =
    128 << 56 | 128 << 48 | 128 << 40 | 128 << 32 | 128 << 24 | 128 << 16 | 128 << 8 | 128;

/// Compute the GF(2^8) affine transformation matrix for a left shift.
#[must_use]
pub const fn x86_get_gf2p8_logical_shift_left(shift: i32) -> u64 {
    let identity: u64 = (0b0000_0001_u64 << 56)
        | (0b0000_0010_u64 << 48)
        | (0b0000_0100_u64 << 40)
        | (0b0000_1000_u64 << 32)
        | (0b0001_0000_u64 << 24)
        | (0b0010_0000_u64 << 16)
        | (0b0100_0000_u64 << 8)
        | 0b1000_0000_u64;

    if shift >= 0 {
        identity >> (shift as u32 * 8)
    } else {
        identity << ((-shift) as u32 * 8)
    }
}

// =========================================================================
// X86 SSE Intrinsic Tables
// =========================================================================

/// Packed add (byte, word, dword, qword).
pub static X86_PADD_INSTRUCTION: [Intrinsic; 4] = [
    Intrinsic::X86_PADDB,
    Intrinsic::X86_PADDW,
    Intrinsic::X86_PADDD,
    Intrinsic::X86_PADDQ,
];

/// Packed compare-equal (byte, word, dword, qword).
pub static X86_PCMPEQ_INSTRUCTION: [Intrinsic; 4] = [
    Intrinsic::X86_PCMPEQB,
    Intrinsic::X86_PCMPEQW,
    Intrinsic::X86_PCMPEQD,
    Intrinsic::X86_PCMPEQQ,
];

/// Packed compare-greater-than signed (byte, word, dword, qword).
pub static X86_PCMPGT_INSTRUCTION: [Intrinsic; 4] = [
    Intrinsic::X86_PCMPGTB,
    Intrinsic::X86_PCMPGTW,
    Intrinsic::X86_PCMPGTD,
    Intrinsic::X86_PCMPGTQ,
];

/// Packed signed maximum (byte, word, dword).
pub static X86_PMAXS_INSTRUCTION: [Intrinsic; 3] = [
    Intrinsic::X86_PMAXSB,
    Intrinsic::X86_PMAXSW,
    Intrinsic::X86_PMAXSD,
];

/// Packed unsigned maximum (byte, word, dword).
pub static X86_PMAXU_INSTRUCTION: [Intrinsic; 3] = [
    Intrinsic::X86_PMAXUB,
    Intrinsic::X86_PMAXUW,
    Intrinsic::X86_PMAXUD,
];

/// Packed signed minimum (byte, word, dword).
pub static X86_PMINS_INSTRUCTION: [Intrinsic; 3] = [
    Intrinsic::X86_PMINSB,
    Intrinsic::X86_PMINSW,
    Intrinsic::X86_PMINSD,
];

/// Packed unsigned minimum (byte, word, dword).
pub static X86_PMINU_INSTRUCTION: [Intrinsic; 3] = [
    Intrinsic::X86_PMINUB,
    Intrinsic::X86_PMINUW,
    Intrinsic::X86_PMINUD,
];

/// Packed sign-extend move (byte->word, word->dword, dword->qword).
pub static X86_PMOVSXINSTRUCTION: [Intrinsic; 3] = [
    Intrinsic::X86_PMOVSXBW,
    Intrinsic::X86_PMOVSXWD,
    Intrinsic::X86_PMOVSXDQ,
];

/// Packed zero-extend move (byte->word, word->dword, dword->qword).
pub static X86_PMOVZX_INSTRUCTION: [Intrinsic; 3] = [
    Intrinsic::X86_PMOVZXBW,
    Intrinsic::X86_PMOVZXWD,
    Intrinsic::X86_PMOVZXDQ,
];

/// Packed shift-left logical (dqword, word, dword, qword).
pub static X86_PSLL_INSTRUCTION: [Intrinsic; 4] = [
    Intrinsic::X86_PSLLDQ,
    Intrinsic::X86_PSLLW,
    Intrinsic::X86_PSLLD,
    Intrinsic::X86_PSLLQ,
];

/// Packed shift-right arithmetic (dqword, word, dword).
pub static X86_PSRA_INSTRUCTION: [Intrinsic; 3] = [
    Intrinsic::X86_PSRLDQ,
    Intrinsic::X86_PSRAW,
    Intrinsic::X86_PSRAD,
];

/// Packed shift-right logical (dqword, word, dword, qword).
pub static X86_PSRL_INSTRUCTION: [Intrinsic; 4] = [
    Intrinsic::X86_PSRLDQ,
    Intrinsic::X86_PSRLW,
    Intrinsic::X86_PSRLD,
    Intrinsic::X86_PSRLQ,
];

/// Packed subtract (byte, word, dword, qword).
pub static X86_PSUB_INSTRUCTION: [Intrinsic; 4] = [
    Intrinsic::X86_PSUBB,
    Intrinsic::X86_PSUBW,
    Intrinsic::X86_PSUBD,
    Intrinsic::X86_PSUBQ,
];

/// Packed unpack-high (byte, word, dword, qword).
pub static X86_PUNPCKH_INSTRUCTION: [Intrinsic; 4] = [
    Intrinsic::X86_PUNPCKHBW,
    Intrinsic::X86_PUNPCKHWD,
    Intrinsic::X86_PUNPCKHDQ,
    Intrinsic::X86_PUNPCKHQDQ,
];

/// Packed unpack-low (byte, word, dword, qword).
pub static X86_PUNPCKL_INSTRUCTION: [Intrinsic; 4] = [
    Intrinsic::X86_PUNPCKLBW,
    Intrinsic::X86_PUNPCKLWD,
    Intrinsic::X86_PUNPCKLDQ,
    Intrinsic::X86_PUNPCKLQDQ,
];

// =========================================================================
// Shift immediate helpers
// =========================================================================

/// Get the left-shift amount from a shift-immediate opcode.
///
/// `immh:immb` encodes `esize + shift_amount`. The element size in bits is `esize = 8 << size`.
///
/// # Panics
///
/// Panics if the current opcode is not a `SimdShImm` variant.
#[must_use]
pub fn get_imm_shl(op: &OpCode) -> u32 {
    let (imm, size) = read_sh_imm(op);
    #[allow(clippy::cast_possible_wrap)]
    {
        (imm as i32 - (8_i32 << size)) as u32
    }
}

/// Get the right-shift amount from a shift-immediate opcode.
///
/// # Panics
///
/// Panics if the current opcode is not a `SimdShImm` variant.
#[must_use]
pub fn get_imm_shr(op: &OpCode) -> u32 {
    let (imm, size) = read_sh_imm(op);
    // `immh:immb` encodes `2 * esize - shift` for right shifts, so the shift is
    // `2 * esize - imm = (8 << (size + 1)) - imm`. Mirrors C# `GetImmShr`; the
    // old `(8 << size) - imm` was off by the factor-of-two (one element width).
    (8 << (size + 1)) - imm
}

fn read_sh_imm(op: &OpCode) -> (u32, u32) {
    match op {
        OpCode::SimdShImm(v) => (v.imm, v.simd.size),
        _ => panic!("read_sh_imm: expected SimdShImm opcode"),
    }
}

// =========================================================================
// X86 Scalar/Vector Helpers
// =========================================================================

/// Create a scalar V128 from an `f32` value (bits in low 32, rest zero).
pub fn x86_get_scalar_f32(ctx: &mut ArmEmitterContext, value: f32) -> OperandId {
    let c = ctx.ctx.const_i32(value.to_bits() as i32);
    ctx.ctx.vector_create_scalar(c)
}

/// Create a scalar V128 from an `f64` value (bits in low 64, rest zero).
pub fn x86_get_scalar_f64(ctx: &mut ArmEmitterContext, value: f64) -> OperandId {
    let c = ctx.ctx.const_i64(value.to_bits() as i64);
    ctx.ctx.vector_create_scalar(c)
}

/// Create a scalar V128 from an `i32` value.
pub fn x86_get_scalar_i32(ctx: &mut ArmEmitterContext, value: i32) -> OperandId {
    let c = ctx.ctx.const_i32(value);
    ctx.ctx.vector_create_scalar(c)
}

/// Create a scalar V128 from an `i64` value.
pub fn x86_get_scalar_i64(ctx: &mut ArmEmitterContext, value: i64) -> OperandId {
    let c = ctx.ctx.const_i64(value);
    ctx.ctx.vector_create_scalar(c)
}

/// Broadcast an `f32` to all 4 (or 2) S lanes.
pub fn x86_get_all_elements_f32(ctx: &mut ArmEmitterContext, value: f32) -> OperandId {
    let scalar = x86_get_scalar_f32(ctx, value);
    let zero = ctx.ctx.const_i32(0);
    ctx.ctx
        .add_intrinsic(Intrinsic::X86_SHUFPS, &[scalar, scalar, zero])
}

/// Broadcast an `f64` to both D lanes.
pub fn x86_get_all_elements_f64(ctx: &mut ArmEmitterContext, value: f64) -> OperandId {
    let scalar = x86_get_scalar_f64(ctx, value);
    ctx.ctx
        .add_intrinsic(Intrinsic::X86_MOVLHPS, &[scalar, scalar])
}

/// Broadcast an `i16` to all 8 H lanes.
pub fn x86_get_all_elements_i16(ctx: &mut ArmEmitterContext, value: i16) -> OperandId {
    let imm = i64::from(value as u16).wrapping_mul(0x0001_0001_0001_0001);
    x86_get_elements(ctx, imm, imm)
}

/// Broadcast an `i32` to all 4 S lanes.
pub fn x86_get_all_elements_i32(ctx: &mut ArmEmitterContext, value: i32) -> OperandId {
    let imm = i64::from(value) & 0xFFFF_FFFF;
    let imm = imm | (imm << 32);
    x86_get_elements(ctx, imm, imm)
}

/// Broadcast an `i64` to both D lanes.
pub fn x86_get_all_elements_i64(ctx: &mut ArmEmitterContext, value: i64) -> OperandId {
    x86_get_elements(ctx, value, value)
}

/// Create a V128 from two i64 elements (e1 is high, e0 is low).
pub fn x86_get_elements(ctx: &mut ArmEmitterContext, e1: i64, e0: i64) -> OperandId {
    let lo = x86_get_scalar_i64(ctx, e0);
    let hi = x86_get_scalar_i64(ctx, e1);
    ctx.ctx.add_intrinsic(Intrinsic::X86_MOVLHPS, &[lo, hi])
}

/// Map FP rounding mode to x86 SSE4.1 round control bits.
///
/// # Panics
///
/// Panics if `round_mode` is out of range.
#[must_use]
pub const fn x86_get_round_control(round_mode: u32) -> i32 {
    match round_mode {
        0 => 0x8, // FPRoundingMode::ToNearest
        1 => 0xA, // FPRoundingMode::TowardsPlusInf
        2 => 0x9, // FPRoundingMode::TowardsMinusInf
        3 => 0xB, // FPRoundingMode::TowardsZero
        _ => panic!("x86_get_round_control: invalid rounding mode"),
    }
}

// =========================================================================
// Count set bits (popcnt helper for SIMD CNT instruction)
// =========================================================================

/// Emit a popcount of an 8-bit value using arithmetic (for SIMD CNT).
///
/// The mask constants take `op`'s integer type (C# `Const(op.Type, ...)`): the
/// A64 caller extracts the element zero-extended to `I64` while the A32 caller
/// keeps it `I32`, and a `band` requires both operands to share a type -- mixing
/// an `I64` value with an `I32` mask makes Cranelift's verifier reject the block.
/// The shift amounts stay `I32` (shift count width is independent of the value).
pub fn emit_count_set_bits_8(ctx: &mut ArmEmitterContext, op: OperandId) -> OperandId {
    let op_ty = ctx.ctx.operand(op).ty;
    let c55 = ctx.ctx.const_typed(op_ty, 0x55);
    let c33 = ctx.ctx.const_typed(op_ty, 0x33);
    let c0f = ctx.ctx.const_typed(op_ty, 0x0F);
    let one = ctx.ctx.const_i32(1);
    let two = ctx.ctx.const_i32(2);
    let four = ctx.ctx.const_i32(4);

    // op - ((op >> 1) & 0x55)
    let t = ctx.ctx.shift_right_ui(op, one);
    let t = ctx.ctx.bitwise_and(t, c55);
    let op = ctx.ctx.subtract(op, t);

    // (op & 0x33) + ((op >> 2) & 0x33)
    let t1 = ctx.ctx.bitwise_and(op, c33);
    let t2 = ctx.ctx.shift_right_ui(op, two);
    let t2 = ctx.ctx.bitwise_and(t2, c33);
    let op = ctx.ctx.add(t1, t2);

    // (op + (op >> 4)) & 0x0F
    let t = ctx.ctx.shift_right_ui(op, four);
    let op = ctx.ctx.add(op, t);
    ctx.ctx.bitwise_and(op, c0f)
}

// =========================================================================
// FP rounding mode
// =========================================================================

/// Read the current FP rounding mode from FPCR flags (RMode1:RMode0).
pub fn emit_get_rounding_mode(ctx: &mut ArmEmitterContext) -> OperandId {
    let one = ctx.ctx.const_i32(1);
    let flag1 = get_fp_flag(ctx, FpState::RMode1Flag);
    let r_mode = ctx.ctx.shift_left(flag1, one);
    let flag0 = get_fp_flag(ctx, FpState::RMode0Flag);
    ctx.ctx.bitwise_or(r_mode, flag0)
}

// =========================================================================
// Vector Extract / Insert
// =========================================================================

/// Extract a sign-extended element from a vector register.
pub fn emit_vector_extract_sx(
    ctx: &mut ArmEmitterContext,
    reg: u32,
    index: u32,
    size: u32,
) -> OperandId {
    emit_vector_extract(ctx, reg, index, size, true)
}

/// Extract a zero-extended element from a vector register.
pub fn emit_vector_extract_zx(
    ctx: &mut ArmEmitterContext,
    reg: u32,
    index: u32,
    size: u32,
) -> OperandId {
    emit_vector_extract(ctx, reg, index, size, false)
}

/// Extract an element from a vector register, optionally sign-extending.
///
/// # Panics
///
/// Panics if `size > 3` or `index` is out of range for the given size.
pub fn emit_vector_extract(
    ctx: &mut ArmEmitterContext,
    reg: u32,
    index: u32,
    size: u32,
    signed: bool,
) -> OperandId {
    assert!(size <= 3, "invalid element size {size}");

    #[allow(clippy::cast_possible_wrap)]
    let vec = get_vec(ctx, reg as i32);

    #[allow(clippy::cast_possible_wrap)]
    let idx = index as i32;

    let mut res = match size {
        0 => ctx.ctx.vector_extract8(vec, idx),
        1 => ctx.ctx.vector_extract16(vec, idx),
        2 => ctx.ctx.vector_extract(OperandType::I32, vec, idx),
        3 => ctx.ctx.vector_extract(OperandType::I64, vec, idx),
        _ => unreachable!(),
    };

    if signed {
        res = match size {
            0 => ctx.ctx.sign_extend8(OperandType::I64, res),
            1 => ctx.ctx.sign_extend16(OperandType::I64, res),
            2 => ctx.ctx.sign_extend32(OperandType::I64, res),
            _ => res, // size 3 is already 64-bit
        };
    } else {
        res = match size {
            0 => ctx.ctx.zero_extend8(OperandType::I64, res),
            1 => ctx.ctx.zero_extend16(OperandType::I64, res),
            2 => ctx.ctx.zero_extend32(OperandType::I64, res),
            _ => res,
        };
    }

    res
}

/// Insert an element into a vector.
///
/// # Panics
///
/// Panics if `size > 3` or `index` is out of range for the given size.
#[allow(clippy::cast_possible_wrap)]
pub fn emit_vector_insert(
    ctx: &mut ArmEmitterContext,
    vector: OperandId,
    value: OperandId,
    index: u32,
    size: u32,
) -> OperandId {
    assert!(size <= 3, "invalid element size {size}");

    let idx = index as i32;

    // If value is I64 but we need a smaller element, truncate.
    let val = if size < 3 && ctx.ctx.operand(value).ty == OperandType::I64 {
        ctx.ctx.convert_i64_to_i32(value)
    } else {
        value
    };

    match size {
        0 => ctx.ctx.vector_insert8(vector, val, idx),
        1 => ctx.ctx.vector_insert16(vector, val, idx),
        2 | 3 => ctx.ctx.vector_insert(vector, val, idx),
        _ => unreachable!(),
    }
}

// =========================================================================
// Intrinsic-based scalar/vector operations (X86 SSE path)
// =========================================================================

/// Emit a scalar unary FP operation using an X86 intrinsic.
///
/// Selects `inst32` or `inst64` based on the opcode's `size & 1`.
/// Zeros the upper lanes.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_scalar_unary_op_f_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let inst = if (op.size & 1) != 0 { inst64 } else { inst32 };
    let res = ctx.ctx.add_intrinsic(inst, &[n]);
    let res = zero_upper_for_scalar(ctx, res, op.size);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a scalar binary FP operation using an X86 intrinsic.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_scalar_binary_op_f_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let op = read_simd_reg_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let inst = if (op.size & 1) != 0 { inst64 } else { inst32 };
    let res = ctx.ctx.add_intrinsic(inst, &[n, m]);
    let res = zero_upper_for_scalar(ctx, res, op.size);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a scalar ternary FP operation using an X86 intrinsic.
///
/// The accumulator is read from Rd.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_scalar_ternary_op_f_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let op = read_simd_reg_op(ctx);
    let a = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let inst = if (op.size & 1) != 0 { inst64 } else { inst32 };
    let res = ctx.ctx.add_intrinsic(inst, &[a, n, m]);
    let res = zero_upper_for_scalar(ctx, res, op.size);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector unary FP operation using an X86 intrinsic.
///
/// Zeros the upper 64 bits for 64-bit SIMD register size.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_unary_op_f_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let inst = if (op.size & 1) != 0 { inst64 } else { inst32 };
    let mut res = ctx.ctx.add_intrinsic(inst, &[n]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector binary FP operation using an X86 intrinsic.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_binary_op_f_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let op = read_simd_reg_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let inst = if (op.size & 1) != 0 { inst64 } else { inst32 };
    let mut res = ctx.ctx.add_intrinsic(inst, &[n, m]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector ternary FP operation using an X86 intrinsic.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_ternary_op_f_intrinsic(
    ctx: &mut ArmEmitterContext,
    inst32: Intrinsic,
    inst64: Intrinsic,
) {
    let op = read_simd_reg_op(ctx);
    let a = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let inst = if (op.size & 1) != 0 { inst64 } else { inst32 };
    let mut res = ctx.ctx.add_intrinsic(inst, &[a, n, m]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector unary integer operation using an X86 intrinsic.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_unary_op_intrinsic(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let mut res = ctx.ctx.add_intrinsic(inst, &[n]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector binary integer operation using an X86 intrinsic.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_binary_op_intrinsic(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = read_simd_reg_op(ctx);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let mut res = ctx.ctx.add_intrinsic(inst, &[n, m]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a vector ternary integer operation using an X86 intrinsic.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_ternary_op_intrinsic(ctx: &mut ArmEmitterContext, inst: Intrinsic) {
    let op = read_simd_reg_op(ctx);
    let a = get_vec(ctx, op.rd as i32);
    let n = get_vec(ctx, op.rn as i32);
    let m = get_vec(ctx, op.rm as i32);
    let mut res = ctx.ctx.add_intrinsic(inst, &[a, n, m]);
    if op.is_simd64 {
        res = ctx.ctx.vector_zero_upper64(res);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Callback-based scalar operations (Sx / Zx / F)
// =========================================================================

/// Scalar unary op with sign-extended extract.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_scalar_unary_op_sx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);
    let n = emit_vector_extract_sx(ctx, op.rn, 0, op.size);
    let result = emit(ctx, n);
    let z = ctx.ctx.vector_zero();
    let d_val = emit_vector_insert(ctx, z, result, 0, op.size);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar binary op with sign-extended extracts.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_scalar_binary_op_sx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let n = emit_vector_extract_sx(ctx, op.rn, 0, op.size);
    let m = emit_vector_extract_sx(ctx, op.rm, 0, op.size);
    let result = emit(ctx, n, m);
    let z = ctx.ctx.vector_zero();
    let d_val = emit_vector_insert(ctx, z, result, 0, op.size);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar unary op with zero-extended extract.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_scalar_unary_op_zx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);
    let n = emit_vector_extract_zx(ctx, op.rn, 0, op.size);
    let result = emit(ctx, n);
    let z = ctx.ctx.vector_zero();
    let d_val = emit_vector_insert(ctx, z, result, 0, op.size);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar binary op with zero-extended extracts.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_scalar_binary_op_zx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let n = emit_vector_extract_zx(ctx, op.rn, 0, op.size);
    let m = emit_vector_extract_zx(ctx, op.rm, 0, op.size);
    let result = emit(ctx, n, m);
    let z = ctx.ctx.vector_zero();
    let d_val = emit_vector_insert(ctx, z, result, 0, op.size);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar ternary op with zero-extended extracts (uses Rd as accumulator).
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_scalar_ternary_op_zx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let d_elem = emit_vector_extract_zx(ctx, op.rd, 0, op.size);
    let n = emit_vector_extract_zx(ctx, op.rn, 0, op.size);
    let m = emit_vector_extract_zx(ctx, op.rm, 0, op.size);
    let result = emit(ctx, d_elem, n, m);
    let z = ctx.ctx.vector_zero();
    let d_val = emit_vector_insert(ctx, z, result, 0, op.size);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar unary float op (callback variant).
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_scalar_unary_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);
    let ty = fp_type(op.size);
    let n_vec = get_vec(ctx, op.rn as i32);
    let n = ctx.ctx.vector_extract(ty, n_vec, 0);
    let result = emit(ctx, n);
    let z = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(z, result, 0);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar binary float op (callback variant).
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_scalar_binary_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let ty = fp_type(op.size);
    let n_vec = get_vec(ctx, op.rn as i32);
    let n = ctx.ctx.vector_extract(ty, n_vec, 0);
    let m_vec = get_vec(ctx, op.rm as i32);
    let m = ctx.ctx.vector_extract(ty, m_vec, 0);
    let result = emit(ctx, n, m);
    let z = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(z, result, 0);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar ternary float op with Ra from Rd (callback variant).
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_scalar_ternary_ra_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let ty = fp_type(op.size);
    let d_vec = get_vec(ctx, op.rd as i32);
    let a = ctx.ctx.vector_extract(ty, d_vec, 0);
    let n_vec = get_vec(ctx, op.rn as i32);
    let n = ctx.ctx.vector_extract(ty, n_vec, 0);
    let m_vec = get_vec(ctx, op.rm as i32);
    let m = ctx.ctx.vector_extract(ty, m_vec, 0);
    let result = emit(ctx, a, n, m);
    let z = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(z, result, 0);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar binary float op by element (uses `SimdRegElemF`).
///
/// # Panics
///
/// Panics if there is no current `SimdRegElemF` opcode.
pub fn emit_scalar_binary_op_by_elem_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_elem_f_op(ctx);
    let ty = fp_type(op.size);
    let n_vec = get_vec(ctx, op.rn as i32);
    let n = ctx.ctx.vector_extract(ty, n_vec, 0);
    let m_vec = get_vec(ctx, op.rm as i32);
    let m = ctx.ctx.vector_extract(ty, m_vec, op.index as i32);
    let result = emit(ctx, n, m);
    let z = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(z, result, 0);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar ternary float op by element.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElemF` opcode.
pub fn emit_scalar_ternary_op_by_elem_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_elem_f_op(ctx);
    let ty = fp_type(op.size);
    let d_vec = get_vec(ctx, op.rd as i32);
    let a = ctx.ctx.vector_extract(ty, d_vec, 0);
    let n_vec = get_vec(ctx, op.rn as i32);
    let n = ctx.ctx.vector_extract(ty, n_vec, 0);
    let m_vec = get_vec(ctx, op.rm as i32);
    let m = ctx.ctx.vector_extract(ty, m_vec, op.index as i32);
    let result = emit(ctx, a, n, m);
    let z = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(z, result, 0);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

// =========================================================================
// Callback-based vector operations (Sx / Zx)
// =========================================================================

/// Vector unary op with sign-extended elements.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_unary_op_sx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract_sx(ctx, op.rn, index, op.size);
        let val = emit(ctx, ne);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary op with sign-extended elements.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_binary_op_sx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract_sx(ctx, op.rn, index, op.size);
        let me = emit_vector_extract_sx(ctx, op.rm, index, op.size);
        let val = emit(ctx, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector ternary op with sign-extended elements (Rd is accumulator).
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_ternary_op_sx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let de = emit_vector_extract_sx(ctx, op.rd, index, op.size);
        let ne = emit_vector_extract_sx(ctx, op.rn, index, op.size);
        let me = emit_vector_extract_sx(ctx, op.rm, index, op.size);
        let val = emit(ctx, de, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector unary op with zero-extended elements.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_unary_op_zx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract_zx(ctx, op.rn, index, op.size);
        let val = emit(ctx, ne);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary op with zero-extended elements.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_binary_op_zx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract_zx(ctx, op.rn, index, op.size);
        let me = emit_vector_extract_zx(ctx, op.rm, index, op.size);
        let val = emit(ctx, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector ternary op with zero-extended elements.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_ternary_op_zx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let de = emit_vector_extract_zx(ctx, op.rd, index, op.size);
        let ne = emit_vector_extract_zx(ctx, op.rn, index, op.size);
        let me = emit_vector_extract_zx(ctx, op.rm, index, op.size);
        let val = emit(ctx, de, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Callback-based vector float operations
// =========================================================================

/// Vector unary float op.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_unary_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;
    let ty = fp_type(op.size);
    let elems = op.bytes_count >> (size_f + 2);
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let n_vec = get_vec(ctx, op.rn as i32);
        let ne = ctx.ctx.vector_extract(ty, n_vec, index as i32);
        let val = emit(ctx, ne);
        res = ctx.ctx.vector_insert(res, val, index as i32);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary float op.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_binary_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let size_f = op.size & 1;
    let ty = fp_type(op.size);
    let elems = op.bytes_count >> (size_f + 2);
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let n_vec = get_vec(ctx, op.rn as i32);
        let ne = ctx.ctx.vector_extract(ty, n_vec, index as i32);
        let m_vec = get_vec(ctx, op.rm as i32);
        let me = ctx.ctx.vector_extract(ty, m_vec, index as i32);
        let val = emit(ctx, ne, me);
        res = ctx.ctx.vector_insert(res, val, index as i32);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector ternary float op (Rd as accumulator).
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_ternary_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let size_f = op.size & 1;
    let ty = fp_type(op.size);
    let elems = op.bytes_count >> (size_f + 2);
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let d_vec = get_vec(ctx, op.rd as i32);
        let de = ctx.ctx.vector_extract(ty, d_vec, index as i32);
        let n_vec = get_vec(ctx, op.rn as i32);
        let ne = ctx.ctx.vector_extract(ty, n_vec, index as i32);
        let m_vec = get_vec(ctx, op.rm as i32);
        let me = ctx.ctx.vector_extract(ty, m_vec, index as i32);
        let val = emit(ctx, de, ne, me);
        res = ctx.ctx.vector_insert(res, val, index as i32);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary float op by element.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElemF` opcode.
pub fn emit_vector_binary_op_by_elem_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_elem_f_op(ctx);
    let size_f = op.size & 1;
    let ty = fp_type(op.size);
    let elems = op.bytes_count >> (size_f + 2);
    let m_vec = get_vec(ctx, op.rm as i32);
    let me = ctx.ctx.vector_extract(ty, m_vec, op.index as i32);
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let n_vec = get_vec(ctx, op.rn as i32);
        let ne = ctx.ctx.vector_extract(ty, n_vec, index as i32);
        let val = emit(ctx, ne, me);
        res = ctx.ctx.vector_insert(res, val, index as i32);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector ternary float op by element.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElemF` opcode.
pub fn emit_vector_ternary_op_by_elem_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_elem_f_op(ctx);
    let size_f = op.size & 1;
    let ty = fp_type(op.size);
    let elems = op.bytes_count >> (size_f + 2);
    let m_vec = get_vec(ctx, op.rm as i32);
    let me = ctx.ctx.vector_extract(ty, m_vec, op.index as i32);
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let d_vec = get_vec(ctx, op.rd as i32);
        let de = ctx.ctx.vector_extract(ty, d_vec, index as i32);
        let n_vec = get_vec(ctx, op.rn as i32);
        let ne = ctx.ctx.vector_extract(ty, n_vec, index as i32);
        let val = emit(ctx, de, ne, me);
        res = ctx.ctx.vector_insert(res, val, index as i32);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Callback-based vector by-element operations (integer Sx / Zx)
// =========================================================================

/// Vector binary op by element, sign-extended.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElem` opcode.
pub fn emit_vector_binary_op_by_elem_sx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_elem_op(ctx);
    let me = emit_vector_extract_sx(ctx, op.rm, op.index, op.size);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract_sx(ctx, op.rn, index, op.size);
        let val = emit(ctx, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary op by element, zero-extended.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElem` opcode.
pub fn emit_vector_binary_op_by_elem_zx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_elem_op(ctx);
    let me = emit_vector_extract_zx(ctx, op.rm, op.index, op.size);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract_zx(ctx, op.rn, index, op.size);
        let val = emit(ctx, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector ternary op by element, zero-extended.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElem` opcode.
pub fn emit_vector_ternary_op_by_elem_zx(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_elem_op(ctx);
    let me = emit_vector_extract_zx(ctx, op.rm, op.index, op.size);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let de = emit_vector_extract_zx(ctx, op.rd, index, op.size);
        let ne = emit_vector_extract_zx(ctx, op.rn, index, op.size);
        let val = emit(ctx, de, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Vector immediate operations
// =========================================================================

/// Vector unary op using an immediate value.
///
/// # Panics
///
/// Panics if there is no current `SimdImm` opcode.
pub fn emit_vector_imm_unary_op(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId) -> OperandId,
) {
    let op = read_simd_imm_op(ctx);
    let imm = ctx.ctx.const_i64(op.immediate);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let val = emit(ctx, imm);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Vector binary op using an immediate and existing Rd elements.
///
/// # Panics
///
/// Panics if there is no current `SimdImm` opcode.
pub fn emit_vector_imm_binary_op(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_imm_op(ctx);
    let imm = ctx.ctx.const_i64(op.immediate);
    let elems = op.bytes_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let de = emit_vector_extract_zx(ctx, op.rd, index, op.size);
        let val = emit(ctx, de, imm);
        res = emit_vector_insert(ctx, res, val, index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Vector widen operations
// =========================================================================

/// Widen Rm elements, binary op with sign-extension.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_widen_rm_binary_op_sx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_rm_binary_op(ctx, emit, true);
}

/// Widen Rm elements, binary op with zero-extension.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_widen_rm_binary_op_zx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_rm_binary_op(ctx, emit, false);
}

fn emit_vector_widen_rm_binary_op(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_simd_reg_op(ctx);
    let elems = 8 >> op.size;
    let part = if op.is_simd128 { elems } else { 0 };
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract(ctx, op.rn, index, op.size + 1, signed);
        let me = emit_vector_extract(ctx, op.rm, part + index, op.size, signed);
        let val = emit(ctx, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size + 1);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Widen both Rn and Rm, binary op with sign-extension.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_widen_rn_rm_binary_op_sx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_rn_rm_binary_op(ctx, emit, true);
}

/// Widen both Rn and Rm, binary op with zero-extension.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_widen_rn_rm_binary_op_zx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_rn_rm_binary_op(ctx, emit, false);
}

fn emit_vector_widen_rn_rm_binary_op(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_simd_reg_op(ctx);
    let elems = 8 >> op.size;
    let part = if op.is_simd128 { elems } else { 0 };
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract(ctx, op.rn, part + index, op.size, signed);
        let me = emit_vector_extract(ctx, op.rm, part + index, op.size, signed);
        let val = emit(ctx, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size + 1);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Widen both Rn and Rm, ternary op with sign-extension (accumulator in Rd).
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_widen_rn_rm_ternary_op_sx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_rn_rm_ternary_op(ctx, emit, true);
}

/// Widen both Rn and Rm, ternary op with zero-extension.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_widen_rn_rm_ternary_op_zx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_rn_rm_ternary_op(ctx, emit, false);
}

fn emit_vector_widen_rn_rm_ternary_op(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_simd_reg_op(ctx);
    let elems = 8 >> op.size;
    let part = if op.is_simd128 { elems } else { 0 };
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let de = emit_vector_extract(ctx, op.rd, index, op.size + 1, signed);
        let ne = emit_vector_extract(ctx, op.rn, part + index, op.size, signed);
        let me = emit_vector_extract(ctx, op.rm, part + index, op.size, signed);
        let val = emit(ctx, de, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size + 1);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Widen by-element, binary op with sign-extension.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElem` opcode.
pub fn emit_vector_widen_binary_op_by_elem_sx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_binary_op_by_elem(ctx, emit, true);
}

/// Widen by-element, binary op with zero-extension.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElem` opcode.
pub fn emit_vector_widen_binary_op_by_elem_zx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_binary_op_by_elem(ctx, emit, false);
}

fn emit_vector_widen_binary_op_by_elem(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_simd_reg_elem_op(ctx);
    let me = emit_vector_extract(ctx, op.rm, op.index, op.size, signed);
    let elems = 8 >> op.size;
    let part = if op.is_simd128 { elems } else { 0 };
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let ne = emit_vector_extract(ctx, op.rn, part + index, op.size, signed);
        let val = emit(ctx, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size + 1);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Widen by-element, ternary op with sign-extension.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElem` opcode.
pub fn emit_vector_widen_ternary_op_by_elem_sx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_ternary_op_by_elem(ctx, emit, true);
}

/// Widen by-element, ternary op with zero-extension.
///
/// # Panics
///
/// Panics if there is no current `SimdRegElem` opcode.
pub fn emit_vector_widen_ternary_op_by_elem_zx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
) {
    emit_vector_widen_ternary_op_by_elem(ctx, emit, false);
}

fn emit_vector_widen_ternary_op_by_elem(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_simd_reg_elem_op(ctx);
    let me = emit_vector_extract(ctx, op.rm, op.index, op.size, signed);
    let elems = 8 >> op.size;
    let part = if op.is_simd128 { elems } else { 0 };
    let mut res = ctx.ctx.vector_zero();
    for index in 0..elems {
        let de = emit_vector_extract(ctx, op.rd, index, op.size + 1, signed);
        let ne = emit_vector_extract(ctx, op.rn, part + index, op.size, signed);
        let val = emit(ctx, de, ne, me);
        res = emit_vector_insert(ctx, res, val, index, op.size + 1);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Vector pairwise operations
// =========================================================================

/// Vector pairwise op, sign-extended.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_pairwise_op_sx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_pairwise_op(ctx, emit, true);
}

/// Vector pairwise op, zero-extended.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_pairwise_op_zx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_pairwise_op(ctx, emit, false);
}

fn emit_vector_pairwise_op(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
) {
    let op = read_simd_reg_op(ctx);
    let pairs = op.pairs_count >> op.size;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..pairs {
        let pair_idx = index << 1;
        let n0 = emit_vector_extract(ctx, op.rn, pair_idx, op.size, signed);
        let n1 = emit_vector_extract(ctx, op.rn, pair_idx + 1, op.size, signed);
        let m0 = emit_vector_extract(ctx, op.rm, pair_idx, op.size, signed);
        let m1 = emit_vector_extract(ctx, op.rm, pair_idx + 1, op.size, signed);
        let r_n = emit(ctx, n0, n1);
        res = emit_vector_insert(ctx, res, r_n, index, op.size);
        let r_m = emit(ctx, m0, m1);
        res = emit_vector_insert(ctx, res, r_m, pairs + index, op.size);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Vector across-vector and scalar pairwise operations
// =========================================================================

/// Across-vector reduce, sign-extended.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_across_vector_op_sx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_across_vector_op(ctx, emit, true, false);
}

/// Across-vector reduce, zero-extended.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_across_vector_op_zx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_across_vector_op(ctx, emit, false, false);
}

/// Across-vector long reduce, sign-extended.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_long_across_vector_op_sx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_across_vector_op(ctx, emit, true, true);
}

/// Across-vector long reduce, zero-extended.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_long_across_vector_op_zx(
    ctx: &mut ArmEmitterContext,
    emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    emit_vector_across_vector_op(ctx, emit, false, true);
}

fn emit_vector_across_vector_op(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
    signed: bool,
    widen: bool,
) {
    let op = read_simd_op(ctx);
    let elems = op.bytes_count >> op.size;
    let out_size = if widen { op.size + 1 } else { op.size };

    let mut result = emit_vector_extract(ctx, op.rn, 0, op.size, signed);
    for index in 1..elems {
        let elem = emit_vector_extract(ctx, op.rn, index, op.size, signed);
        result = emit(ctx, result, elem);
    }

    let z = ctx.ctx.vector_zero();
    let d_val = emit_vector_insert(ctx, z, result, 0, out_size);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Across-vector reduce for float.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_vector_across_vector_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;
    let ty = fp_type(op.size);
    let elems = op.bytes_count >> (size_f + 2);
    let n_vec = get_vec(ctx, op.rn as i32);
    let mut result = ctx.ctx.vector_extract(ty, n_vec, 0);
    for index in 1..elems {
        let n_vec = get_vec(ctx, op.rn as i32);
        let elem = ctx.ctx.vector_extract(ty, n_vec, index as i32);
        result = emit(ctx, result, elem);
    }
    let z = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(z, result, 0);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Scalar pairwise float op.
///
/// # Panics
///
/// Panics if there is no current SIMD opcode.
pub fn emit_scalar_pairwise_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);
    let ty = fp_type(op.size);
    let n_vec = get_vec(ctx, op.rn as i32);
    let e0 = ctx.ctx.vector_extract(ty, n_vec, 0);
    let n_vec2 = get_vec(ctx, op.rn as i32);
    let e1 = ctx.ctx.vector_extract(ty, n_vec2, 1);
    let result = emit(ctx, e0, e1);
    let z = ctx.ctx.vector_zero();
    let d_val = ctx.ctx.vector_insert(z, result, 0);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, d_val);
}

/// Vector pairwise float op.
///
/// # Panics
///
/// Panics if there is no current SIMD register opcode.
pub fn emit_vector_pairwise_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let size_f = op.size & 1;
    let ty = fp_type(op.size);
    let elems = op.bytes_count >> (size_f + 2);
    let half = elems / 2;
    let mut res = ctx.ctx.vector_zero();
    for index in 0..half {
        let pair_idx = (index * 2) as i32;
        let n_vec = get_vec(ctx, op.rn as i32);
        let n0 = ctx.ctx.vector_extract(ty, n_vec, pair_idx);
        let n_vec2 = get_vec(ctx, op.rn as i32);
        let n1 = ctx.ctx.vector_extract(ty, n_vec2, pair_idx + 1);
        let val_n = emit(ctx, n0, n1);
        res = ctx.ctx.vector_insert(res, val_n, index as i32);

        let m_vec = get_vec(ctx, op.rm as i32);
        let m0 = ctx.ctx.vector_extract(ty, m_vec, pair_idx);
        let m_vec2 = get_vec(ctx, op.rm as i32);
        let m1 = ctx.ctx.vector_extract(ty, m_vec2, pair_idx + 1);
        let val_m = emit(ctx, m0, m1);
        res = ctx.ctx.vector_insert(res, val_m, (half + index) as i32);
    }
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// Float abs helper
// =========================================================================

/// Absolute value of a floating-point operand (clear sign bit).
pub fn emit_float_abs(
    ctx: &mut ArmEmitterContext,
    value: OperandId,
    single: bool,
    vector: bool,
) -> OperandId {
    if single {
        let mask = if vector {
            x86_get_all_elements_i32(ctx, i32::MAX)
        } else {
            x86_get_scalar_i32(ctx, i32::MAX)
        };
        ctx.ctx.add_intrinsic(Intrinsic::X86_ANDPS, &[value, mask])
    } else {
        let mask = if vector {
            x86_get_all_elements_i64(ctx, i64::MAX)
        } else {
            x86_get_scalar_i64(ctx, i64::MAX)
        };
        ctx.ctx.add_intrinsic(Intrinsic::X86_ANDPD, &[value, mask])
    }
}

/// Negate a floating-point operand (flip sign bit).
pub fn emit_float_negate(
    ctx: &mut ArmEmitterContext,
    value: OperandId,
    single: bool,
    vector: bool,
) -> OperandId {
    if single {
        let mask = if vector {
            x86_get_all_elements_i32(ctx, i32::MIN)
        } else {
            x86_get_scalar_i32(ctx, i32::MIN)
        };
        ctx.ctx.add_intrinsic(Intrinsic::X86_XORPS, &[value, mask])
    } else {
        let mask = if vector {
            x86_get_all_elements_i64(ctx, i64::MIN)
        } else {
            x86_get_scalar_i64(ctx, i64::MIN)
        };
        ctx.ctx.add_intrinsic(Intrinsic::X86_XORPD, &[value, mask])
    }
}

/// Absolute-negate a floating-point operand (set sign bit).
pub fn emit_float_abs_negate(
    ctx: &mut ArmEmitterContext,
    value: OperandId,
    single: bool,
    vector: bool,
) -> OperandId {
    if single {
        let mask = if vector {
            x86_get_all_elements_i32(ctx, i32::MIN)
        } else {
            x86_get_scalar_i32(ctx, i32::MIN)
        };
        ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[value, mask])
    } else {
        let mask = if vector {
            x86_get_all_elements_i64(ctx, i64::MIN)
        } else {
            x86_get_scalar_i64(ctx, i64::MIN)
        };
        ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[value, mask])
    }
}

// =========================================================================
// Private opcode-reading helpers
// =========================================================================

/// Common SIMD opcode fields extracted for helper use.
pub(crate) struct SimdOp {
    pub(crate) rd: u32,
    pub(crate) rn: u32,
    pub(crate) size: u32,
    pub(crate) bytes_count: u32,
    pub(crate) is_simd64: bool,
    pub(crate) is_simd128: bool,
}

/// SIMD register opcode fields.
pub(crate) struct SimdRegOp {
    pub(crate) rd: u32,
    pub(crate) rn: u32,
    pub(crate) rm: u32,
    pub(crate) size: u32,
    pub(crate) bytes_count: u32,
    pub(crate) pairs_count: u32,
    pub(crate) is_simd64: bool,
    pub(crate) is_simd128: bool,
}

/// SIMD register-element opcode fields.
pub(crate) struct SimdRegElemOp {
    pub(crate) rd: u32,
    pub(crate) rn: u32,
    pub(crate) rm: u32,
    pub(crate) index: u32,
    pub(crate) size: u32,
    pub(crate) bytes_count: u32,
    pub(crate) is_simd128: bool,
}

/// SIMD register-element-float opcode fields.
pub(crate) struct SimdRegElemFOp {
    pub(crate) rd: u32,
    pub(crate) rn: u32,
    pub(crate) rm: u32,
    pub(crate) index: u32,
    pub(crate) size: u32,
    pub(crate) bytes_count: u32,
}

/// SIMD immediate opcode fields.
pub(crate) struct SimdImmOp {
    pub(crate) rd: u32,
    pub(crate) size: u32,
    pub(crate) immediate: i64,
    pub(crate) bytes_count: u32,
}

pub(crate) fn read_simd_op(ctx: &ArmEmitterContext) -> SimdOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    SimdOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        size: op.simd_size(),
        bytes_count: op.get_bytes_count(),
        is_simd64: op.register_size() == RegisterSize::Simd64,
        is_simd128: op.register_size() == RegisterSize::Simd128,
    }
}

pub(crate) fn read_simd_reg_op(ctx: &ArmEmitterContext) -> SimdRegOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    SimdRegOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        rm: op.simd_rm(),
        size: op.simd_size(),
        bytes_count: op.get_bytes_count(),
        pairs_count: op.get_bytes_count() / 2,
        is_simd64: op.register_size() == RegisterSize::Simd64,
        is_simd128: op.register_size() == RegisterSize::Simd128,
    }
}

/// SIMD register opcode fields with accumulate register (Ra) for fused multiply-add.
pub(crate) struct SimdRegRaOp {
    pub(crate) rd: u32,
    pub(crate) rn: u32,
    pub(crate) rm: u32,
    pub(crate) ra: u32,
    pub(crate) size: u32,
}

pub(crate) fn read_simd_reg_ra_op(ctx: &ArmEmitterContext) -> SimdRegRaOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    SimdRegRaOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        rm: op.simd_rm(),
        ra: (op.raw_op_code() >> 10) & 0x1F,
        size: op.simd_size(),
    }
}

pub(crate) fn read_simd_reg_elem_op(ctx: &ArmEmitterContext) -> SimdRegElemOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    let (rm, index) = match op {
        OpCode::SimdRegElem(v) => (v.rm, v.index),
        _ => panic!("read_simd_reg_elem_op: expected SimdRegElem"),
    };
    SimdRegElemOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        rm,
        index,
        size: op.simd_size(),
        bytes_count: op.get_bytes_count(),
        is_simd128: op.register_size() == RegisterSize::Simd128,
    }
}

pub(crate) fn read_simd_reg_elem_f_op(ctx: &ArmEmitterContext) -> SimdRegElemFOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    let (rm, index) = match op {
        OpCode::SimdRegElemF(v) => (v.rm, v.index),
        _ => panic!("read_simd_reg_elem_f_op: expected SimdRegElemF"),
    };
    SimdRegElemFOp {
        rd: op.simd_rd(),
        rn: op.simd_rn(),
        rm,
        index,
        size: op.simd_size(),
        bytes_count: op.get_bytes_count(),
    }
}

pub(crate) fn read_simd_imm_op(ctx: &ArmEmitterContext) -> SimdImmOp {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();
    let immediate = match op {
        OpCode::SimdImm(v) => v.immediate,
        _ => panic!("read_simd_imm_op: expected SimdImm"),
    };
    SimdImmOp {
        rd: op.simd_rd(),
        size: op.simd_size(),
        immediate,
        bytes_count: op.get_bytes_count(),
    }
}

/// Zero upper lanes for scalar result based on element size.
fn zero_upper_for_scalar(ctx: &mut ArmEmitterContext, res: OperandId, size: u32) -> OperandId {
    if (size & 1) != 0 {
        ctx.ctx.vector_zero_upper64(res)
    } else {
        ctx.ctx.vector_zero_upper96(res)
    }
}

/// Get the `OperandType` for a float element based on the opcode size.
const fn fp_type(size: u32) -> OperandType {
    if (size & 1) != 0 {
        OperandType::FP64
    } else {
        OperandType::FP32
    }
}

// ---------------------------------------------------------------------------
// Saturation helpers (SatQ)
// ---------------------------------------------------------------------------

/// Signed source saturating to signed or unsigned destination.
///
/// `size_dst` is the destination element size (0=8, 1=16, 2=32).
/// Sets QC flag when saturation occurs.
pub fn emit_signed_src_sat_q(
    ctx: &mut ArmEmitterContext,
    op: OperandId,
    size_dst: u32,
    signed_dst: bool,
) -> OperandId {
    let e_size_dst = 8 << size_dst;

    let lbl1 = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let max_t = if signed_dst {
        ctx.ctx.const_i64((1_i64 << (e_size_dst - 1)) - 1)
    } else {
        ctx.ctx.const_i64((1_u64 << e_size_dst) as i64 - 1)
    };
    let min_t = if signed_dst {
        ctx.ctx.const_i64(-(1_i64 << (e_size_dst - 1)))
    } else {
        ctx.ctx.const_i64(0)
    };

    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, op);

    ctx.ctx.branch_if(
        lbl1,
        op,
        max_t,
        Comparison::LessOrEqual,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_t);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl1, BasicBlockFrequency::Default);
    ctx.ctx.branch_if(
        lbl_end,
        op,
        min_t,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, min_t);
    let one2 = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one2);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// Unsigned source saturating to signed or unsigned destination.
///
/// Sets QC flag when saturation occurs.
pub fn emit_unsigned_src_sat_q(
    ctx: &mut ArmEmitterContext,
    op: OperandId,
    size_dst: u32,
    signed_dst: bool,
) -> OperandId {
    let e_size_dst = 8 << size_dst;

    let lbl_end = ctx.ctx.label();

    let max_t = if signed_dst {
        ctx.ctx.const_i64((1_i64 << (e_size_dst - 1)) - 1)
    } else {
        ctx.ctx.const_i64((1_u64 << e_size_dst) as i64 - 1)
    };

    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, op);

    ctx.ctx.branch_if(
        lbl_end,
        op,
        max_t,
        Comparison::LessOrEqualUi,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_t);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// Signed sign saturation: returns max if op>0, min if op<0, 0 if op==0.
///
/// Sets QC flag when saturation occurs.
pub fn emit_signed_sign_sat_q(ctx: &mut ArmEmitterContext, op: OperandId, size: u32) -> OperandId {
    let e_size = 8_u32 << size;

    let lbl1 = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let zero_l = ctx.ctx.const_i64(0);
    let max_t = ctx.ctx.const_i64(i64::MAX >> (64 - e_size));
    let min_t = ctx.ctx.const_i64(i64::MIN >> (64 - e_size));

    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, zero_l);

    ctx.ctx.branch_if(
        lbl1,
        op,
        zero_l,
        Comparison::LessOrEqual,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_t);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl1, BasicBlockFrequency::Default);
    ctx.ctx.branch_if(
        lbl_end,
        op,
        zero_l,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, min_t);
    let one2 = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one2);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// Unsigned sign saturation: returns max if op>0, 0 if op<=0.
///
/// Sets QC flag when saturation occurs.
pub fn emit_unsigned_sign_sat_q(
    ctx: &mut ArmEmitterContext,
    op: OperandId,
    size: u32,
) -> OperandId {
    let e_size = 8_u32 << size;

    let lbl_end = ctx.ctx.label();

    let zero_ul = ctx.ctx.const_i64(0);
    let max_t = ctx.ctx.const_i64((u64::MAX >> (64 - e_size)) as i64);

    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, zero_ul);

    ctx.ctx.branch_if(
        lbl_end,
        op,
        zero_ul,
        Comparison::LessOrEqualUi,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_t);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

// ---------------------------------------------------------------------------
// 64-bit saturating add/sub/acc helpers
// ---------------------------------------------------------------------------

/// Handles ABS/NEG for size==3 (64-bit): if op == `i64::MIN`, return `i64::MAX` and set QC.
pub fn emit_unary_signed_sat_q_abs_or_neg(ctx: &mut ArmEmitterContext, op: OperandId) -> OperandId {
    let lbl_end = ctx.ctx.label();

    let min_s = ctx.ctx.const_i64(i64::MIN);
    let max_s = ctx.ctx.const_i64(i64::MAX);

    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, op);

    ctx.ctx.branch_if(
        lbl_end,
        op,
        min_s,
        Comparison::NotEqual,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_s);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// Signed 64-bit saturating addition.
pub fn emit_binary_signed_sat_q_add(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    op2: OperandId,
) -> OperandId {
    let lbl_end = ctx.ctx.label();

    let min_s = ctx.ctx.const_i64(i64::MIN);
    let max_s = ctx.ctx.const_i64(i64::MAX);
    let zero_l = ctx.ctx.const_i64(0);

    let add = ctx.ctx.add(op1, op2);
    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, add);

    let xor_ops = ctx.ctx.bitwise_exclusive_or(op1, op2);
    let left = ctx.ctx.bitwise_not(xor_ops);
    let xor_res = ctx.ctx.bitwise_exclusive_or(op1, add);
    let and_val = ctx.ctx.bitwise_and(left, xor_res);
    ctx.ctx.branch_if(
        lbl_end,
        and_val,
        zero_l,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );

    let is_positive = ctx.ctx.i_compare_greater_or_equal(op1, zero_l);
    let sat_val = ctx.ctx.conditional_select(is_positive, max_s, min_s);
    ctx.ctx.copy_to(res, sat_val);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// Unsigned 64-bit saturating addition.
pub fn emit_binary_unsigned_sat_q_add(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    op2: OperandId,
) -> OperandId {
    let lbl_end = ctx.ctx.label();

    let max_ul = ctx.ctx.const_i64(u64::MAX as i64);

    let add = ctx.ctx.add(op1, op2);
    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, add);

    ctx.ctx.branch_if(
        lbl_end,
        add,
        op1,
        Comparison::GreaterOrEqualUi,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_ul);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// Signed 64-bit saturating subtraction.
pub fn emit_binary_signed_sat_q_sub(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    op2: OperandId,
) -> OperandId {
    let lbl_end = ctx.ctx.label();

    let min_s = ctx.ctx.const_i64(i64::MIN);
    let max_s = ctx.ctx.const_i64(i64::MAX);
    let zero_l = ctx.ctx.const_i64(0);

    let sub = ctx.ctx.subtract(op1, op2);
    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, sub);

    let xor_ops = ctx.ctx.bitwise_exclusive_or(op1, op2);
    let xor_res = ctx.ctx.bitwise_exclusive_or(op1, sub);
    let and_val = ctx.ctx.bitwise_and(xor_ops, xor_res);
    ctx.ctx.branch_if(
        lbl_end,
        and_val,
        zero_l,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );

    let is_positive = ctx.ctx.i_compare_greater_or_equal(op1, zero_l);
    let sat_val = ctx.ctx.conditional_select(is_positive, max_s, min_s);
    ctx.ctx.copy_to(res, sat_val);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// Unsigned 64-bit saturating subtraction.
pub fn emit_binary_unsigned_sat_q_sub(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    op2: OperandId,
) -> OperandId {
    let lbl_end = ctx.ctx.label();

    let zero_l = ctx.ctx.const_i64(0);

    let sub = ctx.ctx.subtract(op1, op2);
    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, sub);

    ctx.ctx.branch_if(
        lbl_end,
        op1,
        op2,
        Comparison::GreaterOrEqualUi,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, zero_l);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// Signed accumulate: SUQADD - `op1` treated as unsigned, `op2` as signed, result signed.
pub fn emit_binary_signed_sat_q_acc(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    op2: OperandId,
) -> OperandId {
    let lbl1 = ctx.ctx.label();
    let lbl2 = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let max_s = ctx.ctx.const_i64(i64::MAX);
    let zero_l = ctx.ctx.const_i64(0);

    let add = ctx.ctx.add(op1, op2);
    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, add);

    ctx.ctx.branch_if(
        lbl1,
        op1,
        max_s,
        Comparison::GreaterUi,
        BasicBlockFrequency::Default,
    );
    let not_op2 = ctx.ctx.bitwise_not(op2);
    let not_op2_and_res = ctx.ctx.bitwise_and(not_op2, add);
    ctx.ctx.branch_if(
        lbl_end,
        not_op2_and_res,
        zero_l,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_s);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl1, BasicBlockFrequency::Default);
    ctx.ctx.branch_if(
        lbl2,
        op2,
        zero_l,
        Comparison::Less,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_s);
    let one2 = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one2);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl2, BasicBlockFrequency::Default);
    ctx.ctx.branch_if(
        lbl_end,
        add,
        max_s,
        Comparison::LessOrEqualUi,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_s);
    let one3 = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one3);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// Unsigned accumulate: USQADD - `op1` treated as signed, `op2` as unsigned, result unsigned.
pub fn emit_binary_unsigned_sat_q_acc(
    ctx: &mut ArmEmitterContext,
    op1: OperandId,
    op2: OperandId,
) -> OperandId {
    let lbl1 = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let max_ul = ctx.ctx.const_i64(u64::MAX as i64);
    let max_s = ctx.ctx.const_i64(i64::MAX);
    let zero_l = ctx.ctx.const_i64(0);

    let add = ctx.ctx.add(op1, op2);
    let local = ctx.ctx.allocate_local(OperandType::I64);
    let res = ctx.ctx.copy_to(local, add);

    ctx.ctx.branch_if(
        lbl1,
        op1,
        zero_l,
        Comparison::Less,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.branch_if(
        lbl_end,
        add,
        op1,
        Comparison::GreaterOrEqualUi,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, max_ul);
    let one = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl1, BasicBlockFrequency::Default);
    ctx.ctx.branch_if(
        lbl_end,
        op2,
        max_s,
        Comparison::GreaterUi,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.branch_if(
        lbl_end,
        add,
        zero_l,
        Comparison::GreaterOrEqual,
        BasicBlockFrequency::Default,
    );
    ctx.ctx.copy_to(res, zero_l);
    let one2 = ctx.ctx.const_i32(1);
    set_fp_flag(ctx, FpState::QcFlag, one2);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

// ---------------------------------------------------------------------------
// SaturatingFlags / SaturatingNarrowFlags
// ---------------------------------------------------------------------------

/// Flags controlling saturating binary operations.
#[derive(Clone, Copy)]
pub struct SaturatingFlags(u32);

impl SaturatingFlags {
    /// Default: no flags.
    pub const NONE: Self = Self(0);
    /// Operation is scalar (only element 0).
    pub const SCALAR: Self = Self(1 << 0);
    /// Source is signed.
    pub const SIGNED: Self = Self(1 << 1);
    /// By-element operation.
    pub const BY_ELEM: Self = Self(1 << 2);
    /// Saturating add.
    pub const ADD: Self = Self(1 << 3);
    /// Saturating subtract.
    pub const SUB: Self = Self(1 << 4);
    /// Accumulate (SUQADD/USQADD).
    pub const ACCUMULATE: Self = Self(1 << 5);

    /// Combine two flag sets.
    #[must_use]
    pub const fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Check if a flag is set.
    #[must_use]
    pub const fn has(self, flag: Self) -> bool {
        (self.0 & flag.0) != 0
    }
}

/// Flags controlling saturating narrow operations.
#[derive(Clone, Copy)]
pub struct SaturatingNarrowFlags(u32);

impl SaturatingNarrowFlags {
    /// Scalar, signed src, signed dst.
    pub const SCALAR_SX_SX: Self = Self(0b111);
    /// Scalar, signed src, unsigned dst.
    pub const SCALAR_SX_ZX: Self = Self(0b011);
    /// Scalar, unsigned src, unsigned dst.
    pub const SCALAR_ZX_ZX: Self = Self(0b001);
    /// Vector, signed src, signed dst.
    pub const VECTOR_SX_SX: Self = Self(0b110);
    /// Vector, signed src, unsigned dst.
    pub const VECTOR_SX_ZX: Self = Self(0b010);
    /// Vector, unsigned src, unsigned dst.
    pub const VECTOR_ZX_ZX: Self = Self(0b000);

    /// Is scalar.
    #[must_use]
    pub const fn scalar(self) -> bool {
        (self.0 & 1) != 0
    }
    /// Signed source.
    #[must_use]
    pub const fn signed_src(self) -> bool {
        (self.0 & 2) != 0
    }
    /// Signed destination.
    #[must_use]
    pub const fn signed_dst(self) -> bool {
        (self.0 & 4) != 0
    }
}

// ---------------------------------------------------------------------------
// Packed saturating operations
// ---------------------------------------------------------------------------

/// Fill every lane of `value` with its sign bit.
fn emit_packed_sign_mask(ctx: &mut ArmEmitterContext, value: OperandId, size: u32) -> OperandId {
    let zero = ctx.ctx.vector_zero();
    ctx.ctx
        .add_intrinsic(X86_PCMPGT_INSTRUCTION[size as usize], &[zero, value])
}

/// A vector with every lane holding the most positive signed value of its width.
fn emit_packed_signed_max(ctx: &mut ArmEmitterContext, size: u32) -> OperandId {
    let value = match size {
        0 => 0x7F7F_7F7F_7F7F_7F7F,
        1 => 0x7FFF_7FFF_7FFF_7FFF,
        2 => 0x7FFF_FFFF_7FFF_FFFF,
        _ => i64::MAX,
    };
    x86_get_all_elements_i64(ctx, value)
}

/// Set `FPSR.QC` if any bit of `mask` is set. Unless `is_simd128`, only the low
/// 64 bits count.
pub fn emit_set_qc_if_any(ctx: &mut ArmEmitterContext, mask: OperandId, is_simd128: bool) {
    let mut any = ctx.ctx.vector_extract(OperandType::I64, mask, 0);
    if is_simd128 {
        let high = ctx.ctx.vector_extract(OperandType::I64, mask, 1);
        any = ctx.ctx.bitwise_or(any, high);
    }
    let zero = ctx.ctx.const_i64(0);
    let saturated = ctx.ctx.i_compare_not_equal(any, zero);
    let qc = get_fp_flag(ctx, FpState::QcFlag);
    let qc = ctx.ctx.bitwise_or(qc, saturated);
    set_fp_flag(ctx, FpState::QcFlag, qc);
}

/// Saturating `n + m` (or `n - m` if `sub`) of every lane. Also returns a mask
/// that is non-zero in exactly the lanes that saturated.
pub fn emit_packed_add_sub_sat_q(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    m: OperandId,
    size: u32,
    signed: bool,
    sub: bool,
) -> (OperandId, OperandId) {
    let add_inst = X86_PADD_INSTRUCTION[size as usize];
    let sub_inst = X86_PSUB_INSTRUCTION[size as usize];
    let cmpgt_inst = X86_PCMPGT_INSTRUCTION[size as usize];

    if signed {
        let res = ctx
            .ctx
            .add_intrinsic(if sub { sub_inst } else { add_inst }, &[n, m]);
        // The result overflows when its sign differs from Rn's although the
        // operands' signs could not cause that: equal for add, opposite for sub.
        let operands = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, m]);
        let flipped = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, res]);
        let and_inst = if sub {
            Intrinsic::X86_PAND
        } else {
            Intrinsic::X86_PANDN
        };
        let overflow = ctx.ctx.add_intrinsic(and_inst, &[operands, flipped]);
        let overflow = emit_packed_sign_mask(ctx, overflow, size);
        // MAX for a non-negative Rn, MIN for a negative one.
        let sign = emit_packed_sign_mask(ctx, n, size);
        let max = emit_packed_signed_max(ctx, size);
        let limit = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[sign, max]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PBLENDVB, &[res, limit, overflow]);
        return (res, overflow);
    }

    if size == 3 {
        // No 64-bit unsigned compare: flip the sign bits and compare signed.
        let sign_bits = x86_get_all_elements_i64(ctx, i64::MIN);
        let n_flipped = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[n, sign_bits]);
        return if sub {
            let m_flipped = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[m, sign_bits]);
            let borrow = ctx.ctx.add_intrinsic(cmpgt_inst, &[m_flipped, n_flipped]);
            let res = ctx.ctx.add_intrinsic(sub_inst, &[n, m]);
            let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[borrow, res]);
            (res, borrow)
        } else {
            let res = ctx.ctx.add_intrinsic(add_inst, &[n, m]);
            let flipped = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PXOR, &[res, sign_bits]);
            let carry = ctx.ctx.add_intrinsic(cmpgt_inst, &[n_flipped, flipped]);
            let res = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[res, carry]);
            (res, carry)
        };
    }

    // Clamp Rn so that the operation cannot wrap: to at most MAX - Rm before an
    // add, to at least Rm before a subtract.
    let (clamped, res) = if sub {
        let clamped = ctx
            .ctx
            .add_intrinsic(X86_PMAXU_INSTRUCTION[size as usize], &[n, m]);
        (clamped, ctx.ctx.add_intrinsic(sub_inst, &[clamped, m]))
    } else {
        let ones = ctx.ctx.vector_one();
        let room = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[m, ones]);
        let clamped = ctx
            .ctx
            .add_intrinsic(X86_PMINU_INSTRUCTION[size as usize], &[n, room]);
        (clamped, ctx.ctx.add_intrinsic(add_inst, &[clamped, m]))
    };
    let saturated = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[clamped, n]);
    (res, saturated)
}

/// Narrow every `size + 1` lane of `n` to `size` with saturation, into the low
/// 64 bits of the result (the high 64 bits are zero). Sets `FPSR.QC` if any lane
/// saturated.
fn emit_packed_narrow_sat_q(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    size: u32,
    signed_src: bool,
    signed_dst: bool,
) -> OperandId {
    let ones = ctx.ctx.vector_one();

    if size == 2 {
        // Split into the low and high words of each lane. A lane fits when its
        // high word is the extension of its low word.
        let even = ctx.ctx.const_i32(0b10_00_10_00);
        let low = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[n, n, even]);
        let odd = ctx.ctx.const_i32(0b11_01_11_01);
        let high = ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPS, &[n, n, odd]);
        let c31 = ctx.ctx.const_i32(31);
        let extension = if signed_dst {
            ctx.ctx.add_intrinsic(Intrinsic::X86_PSRAD, &[low, c31])
        } else {
            ctx.ctx.vector_zero()
        };
        let limit = if signed_src {
            // MAX for a positive lane; MIN or 0 for a negative one.
            let sign = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRAD, &[high, c31]);
            let max = if signed_dst {
                x86_get_all_elements_i32(ctx, i32::MAX)
            } else {
                ones
            };
            ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[sign, max])
        } else {
            ones
        };
        let fits = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PCMPEQD, &[high, extension]);
        let res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PBLENDVB, &[limit, low, fits]);
        let saturated = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[fits, ones]);
        emit_set_qc_if_any(ctx, saturated, false);
        return ctx.ctx.vector_zero_upper64(res);
    }

    let wide = size as usize + 1;
    let splat = |ctx: &mut ArmEmitterContext, value: i32| {
        if size == 0 {
            x86_get_all_elements_i16(ctx, value as i16)
        } else {
            x86_get_all_elements_i32(ctx, value)
        }
    };
    let bits = 8 << size;
    let max = splat(ctx, (1 << if signed_dst { bits - 1 } else { bits }) - 1);
    let clamped = if signed_src {
        let min = splat(ctx, if signed_dst { -(1 << (bits - 1)) } else { 0 });
        let clamped = ctx
            .ctx
            .add_intrinsic(X86_PMINS_INSTRUCTION[wide], &[n, max]);
        ctx.ctx
            .add_intrinsic(X86_PMAXS_INSTRUCTION[wide], &[clamped, min])
    } else {
        ctx.ctx
            .add_intrinsic(X86_PMINU_INSTRUCTION[wide], &[n, max])
    };
    let saturated = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[clamped, n]);
    emit_set_qc_if_any(ctx, saturated, true);
    emit_packed_narrow(ctx, clamped, size)
}

/// Pack the low half of every `size + 1` lane (`size` 0 or 1) into the low 64
/// bits, zeroing the high 64 bits.
fn emit_packed_narrow(ctx: &mut ArmEmitterContext, value: OperandId, size: u32) -> OperandId {
    let even_mask = x86_get_elements(ctx, ZERO_MASK, EVEN_MASKS[size as usize]);
    ctx.ctx
        .add_intrinsic(Intrinsic::X86_PSHUFB, &[value, even_mask])
}

/// `SQDMULH` / `SQRDMULH`, or with `accumulate` the `SQRDMLAH` / `SQRDMLSH`
/// (`Some((d, sub))`), of every 16-bit lane. Sets `FPSR.QC` if any lane of the
/// vector saturated. Unless `is_simd128`, only the low 64 bits are computed and
/// the rest are zero.
pub fn emit_packed_doubling_mul_high_16(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    m: OperandId,
    accumulate: Option<(OperandId, bool)>,
    round: bool,
    is_simd128: bool,
) -> OperandId {
    let c8 = ctx.ctx.const_i32(8);
    let c15 = ctx.ctx.const_i32(15);
    let max = x86_get_all_elements_i32(ctx, 0x7FFF);

    let half = |ctx: &mut ArmEmitterContext, high: bool| {
        let widen = |ctx: &mut ArmEmitterContext, value: OperandId| {
            let value = if high {
                ctx.ctx.add_intrinsic(Intrinsic::X86_PSRLDQ, &[value, c8])
            } else {
                value
            };
            ctx.ctx.add_intrinsic(Intrinsic::X86_PMOVSXWD, &[value])
        };
        let wide_n = widen(ctx, n);
        let wide_m = widen(ctx, m);
        let mut res = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PMULLD, &[wide_n, wide_m]);
        // Work on half of the architectural (doubled) value, which fits 32 bits.
        if let Some((d, sub)) = accumulate {
            let wide_d = widen(ctx, d);
            let wide_d = ctx.ctx.add_intrinsic(Intrinsic::X86_PSLLD, &[wide_d, c15]);
            let inst = if sub {
                Intrinsic::X86_PSUBD
            } else {
                Intrinsic::X86_PADDD
            };
            res = ctx.ctx.add_intrinsic(inst, &[wide_d, res]);
        }
        if round {
            let bias = x86_get_all_elements_i32(ctx, 0x4000);
            res = ctx.ctx.add_intrinsic(Intrinsic::X86_PADDD, &[res, bias]);
        }
        let res = ctx.ctx.add_intrinsic(Intrinsic::X86_PSRAD, &[res, c15]);
        let mut clamped = ctx.ctx.add_intrinsic(Intrinsic::X86_PMINSD, &[res, max]);
        if accumulate.is_some() {
            let min = x86_get_all_elements_i32(ctx, -0x8000);
            clamped = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PMAXSD, &[clamped, min]);
        }
        let saturated = ctx.ctx.add_intrinsic(Intrinsic::X86_PXOR, &[clamped, res]);
        (emit_packed_narrow(ctx, clamped, 1), saturated)
    };

    let (low, mut saturated) = half(ctx, false);
    let res = if is_simd128 {
        let (high, saturated_high) = half(ctx, true);
        saturated = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_POR, &[saturated, saturated_high]);
        ctx.ctx.add_intrinsic(Intrinsic::X86_MOVLHPS, &[low, high])
    } else {
        low
    };
    emit_set_qc_if_any(ctx, saturated, true);
    res
}

/// Copy element `index` of `vector` to every lane (`size` 1 or 2).
pub fn emit_splat_element(
    ctx: &mut ArmEmitterContext,
    vector: OperandId,
    index: u32,
    size: u32,
) -> OperandId {
    if size == 2 {
        let select = ctx.ctx.const_i32(index as i32 * 0b01_01_01_01);
        return ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSHUFD, &[vector, select]);
    }
    let bytes = i64::from(2 * index) | i64::from(2 * index + 1) << 8;
    let mask = x86_get_all_elements_i64(ctx, bytes * 0x0001_0001_0001_0001);
    ctx.ctx
        .add_intrinsic(Intrinsic::X86_PSHUFB, &[vector, mask])
}

/// Read `Rm`, or for a by-element instruction a vector of its selected element.
pub fn get_vec_m_or_splat(ctx: &mut ArmEmitterContext, by_elem: bool) -> OperandId {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rm = op.simd_rm();
    let size = op.simd_size();
    let index = if by_elem { op.simd_index() } else { 0 };
    let m = get_vec(ctx, rm as i32);
    if by_elem {
        emit_splat_element(ctx, m, index, size)
    } else {
        m
    }
}

// ---------------------------------------------------------------------------
// High-level saturating operation emitters
// ---------------------------------------------------------------------------

/// Emit a scalar or vector saturating unary operation (signed source).
pub fn emit_saturating_unary_op_sx(
    ctx: &mut ArmEmitterContext,
    emit: fn(&mut ArmEmitterContext, OperandId) -> OperandId,
    scalar: bool,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let bytes_count = op.get_bytes_count();
    let elems = if scalar { 1 } else { bytes_count >> size };

    let mut res = ctx.ctx.vector_zero();

    for index in 0..elems {
        let ne = emit_vector_extract_sx(ctx, rn, index, size);
        let emitted = emit(ctx, ne);

        let de = if size <= 2 {
            emit_signed_src_sat_q(ctx, emitted, size, true)
        } else {
            emit_unary_signed_sat_q_abs_or_neg(ctx, emitted)
        };

        res = emit_vector_insert(ctx, res, de, index, size);
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a scalar or vector saturating binary operation.
///
/// `emit` is `None` for plain add/sub/accumulate, `Some(fn)` for custom ops like `Sqdmulh`.
#[allow(clippy::too_many_lines)]
pub fn emit_saturating_binary_op(
    ctx: &mut ArmEmitterContext,
    emit: Option<fn(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId>,
    flags: SaturatingFlags,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let bytes_count = op.get_bytes_count();
    let elem_idx = if flags.has(SaturatingFlags::BY_ELEM) {
        op.simd_index()
    } else {
        0
    };

    let by_elem = flags.has(SaturatingFlags::BY_ELEM);
    let scalar = flags.has(SaturatingFlags::SCALAR);
    let signed = flags.has(SaturatingFlags::SIGNED);
    let add = flags.has(SaturatingFlags::ADD);
    let sub = flags.has(SaturatingFlags::SUB);
    let accumulate = flags.has(SaturatingFlags::ACCUMULATE);

    if (add || sub) && !scalar {
        let is_simd128 = op.register_size() == RegisterSize::Simd128;
        let n = get_vec(ctx, rn as i32);
        let m = get_vec(ctx, rm as i32);
        let (mut res, saturated) = emit_packed_add_sub_sat_q(ctx, n, m, size, signed, sub);
        emit_set_qc_if_any(ctx, saturated, is_simd128);
        if !is_simd128 {
            res = ctx.ctx.vector_zero_upper64(res);
        }
        let d = get_vec(ctx, rd as i32);
        ctx.ctx.copy_to(d, res);
        return;
    }

    let elems = if scalar { 1 } else { bytes_count >> size };

    let mut res = ctx.ctx.vector_zero();

    if add || sub {
        for index in 0..elems {
            let ne = emit_vector_extract(ctx, rn, index, size, signed);
            let me = emit_vector_extract(ctx, rm, index, size, signed);

            let de = if size <= 2 {
                let temp = if add {
                    ctx.ctx.add(ne, me)
                } else {
                    ctx.ctx.subtract(ne, me)
                };
                emit_signed_src_sat_q(ctx, temp, size, signed)
            } else if add {
                if signed {
                    emit_binary_signed_sat_q_add(ctx, ne, me)
                } else {
                    emit_binary_unsigned_sat_q_add(ctx, ne, me)
                }
            } else if signed {
                emit_binary_signed_sat_q_sub(ctx, ne, me)
            } else {
                emit_binary_unsigned_sat_q_sub(ctx, ne, me)
            };

            res = emit_vector_insert(ctx, res, de, index, size);
        }
    } else if accumulate {
        for index in 0..elems {
            let ne = emit_vector_extract(ctx, rn, index, size, !signed);
            let me = emit_vector_extract(ctx, rd, index, size, signed);

            let de = if size <= 2 {
                let temp = ctx.ctx.add(ne, me);
                emit_signed_src_sat_q(ctx, temp, size, signed)
            } else if signed {
                emit_binary_signed_sat_q_acc(ctx, ne, me)
            } else {
                emit_binary_unsigned_sat_q_acc(ctx, ne, me)
            };

            res = emit_vector_insert(ctx, res, de, index, size);
        }
    } else {
        let emit_fn = emit.expect("emit function required for non-add/sub/accumulate");

        let me_fixed = if by_elem {
            Some(emit_vector_extract(ctx, rm, elem_idx, size, signed))
        } else {
            None
        };

        for index in 0..elems {
            let ne = emit_vector_extract(ctx, rn, index, size, signed);
            let me = me_fixed.unwrap_or_else(|| emit_vector_extract(ctx, rm, index, size, signed));

            let emitted = emit_fn(ctx, ne, me);
            let de = emit_signed_src_sat_q(ctx, emitted, size, signed);
            res = emit_vector_insert(ctx, res, de, index, size);
        }
    }

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// Emit a saturating narrow operation (SQXTN, SQXTUN, UQXTN).
pub fn emit_saturating_narrow_op(ctx: &mut ArmEmitterContext, flags: SaturatingNarrowFlags) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size();
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let reg_size = op.register_size();

    let scalar = flags.scalar();
    let signed_src = flags.signed_src();
    let signed_dst = flags.signed_dst();

    let res = if scalar {
        let ne = emit_vector_extract(ctx, rn, 0, size + 1, signed_src);
        let narrowed = if signed_src {
            emit_signed_src_sat_q(ctx, ne, size, signed_dst)
        } else {
            emit_unsigned_src_sat_q(ctx, ne, size, signed_dst)
        };
        let zero = ctx.ctx.vector_zero();
        emit_vector_insert(ctx, zero, narrowed, 0, size)
    } else {
        let n = get_vec(ctx, rn as i32);
        let narrowed = emit_packed_narrow_sat_q(ctx, n, size, signed_src, signed_dst);
        if reg_size == RegisterSize::Simd128 {
            // The `2` forms write the high half and keep the low half.
            let d = get_vec(ctx, rd as i32);
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_MOVLHPS, &[d, narrowed])
        } else {
            narrowed
        }
    };

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// ---------------------------------------------------------------------------
// SSSE3 vector pairwise operation
// ---------------------------------------------------------------------------

/// Emit a pairwise SSSE3 operation (e.g. ADDP, SMAXP, etc.) using PSHUFB masks.
pub fn emit_ssse3_vector_pairwise_op(ctx: &mut ArmEmitterContext, inst: &[Intrinsic]) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let size = op.simd_size() as usize;
    let rd = op.simd_rd();
    let rn = op.simd_rn();
    let rm = op.simd_rm();
    let reg_size = op.register_size();

    let n = get_vec(ctx, rn as i32);
    let m = get_vec(ctx, rm as i32);

    let res = if reg_size == RegisterSize::Simd64 {
        let zero_even_mask = x86_get_elements(ctx, ZERO_MASK, EVEN_MASKS[size]);
        let zero_odd_mask = x86_get_elements(ctx, ZERO_MASK, ODD_MASKS[size]);

        let m_n = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[n, m]);

        let left = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSHUFB, &[m_n, zero_even_mask]);
        let right = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSHUFB, &[m_n, zero_odd_mask]);

        ctx.ctx.add_intrinsic(inst[size], &[left, right])
    } else if size < 3 {
        let odd_even_mask = x86_get_elements(ctx, ODD_MASKS[size], EVEN_MASKS[size]);

        let odd_even_n = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSHUFB, &[n, odd_even_mask]);
        let odd_even_m = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSHUFB, &[m, odd_even_mask]);

        let left = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[odd_even_n, odd_even_m]);
        let right = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PUNPCKHQDQ, &[odd_even_n, odd_even_m]);

        ctx.ctx.add_intrinsic(inst[size], &[left, right])
    } else {
        let left = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[n, m]);
        let right = ctx.ctx.add_intrinsic(Intrinsic::X86_PUNPCKHQDQ, &[n, m]);

        ctx.ctx.add_intrinsic(inst[3], &[left, right])
    };

    let d = get_vec(ctx, rd as i32);
    ctx.ctx.copy_to(d, res);
}

// =========================================================================
// SSE2 FP pairwise / across-vector helpers
// =========================================================================

/// SSE2 scalar FP pairwise op -- shuffles the two elements from Rn and applies
/// `emit` to produce a single-element result.
pub fn emit_sse2_scalar_pairwise_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;
    let n = get_vec(ctx, op.rn as i32);

    let (op0, op1) = if size_f == 0 {
        const SM0: i32 = 2 << 6 | 2 << 4 | 2 << 2; // {0, 2, 2, 2}
        const SM1: i32 = 2 << 6 | 2 << 4 | 2 << 2 | 1; // {1, 2, 2, 2}

        let zero_n = ctx.ctx.vector_zero_upper64(n);
        let sm0_c = ctx.ctx.const_i32(SM0);
        let a = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSHUFD, &[zero_n, sm0_c]);
        let sm1_c = ctx.ctx.const_i32(SM1);
        let b = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PSHUFD, &[zero_n, sm1_c]);
        (a, b)
    } else {
        let zero = ctx.ctx.vector_zero();
        let a = ctx.ctx.add_intrinsic(Intrinsic::X86_MOVLHPS, &[n, zero]);
        let b = ctx.ctx.add_intrinsic(Intrinsic::X86_MOVHLPS, &[zero, n]);
        (a, b)
    };

    let res = emit(ctx, op0, op1);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// SSE2 vector FP pairwise op -- shuffles Rn/Rm pairs and applies `emit`.
pub fn emit_sse2_vector_pairwise_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_reg_op(ctx);
    let size_f = op.size & 1;
    let n_copy = {
        let nv = get_vec(ctx, op.rn as i32);
        ctx.ctx.copy(nv)
    };
    let m_copy = {
        let mv = get_vec(ctx, op.rm as i32);
        ctx.ctx.copy(mv)
    };

    if size_f == 0 {
        if op.is_simd64 {
            let unpck = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_UNPCKLPS, &[n_copy, m_copy]);
            let zero = ctx.ctx.vector_zero();
            let part0 = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MOVLHPS, &[unpck, zero]);
            let part1 = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_MOVHLPS, &[zero, unpck]);
            let res = emit(ctx, part0, part1);
            let d = get_vec(ctx, op.rd as i32);
            ctx.ctx.copy_to(d, res);
        } else {
            const SM0: i32 = 2 << 6 | 0 << 4 | 2 << 2; // {0, 2, 0, 2}
            const SM1: i32 = 3 << 6 | 1 << 4 | 3 << 2 | 1; // {1, 3, 1, 3}

            let sm0_c = ctx.ctx.const_i32(SM0);
            let part0 = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_SHUFPS, &[n_copy, m_copy, sm0_c]);
            let sm1_c = ctx.ctx.const_i32(SM1);
            let part1 = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_SHUFPS, &[n_copy, m_copy, sm1_c]);
            let res = emit(ctx, part0, part1);
            let d = get_vec(ctx, op.rd as i32);
            ctx.ctx.copy_to(d, res);
        }
    } else {
        let part0 = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_UNPCKLPD, &[n_copy, m_copy]);
        let part1 = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_UNPCKHPD, &[n_copy, m_copy]);
        let res = emit(ctx, part0, part1);
        let d = get_vec(ctx, op.rd as i32);
        ctx.ctx.copy_to(d, res);
    }
}

/// SSE2 vector FP across-vector op -- 4x float32 reduction.
pub fn emit_sse2_vector_across_vector_op_f(
    ctx: &mut ArmEmitterContext,
    mut emit: impl FnMut(&mut ArmEmitterContext, OperandId, OperandId) -> OperandId,
) {
    let op = read_simd_op(ctx);

    const SM0: i32 = 0 << 6 | 0 << 4 | 0 << 2; // broadcast [0]
    const SM1: i32 = 1 << 6 | 1 << 4 | 1 << 2 | 1; // broadcast [1]
    const SM2: i32 = 2 << 6 | 2 << 4 | 2 << 2 | 2; // broadcast [2]
    const SM3: i32 = 3 << 6 | 3 << 4 | 3 << 2 | 3; // broadcast [3]

    let n_copy = {
        let nv = get_vec(ctx, op.rn as i32);
        ctx.ctx.copy(nv)
    };

    let sm0_c = ctx.ctx.const_i32(SM0);
    let part0 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_SHUFPS, &[n_copy, n_copy, sm0_c]);
    let sm1_c = ctx.ctx.const_i32(SM1);
    let part1 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_SHUFPS, &[n_copy, n_copy, sm1_c]);
    let sm2_c = ctx.ctx.const_i32(SM2);
    let part2 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_SHUFPS, &[n_copy, n_copy, sm2_c]);
    let sm3_c = ctx.ctx.const_i32(SM3);
    let part3 = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_SHUFPS, &[n_copy, n_copy, sm3_c]);

    let left = emit(ctx, part0, part1);
    let right = emit(ctx, part2, part3);
    let res = emit(ctx, left, right);

    let res = ctx.ctx.vector_zero_upper96(res);
    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// SSE4.1 round-to-nearest with ties to away (used for FRINTA).
/// Read the SIMD element `size` field from either an A64 or A32 SIMD opcode.
fn read_simd_fp_size_any(ctx: &ArmEmitterContext) -> u32 {
    match ctx.curr_op.expect("no current opcode") {
        crate::translation::CurrOp::A64(_) => read_simd_op(ctx).size,
        crate::translation::CurrOp::A32Simd(_) => {
            super::inst_emit_simd_helper32::read_a32_simd(ctx).size
        }
        _ => panic!("expected A64 or A32Simd opcode"),
    }
}

pub fn emit_sse41_round_to_nearest_with_ties_to_away_op_f(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    scalar: bool,
) -> OperandId {
    let size_f = read_simd_fp_size_any(ctx) & 1;
    let rc = ctx.ctx.const_i32(x86_get_round_control(3)); // TowardsZero

    let n_copy = ctx.ctx.copy(n);

    if size_f == 0 {
        // 0x3EFFFFFF == f32::to_bits(0.5f32) - 1
        let sign_mask = if scalar {
            x86_get_scalar_i32(ctx, i32::MIN)
        } else {
            x86_get_all_elements_i32(ctx, i32::MIN)
        };
        let sign = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PAND, &[sign_mask, n_copy]);

        let value_mask = if scalar {
            x86_get_scalar_i32(ctx, 0x3EFF_FFFF)
        } else {
            x86_get_all_elements_i32(ctx, 0x3EFF_FFFF)
        };
        let biased = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_POR, &[value_mask, sign]);

        let add_inst = if scalar {
            Intrinsic::X86_ADDSS
        } else {
            Intrinsic::X86_ADDPS
        };
        let added = ctx.ctx.add_intrinsic(add_inst, &[n_copy, biased]);

        let round_inst = if scalar {
            Intrinsic::X86_ROUNDSS
        } else {
            Intrinsic::X86_ROUNDPS
        };
        ctx.ctx.add_intrinsic(round_inst, &[added, rc])
    } else {
        // 0x3FDFFFFFFFFFFFFFL == f64::to_bits(0.5f64) - 1
        let sign_mask = if scalar {
            x86_get_scalar_i64(ctx, i64::MIN)
        } else {
            x86_get_all_elements_i64(ctx, i64::MIN)
        };
        let sign = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PAND, &[sign_mask, n_copy]);

        let value_mask = if scalar {
            x86_get_scalar_i64(ctx, 0x3FDF_FFFF_FFFF_FFFF)
        } else {
            x86_get_all_elements_i64(ctx, 0x3FDF_FFFF_FFFF_FFFF)
        };
        let biased = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_POR, &[value_mask, sign]);

        let add_inst = if scalar {
            Intrinsic::X86_ADDSD
        } else {
            Intrinsic::X86_ADDPD
        };
        let added = ctx.ctx.add_intrinsic(add_inst, &[n_copy, biased]);

        let round_inst = if scalar {
            Intrinsic::X86_ROUNDSD
        } else {
            Intrinsic::X86_ROUNDPD
        };
        ctx.ctx.add_intrinsic(round_inst, &[added, rc])
    }
}

// =========================================================================
// SSE41 FP NaN-processing / max-min / rounding / recip-step helpers
// =========================================================================

/// Detect QNaN and SNaN in a vector using SSE2 comparisons.
///
/// Returns `(qNaNMask, sNaNMask)` -- either may be `OperandId::NONE` when
/// `is_qnan` is `Some(true)` (skips sNaN) or `Some(false)` (skips qNaN).
pub fn emit_sse2_vector_is_nan_op_f(
    ctx: &mut ArmEmitterContext,
    op_f: OperandId,
    is_qnan: Option<bool>,
) -> (OperandId, OperandId) {
    let size_f = read_simd_fp_size_any(ctx) & 1;

    if size_f == 0 {
        const Q_BIT: i32 = 22;
        let q_mask = x86_get_all_elements_i32(ctx, 1 << Q_BIT);

        let cond_unordered = ctx.ctx.const_i32(cmp_condition::UNORDERED_Q);
        let mask1 = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPS, &[op_f, op_f, cond_unordered]);

        let mask2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[op_f, q_mask]);
        // An integer compare, because under `FPCR.FZ` the quiet bit alone is a
        // denormal and so would equal zero.
        let mask2 = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PCMPEQD, &[mask2, q_mask]);

        let q_nan_mask = if is_qnan.is_none() || is_qnan == Some(true) {
            ctx.ctx.add_intrinsic(Intrinsic::X86_ANDPS, &[mask2, mask1])
        } else {
            OperandId::NONE
        };
        let s_nan_mask = if is_qnan.is_none() || is_qnan == Some(false) {
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_ANDNPS, &[mask2, mask1])
        } else {
            OperandId::NONE
        };
        (q_nan_mask, s_nan_mask)
    } else {
        const Q_BIT: i32 = 51;
        let q_mask = x86_get_all_elements_i64(ctx, 1i64 << Q_BIT);

        let cond_unordered = ctx.ctx.const_i32(cmp_condition::UNORDERED_Q);
        let mask1 = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_CMPPD, &[op_f, op_f, cond_unordered]);

        let mask2 = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[op_f, q_mask]);
        let mask2 = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PCMPEQQ, &[mask2, q_mask]);

        let q_nan_mask = if is_qnan.is_none() || is_qnan == Some(true) {
            ctx.ctx.add_intrinsic(Intrinsic::X86_ANDPD, &[mask2, mask1])
        } else {
            OperandId::NONE
        };
        let s_nan_mask = if is_qnan.is_none() || is_qnan == Some(false) {
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_ANDNPD, &[mask2, mask1])
        } else {
            OperandId::NONE
        };
        (q_nan_mask, s_nan_mask)
    }
}

/// FP max/min of every lane that holds no NaN.
///
/// The host returns its second operand for a pair of zeros, so combining both
/// operand orders gives `+0` for the maximum and `-0` for the minimum of `+0`
/// and `-0`. All other lanes get the same value from both, except that the host
/// passes denormals through even if `FPCR.FZ` has made them compare like zeros.
/// Multiplying by one flushes those and changes nothing else.
fn emit_ordered_max_min_op_f(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    m: OperandId,
    is_max: bool,
    size_f: u32,
) -> OperandId {
    let inst = match (is_max, size_f) {
        (true, 0) => Intrinsic::X86_MAXPS,
        (true, _) => Intrinsic::X86_MAXPD,
        (false, 0) => Intrinsic::X86_MINPS,
        (false, _) => Intrinsic::X86_MINPD,
    };
    let combine_inst = if is_max {
        Intrinsic::X86_PAND
    } else {
        Intrinsic::X86_POR
    };
    let (mul_inst, one) = if size_f == 0 {
        (Intrinsic::X86_MULPS, x86_get_all_elements_f32(ctx, 1f32))
    } else {
        (Intrinsic::X86_MULPD, x86_get_all_elements_f64(ctx, 1f64))
    };
    let nm = ctx.ctx.add_intrinsic(inst, &[n, m]);
    let mn = ctx.ctx.add_intrinsic(inst, &[m, n]);
    let res = ctx.ctx.add_intrinsic(combine_inst, &[nm, mn]);
    ctx.ctx.add_intrinsic(mul_inst, &[res, one])
}

/// FP max/min of every lane with exact NaN propagation. If `is_num`, a number wins
/// against a quiet NaN.
fn emit_exact_max_min_op_f(
    ctx: &mut ArmEmitterContext,
    mut n: OperandId,
    mut m: OperandId,
    is_max: bool,
    is_num: bool,
    size_f: u32,
) -> OperandId {
    let (blend_inst, cmp_inst) = if size_f == 0 {
        (Intrinsic::X86_BLENDVPS, Intrinsic::X86_CMPPS)
    } else {
        (Intrinsic::X86_BLENDVPD, Intrinsic::X86_CMPPD)
    };

    if is_num {
        // Replace a lone quiet NaN with the value that loses every comparison.
        let (n_q_nan, _) = emit_sse2_vector_is_nan_op_f(ctx, n, Some(true));
        let (m_q_nan, _) = emit_sse2_vector_is_nan_op_f(ctx, m, Some(true));
        let loser = match (size_f, is_max) {
            (0, true) => x86_get_all_elements_f32(ctx, f32::NEG_INFINITY),
            (0, false) => x86_get_all_elements_f32(ctx, f32::INFINITY),
            (_, true) => x86_get_all_elements_f64(ctx, f64::NEG_INFINITY),
            (_, false) => x86_get_all_elements_f64(ctx, f64::INFINITY),
        };
        let n_mask = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PANDN, &[m_q_nan, n_q_nan]);
        let m_mask = ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PANDN, &[n_q_nan, m_q_nan]);
        n = ctx.ctx.add_intrinsic(blend_inst, &[n, loser, n_mask]);
        m = ctx.ctx.add_intrinsic(blend_inst, &[m, loser, m_mask]);
    }

    // The NaN to return, in order: signaling Rn, signaling Rm, quiet Rn, quiet Rm.
    let (n_q_nan, n_s_nan) = emit_sse2_vector_is_nan_op_f(ctx, n, None);
    let (_, m_s_nan) = emit_sse2_vector_is_nan_op_f(ctx, m, Some(false));
    let take_n = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PANDN, &[m_s_nan, n_q_nan]);
    let take_n = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_POR, &[take_n, n_s_nan]);
    let nan = ctx.ctx.add_intrinsic(blend_inst, &[m, n, take_n]);
    let quiet_bit = if size_f == 0 {
        x86_get_all_elements_i32(ctx, 1 << 22)
    } else {
        x86_get_all_elements_i64(ctx, 1 << 51)
    };
    let nan = ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[nan, quiet_bit]);

    let cond_ordered = ctx.ctx.const_i32(cmp_condition::ORDERED_Q);
    let ordered = ctx.ctx.add_intrinsic(cmp_inst, &[n, m, cond_ordered]);
    let res = emit_ordered_max_min_op_f(ctx, n, m, is_max, size_f);
    ctx.ctx.add_intrinsic(blend_inst, &[nan, res, ordered])
}

/// FP max/min of every lane: `FMAX`/`FMIN`, or `FMAXNM`/`FMINNM` if `is_num`.
///
/// The code for NaNs is out of line and only runs if an operand lane that counts
/// is a NaN: the lowest one if `scalar`, else those of the vector size.
pub fn emit_max_min_op_f(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    m: OperandId,
    is_max: bool,
    is_num: bool,
    scalar: bool,
) -> OperandId {
    let op = read_simd_op(ctx);
    let size_f = op.size & 1;

    let res = ctx.ctx.allocate_local(OperandType::V128);
    let lbl_nan = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let cmp_inst = if size_f == 0 {
        Intrinsic::X86_CMPPS
    } else {
        Intrinsic::X86_CMPPD
    };
    let cond_unordered = ctx.ctx.const_i32(cmp_condition::UNORDERED_Q);
    let unordered = ctx.ctx.add_intrinsic(cmp_inst, &[n, m, cond_unordered]);
    let any = if scalar && size_f == 0 {
        ctx.ctx.vector_extract(OperandType::I32, unordered, 0)
    } else {
        let low = ctx.ctx.vector_extract(OperandType::I64, unordered, 0);
        if scalar || op.is_simd64 {
            low
        } else {
            let high = ctx.ctx.vector_extract(OperandType::I64, unordered, 1);
            ctx.ctx.bitwise_or(low, high)
        }
    };
    ctx.ctx
        .branch_if_true(lbl_nan, any, BasicBlockFrequency::Default);

    let ordered = emit_ordered_max_min_op_f(ctx, n, m, is_max, size_f);
    ctx.ctx.copy_to(res, ordered);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_nan, BasicBlockFrequency::Cold);
    let exact = emit_exact_max_min_op_f(ctx, n, m, is_max, is_num, size_f);
    ctx.ctx.copy_to(res, exact);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}

/// SSE41 scalar rounding (FRINTA/FRINTM/FRINTN/FRINTP/FRINTZ).
pub fn emit_sse41_scalar_round_op_f(ctx: &mut ArmEmitterContext, round_mode: u32) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);

    let res = if round_mode != fp_rounding_mode::TO_NEAREST_AWAY {
        let rc = ctx.ctx.const_i32(x86_get_round_control(round_mode));
        let inst = if (op.size & 1) != 0 {
            Intrinsic::X86_ROUNDSD
        } else {
            Intrinsic::X86_ROUNDSS
        };
        ctx.ctx.add_intrinsic(inst, &[n, rc])
    } else {
        emit_sse41_round_to_nearest_with_ties_to_away_op_f(ctx, n, true)
    };

    let res = if (op.size & 1) != 0 {
        ctx.ctx.vector_zero_upper64(res)
    } else {
        ctx.ctx.vector_zero_upper96(res)
    };

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// SSE41 vector rounding (FRINTA/FRINTM/FRINTN/FRINTP/FRINTZ).
pub fn emit_sse41_vector_round_op_f(ctx: &mut ArmEmitterContext, round_mode: u32) {
    let op = read_simd_op(ctx);
    let n = get_vec(ctx, op.rn as i32);

    let res = if round_mode != fp_rounding_mode::TO_NEAREST_AWAY {
        let rc = ctx.ctx.const_i32(x86_get_round_control(round_mode));
        let inst = if (op.size & 1) != 0 {
            Intrinsic::X86_ROUNDPD
        } else {
            Intrinsic::X86_ROUNDPS
        };
        ctx.ctx.add_intrinsic(inst, &[n, rc])
    } else {
        emit_sse41_round_to_nearest_with_ties_to_away_op_f(ctx, n, false)
    };

    let res = if op.is_simd64 {
        ctx.ctx.vector_zero_upper64(res)
    } else {
        res
    };

    let d = get_vec(ctx, op.rd as i32);
    ctx.ctx.copy_to(d, res);
}

/// SSE41 round to 8-bit exponent accuracy (for FRECPE/FRSQRTE fast paths, f32 only).
pub fn emit_sse41_round_32_exp8_op_f(
    ctx: &mut ArmEmitterContext,
    value: OperandId,
    scalar: bool,
) -> OperandId {
    let round_mask = if scalar {
        x86_get_scalar_i32(ctx, 0x4000)
    } else {
        x86_get_all_elements_i32(ctx, 0x4000)
    };
    let trunc_mask = if scalar {
        x86_get_scalar_i32(ctx, -0x0000_8000i32) // 0xFFFF8000 as i32
    } else {
        x86_get_all_elements_i32(ctx, -0x0000_8000i32)
    };
    let exp_mask = if scalar {
        x86_get_scalar_i32(ctx, 0x7F80_0000)
    } else {
        x86_get_all_elements_i32(ctx, 0x7F80_0000)
    };

    let o_value = value;
    let masked = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PAND, &[value, exp_mask]);
    let is_nan_inf = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PCMPEQD, &[masked, exp_mask]);

    let value = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PADDD, &[value, round_mask]);
    let value = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PAND, &[value, trunc_mask]);

    ctx.ctx
        .add_intrinsic(Intrinsic::X86_BLENDVPS, &[value, o_value, is_nan_inf])
}

/// Replace the lanes of an FRECPS/FRSQRTS result that come from `0 * inf` with
/// `default`.
///
/// That product is the only way to get a NaN from operands that are not NaN.
pub fn emit_recip_step_select_op_f(
    ctx: &mut ArmEmitterContext,
    n: OperandId,
    m: OperandId,
    res: OperandId,
    default: OperandId,
    size_f: u32,
) -> OperandId {
    let (cmp_inst, blend_inst) = if size_f == 0 {
        (Intrinsic::X86_CMPPS, Intrinsic::X86_BLENDVPS)
    } else {
        (Intrinsic::X86_CMPPD, Intrinsic::X86_BLENDVPD)
    };
    let cond_unordered = ctx.ctx.const_i32(cmp_condition::UNORDERED_Q);
    let res_nan = ctx.ctx.add_intrinsic(cmp_inst, &[res, res, cond_unordered]);
    let cond_ordered = ctx.ctx.const_i32(cmp_condition::ORDERED_Q);
    let ordered = ctx.ctx.add_intrinsic(cmp_inst, &[n, m, cond_ordered]);
    let invalid = ctx
        .ctx
        .add_intrinsic(Intrinsic::X86_PAND, &[res_nan, ordered]);
    ctx.ctx.add_intrinsic(blend_inst, &[res, default, invalid])
}

// =========================================================================
// Soft float / math helper calls
// =========================================================================

/// Comparison condition for SSE CMPPS/CMPPD instructions.
pub mod cmp_condition {
    pub const EQUAL: i32 = 0;
    pub const LESS_THAN: i32 = 1;
    pub const LESS_THAN_OR_EQUAL: i32 = 2;
    pub const UNORDERED_Q: i32 = 3;
    pub const NOT_LESS_THAN: i32 = 5;
    pub const NOT_LESS_THAN_OR_EQUAL: i32 = 6;
    pub const ORDERED_Q: i32 = 7;
}

/// Emit a JIT call to the SoftFloat routine named `name`, returning its result.
///
/// Mirrors C# `EmitSoftFloatCall`: the ARM FP operations that have no single
/// host intrinsic (`FMULX`, the `FRECPE`/`FRECPX`/`FRSQRTE` estimates, the A32
/// `*Fpscr` estimates, and the half-precision `FCVT` conversions) are evaluated
/// by the ported [`SoftFloat`](crate::instructions::soft_float) routines via
/// `extern "C"` thunks in [`soft_float::jit`](crate::instructions::soft_float::jit).
///
/// The live guest `FPCR` is packed from the native context and passed as the
/// thunk's last argument, so the routine evaluates in the guest's actual
/// rounding / flush-to-zero / default-NaN mode without depending on any
/// thread-local state. The single-vs-double precision is taken from the first
/// operand's type (the conversions encode it in `name`; the A32 `*Fpscr`
/// estimates are inherently single-precision), matching C#'s `SoftFloat32`
/// vs `SoftFloat64` selection by `op.Size`.
///
/// # Panics
///
/// Panics if `name` is not one of the supported `SoftFloat` routines.
pub fn emit_soft_float_call(
    ctx: &mut ArmEmitterContext,
    name: &str,
    args: &[OperandId],
    _size: u32,
) -> OperandId {
    use crate::instructions::soft_float::jit;

    let is_f64 = |ctx: &ArmEmitterContext| ctx.ctx.operand(args[0]).ty == OperandType::FP64;

    let (fn_ptr, ret_ty): (*const (), OperandType) = match name {
        // Half-precision conversions -- precision encoded in the name.
        "SoftFloat32_16.FPConvert" => (jit::fcvt_f32_to_f16 as *const (), OperandType::I32),
        "SoftFloat64_16.FPConvert" => (jit::fcvt_f64_to_f16 as *const (), OperandType::I32),
        "SoftFloat16_32.FPConvert" => (jit::fcvt_f16_to_f32 as *const (), OperandType::FP32),
        "SoftFloat16_64.FPConvert" => (jit::fcvt_f16_to_f64 as *const (), OperandType::FP64),
        // A32 NEON estimates -- evaluated in the fixed standard-FPSCR mode and
        // always single-precision (`VRECPE.F32` / `VRSQRTE.F32`).
        "FPRecipEstimateFpscr" => (
            jit::frecip_estimate_fpscr_f32 as *const (),
            OperandType::FP32,
        ),
        "FPRSqrtEstimateFpscr" => (
            jit::frsqrt_estimate_fpscr_f32 as *const (),
            OperandType::FP32,
        ),
        // FP-result ops -- dispatch f32/f64 on the operand type.
        "FPMulX" if is_f64(ctx) => (jit::fpmulx_f64 as *const (), OperandType::FP64),
        "FPMulX" => (jit::fpmulx_f32 as *const (), OperandType::FP32),
        "FPRecipEstimate" if is_f64(ctx) => {
            (jit::frecip_estimate_f64 as *const (), OperandType::FP64)
        }
        "FPRecipEstimate" => (jit::frecip_estimate_f32 as *const (), OperandType::FP32),
        "FPRecpX" if is_f64(ctx) => (jit::frecpx_f64 as *const (), OperandType::FP64),
        "FPRecpX" => (jit::frecpx_f32 as *const (), OperandType::FP32),
        "FPRSqrtEstimate" if is_f64(ctx) => {
            (jit::frsqrt_estimate_f64 as *const (), OperandType::FP64)
        }
        "FPRSqrtEstimate" => (jit::frsqrt_estimate_f32 as *const (), OperandType::FP32),
        other => panic!("emit_soft_float_call: unsupported SoftFloat routine {other}"),
    };

    // Operands first, then the live guest FPCR, then the native-context base
    // pointer (the JIT function's argument 0). The thunk evaluates in the
    // guest's rounding / flush-to-zero / NaN mode and writes any FPSR exception
    // flags it raises back through the context pointer.
    let fpcr = super::inst_emit_system::emit_pack_fpcr(ctx);
    let ctx_ptr = ctx.ctx.load_argument(OperandType::I64, 0);
    let mut call_args = args.to_vec();
    call_args.push(fpcr);
    call_args.push(ctx_ptr);

    emit_native_call(ctx, fn_ptr, ret_ty, &call_args)
}

/// Emit an indirect call to a native (`extern "C"`) helper function.
///
/// Centralises the function-pointer-to-address cast (the one place a raw
/// pointer becomes a JIT call target), so callers stay cast-free.
pub fn emit_native_call(
    ctx: &mut ArmEmitterContext,
    fn_ptr: *const (),
    ret_ty: OperandType,
    args: &[OperandId],
) -> OperandId {
    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx.ctx.const_i64(fn_ptr as usize as i64);
    ctx.ctx.call(fn_addr, ret_ty, args)
}

/// Emit a call to a unary math function (Abs, Floor, Ceiling, Truncate).
pub fn emit_unary_math_call(
    ctx: &mut ArmEmitterContext,
    name: &str,
    op: OperandId,
    size: u32,
) -> OperandId {
    let is_fp32 = (size & 1) == 0;

    let (fn_ptr, ret_ty) = match (name, is_fp32) {
        ("Abs", true) => (math_abs_f as *const (), OperandType::FP32),
        ("Abs", false) => (math_abs as *const (), OperandType::FP64),
        ("Ceiling", true) => (math_ceiling_f as *const (), OperandType::FP32),
        ("Ceiling", false) => (math_ceiling as *const (), OperandType::FP64),
        ("Floor", true) => (math_floor_f as *const (), OperandType::FP32),
        ("Floor", false) => (math_floor as *const (), OperandType::FP64),
        ("Truncate", true) => (math_truncate_f as *const (), OperandType::FP32),
        ("Truncate", false) => (math_truncate as *const (), OperandType::FP64),
        _ => panic!("emit_unary_math_call: unsupported method {name}"),
    };

    emit_native_call(ctx, fn_ptr, ret_ty, &[op])
}

/// Emit a call to Math.Round with a MidpointRounding mode.
pub fn emit_round_math_call(
    ctx: &mut ArmEmitterContext,
    round_mode: i32,
    op: OperandId,
    size: u32,
) -> OperandId {
    let is_fp32 = (size & 1) == 0;

    let (fn_ptr, ret_ty) = if is_fp32 {
        (math_round_f as *const (), OperandType::FP32)
    } else {
        (math_round as *const (), OperandType::FP64)
    };

    let mode = ctx.ctx.const_i32(round_mode);
    emit_native_call(ctx, fn_ptr, ret_ty, &[op, mode])
}

/// FP rounding mode constants (matching C# FPRoundingMode enum).
pub mod fp_rounding_mode {
    pub const TO_NEAREST: u32 = 0;
    pub const TOWARDS_PLUS_INFINITY: u32 = 1;
    pub const TOWARDS_MINUS_INFINITY: u32 = 2;
    pub const TOWARDS_ZERO: u32 = 3;
    pub const TO_NEAREST_AWAY: u32 = 4;
}

/// MidpointRounding constants (matching C# enumeration).
pub mod midpoint_rounding {
    pub const TO_EVEN: i32 = 0;
    pub const AWAY_FROM_ZERO: i32 = 1;
}

/// Emit rounding by the current FPCR rounding mode (FPRMode).
///
/// Dispatches to the appropriate rounding function based on the
/// runtime rounding mode read from FP flags.
pub fn emit_round_by_rmode(ctx: &mut ArmEmitterContext, op: OperandId, size: u32) -> OperandId {
    let lbl1 = ctx.ctx.label();
    let lbl2 = ctx.ctx.label();
    let lbl3 = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let rn = ctx.ctx.const_i32(fp_rounding_mode::TO_NEAREST as i32);
    let rp = ctx
        .ctx
        .const_i32(fp_rounding_mode::TOWARDS_PLUS_INFINITY as i32);
    let rm = ctx
        .ctx
        .const_i32(fp_rounding_mode::TOWARDS_MINUS_INFINITY as i32);

    let ty = if (size & 1) == 0 {
        OperandType::FP32
    } else {
        OperandType::FP64
    };
    let res = ctx.ctx.allocate_local(ty);

    let r_mode = emit_get_rounding_mode(ctx);

    // if rMode != ToNearest goto lbl1
    ctx.ctx.branch_if(
        lbl1,
        r_mode,
        rn,
        Comparison::NotEqual,
        BasicBlockFrequency::Default,
    );
    let val = emit_round_math_call(ctx, midpoint_rounding::TO_EVEN, op, size);
    ctx.ctx.copy_to(res, val);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl1, BasicBlockFrequency::Default);
    ctx.ctx.branch_if(
        lbl2,
        r_mode,
        rp,
        Comparison::NotEqual,
        BasicBlockFrequency::Default,
    );
    let val = emit_unary_math_call(ctx, "Ceiling", op, size);
    ctx.ctx.copy_to(res, val);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl2, BasicBlockFrequency::Default);
    ctx.ctx.branch_if(
        lbl3,
        r_mode,
        rm,
        Comparison::NotEqual,
        BasicBlockFrequency::Default,
    );
    let val = emit_unary_math_call(ctx, "Floor", op, size);
    ctx.ctx.copy_to(res, val);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl3, BasicBlockFrequency::Default);
    let val = emit_unary_math_call(ctx, "Truncate", op, size);
    ctx.ctx.copy_to(res, val);
    ctx.ctx.branch(lbl_end);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    res
}
