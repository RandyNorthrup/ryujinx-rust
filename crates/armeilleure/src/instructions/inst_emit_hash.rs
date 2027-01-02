// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CRC32 hash instruction emitters.
//!
//! Mirrors the C# `InstEmit` partial class for CRC32 / CRC32C instructions,
//! delegating to the PCLMULQDQ-based helper in [`inst_emit_hash_helper`].

use crate::decoders::OpCode;
use crate::translation::ArmEmitterContext;

use super::inst_emit_hash_helper::emit_crc32;
use super::inst_emit_helper::{get_int_or_zr, set_int_or_zr};

/// Size constants (log2 of byte count).
const BYTE_SIZE_LOG2: u32 = 0;
const HWORD_SIZE_LOG2: u32 = 1;
const WORD_SIZE_LOG2: u32 = 2;
const DWORD_SIZE_LOG2: u32 = 3;

/// Emit `CRC32B` (8-bit CRC32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_crc32b(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, BYTE_SIZE_LOG2, false);
}

/// Emit `CRC32H` (16-bit CRC32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_crc32h(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, HWORD_SIZE_LOG2, false);
}

/// Emit `CRC32W` (32-bit CRC32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_crc32w(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, WORD_SIZE_LOG2, false);
}

/// Emit `CRC32X` (64-bit CRC32).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_crc32x(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, DWORD_SIZE_LOG2, false);
}

/// Emit `CRC32CB` (8-bit CRC32C / Castagnoli).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_crc32cb(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, BYTE_SIZE_LOG2, true);
}

/// Emit `CRC32CH` (16-bit CRC32C / Castagnoli).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_crc32ch(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, HWORD_SIZE_LOG2, true);
}

/// Emit `CRC32CW` (32-bit CRC32C / Castagnoli).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_crc32cw(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, WORD_SIZE_LOG2, true);
}

/// Emit `CRC32CX` (64-bit CRC32C / Castagnoli).
///
/// # Panics
///
/// Panics if no current opcode is set.
pub fn emit_crc32cx(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, DWORD_SIZE_LOG2, true);
}

fn emit_crc32_call(ctx: &mut ArmEmitterContext, size: u32, castagnoli: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let OpCode::AluBinary(v) = op else {
        panic!("emit_crc32_call: expected AluBinary opcode");
    };

    let rn = v.alu.rn;
    let rm = v.rm;
    let rd = v.alu.rd;

    #[allow(clippy::cast_possible_wrap)]
    let mut n = get_int_or_zr(ctx, rn as i32);
    if size == DWORD_SIZE_LOG2 {
        // The X forms read the accumulator as Wn; the upper half of Xn is ignored.
        n = ctx.ctx.convert_i64_to_i32(n);
    }
    #[allow(clippy::cast_possible_wrap)]
    let m = get_int_or_zr(ctx, rm as i32);

    let d = emit_crc32(ctx, n, m, size, castagnoli);

    #[allow(clippy::cast_possible_wrap)]
    set_int_or_zr(ctx, rd as i32, d);
}
