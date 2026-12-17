// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CRC32 hash instruction emitters (A32).
//!
//! Mirrors the C# `InstEmit32` partial class for A32 CRC32 / CRC32C
//! instructions, delegating to the PCLMULQDQ-based helper in
//! [`inst_emit_hash_helper`].

#![allow(dead_code)]

use crate::decoders::OpCode32;
use crate::translation::ArmEmitterContext;

use super::inst_emit_hash_helper::emit_crc32;
use super::inst_emit_helper::{get_int_a32, set_int_a32};

const BYTE_SIZE_LOG2: u32 = 0;
const HWORD_SIZE_LOG2: u32 = 1;
const WORD_SIZE_LOG2: u32 = 2;

pub fn emit_crc32b_32(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, BYTE_SIZE_LOG2, false);
}

pub fn emit_crc32h_32(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, HWORD_SIZE_LOG2, false);
}

pub fn emit_crc32w_32(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, WORD_SIZE_LOG2, false);
}

pub fn emit_crc32cb_32(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, BYTE_SIZE_LOG2, true);
}

pub fn emit_crc32ch_32(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, HWORD_SIZE_LOG2, true);
}

pub fn emit_crc32cw_32(ctx: &mut ArmEmitterContext) {
    emit_crc32_call(ctx, WORD_SIZE_LOG2, true);
}

fn emit_crc32_call(ctx: &mut ArmEmitterContext, size: u32, castagnoli: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32() {
        OpCode32::AluReg(v) => v,
        _ => panic!("emit_crc32_call: expected AluReg opcode"),
    };

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_a32(ctx, op.alu.rn as i32);
    #[allow(clippy::cast_possible_wrap)]
    let m = get_int_a32(ctx, op.rm as i32);

    let d = emit_crc32(ctx, n, m, size, castagnoli);

    #[allow(clippy::cast_possible_wrap)]
    set_int_a32(ctx, op.alu.rd as i32, d);
}
