// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory instruction emitters (A32).
//!
//! Mirrors the C# `InstEmit32` partial class for LDM, LDR, LDRB, LDRD,
//! LDRH, LDRSB, LDRSH, STM, STR, STRB, STRD, STRH, ADR.

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::decoders::{OpCode32, OpCodeT16, OpCodeT32};
use crate::intermediate_repr::{BasicBlockFrequency, OperandId};
use crate::state::{PState, RegisterAlias};
use crate::translation::{ArmEmitterContext, CurrOp};

use super::inst_emit_helper::{get_flag, get_int_a32, get_int_a32_aligned_pc, set_int_a32};
use super::inst_emit_memory_helper::{emit_load_sx32, emit_load_zx, emit_store, get_mem_m};

// =========================================================================
// Size constants
// =========================================================================

const BYTE_SIZE_LOG2: i32 = 0;
const HWORD_SIZE_LOG2: i32 = 1;
const WORD_SIZE_LOG2: i32 = 2;
const DWORD_SIZE_LOG2: i32 = 3;

// =========================================================================
// Access type flags
// =========================================================================

#[derive(Clone, Copy)]
struct AccessType(u32);

impl AccessType {
    const STORE: Self = Self(0);
    const SIGNED: Self = Self(1);
    const LOAD: Self = Self(2);

    const LOAD_ZX: Self = Self(2);
    const LOAD_SX: Self = Self(2 | 1);

    const fn is_load(self) -> bool {
        self.0 & Self::LOAD.0 != 0
    }
    const fn is_signed(self) -> bool {
        self.0 & Self::SIGNED.0 != 0
    }
}

// =========================================================================
// Public entry points
// =========================================================================

/// Extract `(rn, register_mask, offset, post_offset)` from an A32/T16/T32
/// load/store-multiple opcode.
fn extract_mem_mult_fields(curr: &CurrOp) -> (u32, u32, i32, i32) {
    match curr {
        CurrOp::A32(OpCode32::MemMult(v)) => (v.rn, v.register_mask, v.offset, v.post_offset),
        CurrOp::T16(OpCodeT16::MemMult(v)) => (v.rn, v.register_mask, v.offset, v.post_offset),
        CurrOp::T16(OpCodeT16::MemStack(v)) => (v.rn(), v.register_mask, v.offset, v.post_offset),
        CurrOp::T32(OpCodeT32::MemMult(v)) => (v.rn, v.register_mask, v.offset, v.post_offset),
        _ => panic!("extract_mem_mult_fields: expected A32/T16/T32 MemMult opcode"),
    }
}

/// `LDM` / `POP` - load multiple registers.
pub fn emit_ldm(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let (rn, register_mask, base_offset, post_offset) = extract_mem_mult_fields(&curr);

    let n = get_int_a32(ctx, rn as i32);
    let off = ctx.ctx.const_i32(base_offset);
    let base_address = ctx.ctx.add(n, off);

    let writes_to_pc = (register_mask & (1 << RegisterAlias::AARCH32_PC)) != 0;
    let write_back = post_offset != 0 && (rn != RegisterAlias::AARCH32_PC as u32 || !writes_to_pc);

    if write_back {
        let post_off = ctx.ctx.const_i32(post_offset);
        let wb_val = ctx.ctx.add(n, post_off);
        set_int_a32(ctx, rn as i32, wb_val);
    }

    let mut mask = register_mask;
    let mut offset = 0i32;
    let mut register = 0i32;

    while mask != 0 {
        if mask & 1 != 0 {
            let off = ctx.ctx.const_i32(offset);
            let address = ctx.ctx.add(base_address, off);
            emit_load_zx(ctx, address, register, WORD_SIZE_LOG2);
            offset += 4;
        }
        mask >>= 1;
        register += 1;
    }
}

pub fn emit_ldr_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, WORD_SIZE_LOG2, AccessType::LOAD_ZX);
}

pub fn emit_ldrb_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, BYTE_SIZE_LOG2, AccessType::LOAD_ZX);
}

pub fn emit_ldrd_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, DWORD_SIZE_LOG2, AccessType::LOAD_ZX);
}

pub fn emit_ldrh_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, HWORD_SIZE_LOG2, AccessType::LOAD_ZX);
}

pub fn emit_ldrsb_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, BYTE_SIZE_LOG2, AccessType::LOAD_SX);
}

pub fn emit_ldrsh_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, HWORD_SIZE_LOG2, AccessType::LOAD_SX);
}

/// `STM` / `PUSH` - store multiple registers.
pub fn emit_stm(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let (rn, register_mask, base_offset, post_offset) = extract_mem_mult_fields(&curr);

    let n = get_int_a32(ctx, rn as i32);
    let n_copy = ctx.ctx.copy(n);

    let off = ctx.ctx.const_i32(base_offset);
    let base_address = ctx.ctx.add(n_copy, off);

    let mut mask = register_mask;
    let mut offset = 0i32;
    let mut register = 0i32;

    while mask != 0 {
        if mask & 1 != 0 {
            let off = ctx.ctx.const_i32(offset);
            let address = ctx.ctx.add(base_address, off);
            emit_store(ctx, address, register, WORD_SIZE_LOG2);

            // Emit write-back after the first write.
            if offset == 0 && post_offset != 0 {
                let post_off = ctx.ctx.const_i32(post_offset);
                let wb_val = ctx.ctx.add(n_copy, post_off);
                set_int_a32(ctx, rn as i32, wb_val);
            }

            offset += 4;
        }
        mask >>= 1;
        register += 1;
    }
}

pub fn emit_str_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, WORD_SIZE_LOG2, AccessType::STORE);
}

pub fn emit_strb_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, BYTE_SIZE_LOG2, AccessType::STORE);
}

pub fn emit_strd_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, DWORD_SIZE_LOG2, AccessType::STORE);
}

pub fn emit_strh_32(ctx: &mut ArmEmitterContext) {
    emit_load_or_store(ctx, HWORD_SIZE_LOG2, AccessType::STORE);
}

/// `ADR` (A32) -- compute address from immediate.
pub fn emit_adr_32(ctx: &mut ArmEmitterContext) {
    // A32 ADR: IOpCode32Adr provides Rd and Immediate.
    // In Rust, the decoder may represent this differently.
    // For T16, it's OpCodeT16::Adr.
    let curr = ctx.curr_op.expect("no current opcode");

    match &curr {
        crate::translation::CurrOp::T16(OpCodeT16::Adr(v)) => {
            let val = ctx.ctx.const_i32(v.immediate);
            set_int_a32(ctx, v.rd as i32, val);
        }
        _ => {
            // A32 ADR may be decoded as ALU-with-PC variant.
            // NOTE: Handle A32 ADR opcode variant when decoder supports it.
            panic!("emit_adr_32: unexpected opcode variant for ADR");
        }
    }
}

// =========================================================================
// Private helpers
// =========================================================================

/// Core load/store dispatch for A32 / Thumb memory instructions.
fn emit_load_or_store(ctx: &mut ArmEmitterContext, size: i32, acc_type: AccessType) {
    // Extract common fields from the memory opcode.
    let curr = ctx.curr_op.expect("no current opcode");
    let (rn, rt, rt2, index, add, w_back) = extract_mem_fields(&curr);

    let n = get_int_a32_aligned_pc(ctx, rn as i32);
    let n_copy = ctx.ctx.copy(n);

    let m = get_mem_m(ctx, false);

    let temp = if index || w_back {
        if add {
            ctx.ctx.add(n_copy, m)
        } else {
            ctx.ctx.subtract(n_copy, m)
        }
    } else {
        OperandId::NONE
    };

    if w_back {
        set_int_a32(ctx, rn as i32, temp);
    }

    let address = if index { temp } else { n_copy };

    if acc_type.is_load() {
        if size == DWORD_SIZE_LOG2 {
            emit_dword_load(ctx, address, rt as i32, rt2 as i32, acc_type);
        } else if acc_type.is_signed() {
            emit_load_sx32(ctx, address, rt as i32, size);
        } else {
            emit_load_zx(ctx, address, rt as i32, size);
        }
    } else if size == DWORD_SIZE_LOG2 {
        emit_dword_store(ctx, address, rt as i32, rt2 as i32);
    } else {
        emit_store(ctx, address, rt as i32, size);
    }
}

/// Emit a double-word load with endianness branching.
fn emit_dword_load(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    rt: i32,
    rt2: i32,
    acc_type: AccessType,
) {
    let lbl_big_endian = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let e_flag = get_flag(ctx, PState::EFlag);
    ctx.ctx
        .branch_if_true(lbl_big_endian, e_flag, BasicBlockFrequency::Cold);

    // Little-endian path.
    emit_single_load(ctx, address, rt, 0, WORD_SIZE_LOG2, acc_type);
    emit_single_load(ctx, address, rt2, 4, WORD_SIZE_LOG2, acc_type);

    ctx.ctx.branch(lbl_end);

    ctx.ctx
        .mark_label(lbl_big_endian, BasicBlockFrequency::Cold);

    // Big-endian path (swapped register order).
    emit_single_load(ctx, address, rt2, 0, WORD_SIZE_LOG2, acc_type);
    emit_single_load(ctx, address, rt, 4, WORD_SIZE_LOG2, acc_type);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}

/// Emit a double-word store with endianness branching.
fn emit_dword_store(ctx: &mut ArmEmitterContext, address: OperandId, rt: i32, rt2: i32) {
    let lbl_big_endian = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let e_flag = get_flag(ctx, PState::EFlag);
    ctx.ctx
        .branch_if_true(lbl_big_endian, e_flag, BasicBlockFrequency::Cold);

    // Little-endian path.
    emit_single_store(ctx, address, rt, 0, WORD_SIZE_LOG2);
    emit_single_store(ctx, address, rt2, 4, WORD_SIZE_LOG2);

    ctx.ctx.branch(lbl_end);

    ctx.ctx
        .mark_label(lbl_big_endian, BasicBlockFrequency::Cold);

    // Big-endian path.
    emit_single_store(ctx, address, rt2, 0, WORD_SIZE_LOG2);
    emit_single_store(ctx, address, rt, 4, WORD_SIZE_LOG2);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}

fn emit_single_load(
    ctx: &mut ArmEmitterContext,
    base: OperandId,
    rt: i32,
    offs: i32,
    size: i32,
    acc_type: AccessType,
) {
    let off = ctx.ctx.const_i32(offs);
    let addr = ctx.ctx.add(base, off);
    if acc_type.is_signed() {
        emit_load_sx32(ctx, addr, rt, size);
    } else {
        emit_load_zx(ctx, addr, rt, size);
    }
}

fn emit_single_store(ctx: &mut ArmEmitterContext, base: OperandId, rt: i32, offs: i32, size: i32) {
    let off = ctx.ctx.const_i32(offs);
    let addr = ctx.ctx.add(base, off);
    emit_store(ctx, addr, rt, size);
}

/// Extract common memory fields from an A32 / T16 / T32 memory opcode.
fn extract_mem_fields(curr: &CurrOp) -> (u32, u32, u32, bool, bool, bool) {
    match curr {
        CurrOp::A32(op) => match op {
            OpCode32::MemImm(v) => (
                v.mem.rn,
                v.mem.rt,
                v.mem.rt | 1,
                v.mem.index,
                v.mem.add,
                v.mem.w_back,
            ),
            OpCode32::MemImm8(v) => (
                v.mem.rn,
                v.mem.rt,
                v.mem.rt | 1,
                v.mem.index,
                v.mem.add,
                v.mem.w_back,
            ),
            OpCode32::MemReg(v) => (
                v.mem.rn,
                v.mem.rt,
                v.mem.rt | 1,
                v.mem.index,
                v.mem.add,
                v.mem.w_back,
            ),
            OpCode32::MemRsImm(v) => (
                v.mem.rn,
                v.mem.rt,
                v.mem.rt | 1,
                v.mem.index,
                v.mem.add,
                v.mem.w_back,
            ),
            _ => panic!("extract_mem_fields: unexpected A32 opcode variant"),
        },
        CurrOp::T16(op) => match op {
            OpCodeT16::MemImm5(v) => (v.rn, v.rt, v.rt | 1, v.index(), v.add(), v.w_back()),
            OpCodeT16::MemLit(v) => (v.rn(), v.rt, v.rt | 1, v.index(), v.add(), v.w_back()),
            OpCodeT16::MemReg(v) => (v.rn, v.rt, v.rt | 1, v.index(), v.add(), v.w_back()),
            OpCodeT16::MemSp(v) => (v.rn(), v.rt, v.rt | 1, v.index(), v.add(), v.w_back()),
            _ => panic!("extract_mem_fields: unexpected T16 opcode variant"),
        },
        CurrOp::T32(op) => match op {
            OpCodeT32::MemImm8(v) => (v.rn, v.rt, v.rt | 1, v.index, v.add, v.w_back),
            OpCodeT32::MemImm12(v) => (v.rn, v.rt, v.rt | 1, v.index(), v.add(), v.w_back()),
            OpCodeT32::MemImm8D(v) => (v.rn, v.rt, v.rt2, v.index, v.add, v.w_back),
            OpCodeT32::MemRsImm(v) => (v.rn, v.rt, v.rt | 1, v.index(), v.add(), v.w_back()),
            _ => panic!("extract_mem_fields: unexpected T32 opcode variant"),
        },
        _ => panic!("extract_mem_fields: unexpected CurrOp variant"),
    }
}
