// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Exclusive / ordered memory instruction emitters (A32).
//!
//! Mirrors the C# `InstEmit32` partial class for CLREX, CSDB, DMB, DSB,
//! LDREX, LDREXB, LDREXD, LDREXH, LDA, LDAB, LDAEX, LDAEXB, LDAEXD,
//! LDAEXH, LDAH, STREX, STREXB, STREXD, STREXH, STL, STLB, STLEX,
//! STLEXB, STLEXD, STLEXH, STLH.

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::decoders::OpCode32;
use crate::intermediate_repr::{BasicBlockFrequency, OperandType};
use crate::state::PState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_flag, get_int_a32, set_int_a32};
use super::inst_emit_memory_ex_helper::{
    emit_clear_exclusive, emit_load_exclusive, emit_store_exclusive,
};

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
    const LOAD: u32 = 2;
    const SIGNED: u32 = 1;
    const ORDERED: u32 = 4;
    const EXCLUSIVE: u32 = 8;

    const LOAD_ZX_EX: Self = Self(Self::LOAD | Self::EXCLUSIVE);
    const LOAD_ZX_ORD: Self = Self(Self::LOAD | Self::ORDERED);
    const LOAD_ZX_ORD_EX: Self = Self(Self::LOAD | Self::ORDERED | Self::EXCLUSIVE);
    const STORE_EX: Self = Self(Self::EXCLUSIVE);
    const STORE_ORD: Self = Self(Self::ORDERED);
    const STORE_ORD_EX: Self = Self(Self::ORDERED | Self::EXCLUSIVE);

    const fn is_load(self) -> bool {
        self.0 & Self::LOAD != 0
    }
    const fn is_ordered(self) -> bool {
        self.0 & Self::ORDERED != 0
    }
    const fn is_exclusive(self) -> bool {
        self.0 & Self::EXCLUSIVE != 0
    }
}

// =========================================================================
// Public entry points
// =========================================================================

pub fn emit_clrex_32(ctx: &mut ArmEmitterContext) {
    emit_clear_exclusive(ctx);
}

pub const fn emit_csdb_32(_ctx: &mut ArmEmitterContext) {
    // No-op.
}

pub fn emit_dmb_32(ctx: &mut ArmEmitterContext) {
    emit_barrier(ctx);
}

pub fn emit_dsb_32(ctx: &mut ArmEmitterContext) {
    emit_barrier(ctx);
}

// Exclusive loads.
pub fn emit_ldrex(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, WORD_SIZE_LOG2, AccessType::LOAD_ZX_EX);
}

pub fn emit_ldrexb(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, BYTE_SIZE_LOG2, AccessType::LOAD_ZX_EX);
}

pub fn emit_ldrexd(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, DWORD_SIZE_LOG2, AccessType::LOAD_ZX_EX);
}

pub fn emit_ldrexh(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, HWORD_SIZE_LOG2, AccessType::LOAD_ZX_EX);
}

// Acquire loads.
pub fn emit_lda(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, WORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD);
}

pub fn emit_ldab(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, BYTE_SIZE_LOG2, AccessType::LOAD_ZX_ORD);
}

pub fn emit_ldaex(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, WORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD_EX);
}

pub fn emit_ldaexb(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, BYTE_SIZE_LOG2, AccessType::LOAD_ZX_ORD_EX);
}

pub fn emit_ldaexd(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, DWORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD_EX);
}

pub fn emit_ldaexh(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, HWORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD_EX);
}

pub fn emit_ldah(ctx: &mut ArmEmitterContext) {
    emit_ex_load(ctx, HWORD_SIZE_LOG2, AccessType::LOAD_ZX_ORD);
}

// Exclusive stores.
pub fn emit_strex(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, WORD_SIZE_LOG2, AccessType::STORE_EX);
}

pub fn emit_strexb(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, BYTE_SIZE_LOG2, AccessType::STORE_EX);
}

pub fn emit_strexd(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, DWORD_SIZE_LOG2, AccessType::STORE_EX);
}

pub fn emit_strexh(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, HWORD_SIZE_LOG2, AccessType::STORE_EX);
}

// Release stores.
pub fn emit_stl(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, WORD_SIZE_LOG2, AccessType::STORE_ORD);
}

pub fn emit_stlb(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, BYTE_SIZE_LOG2, AccessType::STORE_ORD);
}

pub fn emit_stlex(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, WORD_SIZE_LOG2, AccessType::STORE_ORD_EX);
}

pub fn emit_stlexb(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, BYTE_SIZE_LOG2, AccessType::STORE_ORD_EX);
}

pub fn emit_stlexd(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, DWORD_SIZE_LOG2, AccessType::STORE_ORD_EX);
}

pub fn emit_stlexh(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, HWORD_SIZE_LOG2, AccessType::STORE_ORD_EX);
}

pub fn emit_stlh(ctx: &mut ArmEmitterContext) {
    emit_ex_store(ctx, HWORD_SIZE_LOG2, AccessType::STORE_ORD);
}

// =========================================================================
// Private helpers
// =========================================================================

fn emit_ex_load(ctx: &mut ArmEmitterContext, size: i32, acc_type: AccessType) {
    let curr = ctx.curr_op.expect("no current opcode");
    let (rn, rt, rt2, immediate) = match curr {
        crate::translation::CurrOp::A32(OpCode32::MemLdEx(v)) => {
            (v.mem.rn, v.mem.rt, v.mem.rt | 1, 0)
        }
        crate::translation::CurrOp::T32(crate::decoders::OpCodeT32::MemLdEx(v)) => {
            (v.rn, v.rt, v.rt2, v.immediate)
        }
        _ => panic!("emit_ex_load: expected A32 or T32 MemLdEx opcode"),
    };

    let base_addr = get_int_a32(ctx, rn as i32);
    let address = if immediate != 0 {
        let off = ctx.ctx.const_i32(immediate);
        ctx.ctx.add(base_addr, off)
    } else {
        ctx.ctx.copy(base_addr)
    };

    let value = emit_load_exclusive(ctx, address, acc_type.is_exclusive(), size);
    if size == DWORD_SIZE_LOG2 {
        let value_low = ctx.ctx.convert_i64_to_i32(value);
        let value_low = ctx.ctx.zero_extend32(OperandType::I64, value_low);
        let shift = ctx.ctx.const_i32(32);
        let value_high = ctx.ctx.shift_right_ui(value, shift);

        // Endianness branching.
        let lbl_big_endian = ctx.ctx.label();
        let lbl_end = ctx.ctx.label();

        let e_flag = get_flag(ctx, PState::EFlag);
        ctx.ctx
            .branch_if_true(lbl_big_endian, e_flag, BasicBlockFrequency::Cold);

        // Little-endian.
        set_int_a32(ctx, rt as i32, value_low);
        set_int_a32(ctx, rt2 as i32, value_high);

        ctx.ctx.branch(lbl_end);

        ctx.ctx
            .mark_label(lbl_big_endian, BasicBlockFrequency::Cold);

        // Big-endian (swapped).
        set_int_a32(ctx, rt2 as i32, value_low);
        set_int_a32(ctx, rt as i32, value_high);

        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    } else {
        set_int_a32(ctx, rt as i32, value);
    }

    if acc_type.is_ordered() {
        emit_barrier(ctx);
    }
}

fn emit_ex_store(ctx: &mut ArmEmitterContext, size: i32, acc_type: AccessType) {
    let curr = ctx.curr_op.expect("no current opcode");
    let (rn, rt, rt2, rd, immediate) = match curr {
        crate::translation::CurrOp::A32(OpCode32::MemStEx(v)) => {
            (v.mem.rn, v.mem.rt, v.mem.rt | 1, v.rd, 0)
        }
        crate::translation::CurrOp::T32(crate::decoders::OpCodeT32::MemStEx(v)) => {
            (v.rn, v.rt, v.rt2, v.rd, v.immediate)
        }
        _ => panic!("emit_ex_store: expected A32 or T32 MemStEx opcode"),
    };

    if acc_type.is_ordered() {
        emit_barrier(ctx);
    }

    let base_addr = get_int_a32(ctx, rn as i32);
    let address = if immediate != 0 {
        let off = ctx.ctx.const_i32(immediate);
        ctx.ctx.add(base_addr, off)
    } else {
        ctx.ctx.copy(base_addr)
    };

    if size == DWORD_SIZE_LOG2 {
        let lo = get_int_a32(ctx, rt as i32);
        let lo = ctx.ctx.zero_extend32(OperandType::I64, lo);
        let hi = get_int_a32(ctx, rt2 as i32);
        let hi = ctx.ctx.zero_extend32(OperandType::I64, hi);

        // Endianness branching.
        let lbl_big_endian = ctx.ctx.label();
        let lbl_end = ctx.ctx.label();

        let e_flag = get_flag(ctx, PState::EFlag);
        ctx.ctx
            .branch_if_true(lbl_big_endian, e_flag, BasicBlockFrequency::Cold);

        // Little-endian: lo | (hi << 32).
        let shift = ctx.ctx.const_i32(32);
        let hi_shifted = ctx.ctx.shift_left(hi, shift);
        let le_result = ctx.ctx.bitwise_or(lo, hi_shifted);
        emit_store_exclusive(
            ctx,
            address,
            le_result,
            acc_type.is_exclusive(),
            size,
            rd as i32,
            true,
        );

        ctx.ctx.branch(lbl_end);

        ctx.ctx
            .mark_label(lbl_big_endian, BasicBlockFrequency::Cold);

        // Big-endian: hi | (lo << 32).
        let shift = ctx.ctx.const_i32(32);
        let lo_shifted = ctx.ctx.shift_left(lo, shift);
        let be_result = ctx.ctx.bitwise_or(hi, lo_shifted);
        emit_store_exclusive(
            ctx,
            address,
            be_result,
            acc_type.is_exclusive(),
            size,
            rd as i32,
            true,
        );

        ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
    } else {
        let value = get_int_a32(ctx, rt as i32);
        let value = ctx.ctx.zero_extend32(OperandType::I64, value);
        emit_store_exclusive(
            ctx,
            address,
            value,
            acc_type.is_exclusive(),
            size,
            rd as i32,
            true,
        );
    }

    if acc_type.is_ordered() {
        emit_barrier(ctx);
    }
}

fn emit_barrier(ctx: &mut ArmEmitterContext) {
    ctx.ctx.memory_barrier();
}
