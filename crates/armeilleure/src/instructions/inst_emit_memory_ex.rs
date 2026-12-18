// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Exclusive / ordered memory instruction emitters (A64).
//!
//! Mirrors the C# `InstEmit` partial class for CLREX, CSDB, DMB, DSB,
//! LDAR, LDAXR, LDXR, LDXP, LDAXP, PRFM, STLR, STLXR, STXR, STXP,
//! STLXP.

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::decoders::OpCode;
use crate::intermediate_repr::OperandType;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_or_sp, get_int_or_zr, set_int_or_zr};
use super::inst_emit_memory_ex_helper::{
    emit_clear_exclusive, emit_load_exclusive, emit_store_exclusive,
};

// =========================================================================
// Access type flags
// =========================================================================

#[derive(Clone, Copy)]
struct AccessType(u32);

impl AccessType {
    const ORDERED: Self = Self(1);
    const EXCLUSIVE: Self = Self(2);
    const ORDERED_EX: Self = Self(1 | 2);

    const fn is_ordered(self) -> bool {
        self.0 & 1 != 0
    }
    const fn is_exclusive(self) -> bool {
        self.0 & 2 != 0
    }
}

// =========================================================================
// Public entry points
// =========================================================================

/// `CLREX` -- clear exclusive monitor.
pub fn emit_clrex(ctx: &mut ArmEmitterContext) {
    emit_clear_exclusive(ctx);
}

/// `CSDB` -- consumption of speculative data barrier.
pub const fn emit_csdb(_ctx: &mut ArmEmitterContext) {
    // No-op.
}

/// `DMB` -- data memory barrier.
pub fn emit_dmb(ctx: &mut ArmEmitterContext) {
    emit_barrier(ctx);
}

/// `DSB` -- data synchronization barrier.
pub fn emit_dsb(ctx: &mut ArmEmitterContext) {
    emit_barrier(ctx);
}

/// `LDAR` -- load-acquire register.
pub fn emit_ldar(ctx: &mut ArmEmitterContext) {
    emit_ldr_ex(ctx, AccessType::ORDERED, false);
}

/// `LDAXR` -- load-acquire exclusive register.
pub fn emit_ldaxr(ctx: &mut ArmEmitterContext) {
    emit_ldr_ex(ctx, AccessType::ORDERED_EX, false);
}

/// `LDXR` -- load exclusive register.
pub fn emit_ldxr(ctx: &mut ArmEmitterContext) {
    emit_ldr_ex(ctx, AccessType::EXCLUSIVE, false);
}

/// `LDXP` -- load exclusive pair of registers.
pub fn emit_ldxp(ctx: &mut ArmEmitterContext) {
    emit_ldr_ex(ctx, AccessType::EXCLUSIVE, true);
}

/// `LDAXP` -- load-acquire exclusive pair of registers.
pub fn emit_ldaxp(ctx: &mut ArmEmitterContext) {
    emit_ldr_ex(ctx, AccessType::ORDERED_EX, true);
}

/// `PRFM` -- prefetch memory (no-op).
pub const fn emit_prfm(_ctx: &mut ArmEmitterContext) {
    // No-op.
}

/// `STLR` -- store-release register.
pub fn emit_stlr(ctx: &mut ArmEmitterContext) {
    emit_str_ex(ctx, AccessType::ORDERED, false);
}

/// `STLXR` -- store-release exclusive register.
pub fn emit_stlxr(ctx: &mut ArmEmitterContext) {
    emit_str_ex(ctx, AccessType::ORDERED_EX, false);
}

/// `STXR` -- store exclusive register.
pub fn emit_stxr(ctx: &mut ArmEmitterContext) {
    emit_str_ex(ctx, AccessType::EXCLUSIVE, false);
}

/// `STXP` -- store exclusive pair.
pub fn emit_stxp(ctx: &mut ArmEmitterContext) {
    emit_str_ex(ctx, AccessType::EXCLUSIVE, true);
}

/// `STLXP` -- store-release exclusive pair.
pub fn emit_stlxp(ctx: &mut ArmEmitterContext) {
    emit_str_ex(ctx, AccessType::ORDERED_EX, true);
}

// =========================================================================
// Private helpers
// =========================================================================

fn emit_ldr_ex(ctx: &mut ArmEmitterContext, acc_type: AccessType, pair: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::MemEx(v) => v,
        _ => panic!("emit_ldr_ex: expected MemEx opcode"),
    };

    let address = get_int_or_sp(ctx, op.mem.rn as i32);
    let address = ctx.ctx.copy(address);

    if pair {
        let size = op.mem.size;
        if size == 2 {
            // 32-bit pair: load 64 bits then split.
            let value = emit_load_exclusive(ctx, address, acc_type.is_exclusive(), 3);
            let value_low = ctx.ctx.convert_i64_to_i32(value);
            let value_low = ctx.ctx.zero_extend32(OperandType::I64, value_low);
            let shift = ctx.ctx.const_i32(32);
            let value_high = ctx.ctx.shift_right_ui(value, shift);

            set_int_or_zr(ctx, op.mem.rt as i32, value_low);
            set_int_or_zr(ctx, op.rt2 as i32, value_high);
        } else if size == 3 {
            // 64-bit pair: load 128 bits then extract.
            let value = emit_load_exclusive(ctx, address, acc_type.is_exclusive(), 4);
            let value_low = ctx.ctx.vector_extract(OperandType::I64, value, 0);
            let value_high = ctx.ctx.vector_extract(OperandType::I64, value, 1);

            set_int_or_zr(ctx, op.mem.rt as i32, value_low);
            set_int_or_zr(ctx, op.rt2 as i32, value_high);
        } else {
            panic!("Invalid load size of {} bytes", 1 << size);
        }
    } else {
        let value = emit_load_exclusive(ctx, address, acc_type.is_exclusive(), op.mem.size as i32);
        set_int_or_zr(ctx, op.mem.rt as i32, value);
    }

    // Load-acquire (`LDAR`/`LDAXR`/`LDAXP`) prevents subsequent accesses from
    // being reordered before the load.
    if acc_type.is_ordered() {
        emit_barrier(ctx);
    }
}

fn emit_str_ex(ctx: &mut ArmEmitterContext, acc_type: AccessType, pair: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::MemEx(v) => v,
        _ => panic!("emit_str_ex: expected MemEx opcode"),
    };

    // Store-release (`STLR`/`STLXR`/`STLXP`) ensures all prior memory accesses
    // are globally visible before the store.
    if acc_type.is_ordered() {
        emit_barrier(ctx);
    }

    let address = get_int_or_sp(ctx, op.mem.rn as i32);
    let address = ctx.ctx.copy(address);

    let t = get_int_or_zr(ctx, op.mem.rt as i32);

    if pair {
        let size = op.mem.size;
        debug_assert!(size == 2 || size == 3, "Invalid size for pairwise store");

        let t2 = get_int_or_zr(ctx, op.rt2 as i32);

        let value = if size == 2 {
            // Zero-extend low 32 bits of `Xt` so stale upper bits do not corrupt `Wt2 << 32`.
            let t_lo32 = ctx.ctx.convert_i64_to_i32(t);
            let t_lo = ctx.ctx.zero_extend32(OperandType::I64, t_lo32);
            let shift = ctx.ctx.const_i32(32);
            let shifted = ctx.ctx.shift_left(t2, shift);
            ctx.ctx.bitwise_or(t_lo, shifted)
        } else {
            let zero = ctx.ctx.vector_zero();
            let v = ctx.ctx.vector_insert(zero, t, 0);
            ctx.ctx.vector_insert(v, t2, 1)
        };

        emit_store_exclusive(
            ctx,
            address,
            value,
            acc_type.is_exclusive(),
            (size + 1) as i32,
            op.rs as i32,
            false,
        );
    } else {
        emit_store_exclusive(
            ctx,
            address,
            t,
            acc_type.is_exclusive(),
            op.mem.size as i32,
            op.rs as i32,
            false,
        );
    }

    if acc_type.is_ordered() {
        emit_barrier(ctx);
    }
}

fn emit_barrier(ctx: &mut ArmEmitterContext) {
    ctx.ctx.memory_barrier();
}
