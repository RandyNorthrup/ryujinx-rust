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
use crate::intermediate_repr::{BasicBlockFrequency, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_or_sp, get_int_or_zr, set_int_or_zr};
use super::inst_emit_memory_ex_helper::{
    emit_clear_exclusive, emit_load_exclusive, emit_store_exclusive,
};
use super::inst_emit_memory_helper::emit_pt_pointer_load;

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

// =========================================================================
// ARMv8.1 FEAT_LSE Atomics & ARMv8.3 FEAT_PAuth helpers
// =========================================================================

/// `PACGA` -- generic pointer authentication code (zeros destination when `PAuth` keys inactive).
pub fn emit_pacga(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::AluBinary(v) => v,
        _ => panic!("emit_pacga: expected AluBinary opcode"),
    };
    let zero = ctx.ctx.const_i64(0);
    set_int_or_zr(ctx, op.alu.rd as i32, zero);
}

/// `CAS` / `CASA` / `CASL` / `CASAL` -- atomic compare-and-swap (8/16/32/64-bit).
pub fn emit_cas(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::MemEx(v) => v,
        _ => panic!("emit_cas: expected MemEx opcode"),
    };
    let raw = op.mem.base.raw_op_code;
    let acquire = ((raw >> 22) & 1) != 0;
    let release = ((raw >> 15) & 1) != 0;
    let size = op.mem.size as i32;

    if release {
        emit_barrier(ctx);
    }

    let address = get_int_or_sp(ctx, op.mem.rn as i32);
    let address = ctx.ctx.copy(address);
    let phys_addr = emit_pt_pointer_load(ctx, address, size);

    let mut expected = get_int_or_zr(ctx, op.rs as i32);
    let mut desired = get_int_or_zr(ctx, op.mem.rt as i32);
    if size < 3 {
        expected = ctx.ctx.convert_i64_to_i32(expected);
        desired = ctx.ctx.convert_i64_to_i32(desired);
    }

    let old = match size {
        0 => ctx.ctx.compare_and_swap8(phys_addr, expected, desired),
        1 => ctx.ctx.compare_and_swap16(phys_addr, expected, desired),
        _ => ctx.ctx.compare_and_swap(phys_addr, expected, desired),
    };
    let old_out = if size < 3 {
        ctx.ctx.zero_extend32(OperandType::I64, old)
    } else {
        old
    };
    set_int_or_zr(ctx, op.rs as i32, old_out);

    if acquire {
        emit_barrier(ctx);
    }
}

/// `CASP` / `CASPA` / `CASPL` / `CASPAL` -- atomic compare-and-swap pair (32/64-bit pair).
pub fn emit_casp(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::MemEx(v) => v,
        _ => panic!("emit_casp: expected MemEx opcode"),
    };
    let raw = op.mem.base.raw_op_code;
    let acquire = ((raw >> 22) & 1) != 0;
    let release = ((raw >> 15) & 1) != 0;
    let size = op.mem.size;
    let rs = op.rs as i32;
    let rt = op.mem.rt as i32;

    if release {
        emit_barrier(ctx);
    }

    let address = get_int_or_sp(ctx, op.mem.rn as i32);
    let address = ctx.ctx.copy(address);
    let phys_addr = emit_pt_pointer_load(ctx, address, (size + 1) as i32);

    let exp_lo = get_int_or_zr(ctx, rs);
    let exp_hi = get_int_or_zr(ctx, rs + 1);
    let des_lo = get_int_or_zr(ctx, rt);
    let des_hi = get_int_or_zr(ctx, rt + 1);

    if size == 2 {
        let exp_lo32 = ctx.ctx.convert_i64_to_i32(exp_lo);
        let exp_lo64 = ctx.ctx.zero_extend32(OperandType::I64, exp_lo32);
        let shift = ctx.ctx.const_i32(32);
        let exp_hi64 = ctx.ctx.shift_left(exp_hi, shift);
        let exp64 = ctx.ctx.bitwise_or(exp_lo64, exp_hi64);

        let des_lo32 = ctx.ctx.convert_i64_to_i32(des_lo);
        let des_lo64 = ctx.ctx.zero_extend32(OperandType::I64, des_lo32);
        let des_hi64 = ctx.ctx.shift_left(des_hi, shift);
        let des64 = ctx.ctx.bitwise_or(des_lo64, des_hi64);

        let old64 = ctx.ctx.compare_and_swap(phys_addr, exp64, des64);
        let old_lo32 = ctx.ctx.convert_i64_to_i32(old64);
        let old_lo = ctx.ctx.zero_extend32(OperandType::I64, old_lo32);
        let old_hi = ctx.ctx.shift_right_ui(old64, shift);
        set_int_or_zr(ctx, rs, old_lo);
        set_int_or_zr(ctx, rs + 1, old_hi);
    } else {
        let zero = ctx.ctx.vector_zero();
        let exp_v = ctx.ctx.vector_insert(zero, exp_lo, 0);
        let exp_v = ctx.ctx.vector_insert(exp_v, exp_hi, 1);
        let des_v = ctx.ctx.vector_insert(zero, des_lo, 0);
        let des_v = ctx.ctx.vector_insert(des_v, des_hi, 1);

        let old_v = ctx.ctx.compare_and_swap(phys_addr, exp_v, des_v);
        let old_lo = ctx.ctx.vector_extract(OperandType::I64, old_v, 0);
        let old_hi = ctx.ctx.vector_extract(OperandType::I64, old_v, 1);
        set_int_or_zr(ctx, rs, old_lo);
        set_int_or_zr(ctx, rs + 1, old_hi);
    }

    if acquire {
        emit_barrier(ctx);
    }
}

#[derive(Clone, Copy)]
enum LseRmwOp {
    Swp,
    Add,
    Clr,
    Eor,
    Set,
    Smax,
    Smin,
    Umax,
    Umin,
}

fn emit_lse_rmw(ctx: &mut ArmEmitterContext, kind: LseRmwOp) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::MemEx(v) => v,
        _ => panic!("emit_lse_rmw: expected MemEx opcode"),
    };
    let raw = op.mem.base.raw_op_code;
    let acquire = ((raw >> 23) & 1) != 0;
    let release = ((raw >> 22) & 1) != 0;
    let size = op.mem.size as i32;

    if release {
        emit_barrier(ctx);
    }

    let address = get_int_or_sp(ctx, op.mem.rn as i32);
    let address = ctx.ctx.copy(address);
    let phys_addr = emit_pt_pointer_load(ctx, address, size);

    let mut rhs = get_int_or_zr(ctx, op.rs as i32);
    let val_ty = if size < 3 {
        rhs = ctx.ctx.convert_i64_to_i32(rhs);
        OperandType::I32
    } else {
        OperandType::I64
    };
    let rhs = ctx.ctx.copy(rhs);

    let init = match size {
        0 => ctx.ctx.load8(phys_addr),
        1 => ctx.ctx.load16(phys_addr),
        2 => ctx.ctx.load(OperandType::I32, phys_addr),
        _ => ctx.ctx.load(OperandType::I64, phys_addr),
    };
    let old_local = ctx.ctx.allocate_local(val_ty);
    ctx.ctx.copy_to(old_local, init);

    let lbl_loop = ctx.ctx.label();
    ctx.ctx.mark_label(lbl_loop, BasicBlockFrequency::Default);

    let old = ctx.ctx.copy(old_local);
    let new_val: OperandId = match kind {
        LseRmwOp::Swp => rhs,
        LseRmwOp::Add => ctx.ctx.add(old, rhs),
        LseRmwOp::Clr => {
            let not_rhs = ctx.ctx.bitwise_not(rhs);
            ctx.ctx.bitwise_and(old, not_rhs)
        }
        LseRmwOp::Eor => ctx.ctx.bitwise_exclusive_or(old, rhs),
        LseRmwOp::Set => ctx.ctx.bitwise_or(old, rhs),
        LseRmwOp::Smax | LseRmwOp::Smin | LseRmwOp::Umax | LseRmwOp::Umin => {
            let (lhs_cmp, rhs_cmp) = match (kind, size) {
                (LseRmwOp::Smax | LseRmwOp::Smin, 0) => (
                    ctx.ctx.sign_extend8(OperandType::I32, old),
                    ctx.ctx.sign_extend8(OperandType::I32, rhs),
                ),
                (LseRmwOp::Smax | LseRmwOp::Smin, 1) => (
                    ctx.ctx.sign_extend16(OperandType::I32, old),
                    ctx.ctx.sign_extend16(OperandType::I32, rhs),
                ),
                (LseRmwOp::Umax | LseRmwOp::Umin, 0) => (
                    ctx.ctx.zero_extend8(OperandType::I32, old),
                    ctx.ctx.zero_extend8(OperandType::I32, rhs),
                ),
                (LseRmwOp::Umax | LseRmwOp::Umin, 1) => (
                    ctx.ctx.zero_extend16(OperandType::I32, old),
                    ctx.ctx.zero_extend16(OperandType::I32, rhs),
                ),
                _ => (old, rhs),
            };
            let take_old = match kind {
                LseRmwOp::Smax => ctx.ctx.i_compare_greater(lhs_cmp, rhs_cmp),
                LseRmwOp::Smin => ctx.ctx.i_compare_less(lhs_cmp, rhs_cmp),
                LseRmwOp::Umax => ctx.ctx.i_compare_greater_ui(lhs_cmp, rhs_cmp),
                LseRmwOp::Umin => ctx.ctx.i_compare_less_ui(lhs_cmp, rhs_cmp),
                _ => unreachable!(),
            };
            ctx.ctx.conditional_select(take_old, old, rhs)
        }
    };

    let cur = match size {
        0 => ctx.ctx.compare_and_swap8(phys_addr, old, new_val),
        1 => ctx.ctx.compare_and_swap16(phys_addr, old, new_val),
        _ => ctx.ctx.compare_and_swap(phys_addr, old, new_val),
    };
    let failed = ctx.ctx.i_compare_not_equal(cur, old);
    ctx.ctx.copy_to(old_local, cur);
    ctx.ctx
        .branch_if_true(lbl_loop, failed, BasicBlockFrequency::Cold);

    let old_out = if size < 3 {
        ctx.ctx.zero_extend32(OperandType::I64, old_local)
    } else {
        ctx.ctx.copy(old_local)
    };
    set_int_or_zr(ctx, op.mem.rt as i32, old_out);

    if acquire {
        emit_barrier(ctx);
    }
}

/// `SWP` / `SWPA` / `SWPL` / `SWPAL` -- atomic swap.
pub fn emit_swp(ctx: &mut ArmEmitterContext) {
    emit_lse_rmw(ctx, LseRmwOp::Swp);
}

/// `LDADD` / `STADD` (+ A/L/AL) -- atomic add.
pub fn emit_ldadd(ctx: &mut ArmEmitterContext) {
    emit_lse_rmw(ctx, LseRmwOp::Add);
}

/// `LDCLR` / `STCLR` (+ A/L/AL) -- atomic bit clear.
pub fn emit_ldclr(ctx: &mut ArmEmitterContext) {
    emit_lse_rmw(ctx, LseRmwOp::Clr);
}

/// `LDEOR` / `STEOR` (+ A/L/AL) -- atomic exclusive-OR.
pub fn emit_ldeor(ctx: &mut ArmEmitterContext) {
    emit_lse_rmw(ctx, LseRmwOp::Eor);
}

/// `LDSET` / `STSET` (+ A/L/AL) -- atomic bit set.
pub fn emit_ldset(ctx: &mut ArmEmitterContext) {
    emit_lse_rmw(ctx, LseRmwOp::Set);
}

/// `LDSMAX` / `STSMAX` (+ A/L/AL) -- atomic signed maximum.
pub fn emit_ldsmax(ctx: &mut ArmEmitterContext) {
    emit_lse_rmw(ctx, LseRmwOp::Smax);
}

/// `LDSMIN` / `STSMIN` (+ A/L/AL) -- atomic signed minimum.
pub fn emit_ldsmin(ctx: &mut ArmEmitterContext) {
    emit_lse_rmw(ctx, LseRmwOp::Smin);
}

/// `LDUMAX` / `STUMAX` (+ A/L/AL) -- atomic unsigned maximum.
pub fn emit_ldumax(ctx: &mut ArmEmitterContext) {
    emit_lse_rmw(ctx, LseRmwOp::Umax);
}

/// `LDUMIN` / `STUMIN` (+ A/L/AL) -- atomic unsigned minimum.
pub fn emit_ldumin(ctx: &mut ArmEmitterContext) {
    emit_lse_rmw(ctx, LseRmwOp::Umin);
}
