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
use crate::intermediate_repr::{AtomicRmwOp, BasicBlockFrequency, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_or_sp, get_int_or_zr, set_int_or_zr};
use super::inst_emit_memory_ex_helper::{
    emit_clear_exclusive, emit_compiler_barrier, emit_load_exclusive, emit_store_exclusive,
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
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::System(v) => v,
        _ => panic!("emit_dmb: expected System opcode"),
    };

    // `CRm<1:0>` selects the access types: `01` is `*LD` (Load-Load and
    // Load-Store), `10` is `*ST` (Store-Store), and `11` is all of them. Only the
    // last orders Store-Load, the one pair x86-64 TSO does not.
    let load_or_store_only = matches!(op.crm & 0b11, 0b01 | 0b10);
    if cfg!(target_arch = "x86_64") && load_or_store_only {
        emit_compiler_barrier(ctx);
    } else {
        emit_barrier(ctx);
    }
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
    // being reordered before the load. Every x86-64 load already has Acquire
    // semantics in hardware, and a preceding `STLR` is an `XCHG`, which keeps the
    // RCsc Store-Load order. So only Cranelift has to be stopped from moving
    // plain loads across this one. 128-bit `LDAXP` on x86-64 needs nothing:
    // `emit_load_exclusive` emits `CompareAndSwap` (Cranelift `atomic_cas`), a
    // full fence for both the compiler and the hardware.
    let already_fenced_cas =
        cfg!(target_arch = "x86_64") && pair && acc_type.is_exclusive() && op.mem.size == 3;
    if acc_type.is_ordered() && !already_fenced_cas {
        if cfg!(target_arch = "x86_64") {
            emit_compiler_barrier(ctx);
        } else {
            emit_barrier(ctx);
        }
    }
}

fn emit_str_ex(ctx: &mut ArmEmitterContext, acc_type: AccessType, pair: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::MemEx(v) => v,
        _ => panic!("emit_str_ex: expected MemEx opcode"),
    };

    // Store-release (`STLR`/`STLXR`/`STLXP`) ensures all prior memory accesses
    // are globally visible before the store. On x86-64 TSO prior loads/stores
    // already cannot pass a store (and CAS/XCHG is a full fence).
    if acc_type.is_ordered() && !cfg!(target_arch = "x86_64") {
        emit_barrier(ctx);
    }

    let address = get_int_or_sp(ctx, op.mem.rn as i32);
    let address = ctx.ctx.copy(address);

    let t = get_int_or_zr(ctx, op.mem.rt as i32);

    // Non-exclusive `STLR` on x86-64: a single `XCHG` (`LOCK` implicit) gives
    // full RCsc Store-Release + Store-Load ordering with zero `mfence`s.
    if cfg!(target_arch = "x86_64") && acc_type.is_ordered() && !acc_type.is_exclusive() {
        debug_assert!(!pair, "non-exclusive pairwise STLR does not exist");
        let size = op.mem.size as i32;
        let phys_addr = emit_pt_pointer_load(ctx, address, size);
        let val = if size < 3 {
            ctx.ctx.convert_i64_to_i32(t)
        } else {
            t
        };
        let _ = match size {
            0 => ctx.ctx.atomic_rmw8(AtomicRmwOp::Xchg, phys_addr, val),
            1 => ctx.ctx.atomic_rmw16(AtomicRmwOp::Xchg, phys_addr, val),
            _ => ctx.ctx.atomic_rmw(AtomicRmwOp::Xchg, phys_addr, val),
        };
        return;
    }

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

    if acc_type.is_ordered() && !cfg!(target_arch = "x86_64") {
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

    if release && !cfg!(target_arch = "x86_64") {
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

    if acquire && !cfg!(target_arch = "x86_64") {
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

    if release && !cfg!(target_arch = "x86_64") {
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

    if acquire && !cfg!(target_arch = "x86_64") {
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

    if release && !cfg!(target_arch = "x86_64") {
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

    // Lower SWP / LDADD / LDCLR / LDSET / LDEOR directly to native Cranelift
    // `atomic_rmw` (single `XCHG` / `LOCK XADD` / single-block RMW) instead of
    // an IR-level multi-block CAS loop.
    let native_rmw = match kind {
        LseRmwOp::Swp => Some((AtomicRmwOp::Xchg, rhs)),
        LseRmwOp::Add => Some((AtomicRmwOp::Add, rhs)),
        // ARM `LDCLR` performs `mem = mem & !operand` and returns the old value.
        LseRmwOp::Clr => Some((AtomicRmwOp::And, ctx.ctx.bitwise_not(rhs))),
        LseRmwOp::Set => Some((AtomicRmwOp::Or, rhs)),
        LseRmwOp::Eor => Some((AtomicRmwOp::Xor, rhs)),
        LseRmwOp::Smax | LseRmwOp::Smin | LseRmwOp::Umax | LseRmwOp::Umin => None,
    };

    if let Some((rmw_op, operand)) = native_rmw {
        let old = match size {
            0 => ctx.ctx.atomic_rmw8(rmw_op, phys_addr, operand),
            1 => ctx.ctx.atomic_rmw16(rmw_op, phys_addr, operand),
            _ => ctx.ctx.atomic_rmw(rmw_op, phys_addr, operand),
        };
        let old_out = if size < 3 {
            ctx.ctx.zero_extend32(OperandType::I64, old)
        } else {
            old
        };
        set_int_or_zr(ctx, op.mem.rt as i32, old_out);

        if acquire && !cfg!(target_arch = "x86_64") {
            emit_barrier(ctx);
        }
        return;
    }

    // Min/Max LSE atomics: CAS loop without redundant `mfence`s on x86-64.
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
    let new_val: OperandId = ctx.ctx.conditional_select(take_old, old, rhs);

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

    if acquire && !cfg!(target_arch = "x86_64") {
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

#[cfg(test)]
mod tests {
    use crate::decoders::OpCodeTable;
    use crate::intermediate_repr::Instruction;
    use crate::state::{Aarch32Mode, NativeContext};
    use crate::translation::{ArmEmitterContext, CurrOp, Translator, emit_instruction};

    const RET: u32 = 0xD65F_03C0;
    const LDR_X2_X1: u32 = 0xF940_0022; // LDR X2, [X1]
    const LDR_X4_X1: u32 = 0xF940_0024; // LDR X4, [X1]
    const MOVZ_X5_1: u32 = 0xD280_0025; // MOVZ X5, #1
    const MSUB_X2_X5_X2_X4: u32 = 0x9B02_90A2; // MSUB X2, X5, X2, X4 (X4 - X5 * X2)
    const MOVZ_X4_4242: u32 = 0xD280_0004 | (0x4242 << 5); // MOVZ X4, #0x4242
    const MUL_X2_X2_X4: u32 = 0x9B04_7C42; // MUL X2, X2, X4
    const MOVZ_X4_0: u32 = 0xD280_0004; // MOVZ X4, #0
    const MOVZ_X5_0: u32 = 0xD280_0005; // MOVZ X5, #0

    /// What a barrier that never orders Store-Load is emitted as: x86-64 hardware
    /// already keeps the order, so there only the compiler is told about it.
    const LIGHT_BARRIER: Instruction = if cfg!(target_arch = "x86_64") {
        Instruction::CompilerBarrier
    } else {
        Instruction::MemoryBarrier
    };

    const fn dmb(crm: u32) -> u32 {
        0xD503_30BF | ((crm & 0xF) << 8)
    }

    const fn dsb(crm: u32) -> u32 {
        0xD503_309F | ((crm & 0xF) << 8)
    }

    const fn ldar(size: u32, rn: u32, rt: u32) -> u32 {
        (size << 30) | 0x08DF_FC00 | (rn << 5) | rt
    }

    const fn ldaxr(size: u32, rn: u32, rt: u32) -> u32 {
        (size << 30) | 0x085F_FC00 | (rn << 5) | rt
    }

    const fn ldaxp(size: u32, rn: u32, rt: u32, rt2: u32) -> u32 {
        (size << 30) | 0x087F_8000 | (rt2 << 10) | (rn << 5) | rt
    }

    const fn stlr(size: u32, rn: u32, rt: u32) -> u32 {
        (size << 30) | 0x089F_FC00 | (rn << 5) | rt
    }

    fn ir_opcodes_for(words: &[u32]) -> Vec<Instruction> {
        let table = OpCodeTable::new_a64();
        let mut ctx = ArmEmitterContext::new(0, true, false, Aarch32Mode::User, false);
        for (i, &word) in words.iter().enumerate() {
            let op = table.decode((i as u64) * 4, word);
            ctx.curr_op = Some(CurrOp::A64(op));
            emit_instruction(&mut ctx).expect("emit A64 instruction");
        }
        let cfg = ctx.ctx.into_control_flow_graph();
        let mut ops = Vec::new();
        for block_id in cfg.iter_blocks() {
            let mut op_id = cfg.block(block_id).operations_first;
            while !op_id.is_none() {
                let op = cfg.operation(op_id);
                ops.push(op.instruction);
                op_id = op.list_next;
            }
        }
        ops
    }

    /// The barriers among the IR operations emitted for the instruction `word`.
    fn ir_barriers_for(word: u32) -> Vec<Instruction> {
        let mut ops = ir_opcodes_for(&[word]);
        ops.retain(|op| {
            matches!(
                op,
                Instruction::CompilerBarrier | Instruction::MemoryBarrier
            )
        });
        ops
    }

    fn compile_tier1(
        translator: &Translator,
        code: &[u32],
    ) -> crate::translation::TranslatedFunction {
        translator
            .translate_function(0, true, |addr| {
                let idx = usize::try_from(addr / 4).ok()?;
                code.get(idx).copied()
            })
            .expect("Tier-1 translate_function")
    }

    /// Every `DMB` variant as well as `LDAR`, `LDAXR`, and 64-bit `LDAXP` must emit
    /// an explicit barrier so Cranelift's optimizer sees a memory fence. On x86-64
    /// it is a `CompilerBarrier` for all but the `DMB` variants that order
    /// Store-Load. 128-bit `LDAXP` and x86-64 `STLR` rely on `CompareAndSwap` and
    /// `AtomicRmw` respectively, which already carry fence semantics.
    #[test]
    fn ordered_loads_and_dmb_variants_emit_compiler_barrier_ir() {
        for crm in [1u32, 2, 5, 6, 9, 10, 13, 14] {
            assert_eq!(ir_barriers_for(dmb(crm)), [LIGHT_BARRIER], "DMB crm={crm}");
        }
        for crm in [3u32, 7, 11, 15] {
            assert_eq!(
                ir_barriers_for(dmb(crm)),
                [Instruction::MemoryBarrier],
                "DMB crm={crm}"
            );
        }
        // A `DSB` stays a full barrier whatever access types it names.
        for crm in [9u32, 10, 11, 15] {
            assert_eq!(
                ir_barriers_for(dsb(crm)),
                [Instruction::MemoryBarrier],
                "DSB crm={crm}"
            );
        }

        for size in 0u32..4 {
            assert_eq!(
                ir_barriers_for(ldar(size, 0, 3)),
                [LIGHT_BARRIER],
                "LDAR size={size}"
            );
            assert_eq!(
                ir_barriers_for(ldaxr(size, 0, 3)),
                [LIGHT_BARRIER],
                "LDAXR size={size}"
            );
        }

        // 32-bit pair LDAXP (64-bit total) uses a plain Load and needs a barrier.
        assert_eq!(
            ir_barriers_for(ldaxp(2, 0, 3, 6)),
            [LIGHT_BARRIER],
            "32-bit pair LDAXP"
        );

        // 64-bit pair LDAXP (128-bit total) uses CompareAndSwap (atomic_cas).
        let ldaxp_x_ops = ir_opcodes_for(&[ldaxp(3, 0, 3, 6)]);
        assert!(
            ldaxp_x_ops.contains(&Instruction::CompareAndSwap),
            "64-bit pair LDAXP must emit CompareAndSwap, got {ldaxp_x_ops:?}"
        );

        // Non-exclusive STLR on x86-64 stays on AtomicRmw(Xchg) with no barrier. It is
        // what orders a later LDAR behind it, now that LDAR itself has no MFENCE.
        #[cfg(target_arch = "x86_64")]
        {
            let stlr_ops = ir_opcodes_for(&[stlr(2, 0, 3)]);
            assert!(stlr_ops.contains(&Instruction::AtomicRmw));
            assert_eq!(ir_barriers_for(stlr(2, 0, 3)), []);
        }
    }

    /// Only the barriers that order Store-Load may cost an `MFENCE`.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn only_store_load_barriers_emit_mfence() {
        const MFENCE: [u8; 3] = [0x0F, 0xAE, 0xF0];

        let translator = Translator::new();
        for (name, inst, expected) in [
            ("LDARB", ldar(0, 0, 3), 0),
            ("LDARH", ldar(1, 0, 3), 0),
            ("LDAR W", ldar(2, 0, 3), 0),
            ("LDAR X", ldar(3, 0, 3), 0),
            ("LDAXRB", ldaxr(0, 0, 3), 0),
            ("LDAXRH", ldaxr(1, 0, 3), 0),
            ("LDAXR W", ldaxr(2, 0, 3), 0),
            ("LDAXR X", ldaxr(3, 0, 3), 0),
            ("LDAXP W", ldaxp(2, 0, 3, 6), 0),
            ("DMB ISHLD", dmb(9), 0),
            ("DMB ISHST", dmb(10), 0),
            ("DMB ISH", dmb(11), 1),
            ("DMB SY", dmb(15), 1),
            ("DSB ISH", dsb(11), 1),
        ] {
            for high_cq in [false, true] {
                let code = [inst, RET];
                let func = translator
                    .translate_function(0, high_cq, |addr| {
                        code.get(usize::try_from(addr / 4).ok()?).copied()
                    })
                    .expect("translation succeeds");
                let count = func
                    .code_bytes()
                    .windows(MFENCE.len())
                    .filter(|bytes| *bytes == MFENCE)
                    .count();
                assert_eq!(count, expected, "{name} high_cq={high_cq}");
            }
        }
    }

    /// End-to-end Tier-1 (`opt_level = "speed"`, `AliasAnalysis` enabled) test
    /// proving that Cranelift CSEs `LDR X2, [X1]; LDR X4, [X1]` when no barrier
    /// separates them (folding `(X4 - X2) * 0x4242` to `0` and dead-code
    /// eliminating `0x4242`), whereas inserting `LDAR`, `LDAXR`, `LDAXP`,
    /// `STLR`, or ANY `DMB`/`DSB` variant prevents load CSE and preserves the
    /// reload and multiply.
    #[test]
    fn tier1_alias_analysis_does_not_cse_loads_across_ldar_ldaxr_or_dmb() {
        let translator = Translator::new();

        // Control: two back-to-back plain loads from `[X1]` with no barrier.
        // Cranelift's AliasAnalysis CSEs X4 to X2, then egraph folds
        // `(X2 - 1 * X2) * 0x4242` to `0`, dead-code eliminating `0x4242`.
        let control = [
            LDR_X2_X1,
            LDR_X4_X1,
            MOVZ_X5_1,
            MSUB_X2_X5_X2_X4,
            MOVZ_X4_4242,
            MUL_X2_X2_X4,
            MOVZ_X4_0,
            MOVZ_X5_0,
            RET,
        ];
        let control_fn = compile_tier1(&translator, &control);
        assert!(
            !control_fn
                .code_bytes()
                .windows(2)
                .any(|w| w == [0x42, 0x42]),
            "sanity check: Tier-1 AliasAnalysis should CSE unbarriered duplicate loads"
        );

        let barrier_cases: &[(&str, u32, bool)] = &[
            ("LDARB", ldar(0, 0, 3), false),
            ("LDARH", ldar(1, 0, 3), false),
            ("LDAR W", ldar(2, 0, 3), false),
            ("LDAR X", ldar(3, 0, 3), false),
            ("LDAXRB", ldaxr(0, 0, 3), false),
            ("LDAXRH", ldaxr(1, 0, 3), false),
            ("LDAXR W", ldaxr(2, 0, 3), false),
            ("LDAXR X", ldaxr(3, 0, 3), false),
            ("LDAXP W", ldaxp(2, 0, 3, 6), false),
            ("LDAXP X", ldaxp(3, 0, 3, 6), false),
            ("DMB OSHLD", dmb(1), false),
            ("DMB OSHST", dmb(2), false),
            ("DMB NSHLD", dmb(5), false),
            ("DMB NSHST", dmb(6), false),
            ("DMB ISHLD", dmb(9), false),
            ("DMB ISHST", dmb(10), false),
            ("DMB ISH", dmb(11), true),
            ("DMB LD", dmb(13), false),
            ("DMB ST", dmb(14), false),
            ("DMB SY", dmb(15), true),
            ("DSB SY", dsb(15), true),
            ("STLR W", stlr(2, 0, 3), false),
        ];

        for &(name, inst, expect_mfence) in barrier_cases {
            let code = [
                LDR_X2_X1,
                inst,
                LDR_X4_X1,
                MOVZ_X5_1,
                MSUB_X2_X5_X2_X4,
                MOVZ_X4_4242,
                MUL_X2_X2_X4,
                MOVZ_X4_0,
                MOVZ_X5_0,
                RET,
            ];
            let func = compile_tier1(&translator, &code);
            let bytes = func.code_bytes();

            assert!(
                bytes.windows(2).any(|w| w == [0x42, 0x42]),
                "{name}: Tier-1 must NOT CSE second LDR [X1] across acquire/barrier"
            );

            #[cfg(target_arch = "x86_64")]
            {
                let has_mfence = bytes.windows(3).any(|w| w == [0x0F, 0xAE, 0xF0]);
                assert_eq!(
                    has_mfence, expect_mfence,
                    "{name}: unexpected x86-64 mfence presence"
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = expect_mfence;

            // Execute on a real guest buffer (16-byte aligned for 128-bit LDAXP)
            // to verify runtime correctness.
            #[repr(align(16))]
            struct AlignedMem([u8; 48]);
            let mut mem = AlignedMem([0u8; 48]);
            mem.0[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
            mem.0[8..16].copy_from_slice(&0x99AA_BBCC_DDEE_FF00u64.to_le_bytes());
            mem.0[32..40].copy_from_slice(&0xCAFE_BABE_1234_5678u64.to_le_bytes());

            let ctx = NativeContext::new();
            ctx.set_memory_base(mem.0.as_mut_ptr() as u64);
            ctx.set_x(0, 0); // [X0] = 16-byte aligned slot 0
            ctx.set_x(1, 32); // [X1] = payload slot at +32
            ctx.set_x(3, 0xDEAD_BEEF);
            // SAFETY: matching guest ABI; `ctx` and `mem` outlive the call.
            unsafe { func.execute(ctx.base_ptr()) };

            assert_eq!(
                ctx.get_x(2),
                0,
                "{name}: unmodified payload yields (X4 - X2) * 0x4242 == 0"
            );
            assert_eq!(ctx.get_x(4), 0, "{name}: cleared scratch register");
        }
    }
}
