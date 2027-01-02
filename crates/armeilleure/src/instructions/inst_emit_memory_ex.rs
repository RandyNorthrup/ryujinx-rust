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

use crate::decoders::{Block, InstName, OpCode};
use crate::intermediate_repr::{AtomicRmwOp, BasicBlockFrequency, OperandId, OperandType};
use crate::translation::ArmEmitterContext;

use super::inst_emit_alu::{emit_add, emit_and, emit_eor, emit_orr, emit_sub};
use super::inst_emit_alu_helper::get_alu_m;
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
    // plain loads across this one.
    if acc_type.is_ordered() {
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

/// Emit `block` as one atomic operation if it is nothing but an exclusive
/// read-modify-write loop, and return whether it is:
///
/// ```text
/// retry:
///     LDXR  Rt, [Rn]          ; or LDAXR
///     ADD   Rd, Rt, operand   ; or SUB, AND, ORR, EOR
///     STXR  Rs, Rd, [Rn]      ; or STLXR
///     CBNZ  Rs, retry
/// ```
///
/// Such a loop can only be left after a successful attempt, and all registers, as
/// well as the exclusive monitor, are left as that attempt leaves them.
pub fn try_emit_exclusive_rmw(ctx: &mut ArmEmitterContext, block: &Block) -> bool {
    let [
        OpCode::MemEx(load),
        alu @ (OpCode::AluImm(_) | OpCode::AluRs(_) | OpCode::AluRx(_)),
        OpCode::MemEx(store),
        OpCode::BImmCmp(branch),
    ] = block.op_codes.as_slice()
    else {
        return false;
    };
    let (rmw_op, emit_alu): (_, fn(&mut ArmEmitterContext)) = match alu.inst_name() {
        // Subtracting is adding the negated operand.
        InstName::Add => (AtomicRmwOp::Add, emit_add),
        InstName::Sub => (AtomicRmwOp::Add, emit_sub),
        InstName::And => (AtomicRmwOp::And, emit_and),
        InstName::Orr => (AtomicRmwOp::Or, emit_orr),
        InstName::Eor => (AtomicRmwOp::Xor, emit_eor),
        _ => return false,
    };

    let (rt, rn, size) = (load.mem.rt, load.mem.rn, load.mem.size);
    let (rd, rs) = (store.mem.rt, store.rs);
    let is_loop = matches!(load.mem.base.inst_name, InstName::Ldxr | InstName::Ldaxr)
        && matches!(store.mem.base.inst_name, InstName::Stxr | InstName::Stlxr)
        && branch.bimm.base.inst_name == InstName::Cbnz
        && branch.bimm.immediate as u64 == block.address
        && (store.mem.rn, store.mem.size) == (rn, size)
        && (alu.alu_rn(), alu.alu_rd()) == (rt, rd)
        && branch.rt == rs
        && alu.is_32bit() == (size < 3);
    // All attempts must use the same address and operand, and the results must not
    // depend on which registers are written first.
    let written = [rt, rd, rs];
    let is_fusible = !written.contains(&31)
        && !written.contains(&rn)
        && rs != rd
        && (matches!(alu, OpCode::AluImm(_)) || !written.contains(&alu.alu_rm()));
    if !cfg!(target_arch = "x86_64") || !is_loop || !is_fusible {
        return false;
    }

    // First, so that it does not separate the operation, which is a full barrier, from
    // a `DMB` behind the loop.
    emit_clear_exclusive(ctx);

    ctx.set_curr_op_in_block(&block.op_codes, 0);
    let address = get_int_or_sp(ctx, rn as i32);
    let phys_addr = emit_pt_pointer_load(ctx, address, size as i32);

    ctx.set_curr_op_in_block(&block.op_codes, 1);
    let mut operand = get_alu_m(ctx, false);
    if alu.inst_name() == InstName::Sub {
        operand = ctx.ctx.negate(operand);
    }
    let old = match size {
        0 => ctx.ctx.atomic_rmw8(rmw_op, phys_addr, operand),
        1 => ctx.ctx.atomic_rmw16(rmw_op, phys_addr, operand),
        _ => ctx.ctx.atomic_rmw(rmw_op, phys_addr, operand),
    };
    set_int_or_zr(ctx, rt as i32, old);
    emit_alu(ctx);

    let stored = ctx.ctx.const_i32(0);
    set_int_or_zr(ctx, rs as i32, stored);
    true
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
    #[cfg(target_arch = "x86_64")]
    use super::super::inst_emit_memory_ex_helper::full_fence_count;
    use super::try_emit_exclusive_rmw;
    use crate::decoders::{OpCodeTable, decode_single_block};
    use crate::intermediate_repr::Instruction;
    use crate::state::{Aarch32Mode, NativeContext, V128};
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
    const LDR_X2_X3: u32 = 0xF940_0062; // LDR X2, [X3]
    const LDXP_X1_X2_X0: u32 = 0xC87F_0801; // LDXP X1, X2, [X0]
    const LDR_X3_X0: u32 = 0xF940_0003; // LDR X3, [X0]
    const STR_X1_X0: u32 = 0xF900_0001; // STR X1, [X0]
    const STR_X1_X3: u32 = 0xF900_0061; // STR X1, [X3]
    const STR_X2_X4_POST_8: u32 = 0xF800_8482; // STR X2, [X4], #8
    const SWPAL_X1_X6_X0: u32 = 0xF8E1_8006; // SWPAL X1, X6, [X0]
    const SWPAL_X1_X6_X7: u32 = 0xF8E1_80E6; // SWPAL X1, X6, [X7]
    const ADD_X1_X1_1: u32 = 0x9100_0421; // ADD X1, X1, #1
    const SUBS_X5_X5_1: u32 = 0xF100_04A5; // SUBS X5, X5, #1
    const CBZ_X2_8: u32 = 0xB400_0042; // CBZ X2, .+8
    const CBZ_X2_12: u32 = 0xB400_0062; // CBZ X2, .+12
    const CBZ_X3_BACK_8: u32 = 0xB4FF_FFC3; // CBZ X3, .-8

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

    /// Every `DMB` variant as well as `LDAR`, `LDAXR`, and `LDAXP` must emit an
    /// explicit barrier so Cranelift's optimizer sees a memory fence. On x86-64 it is
    /// a `CompilerBarrier` for all but the `DMB` variants that order Store-Load, and
    /// `STLR` relies on `AtomicRmw`, which already carries fence semantics.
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

        for size in [2, 3] {
            assert_eq!(
                ir_barriers_for(ldaxp(size, 0, 3, 6)),
                [LIGHT_BARRIER],
                "LDAXP size={size}"
            );
        }

        // Non-exclusive STLR on x86-64 stays on AtomicRmw(Xchg) with no barrier. It is
        // what orders a later LDAR behind it, now that LDAR itself has no MFENCE.
        #[cfg(target_arch = "x86_64")]
        {
            let stlr_ops = ir_opcodes_for(&[stlr(2, 0, 3)]);
            assert!(stlr_ops.contains(&Instruction::AtomicRmw));
            assert_eq!(ir_barriers_for(stlr(2, 0, 3)), []);
        }
    }

    /// Only the barriers that order Store-Load may cost a full fence.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn only_store_load_barriers_emit_a_full_fence() {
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
            ("LDAXP X", ldaxp(3, 0, 3, 6), 0),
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
                let count = full_fence_count(func.code_bytes());
                assert_eq!(count, expected, "{name} high_cq={high_cq}");
            }
        }
    }

    /// A full barrier is dropped exactly where a locked instruction or another full
    /// barrier already separates all earlier accesses from all later ones.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_full_barrier_is_elided_only_right_behind_another() {
        let translator = Translator::new();
        let cases: &[(&str, &[u32], usize)] = &[
            ("atomic, DMB", &[SWPAL_X1_X6_X0, dmb(11)], 0),
            ("STLR, DMB", &[stlr(3, 0, 1), dmb(11)], 0),
            (
                "atomic, register operation, DMB",
                &[SWPAL_X1_X6_X0, ADD_X1_X1_1, dmb(11)],
                0,
            ),
            ("atomic, DMB, DSB", &[SWPAL_X1_X6_X0, dmb(11), dsb(15)], 0),
            ("DMB, DMB", &[dmb(11), dmb(15)], 1),
            ("DMB, load barrier, DMB", &[dmb(11), dmb(9), dmb(11)], 1),
            // An access behind the atomic still has to be ordered.
            (
                "atomic, store, DMB",
                &[SWPAL_X1_X6_X0, STR_X1_X3, dmb(11)],
                1,
            ),
            (
                "atomic, load, DMB",
                &[SWPAL_X1_X6_X0, LDR_X2_X3, dmb(11)],
                1,
            ),
            ("DMB, load, DMB", &[dmb(11), LDR_X2_X3, dmb(11)], 2),
            // Into the next block only if there is no other way to get there.
            (
                "DMB, CBZ, DMB",
                &[dmb(11), CBZ_X2_12, dmb(11), LDR_X2_X3],
                1,
            ),
            ("CBZ over DMB, DMB", &[CBZ_X2_8, dmb(11), dmb(11)], 2),
        ];
        for &(name, code, expected) in cases {
            for high_cq in [false, true] {
                let code = [code, &[RET]].concat();
                let func = translator
                    .translate_function(0, high_cq, |addr| {
                        code.get(usize::try_from(addr / 4).ok()?).copied()
                    })
                    .expect("translation succeeds");
                let count = full_fence_count(func.code_bytes());
                assert_eq!(count, expected, "{name} high_cq={high_cq}");
            }
        }
    }

    /// A 128-bit exclusive load must not write to memory: here that would fault.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_128_bit_exclusive_load_works_on_a_read_only_page() {
        if !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        let page_size = region::page::size();
        let mut page = region::alloc(page_size, region::Protection::READ_WRITE).unwrap();
        // SAFETY: the page is ours, writable, and larger than what is written.
        unsafe {
            let words = page.as_mut_ptr::<u64>();
            words.add(2).write(0x0123_4567_89AB_CDEF);
            words.add(3).write(0xFEDC_BA98_7654_3210);
            region::protect(words, page_size, region::Protection::READ).unwrap();
        }

        let translator = Translator::new();
        for load in [LDXP_X1_X2_X0, ldaxp(3, 0, 1, 2)] {
            for high_cq in [false, true] {
                let code = [load, RET];
                let func = translator
                    .translate_function(0, high_cq, |addr| {
                        code.get(usize::try_from(addr / 4).ok()?).copied()
                    })
                    .expect("translation succeeds");
                let ctx = NativeContext::new();
                ctx.set_memory_base(page.as_ptr::<u8>() as u64);
                ctx.set_x(0, 16);
                // SAFETY: matching guest ABI; `ctx` and `page` outlive the call.
                unsafe { func.execute(ctx.base_ptr()) };
                assert_eq!(
                    (ctx.get_x(1), ctx.get_x(2)),
                    (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
                    "{load:#010x} high_cq={high_cq}"
                );
            }
        }
    }

    /// Exactly the loops that a single operation can replace are replaced.
    #[test]
    fn exclusive_read_modify_write_loops_are_recognized() {
        const LDXR: u32 = 0x885F_7C08; // LDXR W8, [X0]
        const ADD: u32 = 0x0B01_0109; // ADD W9, W8, W1
        const STXR: u32 = 0x880A_7C09; // STXR W10, W9, [X0]
        const CBNZ: u32 = 0x35FF_FFAA; // CBNZ W10, .-12

        let fused = cfg!(target_arch = "x86_64");
        let cases = [
            ("loop", [LDXR, ADD, STXR, CBNZ], fused),
            (
                "LDAXR, STLXR",
                [LDXR | 0x8000, ADD, STXR | 0x8000, CBNZ],
                fused,
            ),
            (
                "operand from address",
                [LDXR, 0x0B00_0109, STXR, CBNZ],
                fused,
            ),
            ("LDAR", [0x88DF_FC08, ADD, STXR, CBNZ], false),
            ("loads another register", [LDXR | 1, ADD, STXR, CBNZ], false),
            (
                "stores another register",
                [LDXR, ADD, STXR ^ 2, CBNZ],
                false,
            ),
            ("other address", [LDXR, ADD, STXR | 0x40, CBNZ], false),
            ("other size", [LDXR, ADD, STXR ^ 0x4000_0000, CBNZ], false),
            ("other width", [LDXR, ADD | 0x8000_0000, STXR, CBNZ], false),
            ("other status", [LDXR, ADD, STXR, CBNZ ^ 1], false),
            ("CBZ", [LDXR, ADD, STXR, CBNZ ^ 0x0100_0000], false),
            ("other target", [LDXR, ADD, STXR, CBNZ ^ 0x20], false),
            ("ADDS", [LDXR, ADD | 0x2000_0000, STXR, CBNZ], false),
            (
                "old value as operand",
                [LDXR, 0x0B08_0109, STXR, CBNZ],
                false,
            ),
            (
                "new value as operand",
                [LDXR, 0x0B09_0109, STXR, CBNZ],
                false,
            ),
            ("status as operand", [LDXR, 0x0B0A_0109, STXR, CBNZ], false),
            (
                "overwrites the address",
                [LDXR, 0x0B01_0100, 0x880A_7C00, CBNZ],
                false,
            ),
        ];
        let table = OpCodeTable::new_a64();
        for (name, code, expected) in cases {
            let block = decode_single_block(&table, 0, code.len(), |addr| {
                code.get(usize::try_from(addr / 4).ok()?).copied()
            });
            let mut ctx = ArmEmitterContext::new(0, true, false, Aarch32Mode::User, false);
            assert_eq!(try_emit_exclusive_rmw(&mut ctx, &block), expected, "{name}");
        }
    }

    /// Updates of the same memory from several threads must all take effect, whether
    /// they are single operations or actual exclusive loops.
    #[test]
    fn exclusive_read_modify_writes_from_several_threads_are_atomic() {
        use std::sync::atomic::AtomicU64;

        #[repr(align(16))]
        struct Counters([AtomicU64; 2]);

        const ITERATIONS: u64 = 20_000;
        const SUBS_X5_X5_1_B_NE: [u32; 2] = [SUBS_X5_X5_1, 0x5400_0001];

        // All add X1 to the first counter, the last two also X2 to the second.
        let bodies: [&[u32]; 4] = [
            // Fused: LDXR X8, [X0]; ADD X9, X8, X1; STXR W10, X9, [X0]; CBNZ W10, .-12
            &[0xC85F_7C08, 0x8B01_0109, 0xC80A_7C09, 0x35FF_FFAA],
            // The same with a NOP in between.
            &[
                0xC85F_7C08,
                0x8B01_0109,
                0xD503_201F,
                0xC80A_7C09,
                0x35FF_FF8A,
            ],
            // LDXP X8, X9, [X0]; ADD X8, X8, X1; ADD X9, X9, X2;
            // STXP W10, X8, X9, [X0]; CBNZ W10, .-16
            &[
                0xC87F_2408,
                0x8B01_0108,
                0x8B02_0129,
                0xC82A_2408,
                0x35FF_FF8A,
            ],
            &[
                0xC87F_A408,
                0x8B01_0108,
                0x8B02_0129,
                0xC82A_A408,
                0x35FF_FF8A,
            ],
        ];
        for high_cq in [false, true] {
            let counters = Counters([AtomicU64::new(0), AtomicU64::new(0)]);
            let translator = Translator::new();
            std::thread::scope(|scope| {
                for body in bodies {
                    let (translator, counters) = (&translator, &counters);
                    scope.spawn(move || {
                        let mut code = [body, &SUBS_X5_X5_1_B_NE, &[RET]].concat();
                        let branch = body.len() + 1;
                        let back = u32::try_from(branch).unwrap().wrapping_neg() & 0x7_FFFF;
                        code[branch] |= back << 5;
                        let func = translator
                            .translate_function(0, high_cq, |addr| {
                                code.get(usize::try_from(addr / 4).ok()?).copied()
                            })
                            .expect("translation succeeds");
                        let ctx = NativeContext::new();
                        ctx.set_memory_base(std::ptr::from_ref(counters) as u64);
                        ctx.set_x(1, 3);
                        ctx.set_x(2, 5);
                        ctx.set_x(5, ITERATIONS);
                        // SAFETY: matching guest ABI; `ctx` and `counters` outlive the
                        // call.
                        unsafe { func.execute(ctx.base_ptr()) };
                        assert_eq!(ctx.get_x(5), 0);
                    });
                }
            });
            let totals = counters.0.map(AtomicU64::into_inner);
            assert_eq!(
                totals,
                [4 * 3 * ITERATIONS, 2 * 5 * ITERATIONS],
                "high_cq={high_cq}"
            );
        }
    }

    /// The store-buffer litmus test on real host threads: each thread publishes an
    /// increasing value and then reads what the other one has published. With a
    /// Store-Load barrier in between they can never both miss the other's value.
    #[test]
    fn full_barriers_order_an_earlier_store_before_a_later_load() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicU64, Ordering};

        const ITERATIONS: usize = 50_000;
        // Word offsets of the two published values, 256 bytes apart, of a private
        // word per thread, and of the threads' logs of what they read.
        const PUBLISHED: [usize; 2] = [0, 32];
        const PRIVATE: [usize; 2] = [64, 96];
        const LOGS: [usize; 2] = [128, 128 + ITERATIONS];

        // X0 = own value, X3 = other thread's value, X4 = log, X7 = private word.
        let cases: &[(&str, &[u32])] = &[
            ("STR, DMB ISH", &[STR_X1_X0, dmb(11)]),
            ("STR, DSB SY", &[STR_X1_X0, dsb(15)]),
            ("SWPAL, DMB ISH", &[SWPAL_X1_X6_X0, dmb(11)]),
            (
                "SWPAL elsewhere, STR, DMB ISH",
                &[SWPAL_X1_X6_X7, STR_X1_X0, dmb(11)],
            ),
        ];
        for &(name, publish) in cases {
            for high_cq in [false, true] {
                let mut code = vec![ADD_X1_X1_1];
                code.extend_from_slice(publish);
                code.extend_from_slice(&[LDR_X2_X3, STR_X2_X4_POST_8, SUBS_X5_X5_1]);
                // B.NE back to the start.
                let back = u32::try_from(code.len()).unwrap().wrapping_neg() & 0x7_FFFF;
                code.extend_from_slice(&[0x5400_0001 | (back << 5), RET]);

                let translator = Translator::new();
                let func = translator
                    .translate_function(0, high_cq, |addr| {
                        code.get(usize::try_from(addr / 4).ok()?).copied()
                    })
                    .expect("translation succeeds");

                let memory: Vec<AtomicU64> = std::iter::repeat_with(AtomicU64::default)
                    .take(LOGS[1] + ITERATIONS)
                    .collect();
                let start = Barrier::new(2);
                std::thread::scope(|scope| {
                    for thread in 0..2 {
                        let (memory, start, func) = (&memory, &start, &func);
                        scope.spawn(move || {
                            let address = |word: usize| word as u64 * 8;
                            let ctx = NativeContext::new();
                            ctx.set_memory_base(memory.as_ptr() as u64);
                            ctx.set_x(0, address(PUBLISHED[thread]));
                            ctx.set_x(3, address(PUBLISHED[1 - thread]));
                            ctx.set_x(4, address(LOGS[thread]));
                            ctx.set_x(5, ITERATIONS as u64);
                            ctx.set_x(7, address(PRIVATE[thread]));
                            start.wait();
                            // SAFETY: matching guest ABI; `ctx` and `memory` outlive the
                            // call, which stays within `memory`.
                            unsafe { func.execute(ctx.base_ptr()) };
                        });
                    }
                });

                let log = |thread: usize| &memory[LOGS[thread]..][..ITERATIONS];
                for (i, seen) in log(0).iter().enumerate() {
                    // Thread 0 published `i + 1` and then missed `seen + 1`, so thread 1
                    // must have found `i + 1` after publishing that.
                    let seen = usize::try_from(seen.load(Ordering::Relaxed)).unwrap();
                    if let Some(other) = log(1).get(seen) {
                        assert!(
                            other.load(Ordering::Relaxed) > i as u64,
                            "{name} high_cq={high_cq}: both threads missed a store"
                        );
                    }
                }
            }
        }
    }

    /// A loop polling behind `YIELD` or `WFE` sees the store it waits for, and the
    /// host call behind the hint leaves every guest register alone.
    #[test]
    fn a_spin_wait_hint_keeps_polling_and_clobbers_nothing() {
        use std::sync::atomic::{AtomicU64, Ordering};

        for hint in [0xD503_203F, 0xD503_205F] {
            for high_cq in [false, true] {
                let code = [LDR_X3_X0, hint, CBZ_X3_BACK_8, hint, RET];
                let translator = Translator::new();
                let func = translator
                    .translate_function(0, high_cq, |addr| {
                        code.get(usize::try_from(addr / 4).ok()?).copied()
                    })
                    .expect("translation succeeds");

                let flag = AtomicU64::new(0);
                let ctx = NativeContext::new();
                ctx.set_memory_base(flag.as_ptr() as u64);
                for reg in 1..31 {
                    ctx.set_x(reg, 0x0101_0101_0101_0101 * reg as u64);
                    ctx.set_v(reg, V128::from_u64(reg as u64, !0));
                }
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        flag.store(7, Ordering::Release);
                    });
                    // SAFETY: matching guest ABI; `ctx` and `flag` outlive the call, which
                    // accesses only `flag`.
                    unsafe { func.execute(ctx.base_ptr()) };
                });
                assert_eq!(ctx.get_x(3), 7);
                for reg in (1..31).filter(|&reg| reg != 3) {
                    assert_eq!(ctx.get_x(reg), 0x0101_0101_0101_0101 * reg as u64);
                    let v = V128::from_u64(reg as u64, !0);
                    assert_eq!(ctx.get_v(reg), v);
                }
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

        for &(name, inst, expect_fence) in barrier_cases {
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
                let has_fence = full_fence_count(bytes) != 0;
                assert_eq!(
                    has_fence, expect_fence,
                    "{name}: unexpected x86-64 full fence presence"
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = expect_fence;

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
