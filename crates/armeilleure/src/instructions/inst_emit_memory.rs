// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory instruction emitters (A64).
//!
//! Mirrors the C# `InstEmit` partial class for ADR, ADRP, LDR, LDRS,
//! LDP, STR, STP, `LDR_Literal`.

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::decoders::OpCode;
use crate::intermediate_repr::OperandId;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_extended_m, get_int_or_sp, set_int_or_sp, set_int_or_zr};
use super::inst_emit_memory_helper::{emit_load_sx32, emit_load_sx64, emit_load_zx, emit_store};

// =========================================================================
// Public entry points
// =========================================================================

/// `ADR` -- compute address relative to PC.
pub fn emit_adr(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::Adr(v) => v,
        _ => panic!("emit_adr: expected Adr opcode"),
    };

    let addr = op.base.address.wrapping_add(op.immediate as u64);
    let val = ctx.ctx.const_i64(addr as i64);
    set_int_or_zr(ctx, op.rd as i32, val);
}

/// `ADRP` -- compute page address relative to PC.
pub fn emit_adrp(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::Adr(v) => v,
        _ => panic!("emit_adrp: expected Adr opcode"),
    };

    let address = (op.base.address & !0xFFF).wrapping_add((op.immediate as u64) << 12);
    let val = ctx.ctx.const_i64(address as i64);
    set_int_or_zr(ctx, op.rd as i32, val);
}

/// `LDR` -- load register (unsigned offset / register / immediate).
pub fn emit_ldr(ctx: &mut ArmEmitterContext) {
    emit_ldr_inner(ctx, false);
}

/// `LDRS` -- load register with sign extension.
pub fn emit_ldrs(ctx: &mut ArmEmitterContext) {
    emit_ldr_inner(ctx, true);
}

/// `LDR` (literal) -- load from PC-relative address.
pub fn emit_ldr_literal(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");

    // C# `Ldr_Literal` reads the shared `IOpCodeLit` interface, implemented by
    // both the integer `OpCodeMemLit` and the SIMD/FP `OpCodeSimdMemLit`. The
    // SIMD literal load never sign-extends and is not a prefetch; `emit_load_zx`
    // routes it to the vector register file via `is_simd`.
    let (prefetch, signed, immediate, rt, size) = match curr.as_a64() {
        OpCode::MemLit(v) => (v.prefetch, v.signed, v.immediate, v.rt, v.size),
        OpCode::SimdMemLit(v) => (v.prefetch, false, v.immediate, v.rt, v.size),
        _ => panic!("emit_ldr_literal: expected MemLit or SimdMemLit opcode"),
    };

    if prefetch {
        return;
    }

    let imm = ctx.ctx.const_i64(immediate);

    if signed {
        emit_load_sx64(ctx, imm, rt as i32, size as i32);
    } else {
        emit_load_zx(ctx, imm, rt as i32, size as i32);
    }
}

/// `LDP` -- load pair of registers.
/// `LDP` -- load pair of registers (integer or SIMD/FP).
///
/// As [`emit_stp`], the integer (`MemPair`) and SIMD/FP (`SimdMemPair`) forms
/// share `InstName::Ldp`. Only the integer form sign-extends (`LDPSW`); SIMD
/// loads the full vector register (the extension is ignored on the vector path),
/// so `extend64` is `false` for `SimdMemPair`.
pub fn emit_ldp(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let (extend64, size, rt, rt2, rn, immediate, wback, post_idx) = match curr.as_a64() {
        OpCode::MemPair(v) => (
            v.mem.extend64,
            v.mem.size as i32,
            v.mem.rt as i32,
            v.rt2 as i32,
            v.mem.rn,
            v.immediate,
            v.wback,
            v.post_idx,
        ),
        OpCode::SimdMemPair(v) => (
            false,
            v.mem.size as i32,
            v.mem.rt as i32,
            v.rt2 as i32,
            v.mem.rn,
            v.immediate,
            v.wback,
            v.post_idx,
        ),
        other => panic!(
            "emit_ldp: expected MemPair or SimdMemPair opcode at {:#x} (raw {:#010x}, {:?})",
            other.address(),
            other.raw_op_code(),
            other.inst_name()
        ),
    };

    let address = get_address_pair(ctx, rn, immediate, post_idx, 0);
    let address2 = get_address_pair(ctx, rn, immediate, post_idx, 1i64 << size);

    if extend64 {
        emit_load_sx64(ctx, address, rt, size);
        emit_load_sx64(ctx, address2, rt2, size);
    } else {
        emit_load_zx(ctx, address, rt, size);
        emit_load_zx(ctx, address2, rt2, size);
    }

    emit_wback_if_needed_pair(ctx, rn, address, wback, post_idx, immediate);
}

/// `STR` -- store register (integer or SIMD/FP).
///
/// The integer and SIMD/FP forms share `InstName::Str` but decode to
/// `MemImm`/`MemReg` and `SimdMemImm`/`SimdMemReg` respectively. `emit_store`
/// picks integer vs vector from the current opcode, so the only differences are
/// the address computation (immediate vs register offset) and write-back, which
/// are extracted explicitly below (register-offset forms have no write-back).
pub fn emit_str(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let MemOperand {
        rt,
        size,
        rn,
        address,
        wback,
        post_idx,
        immediate,
    } = match curr.as_a64() {
        OpCode::MemImm(v) => mem_operand_imm(
            ctx,
            v.mem.rt,
            v.mem.size,
            v.mem.rn,
            v.immediate,
            v.wback,
            v.post_idx,
        ),
        OpCode::SimdMemImm(v) => mem_operand_imm(
            ctx,
            v.mem.rt,
            v.mem.size,
            v.mem.rn,
            v.immediate,
            v.wback,
            v.post_idx,
        ),
        OpCode::MemReg(v) => mem_operand_reg(
            ctx, v.mem.rt, v.mem.size, v.mem.rn, v.rm, v.int_type, v.shift,
        ),
        OpCode::SimdMemReg(v) => mem_operand_reg(
            ctx, v.mem.rt, v.mem.size, v.mem.rn, v.rm, v.int_type, v.shift,
        ),
        other => panic!(
            "emit_str: expected a memory opcode at {:#x} (raw {:#010x}, {:?})",
            other.address(),
            other.raw_op_code(),
            other.inst_name()
        ),
    };

    emit_store(ctx, address, rt, size);
    emit_wback_if_needed_pair(ctx, rn, address, wback, post_idx, immediate);
}

/// `STP` -- store pair of registers (integer or SIMD/FP).
///
/// The integer and SIMD/FP forms share `InstName::Stp` but decode to `MemPair`
/// and `SimdMemPair` respectively; both carry the same pair fields. `emit_store`
/// selects integer vs vector registers from the current opcode, so the store
/// logic is identical -- only the operand source differs.
pub fn emit_stp(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let (size, rt, rt2, rn, immediate, wback, post_idx) = match curr.as_a64() {
        OpCode::MemPair(v) => (
            v.mem.size as i32,
            v.mem.rt as i32,
            v.rt2 as i32,
            v.mem.rn,
            v.immediate,
            v.wback,
            v.post_idx,
        ),
        OpCode::SimdMemPair(v) => (
            v.mem.size as i32,
            v.mem.rt as i32,
            v.rt2 as i32,
            v.mem.rn,
            v.immediate,
            v.wback,
            v.post_idx,
        ),
        other => panic!(
            "emit_stp: expected MemPair or SimdMemPair opcode at {:#x} (raw {:#010x}, {:?})",
            other.address(),
            other.raw_op_code(),
            other.inst_name()
        ),
    };

    let address = get_address_pair(ctx, rn, immediate, post_idx, 0);
    let address2 = get_address_pair(ctx, rn, immediate, post_idx, 1i64 << size);

    emit_store(ctx, address, rt, size);
    emit_store(ctx, address2, rt2, size);

    emit_wback_if_needed_pair(ctx, rn, address, wback, post_idx, immediate);
}

// =========================================================================
// Private helpers
// =========================================================================

fn emit_ldr_inner(ctx: &mut ArmEmitterContext, signed: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    // Integer and SIMD/FP `LDR` share `InstName::Ldr`/`Ldrs`; only the integer
    // form sign-extends, so `extend64` is `false` for the SIMD variants (the
    // vector load path ignores it anyway).
    let (mem, extend64) = match curr.as_a64() {
        OpCode::MemImm(v) => (
            mem_operand_imm(
                ctx,
                v.mem.rt,
                v.mem.size,
                v.mem.rn,
                v.immediate,
                v.wback,
                v.post_idx,
            ),
            v.mem.extend64,
        ),
        OpCode::SimdMemImm(v) => (
            mem_operand_imm(
                ctx,
                v.mem.rt,
                v.mem.size,
                v.mem.rn,
                v.immediate,
                v.wback,
                v.post_idx,
            ),
            false,
        ),
        OpCode::MemReg(v) => (
            mem_operand_reg(
                ctx, v.mem.rt, v.mem.size, v.mem.rn, v.rm, v.int_type, v.shift,
            ),
            v.mem.extend64,
        ),
        OpCode::SimdMemReg(v) => (
            mem_operand_reg(
                ctx, v.mem.rt, v.mem.size, v.mem.rn, v.rm, v.int_type, v.shift,
            ),
            false,
        ),
        other => panic!(
            "emit_ldr_inner: expected a memory opcode at {:#x} (raw {:#010x}, {:?})",
            other.address(),
            other.raw_op_code(),
            other.inst_name()
        ),
    };
    let MemOperand {
        rt,
        size,
        rn,
        address,
        wback,
        post_idx,
        immediate,
    } = mem;

    if signed && extend64 {
        emit_load_sx64(ctx, address, rt, size);
    } else if signed {
        emit_load_sx32(ctx, address, rt, size);
    } else {
        emit_load_zx(ctx, address, rt, size);
    }

    emit_wback_if_needed_pair(ctx, rn, address, wback, post_idx, immediate);
}

/// Compute address for immediate-offset memory operations.
fn get_address_imm(
    ctx: &mut ArmEmitterContext,
    rn: u32,
    immediate: i64,
    post_idx: bool,
) -> OperandId {
    let n = get_int_or_sp(ctx, rn as i32);
    let n_copy = ctx.ctx.copy(n);

    if post_idx {
        n_copy
    } else {
        let off = ctx.ctx.const_i64(immediate);
        ctx.ctx.add(n_copy, off)
    }
}

/// The resolved operands of a single-register load/store: the transfer register
/// and access size, the base register, the computed effective address, and the
/// write-back parameters (`wback`/`post_idx`/`immediate`, all zero/false for
/// register-offset forms, which never write back).
struct MemOperand {
    rt: i32,
    size: i32,
    rn: u32,
    address: OperandId,
    wback: bool,
    post_idx: bool,
    immediate: i64,
}

/// Resolve an immediate-offset single load/store (`MemImm`/`SimdMemImm`).
fn mem_operand_imm(
    ctx: &mut ArmEmitterContext,
    rt: u32,
    size: u32,
    rn: u32,
    immediate: i64,
    wback: bool,
    post_idx: bool,
) -> MemOperand {
    let address = get_address_imm(ctx, rn, immediate, post_idx);
    MemOperand {
        rt: rt as i32,
        size: size as i32,
        rn,
        address,
        wback,
        post_idx,
        immediate,
    }
}

/// Resolve a register-offset single load/store (`MemReg`/`SimdMemReg`). Register
/// offsets have no write-back.
fn mem_operand_reg(
    ctx: &mut ArmEmitterContext,
    rt: u32,
    size: u32,
    rn: u32,
    rm: u32,
    int_type: crate::decoders::IntType,
    shift: u32,
) -> MemOperand {
    let n = get_int_or_sp(ctx, rn as i32);
    let mut m = get_extended_m(ctx, rm as i32, int_type);
    if shift != 0 {
        let shift_amount = ctx.ctx.const_i32(size as i32);
        m = ctx.ctx.shift_left(m, shift_amount);
    }
    let address = ctx.ctx.add(n, m);
    MemOperand {
        rt: rt as i32,
        size: size as i32,
        rn,
        address,
        wback: false,
        post_idx: false,
        immediate: 0,
    }
}

/// Compute address for pair operations.
fn get_address_pair(
    ctx: &mut ArmEmitterContext,
    rn: u32,
    immediate: i64,
    post_idx: bool,
    addend: i64,
) -> OperandId {
    let n = get_int_or_sp(ctx, rn as i32);
    let n_copy = ctx.ctx.copy(n);

    if !post_idx {
        let off = ctx.ctx.const_i64(immediate + addend);
        ctx.ctx.add(n_copy, off)
    } else if addend != 0 {
        let off = ctx.ctx.const_i64(addend);
        ctx.ctx.add(n_copy, off)
    } else {
        n_copy
    }
}

/// Post-indexed / pre-indexed write-back, shared by the single and pair forms:
/// when `wback` is set, `rn` is updated to `address + immediate` for post-index
/// or to `address` (already `base + immediate`) for pre-index.
fn emit_wback_if_needed_pair(
    ctx: &mut ArmEmitterContext,
    rn: u32,
    address: OperandId,
    wback: bool,
    post_idx: bool,
    immediate: i64,
) {
    if wback {
        let result = if post_idx {
            let off = ctx.ctx.const_i64(immediate);
            ctx.ctx.add(address, off)
        } else {
            address
        };
        set_int_or_sp(ctx, rn as i32, result);
    }
}
