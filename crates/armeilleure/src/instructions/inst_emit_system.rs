// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! System instruction emitters (A64).
//!
//! Mirrors the C# `InstEmit` partial class for ISB, MRS, MSR, NOP, SYS, and adds
//! the YIELD/WFE spin-wait hint.

#![allow(dead_code)]

use crate::decoders::OpCode;
use crate::intermediate_repr::{OperandId, OperandType};
use crate::state::{FpState, Fpcr, Fpsr, NativeContext, PState, RegisterConsts};
use crate::translation::ArmEmitterContext;

use super::inst_emit_flow_helper::emit_leave_stale_code;
use super::inst_emit_helper::{
    get_flag, get_fp_flag, get_int_or_zr, set_flag, set_fp_flag, set_int_or_zr,
};
use super::inst_emit_memory_helper::emit_store;
use super::native_interface;
use super::native_interface::{invalidate_cache_line, spin_loop_hint};

const DCZ_SIZE_LOG2: i32 = 4; // Log2 size in words
pub const DCZ_SIZE_IN_BYTES: i64 = 4 << DCZ_SIZE_LOG2;

// =========================================================================
// Public emitters
// =========================================================================

/// `ISB` -- instruction synchronization barrier (no-op).
pub const fn emit_isb(_ctx: &mut ArmEmitterContext) {
    // Execute as no-op.
}

/// `MRS` -- move system register to general-purpose register.
pub fn emit_mrs(ctx: &mut ArmEmitterContext) {
    let (rt, packed_id, _address, _raw) = read_system_op(ctx);

    match packed_id {
        0b11_011_0000_0000_001 => {
            // CTR_EL0
            #[allow(clippy::cast_possible_wrap)]
            let result = ctx.ctx.const_i64(native_interface::CTR_EL0 as i64);
            set_int_or_zr(ctx, rt as i32, result);
        }
        0b11_011_0000_0000_111 => {
            // DCZID_EL0
            #[allow(clippy::cast_possible_wrap)]
            let result = ctx.ctx.const_i64(native_interface::DCZID_EL0 as i64);
            set_int_or_zr(ctx, rt as i32, result);
        }
        0b11_011_0100_0010_000 => emit_get_nzcv(ctx),
        0b11_011_0100_0100_000 => emit_get_fpcr(ctx),
        0b11_011_0100_0100_001 => emit_get_fpsr(ctx),
        0b11_011_1101_0000_010 => emit_get_tpidr_el0(ctx),
        0b11_011_1101_0000_011 => emit_get_tpidrro_el0(ctx),
        0b11_011_1101_0000_101 => emit_get_tpidr2_el0(ctx),
        0b11_011_1110_0000_000 => {
            // CNTFRQ_EL0 -- fast readonly field load from NativeContext (zero extern C call).
            #[allow(clippy::cast_possible_wrap)]
            let result = ctx
                .ctx
                .load_context_readonly(OperandType::I64, NativeContext::cntfrq_offset() as i64);
            set_int_or_zr(ctx, rt as i32, result);
        }
        0b11_011_1110_0000_001 => {
            // CNTPCT_EL0
            #[allow(clippy::cast_possible_wrap)]
            let fn_addr = ctx
                .ctx
                .const_i64(native_interface::get_cntpct_el0 as *const () as usize as i64);
            let result = ctx.ctx.call(fn_addr, OperandType::I64, &[]);
            set_int_or_zr(ctx, rt as i32, result);
        }
        0b11_011_1110_0000_010 => {
            // CNTVCT_EL0
            #[allow(clippy::cast_possible_wrap)]
            let fn_addr = ctx
                .ctx
                .const_i64(native_interface::get_cntvct_el0 as *const () as usize as i64);
            let result = ctx.ctx.call(fn_addr, OperandType::I64, &[]);
            set_int_or_zr(ctx, rt as i32, result);
        }
        _ => {
            super::inst_emit_exception::emit_und(ctx);
        }
    }
}

/// `MSR` -- move general-purpose register to system register.
pub fn emit_msr(ctx: &mut ArmEmitterContext) {
    let (_rt, packed_id, _address, _raw) = read_system_op(ctx);

    match packed_id {
        0b11_011_0100_0010_000 => emit_set_nzcv(ctx),
        0b11_011_0100_0100_000 => emit_set_fpcr(ctx),
        0b11_011_0100_0100_001 => emit_set_fpsr(ctx),
        0b11_011_1101_0000_010 => emit_set_tpidr_el0(ctx),
        0b11_011_1101_0000_101 => emit_set_tpidr2_el0(ctx),
        _ => {
            super::inst_emit_exception::emit_und(ctx);
        }
    }
}

/// `NOP` -- no operation.
pub const fn emit_nop(_ctx: &mut ArmEmitterContext) {
    // Do nothing.
}

/// `YIELD` / `WFE` -- spin-wait hints.
///
/// Guest spin locks poll behind one of these. Pausing the host core there saves
/// power, frees its resources for the sibling hardware thread, which may be the
/// one being waited for, and spares the memory-order misspeculation of leaving a
/// tight load loop.
pub fn emit_yield(ctx: &mut ArmEmitterContext) {
    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(spin_loop_hint as *const () as usize as i64);
    ctx.ctx.call(fn_addr, OperandType::None, &[]);
}

/// `SYS` -- system instruction.
///
/// Handles DC ZVA and IC IVAU. Other system ops are treated as no-ops.
pub fn emit_sys(ctx: &mut ArmEmitterContext) {
    let (rt, packed_id, _address, _raw) = read_system_op(ctx);

    match packed_id {
        0b11_011_0111_0100_001 => {
            // DC ZVA -- zero the `DCZ_SIZE_IN_BYTES`-aligned cache line containing `Xt`.
            let raw_t = get_int_or_zr(ctx, rt as i32);
            let align_mask = ctx.ctx.const_i64(!(DCZ_SIZE_IN_BYTES - 1));
            let t = ctx.ctx.bitwise_and(raw_t, align_mask);

            for offset in (0_i64..DCZ_SIZE_IN_BYTES).step_by(8) {
                let off = ctx.ctx.const_i64(offset);
                let address = ctx.ctx.add(t, off);
                emit_store(ctx, address, RegisterConsts::ZERO_INDEX, 3);
            }
        }
        0b11_011_0111_1110_001 => {
            // DC CIVAC -- no-op
        }
        0b11_011_0111_0101_001 => {
            // IC IVAU -- invalidate instruction cache by VA
            let target = get_int_or_zr(ctx, rt as i32);
            #[allow(clippy::cast_possible_wrap)]
            let fn_addr = ctx
                .ctx
                .const_i64(invalidate_cache_line as *const () as usize as i64);
            ctx.ctx.call(fn_addr, OperandType::None, &[target]);
            emit_leave_stale_code(ctx);
        }
        _ => {
            // Other system ops treated as no-op.
        }
    }
}

// =========================================================================
// Helpers
// =========================================================================

/// Read `OpCodeSystem` fields from current A64 opcode.
/// Returns (rt, `packed_id`, address, `raw_op_code`).
fn read_system_op(ctx: &ArmEmitterContext) -> (u32, i32, u64, u32) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::System(v) => v,
        _ => panic!("read_system_op: expected System opcode"),
    };
    let id = get_packed_id(op.op0, op.op1, op.crn, op.crm, op.op2);
    (op.rt, id, op.base.address, op.base.raw_op_code)
}

const fn get_packed_id(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32) -> i32 {
    let mut id = op2;
    id |= crm << 3;
    id |= crn << 7;
    id |= op1 << 11;
    id |= op0 << 14;
    id as i32
}

// ---- NZCV ----

fn emit_get_nzcv(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);

    let v = get_flag(ctx, PState::VFlag);
    let v_shift = ctx.ctx.const_i32(PState::VFlag as i32);
    let mut nzcv = ctx.ctx.shift_left(v, v_shift);

    let c = get_flag(ctx, PState::CFlag);
    let c_shift = ctx.ctx.const_i32(PState::CFlag as i32);
    let c_shifted = ctx.ctx.shift_left(c, c_shift);
    nzcv = ctx.ctx.bitwise_or(nzcv, c_shifted);

    let z = get_flag(ctx, PState::ZFlag);
    let z_shift = ctx.ctx.const_i32(PState::ZFlag as i32);
    let z_shifted = ctx.ctx.shift_left(z, z_shift);
    nzcv = ctx.ctx.bitwise_or(nzcv, z_shifted);

    let n = get_flag(ctx, PState::NFlag);
    let n_shift = ctx.ctx.const_i32(PState::NFlag as i32);
    let n_shifted = ctx.ctx.shift_left(n, n_shift);
    nzcv = ctx.ctx.bitwise_or(nzcv, n_shifted);

    set_int_or_zr(ctx, rt as i32, nzcv);
}

fn emit_set_nzcv(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);

    let nzcv = get_int_or_zr(ctx, rt as i32);
    let nzcv = ctx.ctx.convert_i64_to_i32(nzcv);

    let one = ctx.ctx.const_i32(1);

    let v_shift = ctx.ctx.const_i32(PState::VFlag as i32);
    let v_shifted = ctx.ctx.shift_right_ui(nzcv, v_shift);
    let v = ctx.ctx.bitwise_and(v_shifted, one);
    set_flag(ctx, PState::VFlag, v);

    let c_shift = ctx.ctx.const_i32(PState::CFlag as i32);
    let c_shifted = ctx.ctx.shift_right_ui(nzcv, c_shift);
    let c = ctx.ctx.bitwise_and(c_shifted, one);
    set_flag(ctx, PState::CFlag, c);

    let z_shift = ctx.ctx.const_i32(PState::ZFlag as i32);
    let z_shifted = ctx.ctx.shift_right_ui(nzcv, z_shift);
    let z = ctx.ctx.bitwise_and(z_shifted, one);
    set_flag(ctx, PState::ZFlag, z);

    let n_shift = ctx.ctx.const_i32(PState::NFlag as i32);
    let n_shifted = ctx.ctx.shift_right_ui(nzcv, n_shift);
    let n = ctx.ctx.bitwise_and(n_shifted, one);
    set_flag(ctx, PState::NFlag, n);
}

// ---- FPCR ----

/// Pack the guest FPCR bits (held per-flag in the native context) into a single
/// I32 operand — the read half of `MRS Xt, FPCR`. Shared with the `SoftFloat`
/// call path, which threads the live control word into its helper thunks.
pub(super) fn emit_pack_fpcr(ctx: &mut ArmEmitterContext) -> OperandId {
    let mut fpcr = ctx.ctx.const_i32(0);

    for flag_bit in 0..RegisterConsts::FP_FLAGS_COUNT {
        if Fpcr::MASK.bits() & (1u32 << flag_bit) != 0 {
            // This bit is part of the FPCR mask.
            // SAFETY: FpState values correspond to bit positions 0..31.
            if let Some(fp) = fp_state_from_i32(flag_bit) {
                let val = get_fp_flag(ctx, fp);
                let shift = ctx.ctx.const_i32(flag_bit);
                let shifted = ctx.ctx.shift_left(val, shift);
                fpcr = ctx.ctx.bitwise_or(fpcr, shifted);
            }
        }
    }

    fpcr
}

fn emit_get_fpcr(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);
    let fpcr = emit_pack_fpcr(ctx);
    set_int_or_zr(ctx, rt as i32, fpcr);
}

fn emit_set_fpcr(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);

    let fpcr = get_int_or_zr(ctx, rt as i32);
    let fpcr = ctx.ctx.convert_i64_to_i32(fpcr);
    let one = ctx.ctx.const_i32(1);

    for flag_bit in 0..RegisterConsts::FP_FLAGS_COUNT {
        if Fpcr::MASK.bits() & (1u32 << flag_bit) != 0 {
            if let Some(fp) = fp_state_from_i32(flag_bit) {
                let shift = ctx.ctx.const_i32(flag_bit);
                let shifted = ctx.ctx.shift_right_ui(fpcr, shift);
                let val = ctx.ctx.bitwise_and(shifted, one);
                set_fp_flag(ctx, fp, val);
            }
        }
    }

    // The guest just changed FPCR (rounding mode / flush-to-zero). Re-sync the host
    // MXCSR so the later intrinsic paths see the new mode (`UpdateArmFpMode`), in
    // this function or in any other that runs next.
    super::arm_fp_mode::emit_update_arm_fp_mode(ctx);
}

// ---- FPSR ----

fn emit_get_fpsr(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);

    // Qc flag is synchronized from the vector backend before FPSR readout.
    ctx.sync_qc_flag(true);

    let mut fpsr = ctx.ctx.const_i32(0);

    for flag_bit in 0..RegisterConsts::FP_FLAGS_COUNT {
        if Fpsr::MASK.bits() & (1u32 << flag_bit) != 0 {
            if let Some(fp) = fp_state_from_i32(flag_bit) {
                let val = get_fp_flag(ctx, fp);
                let shift = ctx.ctx.const_i32(flag_bit);
                let shifted = ctx.ctx.shift_left(val, shift);
                fpsr = ctx.ctx.bitwise_or(fpsr, shifted);
            }
        }
    }

    set_int_or_zr(ctx, rt as i32, fpsr);
}

fn emit_set_fpsr(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);

    ctx.clear_qc_flag_if_modified(true);

    let fpsr = get_int_or_zr(ctx, rt as i32);
    let fpsr = ctx.ctx.convert_i64_to_i32(fpsr);
    let one = ctx.ctx.const_i32(1);

    for flag_bit in 0..RegisterConsts::FP_FLAGS_COUNT {
        if Fpsr::MASK.bits() & (1u32 << flag_bit) != 0 {
            if let Some(fp) = fp_state_from_i32(flag_bit) {
                let shift = ctx.ctx.const_i32(flag_bit);
                let shifted = ctx.ctx.shift_right_ui(fpsr, shift);
                let val = ctx.ctx.bitwise_and(shifted, one);
                set_fp_flag(ctx, fp, val);
            }
        }
    }

    // C# `EmitSetFpsr` calls `UpdateArmFpMode` here too, but FPSR carries no rounding
    // / flush-to-zero, so the host FP mode still matches.
}

// ---- TPIDR ----

/// Byte offset of `NativeContext.TpidrEl0` from context base.
const fn tpidr_el0_offset() -> i64 {
    NativeContext::tpidr_el0_offset() as i64
}

/// Byte offset of `NativeContext.TpidrroEl0` from context base.
const fn tpidrro_el0_offset() -> i64 {
    NativeContext::tpidr_ro_el0_offset() as i64
}

/// Byte offset of `NativeContext.Tpidr2El0` from context base.
const fn tpidr2_el0_offset() -> i64 {
    NativeContext::tpidr2_el0_offset() as i64
}

fn emit_get_tpidr_el0(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);
    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let off = ctx.ctx.const_i64(tpidr_el0_offset());
    let addr = ctx.ctx.add(native_ctx, off);
    let result = ctx.ctx.load(OperandType::I64, addr);
    set_int_or_zr(ctx, rt as i32, result);
}

fn emit_get_tpidrro_el0(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);
    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let off = ctx.ctx.const_i64(tpidrro_el0_offset());
    let addr = ctx.ctx.add(native_ctx, off);
    let result = ctx.ctx.load(OperandType::I64, addr);
    set_int_or_zr(ctx, rt as i32, result);
}

fn emit_get_tpidr2_el0(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);
    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let off = ctx.ctx.const_i64(tpidr2_el0_offset());
    let addr = ctx.ctx.add(native_ctx, off);
    let result = ctx.ctx.load(OperandType::I64, addr);
    set_int_or_zr(ctx, rt as i32, result);
}

fn emit_set_tpidr_el0(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);
    let value = get_int_or_zr(ctx, rt as i32);
    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let off = ctx.ctx.const_i64(tpidr_el0_offset());
    let addr = ctx.ctx.add(native_ctx, off);
    ctx.ctx.store(addr, value);
}

fn emit_set_tpidr2_el0(ctx: &mut ArmEmitterContext) {
    let (rt, _, _, _) = read_system_op(ctx);
    let value = get_int_or_zr(ctx, rt as i32);
    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let off = ctx.ctx.const_i64(tpidr2_el0_offset());
    let addr = ctx.ctx.add(native_ctx, off);
    ctx.ctx.store(addr, value);
}

// ---- FpState utility ----

/// Convert an integer bit position to an `FpState` enum variant.
const fn fp_state_from_i32(val: i32) -> Option<FpState> {
    match val {
        0 => Some(FpState::IocFlag),
        1 => Some(FpState::DzcFlag),
        2 => Some(FpState::OfcFlag),
        3 => Some(FpState::UfcFlag),
        4 => Some(FpState::IxcFlag),
        7 => Some(FpState::IdcFlag),
        8 => Some(FpState::IoeFlag),
        9 => Some(FpState::DzeFlag),
        10 => Some(FpState::OfeFlag),
        11 => Some(FpState::UfeFlag),
        12 => Some(FpState::IxeFlag),
        15 => Some(FpState::IdeFlag),
        22 => Some(FpState::RMode0Flag),
        23 => Some(FpState::RMode1Flag),
        24 => Some(FpState::FzFlag),
        25 => Some(FpState::DnFlag),
        26 => Some(FpState::AhpFlag),
        27 => Some(FpState::QcFlag),
        28 => Some(FpState::VFlag),
        29 => Some(FpState::CFlag),
        30 => Some(FpState::ZFlag),
        31 => Some(FpState::NFlag),
        _ => None,
    }
}
