// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! System instruction emitters (A32).
//!
//! Mirrors the C# `InstEmit32` partial class for MCR, MRC, MRRC, MRS, MSR,
//! NOP, VMRS, VMSR.

#![allow(dead_code, clippy::cast_possible_wrap)]

use crate::decoders::{OpCode32, OpCode32Simd};
use crate::intermediate_repr::OperandType;
use crate::state::{FpState, Fpscr, NativeContext, PState, RegisterAlias, RegisterConsts};
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{
    get_flag, get_fp_flag, get_int_a32, set_flag, set_fp_flag, set_int_a32,
};
use super::native_interface;

/// Byte offset of `NativeContext.TpidrEl0` from context base.
const fn tpidr_el0_offset() -> i64 {
    NativeContext::tpidr_el0_offset() as i64
}
/// Byte offset of `NativeContext.TpidrroEl0` from context base.
const fn tpidrro_el0_offset() -> i64 {
    NativeContext::tpidr_ro_el0_offset() as i64
}

// =========================================================================
// Public emitters
// =========================================================================

/// `MCR` -- move to coprocessor from ARM register.
pub fn emit_mcr(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32() {
        OpCode32::System(v) => v,
        _ => panic!("emit_mcr: expected System opcode"),
    };

    if op.coproc != 15 || op.opc1 != 0 {
        // Undefined instruction.
        // NOTE: Undefined trap callback wiring is deferred to NativeInterface
        // runtime integration. Current behavior mirrors existing no-op fallback.
        return;
    }

    match op.cr_n {
        13 => {
            // Process and Thread Info.
            assert!(
                op.cr_m == 0,
                "Unknown MCR CRm 0x{:X} at 0x{:X} (0x{:X})",
                op.cr_m,
                op.base.address,
                op.base.raw_op_code
            );
            match op.opc2 {
                2 => emit_set_tpidr_el0(ctx, op.rt),
                _ => panic!(
                    "Unknown MCR Opc2 0x{:X} at 0x{:X} (0x{:X})",
                    op.opc2, op.base.address, op.base.raw_op_code
                ),
            }
        }
        7 => {
            // Cache and Memory barrier.
            match op.cr_m {
                10 => match op.opc2 {
                    5 => {} // Data Memory Barrier Register -- no-op.
                    _ => panic!(
                        "Unknown MCR Opc2 0x{:X} at 0x{:X} (0x{:X})",
                        op.opc2, op.base.address, op.base.raw_op_code
                    ),
                },
                _ => panic!(
                    "Unknown MCR CRm 0x{:X} at 0x{:X} (0x{:X})",
                    op.cr_m, op.base.address, op.base.raw_op_code
                ),
            }
        }
        _ => panic!(
            "Unknown MCR 0x{:X} at 0x{:X}",
            op.base.raw_op_code, op.base.address
        ),
    }
}

/// `MRC` -- move to ARM register from coprocessor.
pub fn emit_mrc(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32() {
        OpCode32::System(v) => v,
        _ => panic!("emit_mrc: expected System opcode"),
    };

    if op.coproc != 15 || op.opc1 != 0 {
        // Undefined instruction.
        // NOTE: Undefined trap callback wiring is deferred to NativeInterface
        // runtime integration. Current behavior mirrors existing no-op fallback.
        return;
    }

    let result = match op.cr_n {
        13 => {
            // Process and Thread Info.
            assert!(
                op.cr_m == 0,
                "Unknown MRC CRm 0x{:X} at 0x{:X} (0x{:X})",
                op.cr_m,
                op.base.address,
                op.base.raw_op_code
            );
            match op.opc2 {
                2 => emit_get_tpidr_el0(ctx),
                3 => emit_get_tpidrro_el0(ctx),
                _ => panic!(
                    "Unknown MRC Opc2 0x{:X} at 0x{:X} (0x{:X})",
                    op.opc2, op.base.address, op.base.raw_op_code
                ),
            }
        }
        _ => panic!(
            "Unknown MRC 0x{:X} at 0x{:X}",
            op.base.raw_op_code, op.base.address
        ),
    };

    if op.rt == RegisterAlias::AARCH32_PC as u32 {
        // Special behavior: copy NZCV flags into APSR.
        emit_set_nzcv(ctx, result);
    } else {
        set_int_a32(ctx, op.rt as i32, result);
    }
}

/// `MRRC` -- move to two ARM registers from coprocessor.
pub fn emit_mrrc(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32() {
        OpCode32::System(v) => v,
        _ => panic!("emit_mrrc: expected System opcode"),
    };

    if op.coproc != 15 {
        // Undefined instruction.
        // NOTE: Undefined trap callback wiring is deferred to NativeInterface
        // runtime integration. Current behavior mirrors existing no-op fallback.
        return;
    }

    let opc = op.mrrc_op;
    match op.cr_m {
        14 => match opc {
            0 => {
                // Timer: CNTPCT_EL0
                #[allow(clippy::cast_possible_wrap)]
                let fn_addr = ctx
                    .ctx
                    .const_i64(native_interface::get_cntpct_el0 as *const () as usize as i64);
                let result = ctx.ctx.call(fn_addr, OperandType::I64, &[]);

                let low32 = ctx.ctx.convert_i64_to_i32(result);
                set_int_a32(ctx, op.rt as i32, low32);

                let shift = ctx.ctx.const_i32(32);
                let high_i64 = ctx.ctx.shift_right_ui(result, shift);
                let high32 = ctx.ctx.convert_i64_to_i32(high_i64);
                set_int_a32(ctx, op.cr_n as i32, high32);
            }
            _ => panic!(
                "Unknown MRRC Opc1 0x{:X} at 0x{:X} (0x{:X})",
                opc, op.base.address, op.base.raw_op_code
            ),
        },
        _ => panic!(
            "Unknown MRRC 0x{:X} at 0x{:X}",
            op.base.raw_op_code, op.base.address
        ),
    }
}

/// `MRS` -- move status register to ARM register (A32).
pub fn emit_mrs_32(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32() {
        OpCode32::Mrs(v) => v,
        _ => panic!("emit_mrs_32: expected Mrs opcode"),
    };

    assert!(!op.r, "SPSR not implemented");

    let mut spsr = {
        let v = get_flag(ctx, PState::VFlag);
        let shift = ctx.ctx.const_i32(PState::VFlag as i32);
        ctx.ctx.shift_left(v, shift)
    };

    let c = get_flag(ctx, PState::CFlag);
    let c_shift = ctx.ctx.const_i32(PState::CFlag as i32);
    let c_shifted = ctx.ctx.shift_left(c, c_shift);
    spsr = ctx.ctx.bitwise_or(spsr, c_shifted);

    let z = get_flag(ctx, PState::ZFlag);
    let z_shift = ctx.ctx.const_i32(PState::ZFlag as i32);
    let z_shifted = ctx.ctx.shift_left(z, z_shift);
    spsr = ctx.ctx.bitwise_or(spsr, z_shifted);

    let n = get_flag(ctx, PState::NFlag);
    let n_shift = ctx.ctx.const_i32(PState::NFlag as i32);
    let n_shifted = ctx.ctx.shift_left(n, n_shift);
    spsr = ctx.ctx.bitwise_or(spsr, n_shifted);

    let q = get_flag(ctx, PState::QFlag);
    let q_shift = ctx.ctx.const_i32(PState::QFlag as i32);
    let q_shifted = ctx.ctx.shift_left(q, q_shift);
    spsr = ctx.ctx.bitwise_or(spsr, q_shifted);

    // NOTE: Remaining CPSR flags (GE, x, c) are not yet implemented; only NZCV+Q are handled.

    set_int_a32(ctx, op.rd as i32, spsr);
}

/// `MSR` -- move ARM register to status register (A32).
pub fn emit_msr_32(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32() {
        OpCode32::MsrReg(v) => v,
        _ => panic!("emit_msr_32: expected MsrReg opcode"),
    };

    assert!(!op.r, "SPSR not implemented");

    if op.mask & 8 != 0 {
        let value = get_int_a32(ctx, op.rn as i32);
        emit_set_nzcv(ctx, value);

        let one = ctx.ctx.const_i32(1);
        let q_shift = ctx.ctx.const_i32(PState::QFlag as i32);
        let q_shifted = ctx.ctx.shift_right_ui(value, q_shift);
        let q = ctx.ctx.bitwise_and(q_shifted, one);
        set_flag(ctx, PState::QFlag, q);
    }

    if op.mask & 4 != 0 {
        // NOTE: APSR_g (GE flags) not yet implemented.
    }

    if op.mask & 2 != 0 {
        // NOTE: CPSR_x extension bits not yet implemented.
    }

    if op.mask & 1 != 0 {
        // NOTE: CPSR_c control bits not yet implemented.
    }
}

/// `NOP` (A32).
pub const fn emit_nop_32(_ctx: &mut ArmEmitterContext) {
    // Do nothing.
}

/// `VMRS` -- move SIMD/FP special register to ARM register.
pub fn emit_vmrs(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32_simd() {
        OpCode32Simd::SimdSpecial(v) => v,
        _ => panic!("emit_vmrs: expected SimdSpecial opcode"),
    };

    if op.rt == RegisterAlias::AARCH32_PC as u32 && op.sreg == 0b0001 {
        // Special behavior: copy NZCV flags from FP flags into APSR.
        let v = get_fp_flag(ctx, FpState::VFlag);
        set_flag(ctx, PState::VFlag, v);
        let c = get_fp_flag(ctx, FpState::CFlag);
        set_flag(ctx, PState::CFlag, c);
        let z = get_fp_flag(ctx, FpState::ZFlag);
        set_flag(ctx, PState::ZFlag, z);
        let n = get_fp_flag(ctx, FpState::NFlag);
        set_flag(ctx, PState::NFlag, n);
        return;
    }

    match op.sreg {
        0b0000 => panic!("FPSID: Supervisor Only"),
        0b0001 => emit_get_fpscr(ctx, op.rt),
        0b0101 => emit_get_mvfr(ctx, op.rt, MVFR2_A57),
        0b0110 => emit_get_mvfr(ctx, op.rt, MVFR1_A57),
        0b0111 => emit_get_mvfr(ctx, op.rt, MVFR0_A57),
        0b1000 => panic!("FPEXC: Supervisor Only"),
        _ => panic!(
            "Unknown VMRS 0x{:X} at 0x{:X}",
            op.base.raw_op_code, op.base.address
        ),
    }
}

/// `VMSR` -- move ARM register to SIMD/FP special register.
pub fn emit_vmsr(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32_simd() {
        OpCode32Simd::SimdSpecial(v) => v,
        _ => panic!("emit_vmsr: expected SimdSpecial opcode"),
    };

    match op.sreg {
        0b0000 => panic!("FPSID: Supervisor Only"),
        0b0001 => emit_set_fpscr(ctx, op.rt),
        // MVFR0/1/2 are read-only feature registers; writes are ignored (RAZ/WI
        // on real hardware) rather than faulting.
        0b0101..=0b0111 => {}
        0b1000 => panic!("FPEXC: Supervisor Only"),
        _ => panic!(
            "Unknown VMSR 0x{:X} at 0x{:X}",
            op.base.raw_op_code, op.base.address
        ),
    }
}

// =========================================================================
// Private helpers
// =========================================================================

fn emit_set_nzcv(ctx: &mut ArmEmitterContext, t: crate::intermediate_repr::OperandId) {
    let one = ctx.ctx.const_i32(1);

    let v_shift = ctx.ctx.const_i32(PState::VFlag as i32);
    let v_shifted = ctx.ctx.shift_right_ui(t, v_shift);
    let v = ctx.ctx.bitwise_and(v_shifted, one);
    set_flag(ctx, PState::VFlag, v);

    let c_shift = ctx.ctx.const_i32(PState::CFlag as i32);
    let c_shifted = ctx.ctx.shift_right_ui(t, c_shift);
    let c = ctx.ctx.bitwise_and(c_shifted, one);
    set_flag(ctx, PState::CFlag, c);

    let z_shift = ctx.ctx.const_i32(PState::ZFlag as i32);
    let z_shifted = ctx.ctx.shift_right_ui(t, z_shift);
    let z = ctx.ctx.bitwise_and(z_shifted, one);
    set_flag(ctx, PState::ZFlag, z);

    let n_shift = ctx.ctx.const_i32(PState::NFlag as i32);
    let n_shifted = ctx.ctx.shift_right_ui(t, n_shift);
    let n = ctx.ctx.bitwise_and(n_shifted, one);
    set_flag(ctx, PState::NFlag, n);
}

// Cortex-A57 (Tegra X1, the Switch's CPU) AArch32 Media and VFP Feature
// Registers -- read-only, fixed values describing the VFP/SIMD feature set
// (ARM Cortex-A57 MPCore TRM, "VFP feature registers"). Reading them reports the
// supported features; upstream Ryujinx throws `NotImplementedException` instead.
const MVFR0_A57: i32 = 0x1011_0222;
const MVFR1_A57: i32 = 0x1211_1111;
const MVFR2_A57: i32 = 0x0000_0043;

/// `VMRS` of a fixed read-only feature register: load `value` into ARM register
/// `rt` (used for MVFR0/1/2).
fn emit_get_mvfr(ctx: &mut ArmEmitterContext, rt: u32, value: i32) {
    let v = ctx.ctx.const_i32(value);
    set_int_a32(ctx, i32::try_from(rt).unwrap_or(0), v);
}

fn emit_get_fpscr(ctx: &mut ArmEmitterContext, rt: u32) {
    let mut fpscr = ctx.ctx.const_i32(0);

    for flag_bit in 0..RegisterConsts::FP_FLAGS_COUNT {
        if Fpscr::MASK.bits() & (1u32 << flag_bit) != 0 {
            if let Some(fp) = fp_state_from_i32(flag_bit) {
                let val = get_fp_flag(ctx, fp);
                let shift = ctx.ctx.const_i32(flag_bit);
                let shifted = ctx.ctx.shift_left(val, shift);
                fpscr = ctx.ctx.bitwise_or(fpscr, shifted);
            }
        }
    }

    set_int_a32(ctx, rt as i32, fpscr);
}

fn emit_set_fpscr(ctx: &mut ArmEmitterContext, rt: u32) {
    let fpscr = get_int_a32(ctx, rt as i32);
    let one = ctx.ctx.const_i32(1);

    for flag_bit in 0..RegisterConsts::FP_FLAGS_COUNT {
        if Fpscr::MASK.bits() & (1u32 << flag_bit) != 0 {
            if let Some(fp) = fp_state_from_i32(flag_bit) {
                let shift = ctx.ctx.const_i32(flag_bit);
                let shifted = ctx.ctx.shift_right_ui(fpscr, shift);
                let val = ctx.ctx.bitwise_and(shifted, one);
                set_fp_flag(ctx, fp, val);
            }
        }
    }

    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_update_arm_fp_mode(ctx);
    }
}

fn emit_get_tpidr_el0(ctx: &mut ArmEmitterContext) -> crate::intermediate_repr::OperandId {
    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let off = ctx.ctx.const_i64(tpidr_el0_offset());
    let addr = ctx.ctx.add(native_ctx, off);
    ctx.ctx.load(OperandType::I64, addr)
}

fn emit_get_tpidrro_el0(ctx: &mut ArmEmitterContext) -> crate::intermediate_repr::OperandId {
    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let off = ctx.ctx.const_i64(tpidrro_el0_offset());
    let addr = ctx.ctx.add(native_ctx, off);
    ctx.ctx.load(OperandType::I64, addr)
}

fn emit_set_tpidr_el0(ctx: &mut ArmEmitterContext, rt: u32) {
    let value = get_int_a32(ctx, rt as i32);
    let value64 = ctx.ctx.zero_extend32(OperandType::I64, value);
    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let off = ctx.ctx.const_i64(tpidr_el0_offset());
    let addr = ctx.ctx.add(native_ctx, off);
    ctx.ctx.store(addr, value64);
}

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
