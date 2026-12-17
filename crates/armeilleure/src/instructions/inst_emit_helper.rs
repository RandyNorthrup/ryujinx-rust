// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Instruction emitter helper functions.
//!
//! These free functions provide building-block operations used by all
//! instruction emitters: reading/writing GP and vector registers, accessing
//! flags, and handling `AArch32` banked register mapping.
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmitHelper` class.

use crate::decoders::{IntType, RegisterSize};
use crate::intermediate_repr::{OperandId, OperandType, RegisterType};
use crate::state::{Aarch32Mode, FpState, PState, RegisterAlias, RegisterConsts};
use crate::translation::{ArmEmitterContext, CurrOp};

// ---------------------------------------------------------------------------
// A64 GP register access
// ---------------------------------------------------------------------------

/// Get an A64 integer register, returning zero for the ZR index (31).
pub fn get_int_or_zr(ctx: &mut ArmEmitterContext, reg_index: i32) -> OperandId {
    if reg_index == RegisterConsts::ZERO_INDEX {
        let op_ty = ctx
            .curr_op
            .as_ref()
            .map_or(OperandType::I64, CurrOp::operand_type);
        if op_ty == OperandType::I32 {
            ctx.ctx.const_i32(0)
        } else {
            ctx.ctx.const_i64(0)
        }
    } else {
        get_int_or_sp(ctx, reg_index)
    }
}

/// Set an A64 integer register, silently discarding writes to ZR (31).
pub fn set_int_or_zr(ctx: &mut ArmEmitterContext, reg_index: i32, value: OperandId) {
    if reg_index == RegisterConsts::ZERO_INDEX {
        return;
    }
    set_int_or_sp(ctx, reg_index, value);
}

/// Get an A64 integer register (including SP at index 31).
///
/// Always reads as I64, then truncates to I32 if the current opcode
/// has `RegisterSize::Int32`.
pub fn get_int_or_sp(ctx: &mut ArmEmitterContext, reg_index: i32) -> OperandId {
    let value = ctx
        .ctx
        .register(reg_index, RegisterType::Integer, OperandType::I64);

    let is_32 = ctx
        .curr_op
        .as_ref()
        .is_some_and(|op| op.register_size() == RegisterSize::Int32);

    if is_32 {
        ctx.ctx.convert_i64_to_i32(value)
    } else {
        value
    }
}

/// Set an A64 integer register.
///
/// Zero-extends I32 values to I64 before writing.
pub fn set_int_or_sp(ctx: &mut ArmEmitterContext, reg_index: i32, value: OperandId) {
    let reg = ctx
        .ctx
        .register(reg_index, RegisterType::Integer, OperandType::I64);

    let val_ty = ctx.ctx.operand(value).ty;
    let store_val = if val_ty == OperandType::I32 {
        ctx.ctx.zero_extend32(OperandType::I64, value)
    } else {
        value
    };

    ctx.ctx.copy_to(reg, store_val);
}

// ---------------------------------------------------------------------------
// A32 GP register access
// ---------------------------------------------------------------------------

/// Get an `AArch32` integer register.
///
/// If `reg_index` is the PC (15), returns the pipeline-advanced PC value
/// as a constant. Otherwise returns the banked register operand.
///
/// # Panics
///
/// Panics if `reg_index` is PC and no current opcode is set.
pub fn get_int_a32(ctx: &mut ArmEmitterContext, reg_index: i32) -> OperandId {
    if reg_index == RegisterAlias::AARCH32_PC {
        let op = ctx.curr_op.as_ref().expect("no current opcode");
        let pc = op.get_pc();
        #[allow(clippy::cast_possible_wrap)]
        ctx.ctx.const_i32(pc as i32)
    } else {
        let alias = get_register_alias(ctx.mode, reg_index);
        ctx.ctx
            .register(alias, RegisterType::Integer, OperandType::I32)
    }
}

/// Get an `AArch32` aligned PC value (PC & `0xFFFF_FFFC`).
///
/// # Panics
///
/// Panics if `reg_index` is PC and no current opcode is set.
pub fn get_int_a32_aligned_pc(ctx: &mut ArmEmitterContext, reg_index: i32) -> OperandId {
    if reg_index == RegisterAlias::AARCH32_PC {
        let op = ctx.curr_op.as_ref().expect("no current opcode");
        let pc = op.get_pc() & 0xFFFF_FFFC;
        #[allow(clippy::cast_possible_wrap)]
        ctx.ctx.const_i32(pc as i32)
    } else {
        let alias = get_register_alias(ctx.mode, reg_index);
        ctx.ctx
            .register(alias, RegisterType::Integer, OperandType::I32)
    }
}

/// Set an `AArch32` integer register.
///
/// Writing to the PC triggers a `BxWritePc` (branch exchange);
/// otherwise, truncates I64 to I32 if needed and writes.
pub fn set_int_a32(ctx: &mut ArmEmitterContext, reg_index: i32, value: OperandId) {
    if reg_index == RegisterAlias::AARCH32_PC {
        // Only store context when not returning (returns handle it
        // differently in the flow helper).
        if !super::inst_emit_flow_helper::is_a32_return(ctx) {
            ctx.ctx.store_to_context();
        }
        super::emit_bx_write_pc(ctx, value, 0);
        return;
    }

    let val_ty = ctx.ctx.operand(value).ty;
    let store_val = if val_ty == OperandType::I64 {
        ctx.ctx.convert_i64_to_i32(value)
    } else {
        value
    };

    let alias = get_register_alias(ctx.mode, reg_index);
    let reg = ctx
        .ctx
        .register(alias, RegisterType::Integer, OperandType::I32);
    ctx.ctx.copy_to(reg, store_val);
}

// ---------------------------------------------------------------------------
// Vector register access
// ---------------------------------------------------------------------------

/// Get an A64 SIMD/FP register (V128).
pub fn get_vec(ctx: &mut ArmEmitterContext, reg_index: i32) -> OperandId {
    ctx.ctx
        .register(reg_index, RegisterType::Vector, OperandType::V128)
}

/// Get an `AArch32` SIMD/FP register (V128).
pub fn get_vec_a32(ctx: &mut ArmEmitterContext, reg_index: i32) -> OperandId {
    ctx.ctx
        .register(reg_index, RegisterType::Vector, OperandType::V128)
}

// ---------------------------------------------------------------------------
// Flag access
// ---------------------------------------------------------------------------

/// Get a CPU condition flag as an I32 operand.
pub fn get_flag(ctx: &mut ArmEmitterContext, state_flag: PState) -> OperandId {
    ctx.ctx
        .register(state_flag as i32, RegisterType::Flag, OperandType::I32)
}

/// Get an FP status flag as an I32 operand.
pub fn get_fp_flag(ctx: &mut ArmEmitterContext, state_flag: FpState) -> OperandId {
    ctx.ctx
        .register(state_flag as i32, RegisterType::FpFlag, OperandType::I32)
}

/// Set a CPU condition flag and mark it for comparison fusion tracking.
pub fn set_flag(ctx: &mut ArmEmitterContext, state_flag: PState, value: OperandId) {
    let flag = get_flag(ctx, state_flag);
    ctx.ctx.copy_to(flag, value);
    ctx.mark_flag_set(state_flag);
}

/// Set an FP status flag.
pub fn set_fp_flag(ctx: &mut ArmEmitterContext, state_flag: FpState, value: OperandId) {
    let flag = get_fp_flag(ctx, state_flag);
    ctx.ctx.copy_to(flag, value);
}

// ---------------------------------------------------------------------------
// Extended register (sign/zero extend by IntType)
// ---------------------------------------------------------------------------

/// Read register `rm` and sign/zero extend it based on `int_type`.
pub fn get_extended_m(ctx: &mut ArmEmitterContext, rm: i32, int_type: IntType) -> OperandId {
    let value = get_int_or_zr(ctx, rm);
    let val_ty = ctx.ctx.operand(value).ty;

    match int_type {
        IntType::UInt8 => ctx.ctx.zero_extend8(val_ty, value),
        IntType::UInt16 => ctx.ctx.zero_extend16(val_ty, value),
        IntType::UInt32 => ctx.ctx.zero_extend32(val_ty, value),
        IntType::Int8 => ctx.ctx.sign_extend8(val_ty, value),
        IntType::Int16 => ctx.ctx.sign_extend16(val_ty, value),
        IntType::Int32 => ctx.ctx.sign_extend32(val_ty, value),
        // 64-bit extend is a no-op; the value is already the right width.
        IntType::UInt64 | IntType::Int64 => value,
    }
}

// ---------------------------------------------------------------------------
// AArch32 banked register mapping
// ---------------------------------------------------------------------------

/// Map a logical `AArch32` register index to the physical alias.
///
/// Registers 0-7 always map to themselves. Registers 8-14 are
/// banked depending on the CPU mode.
///
/// # Panics
///
/// Panics if `reg_index` >= 15 (PC is not a normal register).
#[must_use]
pub fn get_register_alias(mode: Aarch32Mode, reg_index: i32) -> i32 {
    if reg_index < 8 {
        return reg_index;
    }
    get_banked_register_alias(mode, reg_index)
}

/// Map a banked `AArch32` register (R8-R14) to its physical alias.
///
/// # Panics
///
/// Panics if `reg_index` is out of the banked range (8-14).
#[must_use]
pub fn get_banked_register_alias(mode: Aarch32Mode, reg_index: i32) -> i32 {
    match reg_index {
        8 => {
            if mode == Aarch32Mode::Fiq {
                RegisterAlias::R8_FIQ
            } else {
                RegisterAlias::R8_USR
            }
        }
        9 => {
            if mode == Aarch32Mode::Fiq {
                RegisterAlias::R9_FIQ
            } else {
                RegisterAlias::R9_USR
            }
        }
        10 => {
            if mode == Aarch32Mode::Fiq {
                RegisterAlias::R10_FIQ
            } else {
                RegisterAlias::R10_USR
            }
        }
        11 => {
            if mode == Aarch32Mode::Fiq {
                RegisterAlias::R11_FIQ
            } else {
                RegisterAlias::R11_USR
            }
        }
        12 => {
            if mode == Aarch32Mode::Fiq {
                RegisterAlias::R12_FIQ
            } else {
                RegisterAlias::R12_USR
            }
        }
        13 => match mode {
            Aarch32Mode::User | Aarch32Mode::System => RegisterAlias::SP_USR,
            Aarch32Mode::Fiq => RegisterAlias::SP_FIQ,
            Aarch32Mode::Irq => RegisterAlias::SP_IRQ,
            Aarch32Mode::Supervisor => RegisterAlias::SP_SVC,
            Aarch32Mode::Abort => RegisterAlias::SP_ABT,
            Aarch32Mode::Hypervisor => RegisterAlias::SP_HYP,
            Aarch32Mode::Undefined => RegisterAlias::SP_UND,
            Aarch32Mode::Monitor => panic!("no such AArch32 mode: {mode:?}"),
        },
        14 => match mode {
            Aarch32Mode::User | Aarch32Mode::Hypervisor | Aarch32Mode::System => {
                RegisterAlias::LR_USR
            }
            Aarch32Mode::Fiq => RegisterAlias::LR_FIQ,
            Aarch32Mode::Irq => RegisterAlias::LR_IRQ,
            Aarch32Mode::Supervisor => RegisterAlias::LR_SVC,
            Aarch32Mode::Abort => RegisterAlias::LR_ABT,
            Aarch32Mode::Undefined => RegisterAlias::LR_UND,
            Aarch32Mode::Monitor => panic!("no such AArch32 mode: {mode:?}"),
        },
        _ => panic!("register index {reg_index} out of banked range (8-14)"),
    }
}
