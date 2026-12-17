// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A32/Thumb branch instruction emitters.
//!
//! Each public function implements a single A32 or Thumb branch
//! instruction by emitting IR operations into the [`ArmEmitterContext`].
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit32` (flow portion).

use crate::decoders::{OpCode32, OpCodeT32};
use crate::intermediate_repr::BasicBlockFrequency;
use crate::state::{PState, RegisterAlias};
use crate::translation::{ArmEmitterContext, CurrOp};

use super::inst_emit_flow_helper::{emit_bx_write_pc, emit_call, emit_virtual_jump};
use super::inst_emit_helper::{get_banked_register_alias, get_int_a32, set_flag, set_int_a32};
use super::inst_emit_memory_helper::{emit_read_int, emit_read_int_aligned};

// ---------------------------------------------------------------------------
// B -- unconditional branch (A32/Thumb)
// ---------------------------------------------------------------------------

/// `B` -- unconditional branch to PC-relative target.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a branch-immediate type.
pub fn emit_b_32(ctx: &mut ArmEmitterContext) {
    let imm = get_b_imm_immediate(ctx);
    #[allow(clippy::cast_sign_loss)]
    let label = ctx.get_label(imm as u64);
    ctx.ctx.branch(label);
}

// ---------------------------------------------------------------------------
// BL -- branch with link
// ---------------------------------------------------------------------------

/// `BL` -- branch with link. Stores return address in LR, then calls.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a branch-immediate type.
pub fn emit_bl_32(ctx: &mut ArmEmitterContext) {
    emit_blx_impl(ctx, false);
}

// ---------------------------------------------------------------------------
// BLX (immediate) -- branch with link and exchange
// ---------------------------------------------------------------------------

/// `BLX` (immediate) -- branch with link and exchange to Thumb/ARM.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a branch-immediate type.
pub fn emit_blx_32(ctx: &mut ArmEmitterContext) {
    emit_blx_impl(ctx, true);
}

/// Shared implementation for `BL` and `BLX` (immediate).
#[allow(clippy::cast_possible_wrap)]
fn emit_blx_impl(ctx: &mut ArmEmitterContext, exchange: bool) {
    let op = ctx.curr_op.expect("no current opcode");
    let (immediate, is_thumb, pc) = match op {
        CurrOp::A32(OpCode32::BImm(ref v)) => (v.immediate, v.base.is_thumb, v.base.get_pc()),
        CurrOp::T32(OpCodeT32::BImm24(ref v)) => (v.immediate, v.base.is_thumb, v.base.get_pc()),
        _ => panic!("emit_blx_impl: expected A32 BImm or T32 BImm24 opcode"),
    };

    let current_pc: u32 = if is_thumb { pc | 1 } else { pc.wrapping_sub(4) };

    let lr_alias = get_banked_register_alias(ctx.mode, RegisterAlias::AARCH32_LR);
    let pc_const = ctx.ctx.const_i32(current_pc as i32);
    set_int_a32(ctx, lr_alias, pc_const);

    // If exchange, swap ARM <-> Thumb mode.
    if exchange {
        let new_t = ctx.ctx.const_i32(i32::from(!is_thumb));
        set_flag(ctx, PState::TFlag, new_t);
    }

    #[allow(clippy::cast_sign_loss)]
    emit_call(ctx, immediate as u64);
}

// ---------------------------------------------------------------------------
// BLXR -- branch with link and exchange (register)
// ---------------------------------------------------------------------------

/// `BLX Rm` -- branch with link and exchange via register.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a register branch opcode.
#[allow(clippy::cast_possible_wrap)]
pub fn emit_blxr_32(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.expect("no current opcode");
    let (rm, is_thumb, pc) = match op {
        CurrOp::A32(OpCode32::BReg(ref v)) => (v.rm, v.base.is_thumb, v.base.get_pc()),
        CurrOp::T16(crate::decoders::OpCodeT16::BReg(ref v)) => {
            (v.rm, v.base.is_thumb, v.base.get_pc())
        }
        _ => panic!("emit_blxr_32: expected A32 or T16 BReg opcode"),
    };

    // Copy Rm before potentially overwriting LR (Rm might be LR).
    let rm_val = get_int_a32(ctx, rm as i32);
    let addr = ctx.ctx.copy(rm_val);
    let one = ctx.ctx.const_i32(1);
    let bit_one = ctx.ctx.bitwise_and(addr, one);

    let current_pc: u32 = if is_thumb {
        (pc.wrapping_sub(2)) | 1
    } else {
        pc.wrapping_sub(4)
    };

    let lr_alias = get_banked_register_alias(ctx.mode, RegisterAlias::AARCH32_LR);
    let pc_const = ctx.ctx.const_i32(current_pc as i32);
    set_int_a32(ctx, lr_alias, pc_const);

    set_flag(ctx, PState::TFlag, bit_one);

    emit_bx_write_pc(ctx, addr, 0);
}

// ---------------------------------------------------------------------------
// BX -- branch and exchange (register)
// ---------------------------------------------------------------------------

/// `BX Rm` -- branch and exchange to address in register.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not a register branch opcode.
#[allow(clippy::cast_possible_wrap)]
pub fn emit_bx_32(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.expect("no current opcode");
    let rm = match op {
        CurrOp::A32(OpCode32::BReg(ref v)) => v.rm,
        CurrOp::T16(crate::decoders::OpCodeT16::BReg(ref v)) => v.rm,
        _ => panic!("emit_bx_32: expected A32 or T16 BReg opcode"),
    };

    let addr = get_int_a32(ctx, rm as i32);
    emit_bx_write_pc(ctx, addr, rm as i32);
}

// ---------------------------------------------------------------------------
// CBNZ/CBZ -- compare and branch (T16 only)
// ---------------------------------------------------------------------------

/// `CBNZ` -- compare and branch on non-zero (Thumb-1).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `OpCodeT16::BImmCmp`.
pub fn emit_cbnz_32(ctx: &mut ArmEmitterContext) {
    emit_cb(ctx, true);
}

/// `CBZ` -- compare and branch on zero (Thumb-1).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `OpCodeT16::BImmCmp`.
pub fn emit_cbz_32(ctx: &mut ArmEmitterContext) {
    emit_cb(ctx, false);
}

/// Shared implementation for `CBNZ` and `CBZ`.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn emit_cb(ctx: &mut ArmEmitterContext, on_not_zero: bool) {
    let op = ctx.curr_op.expect("no current opcode");
    let (rn, immediate) = match op {
        CurrOp::T16(crate::decoders::OpCodeT16::BImmCmp(ref v)) => (v.rn, v.immediate),
        _ => panic!("emit_cb: expected T16 BImmCmp opcode"),
    };

    let value = get_int_a32(ctx, rn as i32);
    let lbl_target = ctx.get_label(immediate as u64);

    if on_not_zero {
        ctx.ctx
            .branch_if_true(lbl_target, value, BasicBlockFrequency::Default);
    } else {
        ctx.ctx
            .branch_if_false(lbl_target, value, BasicBlockFrequency::Default);
    }
}

// ---------------------------------------------------------------------------
// IT -- If-Then block (T16 only)
// ---------------------------------------------------------------------------

/// `IT` -- set up an If-Then block for conditional execution (Thumb-1).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `OpCodeT16::IfThen`.
pub fn emit_it_32(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.expect("no current opcode");
    let conds = match op {
        CurrOp::T16(crate::decoders::OpCodeT16::IfThen(ref v)) => v.conds().to_vec(),
        _ => panic!("emit_it_32: expected T16 IfThen opcode"),
    };

    ctx.set_if_then_block_state(conds);
}

// ---------------------------------------------------------------------------
// TBB/TBH -- table branch (T32 only)
// ---------------------------------------------------------------------------

/// `TBB` -- table branch byte (Thumb-2).
pub fn emit_tbb_32(ctx: &mut ArmEmitterContext) {
    emit_tb(ctx, false);
}

/// `TBH` -- table branch halfword (Thumb-2).
pub fn emit_tbh_32(ctx: &mut ArmEmitterContext) {
    emit_tb(ctx, true);
}

/// Shared implementation for TBB/TBH.
fn emit_tb(ctx: &mut ArmEmitterContext, halfword: bool) {
    let op = ctx.curr_op.expect("no current opcode");
    let (rn, rm, pc) = match op {
        CurrOp::T32(OpCodeT32::Tb(ref v)) => (v.rn, v.rm, v.base.get_pc()),
        _ => panic!("emit_tb: expected T32 Tb opcode"),
    };

    let rn_val = get_int_a32(ctx, rn as i32);
    let rm_val = get_int_a32(ctx, rm as i32);

    let halfwords = if halfword {
        let one = ctx.ctx.const_i32(1);
        let shifted = ctx.ctx.shift_left(rm_val, one);
        let address = ctx.ctx.add(rn_val, shifted);
        emit_read_int(ctx, address, 1)
    } else {
        let address = ctx.ctx.add(rn_val, rm_val);
        emit_read_int_aligned(ctx, address, 0)
    };

    let pc_const = ctx.ctx.const_i32(pc as i32);
    let one = ctx.ctx.const_i32(1);
    let offset = ctx.ctx.shift_left(halfwords, one);
    let target = ctx.ctx.add(pc_const, offset);

    emit_virtual_jump(ctx, target, false);
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Extract the immediate field from the current A32/Thumb branch-immediate opcode.
fn get_b_imm_immediate(ctx: &ArmEmitterContext) -> i64 {
    let op = ctx.curr_op.expect("no current opcode");
    match op {
        CurrOp::A32(OpCode32::BImm(ref v)) => v.immediate,
        CurrOp::T16(crate::decoders::OpCodeT16::BImm8(ref v)) => v.immediate,
        CurrOp::T16(crate::decoders::OpCodeT16::BImm11(ref v)) => v.immediate,
        CurrOp::T32(OpCodeT32::BImm20(ref v)) => v.immediate,
        CurrOp::T32(OpCodeT32::BImm24(ref v)) => v.immediate,
        _ => panic!("get_b_imm_immediate: expected A32/T16/T32 branch-immediate opcode"),
    }
}
