// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A64 branch instruction emitters.
//!
//! Each public function implements a single A64 branch instruction by
//! emitting IR operations into the [`ArmEmitterContext`].
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmit` (flow portion).

use crate::decoders::OpCode;
use crate::intermediate_repr::{BasicBlockFrequency, OperandId};
use crate::state::RegisterAlias;
use crate::translation::ArmEmitterContext;

use super::inst_emit_flow_helper::{
    emit_call, emit_cond_branch, emit_return, emit_virtual_call, emit_virtual_jump,
};
use super::inst_emit_helper::{get_int_or_zr, set_int_or_zr};

// ---------------------------------------------------------------------------
// B -- unconditional branch
// ---------------------------------------------------------------------------

/// `B` -- unconditional branch to PC-relative target.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BImmAl`.
pub fn emit_b(ctx: &mut ArmEmitterContext) {
    let imm = get_b_imm_al_immediate(ctx);
    #[allow(clippy::cast_sign_loss)]
    let label = ctx.get_label(imm as u64);
    ctx.ctx.branch(label);
}

// ---------------------------------------------------------------------------
// B.cond -- conditional branch
// ---------------------------------------------------------------------------

/// `B.cond` -- conditional branch to PC-relative target.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BImmCond`.
pub fn emit_b_cond(ctx: &mut ArmEmitterContext) {
    let (imm, cond) = get_b_imm_cond_fields(ctx);
    emit_branch_cond(ctx, imm, cond);
}

// ---------------------------------------------------------------------------
// BL -- branch with link
// ---------------------------------------------------------------------------

/// `BL` -- branch with link (direct call).
///
/// Stores the return address (current PC + 4) in LR, then calls the target.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BImmAl`.
pub fn emit_bl(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (imm, address) = match op {
        OpCode::BImmAl(v) => (v.bimm.immediate, v.bimm.base.address),
        _ => panic!("expected BImmAl opcode"),
    };

    let ret_pc = address + 4;
    let ret_addr = ctx.ctx.const_i64(i64::from_ne_bytes(ret_pc.to_ne_bytes()));
    set_int_or_zr(ctx, RegisterAlias::LR, ret_addr);

    #[allow(clippy::cast_sign_loss)]
    emit_call(ctx, imm as u64);
}

// ---------------------------------------------------------------------------
// BLR -- branch with link to register
// ---------------------------------------------------------------------------

/// `BLR` -- branch with link to register (indirect call).
///
/// Copies Rn, stores PC+4 in LR, then emits a virtual call.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BReg`.
pub fn emit_blr(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (rn, address) = match op {
        OpCode::BReg(v) => (v.rn, v.base.address),
        _ => panic!("expected BReg opcode"),
    };

    // Copy Rn before writing LR (Rn may be LR).
    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    let n = ctx.ctx.copy(n);

    let ret_pc = address + 4;
    let ret_addr = ctx.ctx.const_i64(i64::from_ne_bytes(ret_pc.to_ne_bytes()));
    set_int_or_zr(ctx, RegisterAlias::LR, ret_addr);

    emit_virtual_call(ctx, n);
}

// ---------------------------------------------------------------------------
// BR -- branch to register
// ---------------------------------------------------------------------------

/// `BR` -- unconditional branch to register (indirect jump).
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BReg`.
pub fn emit_br(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rn = match op {
        OpCode::BReg(v) => v.rn,
        _ => panic!("expected BReg opcode"),
    };

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    emit_virtual_jump(ctx, n, rn == RegisterAlias::LR as u32);
}

/// `BR` at the end of a `switch`.
///
/// Stays in the function if the register holds the address of the case that `cases`
/// has for the `I64` value `index`, and is an ordinary [`emit_br`] otherwise. That
/// includes the cases that `is_in_function` denies for their address. All others must
/// be the start of a block.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BReg`.
pub fn emit_br_to_case(
    ctx: &mut ArmEmitterContext,
    index: OperandId,
    cases: &[u64],
    is_in_function: impl Fn(u64) -> bool,
) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rn = match op {
        OpCode::BReg(v) => v.rn,
        _ => panic!("expected BReg opcode"),
    };

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    let lbl_default = ctx.ctx.label();
    let case_labels: Vec<(u64, OperandId)> = cases
        .iter()
        .map(|&address| {
            let label = if is_in_function(address) {
                ctx.get_label(address)
            } else {
                lbl_default
            };
            (address, label)
        })
        .collect();
    ctx.ctx.branch_table(index, n, lbl_default, &case_labels);
    ctx.ctx
        .mark_label(lbl_default, BasicBlockFrequency::Default);
    emit_br(ctx);
}

// ---------------------------------------------------------------------------
// CBZ / CBNZ -- compare and branch on (not) zero
// ---------------------------------------------------------------------------

/// `CBNZ` -- compare and branch if not zero.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BImmCmp`.
pub fn emit_cbnz(ctx: &mut ArmEmitterContext) {
    emit_cb(ctx, true);
}

/// `CBZ` -- compare and branch if zero.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BImmCmp`.
pub fn emit_cbz(ctx: &mut ArmEmitterContext) {
    emit_cb(ctx, false);
}

fn emit_cb(ctx: &mut ArmEmitterContext, on_not_zero: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (imm, rt) = match op {
        OpCode::BImmCmp(v) => (v.bimm.immediate, v.rt),
        _ => panic!("expected BImmCmp opcode"),
    };

    #[allow(clippy::cast_possible_wrap)]
    let value = get_int_or_zr(ctx, rt as i32);
    emit_branch_value(ctx, imm, value, on_not_zero);
}

// ---------------------------------------------------------------------------
// RET -- return from subroutine
// ---------------------------------------------------------------------------

/// `RET` -- return from subroutine.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BReg`.
pub fn emit_ret(ctx: &mut ArmEmitterContext) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let rn = match op {
        OpCode::BReg(v) => v.rn,
        _ => panic!("expected BReg opcode"),
    };

    #[allow(clippy::cast_possible_wrap)]
    let n = get_int_or_zr(ctx, rn as i32);
    emit_return(ctx, n);
}

// ---------------------------------------------------------------------------
// TBZ / TBNZ -- test bit and branch on (not) zero
// ---------------------------------------------------------------------------

/// `TBNZ` -- test bit and branch if not zero.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BImmTest`.
pub fn emit_tbnz(ctx: &mut ArmEmitterContext) {
    emit_tb(ctx, true);
}

/// `TBZ` -- test bit and branch if zero.
///
/// # Panics
///
/// Panics if no current opcode is set or it is not `BImmTest`.
pub fn emit_tbz(ctx: &mut ArmEmitterContext) {
    emit_tb(ctx, false);
}

fn emit_tb(ctx: &mut ArmEmitterContext, on_not_zero: bool) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    let (imm, rt, bit) = match op {
        OpCode::BImmTest(v) => (v.bimm.immediate, v.rt, v.bit),
        _ => panic!("expected BImmTest opcode"),
    };

    #[allow(clippy::cast_possible_wrap)]
    let reg_val = get_int_or_zr(ctx, rt as i32);
    let mask = ctx.ctx.const_i64(1_i64 << bit);
    let value = ctx.ctx.bitwise_and(reg_val, mask);

    emit_branch_value(ctx, imm, value, on_not_zero);
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Extract the immediate from a `BImmAl` opcode.
fn get_b_imm_al_immediate(ctx: &ArmEmitterContext) -> i64 {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    match op {
        OpCode::BImmAl(v) => v.bimm.immediate,
        _ => panic!("expected BImmAl opcode"),
    }
}

/// Extract the immediate and condition from a `BImmCond` opcode.
fn get_b_imm_cond_fields(ctx: &ArmEmitterContext) -> (i64, crate::decoders::Condition) {
    let op = ctx.curr_op.as_ref().expect("no current opcode").as_a64();
    match op {
        OpCode::BImmCond(v) => (v.bimm.immediate, v.cond),
        _ => panic!("expected BImmCond opcode"),
    }
}

/// Emit a conditional branch given a condition code and branch immediate.
fn emit_branch_cond(ctx: &mut ArmEmitterContext, immediate: i64, cond: crate::decoders::Condition) {
    #[allow(clippy::cast_sign_loss)]
    let label = ctx.get_label(immediate as u64);
    emit_cond_branch(ctx, label, cond);
}

/// Emit a branch on zero / not-zero for the given value and branch immediate.
fn emit_branch_value(
    ctx: &mut ArmEmitterContext,
    immediate: i64,
    value: crate::intermediate_repr::OperandId,
    on_not_zero: bool,
) {
    #[allow(clippy::cast_sign_loss)]
    let label = ctx.get_label(immediate as u64);

    if on_not_zero {
        ctx.ctx
            .branch_if_true(label, value, BasicBlockFrequency::Default);
    } else {
        ctx.ctx
            .branch_if_false(label, value, BasicBlockFrequency::Default);
    }
}
