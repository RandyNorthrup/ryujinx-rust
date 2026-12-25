// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Flow-control emitter helper functions.
//!
//! Condition-code evaluation, conditional branching, calls, jumps, and
//! return-to-dispatcher helpers used by both A64 and A32 branch emitters.
//!
//! This mirrors the C# `ARMeilleure.Instructions.InstEmitFlowHelper` class.

use crate::decoders::{Condition, OpCode32};
use crate::intermediate_repr::{BasicBlockFrequency, Comparison, OperandId, OperandType};
use crate::state::{NativeContext, PState, RegisterAlias};
use crate::translation::{ArmEmitterContext, CurrOp};

use super::inst_emit_helper::{get_flag, set_flag};

// ---------------------------------------------------------------------------
// Conditional branching
// ---------------------------------------------------------------------------

/// Emit a conditional branch to `target` based on the ARM condition code.
///
/// If `cond` is `Condition::Al`, emits an unconditional branch.
/// Otherwise, evaluates the condition from NZCV flags and branches
/// if true.
pub fn emit_cond_branch(ctx: &mut ArmEmitterContext, target: OperandId, cond: Condition) {
    if cond == Condition::Al {
        ctx.ctx.branch(target);
    } else {
        let cond_true = get_cond_true(ctx, cond);
        ctx.ctx
            .branch_if_true(target, cond_true, BasicBlockFrequency::Default);
    }
}

/// Evaluate an ARM condition code by reading NZCV flags.
///
/// First attempts comparison fusion (folding a preceding CMP/CMN into
/// the branch). If fusion is not possible, evaluates the condition from
/// individual flag registers.
///
/// Returns an I32 operand that is 1 when the condition is true, 0 otherwise.
pub fn get_cond_true(ctx: &mut ArmEmitterContext, condition: Condition) -> OperandId {
    // Try comparison fusion first.
    if let Some(result) = ctx.try_get_comparison_result(condition) {
        return result;
    }

    let one = ctx.ctx.const_i32(1);

    match condition {
        Condition::Eq => get_flag(ctx, PState::ZFlag),
        Condition::Ne => {
            let z = get_flag(ctx, PState::ZFlag);
            inverse(ctx, z)
        }
        Condition::GeUn => get_flag(ctx, PState::CFlag),
        Condition::LtUn => {
            let c = get_flag(ctx, PState::CFlag);
            inverse(ctx, c)
        }
        Condition::Mi => get_flag(ctx, PState::NFlag),
        Condition::Pl => {
            let n = get_flag(ctx, PState::NFlag);
            inverse(ctx, n)
        }
        Condition::Vs => get_flag(ctx, PState::VFlag),
        Condition::Vc => {
            let v = get_flag(ctx, PState::VFlag);
            inverse(ctx, v)
        }
        Condition::GtUn => {
            let c = get_flag(ctx, PState::CFlag);
            let z = get_flag(ctx, PState::ZFlag);
            let inv_z = inverse(ctx, z);
            ctx.ctx.bitwise_and(c, inv_z)
        }
        Condition::LeUn => {
            let c = get_flag(ctx, PState::CFlag);
            let z = get_flag(ctx, PState::ZFlag);
            let inv_c = inverse(ctx, c);
            ctx.ctx.bitwise_or(inv_c, z)
        }
        Condition::Ge => {
            let n = get_flag(ctx, PState::NFlag);
            let v = get_flag(ctx, PState::VFlag);
            ctx.ctx.i_compare_equal(n, v)
        }
        Condition::Lt => {
            let n = get_flag(ctx, PState::NFlag);
            let v = get_flag(ctx, PState::VFlag);
            ctx.ctx.i_compare_not_equal(n, v)
        }
        Condition::Gt => {
            let n = get_flag(ctx, PState::NFlag);
            let z = get_flag(ctx, PState::ZFlag);
            let v = get_flag(ctx, PState::VFlag);
            let inv_z = inverse(ctx, z);
            let n_eq_v = ctx.ctx.i_compare_equal(n, v);
            ctx.ctx.bitwise_and(inv_z, n_eq_v)
        }
        Condition::Le => {
            let n = get_flag(ctx, PState::NFlag);
            let z = get_flag(ctx, PState::ZFlag);
            let v = get_flag(ctx, PState::VFlag);
            let n_ne_v = ctx.ctx.i_compare_not_equal(n, v);
            ctx.ctx.bitwise_or(z, n_ne_v)
        }
        // Al/Nv: always true.
        Condition::Al | Condition::Nv => one,
    }
}

/// Helper: invert a boolean I32 value (XOR with 1).
fn inverse(ctx: &mut ArmEmitterContext, val: OperandId) -> OperandId {
    let one = ctx.ctx.const_i32(1);
    ctx.ctx.bitwise_exclusive_or(val, one)
}

// ---------------------------------------------------------------------------
// Call / Jump / Return helpers
// ---------------------------------------------------------------------------

/// Emit a direct call to `immediate` (guest address).
///
/// In single-step mode, returns directly with the target address. If the block
/// after the call is part of the function, calls the target natively and continues
/// there. Otherwise the call leaves the function: if it is recursive (same as the
/// entry address), emits a local branch, else returns the target to the dispatch
/// loop via `emit_table_branch` (the link register was set by the calling
/// instruction emitter).
pub fn emit_call(ctx: &mut ArmEmitterContext, immediate: u64) {
    if ctx.is_single_step {
        #[allow(clippy::cast_possible_wrap)]
        let addr = ctx.ctx.const_i64(immediate as i64);
        ctx.emit_function_return(addr);
        return;
    }

    if ctx.call_continues() {
        #[allow(clippy::cast_possible_wrap)]
        let addr = ctx.ctx.const_i64(immediate as i64);
        emit_guest_call(ctx, addr);
        return;
    }

    let is_recursive = immediate == ctx.entry_address;

    if is_recursive {
        let label = ctx.get_label(immediate);
        ctx.ctx.branch(label);
    } else {
        #[allow(clippy::cast_possible_wrap)]
        let addr = ctx.ctx.const_i64(immediate as i64);
        emit_table_branch(ctx, addr);
    }
}

/// Emit an indirect call (computed target address).
///
/// In single-step mode, zero-extends I32 targets and returns. Otherwise calls the
/// target natively if the block after the call is part of the function, and
/// dispatches via `emit_table_branch` if not.
pub fn emit_virtual_call(ctx: &mut ArmEmitterContext, target: OperandId) {
    let target = widen_i32_to_i64(ctx, target);
    if ctx.is_single_step {
        ctx.emit_function_return(target);
    } else if ctx.call_continues() {
        emit_guest_call(ctx, target);
    } else {
        emit_table_branch(ctx, target);
    }
}

/// Emit a native call from the current instruction to the guest function at
/// `target`, continuing with the next block once it returns there.
fn emit_guest_call(ctx: &mut ArmEmitterContext, target: OperandId) {
    let return_pc = next_instruction_address(ctx);
    let return_address = ctx
        .ctx
        .const_i64(i64::from_ne_bytes(return_pc.to_ne_bytes()));
    ctx.emit_guest_call(target, return_address);
}

/// Emit an indirect jump (computed target address).
///
/// If `is_return` is true, or in single-step mode, emits a return. Otherwise
/// returns the target to the dispatch loop via `emit_table_branch`.
pub fn emit_virtual_jump(ctx: &mut ArmEmitterContext, target: OperandId, is_return: bool) {
    if is_return || ctx.is_single_step {
        emit_return(ctx, target);
    } else {
        let target = widen_i32_to_i64(ctx, target);
        emit_table_branch(ctx, target);
    }
}

/// Emit a guest function return to the given target address.
///
/// A64 code may have been entered by a native call, which its return pairs with.
/// A32 code never is.
pub fn emit_return(ctx: &mut ArmEmitterContext, target: OperandId) {
    let ret_target = widen_i32_to_i64(ctx, target);
    if matches!(ctx.curr_op, Some(CurrOp::A64(_))) {
        ctx.emit_guest_return(ret_target);
    } else {
        ctx.emit_function_return(ret_target);
    }
}

/// Leave the function and every native call it is nested in, resuming after the
/// current instruction. Used once the guest has invalidated instructions: any of
/// those functions may have been compiled from the old ones.
///
/// Callers unwind because the resume address is never the return address of a
/// call, the current instruction not being one.
pub(super) fn emit_leave_stale_code(ctx: &mut ArmEmitterContext) {
    let next_pc = next_instruction_address(ctx);
    let next_pc = ctx.ctx.const_i64(i64::from_ne_bytes(next_pc.to_ne_bytes()));
    emit_return(ctx, next_pc);
}

/// The guest address right after the current instruction.
const fn next_instruction_address(ctx: &ArmEmitterContext) -> u64 {
    let op = ctx.curr_op.as_ref().expect("no current opcode");
    op.address() + op.op_code_size_in_bytes()
}

/// Emit the `Bx`-style write to PC for `AArch32`.
///
/// Checks bit 0 of the target to determine ARM vs Thumb mode, sets the
/// T flag, masks the address appropriately, and emits a virtual jump.
pub fn emit_bx_write_pc(ctx: &mut ArmEmitterContext, pc: OperandId, source_register: i32) {
    let is_return = source_register == RegisterAlias::AARCH32_LR || is_a32_return(ctx);

    let one = ctx.ctx.const_i32(1);
    let mode = ctx.ctx.bitwise_and(pc, one);

    set_flag(ctx, PState::TFlag, mode);

    let mask_thumb = ctx.ctx.const_i32(!1);
    let mask_arm = ctx.ctx.const_i32(!3);
    let addr_thumb = ctx.ctx.bitwise_and(pc, mask_thumb);
    let addr_arm = ctx.ctx.bitwise_and(pc, mask_arm);
    let addr = ctx.ctx.conditional_select(mode, addr_thumb, addr_arm);

    emit_virtual_jump(ctx, addr, is_return);
}

/// Emit a call depth check and increment at function entry.
///
/// If the call depth exceeds [`NativeContext::MAX_CALL_DEPTH`], returns early with
/// the `guest_address` to unwind deep recursion. Otherwise increments the
/// counter and proceeds.
///
/// NOTE: this is gated on `enable_deep_call_recursion_protection`.
/// Currently always enabled.
pub fn emit_call_depth_check_and_increment(
    ctx: &mut ArmEmitterContext,
    guest_address: OperandId,
    enable_deep_call_recursion_protection: bool,
) {
    if !enable_deep_call_recursion_protection {
        return;
    }

    let native_ctx = ctx.ctx.load_argument(OperandType::I64, 0);
    let offset = call_depth_offset();
    let offset_op = ctx.ctx.const_i64(offset);
    let call_depth_addr = ctx.ctx.add(native_ctx, offset_op);
    let current_depth = ctx.ctx.load(OperandType::I32, call_depth_addr);
    let lbl_do_call = ctx.ctx.label();

    let max_depth = ctx.ctx.const_i32(NativeContext::MAX_CALL_DEPTH);
    ctx.ctx.branch_if(
        lbl_do_call,
        current_depth,
        max_depth,
        Comparison::LessUi,
        BasicBlockFrequency::Default,
    );

    // Exceeded max depth: decrement and return.
    let one = ctx.ctx.const_i32(1);
    let decremented = ctx.ctx.subtract(current_depth, one);
    ctx.ctx.store(call_depth_addr, decremented);
    ctx.emit_function_return(guest_address);

    // Normal: increment and continue.
    ctx.ctx
        .mark_label(lbl_do_call, BasicBlockFrequency::Default);
    let incremented = ctx.ctx.add(current_depth, one);
    ctx.ctx.store(call_depth_addr, incremented);
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Emit the dispatch sequence for an indirect jump or a call.
///
/// Flushes guest state and returns the target PC to the caller's dispatch loop
/// (which resolves the next compiled function via its lock-free flat table).
/// A call's link register is already set by its instruction emitter, so the
/// callee's `RET` returns to the instruction after the call.
fn emit_table_branch(ctx: &mut ArmEmitterContext, guest_address: OperandId) {
    ctx.ctx.store_to_context();
    let guest_addr = widen_i32_to_i64(ctx, guest_address);
    ctx.emit_function_return(guest_addr);
}

/// Check whether the current A32/Thumb instruction is a return (B LR / POP {PC} pattern).
pub(super) const fn is_a32_return(ctx: &ArmEmitterContext) -> bool {
    let Some(curr) = &ctx.curr_op else {
        return false;
    };
    match curr {
        CurrOp::A32(op32) => match op32 {
            // Setting PC using LDM is nearly always a return.
            OpCode32::MemMult(_) => true,
            OpCode32::AluRsImm(op) => op.rm == RegisterAlias::AARCH32_LR as u32,
            OpCode32::AluRsReg(op) => op.rm == RegisterAlias::AARCH32_LR as u32,
            OpCode32::AluReg(op) => op.rm == RegisterAlias::AARCH32_LR as u32,
            // Setting PC to an address stored on the stack is nearly always a return.
            OpCode32::MemImm(op) => {
                op.mem.rn == RegisterAlias::AARCH32_SP as u32 && op.mem.w_back && !op.mem.index
            }
            _ => false,
        },
        CurrOp::T16(op16) => match op16 {
            crate::decoders::OpCodeT16::MemMult(_) | crate::decoders::OpCodeT16::MemStack(_) => {
                true
            }
            crate::decoders::OpCodeT16::AluRegHigh(op) => op.rm == RegisterAlias::AARCH32_LR as u32,
            _ => false,
        },
        CurrOp::T32(op32) => match op32 {
            crate::decoders::OpCodeT32::MemMult(_) => true,
            crate::decoders::OpCodeT32::AluRsImm(op) => op.rm == RegisterAlias::AARCH32_LR as u32,
            crate::decoders::OpCodeT32::AluReg(op) => op.rm == RegisterAlias::AARCH32_LR as u32,
            crate::decoders::OpCodeT32::MemImm8(op) => {
                op.rn == RegisterAlias::AARCH32_SP as u32 && op.w_back && !op.index
            }
            _ => false,
        },
        CurrOp::A64(_) | CurrOp::A32Simd(_) => false,
    }
}

/// Zero-extend an I32 operand to I64 if needed.
fn widen_i32_to_i64(ctx: &mut ArmEmitterContext, op: OperandId) -> OperandId {
    let ty = ctx.ctx.operand(op).ty;
    if ty == OperandType::I32 {
        ctx.ctx.zero_extend32(OperandType::I64, op)
    } else {
        op
    }
}

/// Byte offset of `NativeContext.CallDepth` from context base.
const fn call_depth_offset() -> i64 {
    NativeContext::call_depth_offset() as i64
}
