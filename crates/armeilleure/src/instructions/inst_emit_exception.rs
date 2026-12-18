// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Exception instruction emitters (A64).
//!
//! Mirrors the C# `InstEmit` partial class for BRK, SVC, UND.

#![allow(dead_code)]

use crate::decoders::OpCode;
use crate::intermediate_repr::OperandType;
use crate::translation::ArmEmitterContext;

use super::inst_emit_flow_helper::emit_return;
use super::native_interface;

/// `BRK` -- breakpoint exception.
pub fn emit_brk(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::Exception(v) => v,
        _ => panic!("emit_brk: expected Exception opcode"),
    };

    let address = ctx.ctx.const_i64(op.base.address as i64);
    let id = ctx.ctx.const_i32(op.id as i32);

    ctx.ctx.store_to_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_exit_arm_fp_mode(ctx);
    }

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(native_interface::on_break as *const () as usize as i64);
    ctx.ctx.call(fn_addr, OperandType::None, &[address, id]);

    ctx.ctx.load_from_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_enter_arm_fp_mode(ctx);
    }

    let ret_addr = ctx.ctx.const_i64(op.base.address as i64);
    emit_return(ctx, ret_addr);
}

/// `SVC` -- supervisor call.
pub fn emit_svc(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a64() {
        OpCode::Exception(v) => v,
        _ => panic!("emit_svc: expected Exception opcode"),
    };

    let address = ctx.ctx.const_i64(op.base.address as i64);
    let id = ctx.ctx.const_i32(op.id as i32);

    ctx.ctx.store_to_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_exit_arm_fp_mode(ctx);
    }

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(native_interface::on_supervisor_call as *const () as usize as i64);
    ctx.ctx.call(fn_addr, OperandType::None, &[address, id]);

    ctx.ctx.load_from_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_enter_arm_fp_mode(ctx);
    }

    // A supervisor call is a synchronization point (C# `InstEmitException.cs:37`):
    // if the SVC stopped this context (`svcExitThread` -- the handler calls
    // `NativeContext::stop_running`, zeroing the counter), execution returns to
    // the dispatcher here instead of running the guest code after the SVC (the
    // nnSdk exit stub's defensive self-loop).
    crate::translation::translator::emit_synchronization(ctx);
}

/// `UND` -- undefined instruction trap.
///
/// Handles both a real `UDF` and the decoder's fallback for an unrecognized
/// instruction (the compiler emits `UDF #0` after a no-return call, so a decoded
/// function legitimately runs into one). Either way this emits the runtime
/// undefined-instruction trap rather than failing translation -- the address and
/// raw opcode come from the common [`OpCode`] accessors, so no specific opcode
/// variant is required.
pub fn emit_und(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let guest_addr = curr.address();
    let raw = curr.raw_op_code();

    let address = ctx.ctx.const_i64(guest_addr as i64);
    let raw_op_code = ctx.ctx.const_i32(raw as i32);

    ctx.ctx.store_to_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_exit_arm_fp_mode(ctx);
    }

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(native_interface::on_undefined as *const () as usize as i64);
    ctx.ctx
        .call(fn_addr, OperandType::None, &[address, raw_op_code]);

    ctx.ctx.load_from_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_enter_arm_fp_mode(ctx);
    }

    let ret_addr = ctx.ctx.const_i64(guest_addr as i64);
    emit_return(ctx, ret_addr);
}
