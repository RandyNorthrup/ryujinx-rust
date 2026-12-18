// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Exception instruction emitters (A32).
//!
//! Mirrors the C# `InstEmit32` partial class for SVC and Trap (BKPT).

#![allow(dead_code)]

use crate::decoders::OpCode32;
use crate::intermediate_repr::OperandType;
use crate::translation::{ArmEmitterContext, CurrOp};

use super::inst_emit_flow_helper::emit_return;
use super::native_interface;

/// Read the exception `id` and `address` from A32 or T16 exception opcodes.
fn read_exception_op(ctx: &ArmEmitterContext) -> (u32, u64) {
    let curr = ctx.curr_op.expect("no current opcode");
    match curr {
        CurrOp::A32(ref a32) => match a32 {
            OpCode32::Exception(v) => (v.id, v.base.address),
            _ => panic!("read_exception_op: expected A32 Exception opcode"),
        },
        CurrOp::T16(ref t16) => {
            use crate::decoders::OpCodeT16;
            match t16 {
                OpCodeT16::Exception(v) => (v.id, v.base.address),
                _ => panic!("read_exception_op: expected T16 Exception opcode"),
            }
        }
        _ => panic!("read_exception_op: expected A32 or T16 opcode"),
    }
}

/// `SVC` / `SWI` -- supervisor call (A32/Thumb).
pub fn emit_svc_32(ctx: &mut ArmEmitterContext) {
    let (id, address) = read_exception_op(ctx);

    let addr_op = ctx.ctx.const_i64(address as i64);
    let id_op = ctx.ctx.const_i32(id as i32);

    ctx.ctx.store_to_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_exit_arm_fp_mode(ctx);
    }

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(native_interface::on_supervisor_call as *const () as usize as i64);
    ctx.ctx.call(fn_addr, OperandType::None, &[addr_op, id_op]);

    ctx.ctx.load_from_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_enter_arm_fp_mode(ctx);
    }

    // A supervisor call is a synchronization point (C# `InstEmitException32.cs:21`):
    // a stopped context returns to the dispatcher here instead of executing the
    // guest code after the SVC.
    crate::translation::translator::emit_synchronization(ctx);
}

/// `BKPT` / Trap -- breakpoint (A32/Thumb).
pub fn emit_trap_32(ctx: &mut ArmEmitterContext) {
    let (id, address) = read_exception_op(ctx);

    let addr_op = ctx.ctx.const_i64(address as i64);
    let id_op = ctx.ctx.const_i32(id as i32);

    ctx.ctx.store_to_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_exit_arm_fp_mode(ctx);
    }

    #[allow(clippy::cast_possible_wrap)]
    let fn_addr = ctx
        .ctx
        .const_i64(native_interface::on_break as *const () as usize as i64);
    ctx.ctx.call(fn_addr, OperandType::None, &[addr_op, id_op]);

    ctx.ctx.load_from_context();
    if ctx.needs_fp_sync() {
        super::arm_fp_mode::emit_enter_arm_fp_mode(ctx);
    }

    let ret_addr = ctx.ctx.const_i64(address as i64);
    emit_return(ctx, ret_addr);
}
