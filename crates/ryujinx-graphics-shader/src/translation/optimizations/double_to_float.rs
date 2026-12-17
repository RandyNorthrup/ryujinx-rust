// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Replaces FP64 pack/unpack operations with soft-float helper function calls.
//!
//! When the host does not support shader float64, `PackDouble2x32` becomes a
//! call to `ConvertDoubleToFloat` and `UnpackDouble2x32` becomes a call to
//! `ConvertFloatToDouble`.  All remaining FP64 instructions are demoted to
//! their FP32 equivalents via `turn_double_into_float`.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use crate::ir::Operation;
use crate::ir::{BasicBlock, Instruction};
use crate::translation::emitter_context::{const_val, local};
use crate::translation::helper_function_manager::HelperFunctionManager;
use crate::translation::helper_function_name::HelperFunctionName;

/// Runs the double-to-float lowering pass over a single basic block.
pub fn run_pass(hfm: &mut HelperFunctionManager, block: &mut BasicBlock) {
    let len = block.operations.len();
    let mut i = 0;
    while i < len {
        if let Some(op) = block.operations[i].as_operation_mut() {
            insert_soft_float64(hfm, op);
        }
        i += 1;
    }
}

/// Replaces a single FP64 pack/unpack operation in-place, or demotes it
/// to FP32.
fn insert_soft_float64(hfm: &mut HelperFunctionManager, operation: &mut Operation) {
    if operation.inst == Instruction::PACK_DOUBLE_2X32 {
        let function_id = hfm.get_or_create_function_id(HelperFunctionName::ConvertDoubleToFloat);

        let src0 = operation.sources[0];
        let src1 = operation.sources[1];
        let call_args = vec![const_val(function_id as i32), src0, src1];

        // The existing dest becomes the Call's dest; replace the operation.
        operation.inst = Instruction::CALL;
        operation.index = 0;
        operation.sources = call_args;
    } else if operation.inst == Instruction::UNPACK_DOUBLE_2X32 {
        let function_id = hfm.get_or_create_function_id(HelperFunctionName::ConvertFloatToDouble);

        let result_low = if operation.index == 0 {
            operation.dests.first().copied().unwrap_or_else(local)
        } else {
            local()
        };
        let result_high = if operation.index == 1 {
            operation.dests.first().copied().unwrap_or_else(local)
        } else {
            local()
        };

        let src0 = operation.sources[0];
        let call_args = vec![const_val(function_id as i32), src0, result_low, result_high];

        // Call has no destination (outputs are via out-arguments).
        operation.inst = Instruction::CALL;
        operation.index = 0;
        operation.dests.clear();
        operation.sources = call_args;
    } else {
        operation.turn_double_into_float();
    }
}
