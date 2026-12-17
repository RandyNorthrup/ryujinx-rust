// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Replaces 8/16-bit shared memory stores with CAS-loop helper function calls.
//!
//! When the storage kind is `SharedMemory8` or `SharedMemory16`, the `Store`
//! instruction is lowered to a `Call` to the appropriate
//! `SharedStore8`/`SharedStore16` helper function.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use crate::ir::{BasicBlock, Instruction, OperandType, StorageKind};
use crate::translation::emitter_context::const_val;
use crate::translation::helper_function_manager::HelperFunctionManager;
use crate::translation::helper_function_name::HelperFunctionName;

/// Runs the pass over all operations in `block`.
pub fn run_pass(hfm: &mut HelperFunctionManager, block: &mut BasicBlock) {
    for node in &mut block.operations {
        let Some(op) = node.as_operation_mut() else {
            continue;
        };

        let name = match op.storage_kind {
            StorageKind::SharedMemory8 => HelperFunctionName::SharedStore8,
            StorageKind::SharedMemory16 => HelperFunctionName::SharedStore16,
            _ => continue,
        };

        if op.inst != Instruction::STORE {
            continue;
        }

        let memory_id = op.sources[0];
        let byte_offset = op.sources[1];
        let value = op.sources[2];

        debug_assert_eq!(memory_id.op_type, OperandType::Constant);

        let function_id = hfm.get_or_create_function_id_with_id(name, memory_id.value);

        op.inst = Instruction::CALL;
        op.storage_kind = StorageKind::None;
        op.index = 0;
        op.dests.clear();
        op.sources = vec![const_val(function_id as i32), byte_offset, value];
    }
}
