// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Replaces Ampere warp-cooperative matrix instructions (`HMMA`, `IMMA`,
//! `MOVM`) with calls to shared pure-value helper functions generated on
//! demand by [`HelperFunctionManager`].
//!
//! Large DLSS / neural compute shaders issue hundreds to thousands of `HMMA`,
//! `IMMA`, and `MOVM` instructions per kernel. Lowering each call site to a
//! shared pure-value helper (returning `ivec4`/`ivec2`/`int` with zero
//! pointer parameters and `FunctionControl::DONT_INLINE`) shrinks emitted
//! SPIR-V by ~30x–60x and prevents multi-minute driver compilation stalls
//! while preserving identical lane-level semantics.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use crate::gpu_accessor::GpuAccessor;
use crate::ir::{BasicBlock, Instruction};
use crate::translation::emitter_context::const_val;
use crate::translation::helper_function_manager::HelperFunctionManager;

/// Lowers `Instruction::HMMA`, `Instruction::IMMA`, and `Instruction::MOVM`
/// nodes in `block` to pure-value helper function calls.
pub fn run_pass(
    hfm: &mut HelperFunctionManager,
    gpu_accessor: &dyn GpuAccessor,
    block: &mut BasicBlock,
) {
    for node in &mut block.operations {
        let Some(op) = node.as_operation_mut() else {
            continue;
        };

        let function_id = match op.inst {
            Instruction::HMMA => {
                let subgroup_size = gpu_accessor.query_host_subgroup_size();
                hfm.get_or_create_hmma_function_id(op.index, subgroup_size)
            }
            Instruction::IMMA => {
                let subgroup_size = gpu_accessor.query_host_subgroup_size();
                hfm.get_or_create_imma_function_id(op.index, subgroup_size)
            }
            Instruction::MOVM => {
                let subgroup_size = gpu_accessor.query_host_subgroup_size();
                hfm.get_or_create_movm_function_id(subgroup_size)
            }
            _ => continue,
        };

        let mut call_sources = Vec::with_capacity(1 + op.sources.len());
        call_sources.push(const_val(function_id as i32));
        call_sources.extend_from_slice(&op.sources);

        op.inst = Instruction::CALL;
        op.index = 0;
        op.sources = call_sources;
    }
}
