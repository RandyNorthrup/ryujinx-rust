// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Replaces constant-buffer draw parameter references with input variable loads.
//!
//! When the GPU accessor reports that draw parameters (base vertex, base
//! instance, draw index) come from a constant buffer, this pass rewrites
//! those constant-buffer operand sources to `Load(Input, IoVariable::*)` and
//! flags `FeatureFlags::DRAW_PARAMETERS`.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use crate::constants;
use crate::gpu_accessor::GpuAccessor;
use crate::ir::{BasicBlock, Instruction, IoVariable, IrNode, OperandType, Operation, StorageKind};
use crate::translation::emitter_context::{const_val, local};
use crate::translation::feature_flags::FeatureFlags;

/// Runs the draw-parameters replacement over all operations in `block`.
///
/// Returns the `FeatureFlags` that should be OR'd into the used-features set.
pub fn run_pass(gpu_accessor: &dyn GpuAccessor, block: &mut BasicBlock) -> FeatureFlags {
    let mut flags = FeatureFlags::NONE;
    let use_cbuf = gpu_accessor.query_has_constant_buffer_draw_parameters();

    // Build new operations list, inserting loads before operations that need them.
    let mut new_ops: Vec<IrNode> = Vec::with_capacity(block.operations.len());

    for node in block.operations.drain(..) {
        let IrNode::Op(mut operation) = node else {
            new_ops.push(node);
            continue;
        };

        if use_cbuf {
            if replace_constant_buffer_with_draw_parameters(&mut operation, &mut new_ops) {
                flags |= FeatureFlags::DRAW_PARAMETERS;
            }
        } else if has_constant_buffer_draw_parameters(&operation) {
            flags |= FeatureFlags::DRAW_PARAMETERS;
        }

        new_ops.push(IrNode::Op(operation));
    }

    block.operations = new_ops;
    flags
}

/// Byte offsets (divided by 4) for the NVN draw parameters in cbuf slot 0.
const BASE_VERTEX_WORD: i32 = constants::NVN_BASE_VERTEX_BYTE_OFFSET as i32 / 4;
const BASE_INSTANCE_WORD: i32 = constants::NVN_BASE_INSTANCE_BYTE_OFFSET as i32 / 4;
const DRAW_INDEX_WORD: i32 = constants::NVN_DRAW_INDEX_BYTE_OFFSET as i32 / 4;

/// Checks each source; if it references a known draw-parameter cbuf offset,
/// inserts a `Load(Input, IoVariable)` before the current position and
/// rewrites the source.  Returns `true` if any source was replaced.
fn replace_constant_buffer_with_draw_parameters(
    operation: &mut Operation,
    preceding_ops: &mut Vec<IrNode>,
) -> bool {
    let mut modified = false;

    for src in &mut operation.sources {
        if src.op_type != OperandType::ConstantBuffer || src.cbuf_slot() != 0 {
            continue;
        }
        let io_var = match src.cbuf_offset() {
            BASE_VERTEX_WORD => IoVariable::BaseVertex,
            BASE_INSTANCE_WORD => IoVariable::BaseInstance,
            DRAW_INDEX_WORD => IoVariable::DrawIndex,
            _ => continue,
        };

        // Insert a Load(Input, ioVar) before the current operation.
        let dest = local();
        let load_op = Operation::with_storage(
            Instruction::LOAD,
            StorageKind::Input,
            Some(dest),
            vec![const_val(io_var as i32)],
        );
        preceding_ops.push(IrNode::Op(load_op));

        *src = dest;
        modified = true;
    }

    modified
}

/// Returns `true` if any source references one of the known draw-parameter
/// cbuf offsets (but does NOT rewrite them).
fn has_constant_buffer_draw_parameters(operation: &Operation) -> bool {
    operation.sources.iter().any(|src| {
        src.op_type == OperandType::ConstantBuffer
            && src.cbuf_slot() == 0
            && matches!(
                src.cbuf_offset(),
                BASE_VERTEX_WORD | BASE_INSTANCE_WORD | DRAW_INDEX_WORD
            )
    })
}
