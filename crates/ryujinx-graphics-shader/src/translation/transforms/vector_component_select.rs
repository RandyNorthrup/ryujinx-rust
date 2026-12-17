// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vector component select transform.
//!
//! On hosts with a vector-indexing bug, replaces a dynamic `Load(ConstantBuffer)`
//! with a scalar element index by an explicit per-element load chain joined with
//! `ConditionalSelect` and `CompareEqual` operations.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::enums::ShaderStage;
use crate::gpu_accessor::GpuAccessor;
use crate::ir::{BasicBlock, Instruction, IrNode, OperandType, Operation, StorageKind};
use crate::translation::aggregate_type::AggregateType;
use crate::translation::emitter_context::{const_val, local};
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::target::TargetLanguage;

/// Returns `true` if this pass should run.
#[must_use]
pub fn is_enabled(
    gpu_accessor: &dyn GpuAccessor,
    _stage: ShaderStage,
    _target_language: TargetLanguage,
    _used_features: FeatureFlags,
) -> bool {
    gpu_accessor.query_host_has_vector_indexing_bug()
}

/// Runs the vector-component-select lowering over all operations in `block`.
pub fn run_pass(resource_manager: &ResourceManager, block: &mut BasicBlock) {
    let mut new_ops: Vec<IrNode> = Vec::with_capacity(block.operations.len());

    for node in block.operations.drain(..) {
        let IrNode::Op(mut op) = node else {
            new_ops.push(node);
            continue;
        };

        if should_lower(&op) {
            if let Some(result_op) = lower_op(&op, resource_manager, &mut new_ops) {
                op = result_op;
            }
        }

        new_ops.push(IrNode::Op(op));
    }

    block.operations = new_ops;
}

/// Returns `true` if `op` is a `ConstantBuffer` load with a non-constant element index.
fn should_lower(op: &Operation) -> bool {
    if op.inst != Instruction::LOAD || op.storage_kind != StorageKind::ConstantBuffer {
        return false;
    }
    if op.sources.len() < 3 {
        return false;
    }
    let binding_idx = &op.sources[0];
    let field_idx = &op.sources[1];
    let elem_idx = &op.sources[op.sources.len() - 1];

    binding_idx.op_type == OperandType::Constant
        && field_idx.op_type == OperandType::Constant
        && elem_idx.op_type != OperandType::Constant
}

/// Lowers a dynamic-indexed `ConstantBuffer` load to compare-select chains.
///
/// Inserts the generated operations into `preceding_ops` (before the current
/// op in the rebuilt list) and returns the replacement Copy op, or `None` if
/// the buffer/field is not found or has only 1 element (no lowering needed).
fn lower_op(
    op: &Operation,
    resource_manager: &ResourceManager,
    preceding_ops: &mut Vec<IrNode>,
) -> Option<Operation> {
    let binding_value = op.sources[0].value;
    let field_index = op.sources[1].value as usize;
    let elem_index = op.sources[op.sources.len() - 1];

    let buffer = resource_manager
        .properties
        .constant_buffers()
        .get(&binding_value)?;

    let field = buffer.buffer_type.fields.get(field_index)?;
    let elem_count = element_count(field.field_type);

    if elem_count <= 1 {
        return None;
    }

    let original_dest = op.dests.first().copied();
    let mut result = None;

    for i in 0..elem_count {
        // Build sources: all except last (the elem index), replace last with const(i).
        let mut sources: Vec<_> = op.sources[..op.sources.len() - 1].to_vec();
        sources.push(const_val(i as i32));

        let value = local();
        let load_op = Operation::with_storage(
            Instruction::LOAD,
            StorageKind::ConstantBuffer,
            Some(value),
            sources,
        );
        preceding_ops.push(IrNode::Op(load_op));

        if i == 0 {
            result = Some(value);
        } else {
            let is_current = local();
            let selection = local();

            let cmp_op = Operation::with_dest(
                Instruction::COMPARE_EQUAL,
                Some(is_current),
                vec![elem_index, const_val(i as i32)],
            );
            let sel_op = Operation::with_dest(
                Instruction::CONDITIONAL_SELECT,
                Some(selection),
                vec![is_current, value, result.unwrap()],
            );

            preceding_ops.push(IrNode::Op(cmp_op));
            preceding_ops.push(IrNode::Op(sel_op));

            result = Some(selection);
        }
    }

    // Replace original op with Copy(result).
    Some(Operation::with_dest(
        Instruction::COPY,
        original_dest,
        vec![result.unwrap()],
    ))
}

/// Returns the element count for an `AggregateType`.
const fn element_count(ty: AggregateType) -> usize {
    match ty.bits() & AggregateType::ELEMENT_COUNT_MASK.bits() {
        x if x == AggregateType::VECTOR2.bits() => 2,
        x if x == AggregateType::VECTOR3.bits() => 3,
        x if x == AggregateType::VECTOR4.bits() => 4,
        _ => 1,
    }
}
