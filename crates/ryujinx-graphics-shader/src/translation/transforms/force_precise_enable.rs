// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Force-precise enable transform.
//!
//! Marks certain divisions as requiring full-precision arithmetic when the
//! host uses reduced precision, to prevent divide-by-zero from rounding bias
//! to zero.
//!
//! Pattern: `1.0 / (x + const)` -- the add must be precise so the bias
//! constant is not rounded away.

use crate::enums::ShaderStage;
use crate::gpu_accessor::GpuAccessor;
use crate::ir::BasicBlock;
use crate::ir::{Instruction, OperandType};
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::target::TargetLanguage;

/// Returns `true` if this pass should run.
#[must_use]
pub fn is_enabled(
    gpu_accessor: &dyn GpuAccessor,
    stage: ShaderStage,
    _target_language: TargetLanguage,
    _used_features: FeatureFlags,
) -> bool {
    stage == ShaderStage::Fragment && gpu_accessor.query_host_reduced_precision()
}

/// Runs the force-precise pass over a single block.
///
/// Finds `FP32 | Divide` where source 0 is `1.0f` and source 1 is defined
/// by `FP32 | Add` with a constant second operand, then marks the add as
/// `force_precise`.
pub fn run_pass(block: &mut BasicBlock) {
    // Collect (operation-index, local-var-id-of-divisor) pairs that match
    // the `1.0 / local_var` pattern.
    let targets: Vec<i32> = block
        .operations
        .iter()
        .filter_map(|node| {
            let op = node.as_operation()?;
            if op.inst != Instruction::FP32 | Instruction::DIVIDE {
                return None;
            }
            if op.sources.len() < 2 {
                return None;
            }
            let src0 = &op.sources[0];
            let src1 = &op.sources[1];
            if src0.op_type != OperandType::Constant
                || f32::to_bits(src0.as_float()) != f32::to_bits(1.0)
            {
                return None;
            }
            if src1.op_type != OperandType::LocalVariable {
                return None;
            }
            Some(src1.value)
        })
        .collect();

    if targets.is_empty() {
        return;
    }

    // For each target local-var, find its defining FP32|Add and mark precise.
    for node in &mut block.operations {
        if let Some(op) = node.as_operation_mut() {
            if op.inst != Instruction::FP32 | Instruction::ADD {
                continue;
            }
            let Some(dest) = op.dest() else { continue };
            if dest.op_type != OperandType::LocalVariable {
                continue;
            }
            if !targets.contains(&dest.value) {
                continue;
            }
            // Verify second source is constant (the bias).
            if op.sources.len() >= 2 && op.sources[1].op_type == OperandType::Constant {
                op.force_precise = true;
            }
        }
    }
}
