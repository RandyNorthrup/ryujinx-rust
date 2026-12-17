// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Tail merge optimization.
//!
//! Merges multiple `Return` blocks into a single cold return block, reducing
//! code duplication and improving branch prediction on hot paths.

use crate::intermediate_repr::{
    BasicBlockFrequency, BasicBlockId, Instruction, OperandId, OperandType, OperationData,
    OperationId,
};
use crate::translation::CompilerContext;

/// Run the tail merge pass.
///
/// When two or more reachable blocks end with `Return`, creates a single merged
/// return block at the end of the CFG. Each original return block copies its
/// return value (if any) into a shared local and falls through to the merged
/// block, which executes the single `Return`.
pub fn run_pass(cctx: &mut CompilerContext) {
    let cfg = &mut cctx.cfg;

    let block_ids: Vec<BasicBlockId> = cfg.iter_blocks().collect();
    let mut return_blocks: Vec<(BasicBlockId, OperationId)> = Vec::new();

    for block_id in &block_ids {
        let last_op = cfg.block(*block_id).operations_last;
        if !last_op.is_none() && cfg.operation(last_op).instruction == Instruction::Return {
            return_blocks.push((*block_id, last_op));
        }
    }

    // Merging only pays off when there are multiple distinct return sites.
    if return_blocks.len() <= 1 {
        return;
    }

    let shared_ret = if cctx.func_return_type == OperandType::None {
        None
    } else {
        let num = cfg.allocate_local(cctx.func_return_type);
        Some(cfg.alloc_local(cctx.func_return_type, num))
    };

    let merged_id = cfg.push_block(BasicBlockFrequency::Cold);

    for (block_id, ret_op_id) in &return_blocks {
        let ret_src = cfg.operation(*ret_op_id).sources.first().copied();

        // Unlink the old Return operation from this block.
        let prev = cfg.operation(*ret_op_id).list_prev;
        let next = cfg.operation(*ret_op_id).list_next;

        if prev.is_none() {
            cfg.block_mut(*block_id).operations_first = next;
        } else {
            cfg.operation_mut(prev).list_next = next;
        }
        if next.is_none() {
            cfg.block_mut(*block_id).operations_last = prev;
        } else {
            cfg.operation_mut(next).list_prev = prev;
        }
        let count = cfg.block(*block_id).operations_count;
        cfg.block_mut(*block_id).operations_count = count.saturating_sub(1);

        // Copy this block's return value into the shared return local.
        if let (Some(dest), Some(src)) = (shared_ret, ret_src) {
            cfg.append_operation(
                *block_id,
                OperationData {
                    instruction: Instruction::Copy,
                    sources: vec![src],
                    destinations: vec![dest],
                    ..OperationData::default()
                },
            );
        }

        cfg.add_edge(*block_id, merged_id);
    }

    // Emit the single merged Return in the cold epilogue block.
    let ret_sources = shared_ret.into_iter().collect();
    cfg.append_operation(
        merged_id,
        OperationData {
            instruction: Instruction::Return,
            sources: ret_sources,
            destinations: vec![OperandId::NONE],
            ..OperationData::default()
        },
    );

    cfg.update();
}
