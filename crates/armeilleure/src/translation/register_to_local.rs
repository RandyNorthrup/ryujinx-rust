// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Register-to-local renaming pass.
//!
//! Converts register operands to local variable operands so that the
//! code generator does not need to handle raw register references.
//! This is the "low quality" path used when SSA construction is not
//! requested.
//!
//! Ported from C# `RegisterToLocal.Rename`.

use std::collections::HashMap;

use crate::intermediate_repr::{OperandId, OperandKind, Register};
use crate::translation::ControlFlowGraph;

/// Rename all register operands in the CFG to local variables.
///
/// Each unique [`Register`] maps to a new local variable. The operand
/// arena entries are mutated in place.
pub fn rename(cfg: &mut ControlFlowGraph) {
    let mut reg_to_local: HashMap<Register, OperandId> = HashMap::new();

    // Walk all blocks and operations.
    let mut block_id = cfg.blocks_first();
    while !block_id.is_none() {
        let mut op_id = cfg.block(block_id).operations_first;
        while !op_id.is_none() {
            // Process sources.
            let source_ids: Vec<OperandId> = cfg.operation(op_id).sources.clone();
            for (idx, &src_id) in source_ids.iter().enumerate() {
                if src_id.is_none() {
                    continue;
                }
                if cfg.operand(src_id).kind == OperandKind::Register {
                    let local_id = get_or_create_local(cfg, &mut reg_to_local, src_id);
                    cfg.operation_mut(op_id).sources[idx] = local_id;
                }
            }

            // Process destinations.
            let dest_ids: Vec<OperandId> = cfg.operation(op_id).destinations.clone();
            for (idx, &dst_id) in dest_ids.iter().enumerate() {
                if dst_id.is_none() {
                    continue;
                }
                if cfg.operand(dst_id).kind == OperandKind::Register {
                    let local_id = get_or_create_local(cfg, &mut reg_to_local, dst_id);
                    cfg.operation_mut(op_id).destinations[idx] = local_id;
                }
            }

            op_id = cfg.operation(op_id).list_next;
        }
        block_id = cfg.block(block_id).list_next;
    }
}

/// Get or create a local variable operand for the given register operand.
fn get_or_create_local(
    cfg: &mut ControlFlowGraph,
    map: &mut HashMap<Register, OperandId>,
    reg_operand_id: OperandId,
) -> OperandId {
    let operand = cfg.operand(reg_operand_id);
    let reg = operand.get_register();
    let ty = operand.ty;

    if let Some(&existing) = map.get(&reg) {
        return existing;
    }

    let local_number = cfg.allocate_local(ty);
    let local_id = cfg.alloc_local(ty, local_number);
    map.insert(reg, local_id);
    local_id
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::*;
    use crate::translation::ControlFlowGraph;

    #[test]
    fn rename_replaces_register_operands() {
        let reg_val = Register::new(0, RegisterType::Integer).pack();
        let operands = vec![
            // 0: register operand (source)
            OperandData::new(OperandKind::Register, OperandType::I64, reg_val),
            // 1: register operand (dest)
            OperandData::new(OperandKind::Register, OperandType::I64, reg_val),
        ];

        let operations = vec![OperationData {
            instruction: Instruction::Copy,
            sources: vec![OperandId::new(0)],
            destinations: vec![OperandId::new(1)],
            ..OperationData::default()
        }];

        let mut block = BasicBlock::new(0);
        block.operations_first = OperationId::new(0);
        block.operations_last = OperationId::new(0);
        block.operations_count = 1;

        let blocks = vec![block];
        let entry = BasicBlockId::new(0);
        let mut cfg =
            ControlFlowGraph::new(operands, operations, blocks, entry, entry, entry, 1, 0);

        rename(&mut cfg);

        // After renaming, the operation should reference local variable operands,
        // not the original register operands.
        let op = cfg.operation(OperationId::new(0));
        let src = cfg.operand(op.sources[0]);
        let dst = cfg.operand(op.destinations[0]);

        assert_eq!(src.kind, OperandKind::LocalVariable);
        assert_eq!(dst.kind, OperandKind::LocalVariable);
        // Both should map to the same local (same register).
        assert_eq!(op.sources[0], op.destinations[0]);
    }
}
