// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Tail merge optimization.
//!
//! Merges multiple `Return` blocks into cold return blocks, reducing code
//! duplication and improving branch prediction on hot paths.

use crate::intermediate_repr::{
    BasicBlockFrequency, BasicBlockId, Instruction, OperandId, OperandKind, OperandType,
    OperationData, OperationId,
};
use crate::translation::{CompilerContext, ControlFlowGraph};

/// Run the tail merge pass.
///
/// Every loop returns 0 once its context has stopped. Those returns get a block of
/// their own, apart from the ones to guest code: the latter write all guest
/// registers back, so sharing a block with them would keep registers alive in every
/// loop that are otherwise dead there, foremost the condition flags.
pub fn run_pass(cctx: &mut CompilerContext) {
    let return_type = cctx.func_return_type;
    let cfg = &mut cctx.cfg;

    let (stopped, others): (Vec<_>, Vec<_>) = cfg
        .iter_blocks()
        .map(|block| (block, cfg.block(block).operations_last))
        .filter(|&(_, last)| {
            !last.is_none() && cfg.operation(last).instruction == Instruction::Return
        })
        .partition(|&(_, last)| {
            let value = cfg.operation(last).sources.first();
            value.is_some_and(|&value| {
                let value = cfg.operand(value);
                value.kind == OperandKind::Constant && value.value == 0
            })
        });

    // Merging only pays off when there are multiple distinct return sites.
    let merges_stopped = stopped.len() > 1;
    let merges_others = others.len() > 1;
    if merges_stopped {
        let zero = cfg.operation(stopped[0].1).sources[0];
        merge(cfg, &stopped, Some(zero), false);
    }
    if merges_others {
        let shared = (return_type != OperandType::None).then(|| {
            let num = cfg.allocate_local(return_type);
            cfg.alloc_local(return_type, num)
        });
        merge(cfg, &others, shared, true);
    }
    if merges_stopped || merges_others {
        cfg.update();
    }
}

/// Make each of `return_blocks` (with their `Return` operations) continue in a new
/// cold block at the end of the CFG, which returns `value`. If `copies`, they first
/// copy the value that they returned there.
fn merge(
    cfg: &mut ControlFlowGraph,
    return_blocks: &[(BasicBlockId, OperationId)],
    value: Option<OperandId>,
    copies: bool,
) {
    let merged_id = cfg.push_block(BasicBlockFrequency::Cold);

    for (block_id, ret_op_id) in return_blocks {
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

        if let (Some(dest), Some(src), true) = (value, ret_src, copies) {
            cfg.append_operation(
                *block_id,
                OperationData {
                    instruction: Instruction::Copy,
                    sources: [src].into(),
                    destinations: [dest].into(),
                    ..OperationData::default()
                },
            );
        }

        cfg.add_edge(*block_id, merged_id);
    }

    cfg.append_operation(
        merged_id,
        OperationData {
            instruction: Instruction::Return,
            sources: value.into_iter().collect(),
            destinations: [OperandId::NONE].into(),
            ..OperationData::default()
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::BasicBlock;
    use crate::translation::CompilerOptions;

    /// A chain of branches to one block per entry of `returns`, each returning that
    /// constant, or a local variable for `None`.
    fn function_returning(returns: &[Option<u64>]) -> (CompilerContext, Vec<BasicBlockId>) {
        let entry = BasicBlockId::new(0);
        let block = BasicBlock::new(0);
        let mut cfg = ControlFlowGraph::new(vec![], vec![], vec![block], entry, entry, entry, 1, 0);
        let mut branch = entry;
        let blocks = returns
            .iter()
            .map(|value| {
                let block = cfg.push_block(BasicBlockFrequency::Default);
                let next = cfg.push_block(BasicBlockFrequency::Default);
                cfg.add_edge(branch, block);
                cfg.add_edge(branch, next);
                branch = next;
                let value = if let Some(value) = *value {
                    cfg.alloc_const(OperandType::I64, value)
                } else {
                    let number = cfg.allocate_local(OperandType::I64);
                    cfg.alloc_local(OperandType::I64, number)
                };
                cfg.append_operation(
                    block,
                    OperationData {
                        instruction: Instruction::Return,
                        sources: [value].into(),
                        ..OperationData::default()
                    },
                );
                block
            })
            .collect();
        let cctx = CompilerContext {
            cfg,
            func_arg_types: vec![OperandType::I64],
            func_return_type: OperandType::I64,
            options: CompilerOptions::empty(),
        };
        (cctx, blocks)
    }

    /// The blocks that end in a `Return`, and whether each returns the constant 0.
    fn return_blocks(cfg: &ControlFlowGraph) -> Vec<(BasicBlockId, bool)> {
        cfg.iter_blocks()
            .filter_map(|block| {
                let last = cfg.block(block).operations_last;
                if last.is_none() || cfg.operation(last).instruction != Instruction::Return {
                    return None;
                }
                let value = cfg.operand(cfg.operation(last).sources[0]);
                Some((
                    block,
                    value.kind == OperandKind::Constant && value.value == 0,
                ))
            })
            .collect()
    }

    #[test]
    fn stopped_exits_do_not_share_a_block_with_other_returns() {
        let (mut cctx, blocks) = function_returning(&[Some(0), None, Some(0), Some(0x1000)]);
        run_pass(&mut cctx);
        let cfg = &cctx.cfg;

        let returns = return_blocks(cfg);
        assert_eq!(returns.len(), 2);
        let stopped = returns.iter().find(|(_, zero)| *zero).unwrap().0;
        let other = returns.iter().find(|(_, zero)| !*zero).unwrap().0;
        assert_eq!(cfg.block(stopped).predecessors, [blocks[0], blocks[2]]);
        assert_eq!(cfg.block(other).predecessors, [blocks[1], blocks[3]]);
        for block in [stopped, other] {
            assert_eq!(cfg.block(block).frequency, BasicBlockFrequency::Cold);
        }

        // Only the other returns have a value to hand over.
        assert_eq!(cfg.block(blocks[0]).operations_count, 0);
        let copy = cfg.operation(cfg.block(blocks[3]).operations_last);
        assert_eq!(copy.instruction, Instruction::Copy);
        assert_eq!(cfg.operand(copy.sources[0]).value, 0x1000);
        let merged = cfg.operation(cfg.block(other).operations_last);
        assert_eq!(copy.destinations, merged.sources);
    }

    #[test]
    fn single_returns_of_each_kind_stay_in_place() {
        let (mut cctx, blocks) = function_returning(&[Some(0), None]);
        run_pass(&mut cctx);
        assert_eq!(
            return_blocks(&cctx.cfg),
            [(blocks[0], true), (blocks[1], false)]
        );
    }
}
