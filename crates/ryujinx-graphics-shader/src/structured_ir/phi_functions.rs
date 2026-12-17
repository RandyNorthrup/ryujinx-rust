// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Phi function removal pass.
//!
//! Replaces SSA phi nodes with explicit copy operations before
//! structured code generation.

use crate::ir::{BasicBlock, Instruction, IrNode, Operand, Operation};

/// Removes all phi nodes from `blocks`, replacing them with copy
/// operations in the predecessor blocks.
///
/// For each phi node, a fresh local is allocated (using `next_local_id`),
/// and a `Copy` from each predecessor source into the temp local is
/// appended to the corresponding predecessor block.  The phi node itself
/// is replaced by a `Copy` from the temp local into the phi destination.
pub fn remove(blocks: &mut [BasicBlock], next_local_id: &mut i32) {
    for blk_index in 0..blocks.len() {
        let mut op_index = 0;

        while op_index < blocks[blk_index].operations.len() {
            let phi_data = match &blocks[blk_index].operations[op_index] {
                IrNode::Phi(phi) => {
                    let dest = phi.dest;
                    let count = phi.sources_count();
                    let srcs: Vec<(usize, Operand)> =
                        (0..count).map(|i| (phi.block(i), *phi.source(i))).collect();
                    Some((dest, srcs))
                }
                _ => None,
            };

            let Some((dest, srcs)) = phi_data else {
                op_index += 1;
                continue;
            };

            // Allocate a fresh local for the temp copy chain.
            let temp = Operand::local(*next_local_id);
            *next_local_id += 1;

            // Insert copy from each phi source into the temp in predecessor blocks.
            for (src_block, src_operand) in &srcs {
                let copy_op = Operation::new(Instruction::COPY, 0, vec![temp], vec![*src_operand]);
                blocks[*src_block].append(IrNode::Op(copy_op));
            }

            // Replace the phi with a copy from temp into the phi dest.
            if let Some(phi_dest) = dest {
                let copy_op2 = Operation::new(Instruction::COPY, 0, vec![phi_dest], vec![temp]);
                blocks[blk_index].operations[op_index] = IrNode::Op(copy_op2);
            } else {
                blocks[blk_index].operations.remove(op_index);
                continue;
            }

            op_index += 1;
        }
    }
}
