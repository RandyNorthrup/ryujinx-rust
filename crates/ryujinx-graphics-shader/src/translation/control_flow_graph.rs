// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Control-flow graph construction and traversal.
//!
//! Builds a CFG from a flat list of IR operations by splitting at labels
//! and branches, then computes a post-order traversal for use by the
//! dominance algorithm.

use std::collections::{HashMap, HashSet};

use crate::ir::{BasicBlock, Instruction, IrNode};

/// A control-flow graph: an ordered list of basic blocks with a
/// pre-computed post-order traversal.
pub struct ControlFlowGraph {
    /// Basic blocks in program order.
    pub blocks: Vec<BasicBlock>,
    /// Blocks in post-order (DFS finish order).
    pub post_order_blocks: Vec<usize>,
    /// Maps block index -> position in `post_order_blocks`.
    pub post_order_map: Vec<usize>,
}

impl ControlFlowGraph {
    /// Creates a CFG from an already-built block list and computes the
    /// post-order traversal.
    #[must_use]
    pub fn new(blocks: Vec<BasicBlock>) -> Self {
        let len = blocks.len();
        let mut visited: HashSet<usize> = HashSet::new();
        let mut stack: Vec<usize> = Vec::new();
        let mut post_order_blocks: Vec<usize> = Vec::with_capacity(len);
        let mut post_order_map = vec![0usize; len];

        if !blocks.is_empty() {
            visited.insert(0);
            stack.push(0);

            while let Some(&block_idx) = stack.last() {
                let next = blocks[block_idx].next();
                let branch = blocks[block_idx].branch();

                if let Some(n) = next {
                    if visited.insert(n) {
                        stack.push(n);
                        continue;
                    }
                }
                if let Some(b) = branch {
                    if visited.insert(b) {
                        stack.push(b);
                        continue;
                    }
                }
                // All successors visited -- pop and record.
                stack.pop();
                post_order_map[block_idx] = post_order_blocks.len();
                post_order_blocks.push(block_idx);
            }
        }

        Self {
            blocks,
            post_order_blocks,
            post_order_map,
        }
    }

    /// Builds a CFG from a flat array of IR nodes (plain operations and
    /// texture operations, as emitted by the `EmitterContext`).
    ///
    /// Labels (`Instruction::MARK_LABEL`) create new block boundaries.
    /// Branch instructions create edges and split blocks.
    /// Unreachable blocks are removed.
    ///
    /// Mirrors the C# `ControlFlowGraph.Create`, where blocks are objects: a
    /// forward-referenced branch target exists (as a "handle" here) before it
    /// is placed, and only receives its position in the block list when its
    /// `MarkLabel` is reached -- so the final list is in program order and
    /// every edge survives placement.
    ///
    /// # Panics
    ///
    /// Panics when a `MarkLabel` node is not an operation (the emitter only
    /// ever produces label marks as operations).
    #[must_use]
    pub fn create(operations: Vec<IrNode>) -> Self {
        fn new_handle(
            arena: &mut Vec<BasicBlock>,
            next_edge: &mut Vec<Option<usize>>,
            branch_edge: &mut Vec<Option<usize>>,
        ) -> usize {
            arena.push(BasicBlock::new());
            next_edge.push(None);
            branch_edge.push(None);
            arena.len() - 1
        }

        // Blocks by creation-order handle (identity), program-order placement,
        // and edges recorded as handles until every block is placed.
        let mut arena: Vec<BasicBlock> = Vec::new();
        let mut next_edge: Vec<Option<usize>> = Vec::new();
        let mut branch_edge: Vec<Option<usize>> = Vec::new();
        let mut order: Vec<usize> = Vec::new();
        let mut labels: HashMap<i32, usize> = HashMap::new();
        let mut current: Option<usize> = None;

        // Place `handle` as the next block in program order, linking the
        // previous block's fall-through unless it ended unconditionally
        // (the C# `nextBlock` local function).
        let place = |handle: usize,
                     arena: &Vec<BasicBlock>,
                     next_edge: &mut Vec<Option<usize>>,
                     order: &mut Vec<usize>,
                     current: &mut Option<usize>| {
            if let Some(prev) = *current {
                if !ends_with_unconditional(arena[prev].last_op()) {
                    next_edge[prev] = Some(handle);
                }
            }
            order.push(handle);
            *current = Some(handle);
        };

        let mut needs_new_block = true;

        for node in operations {
            // Control flow (labels/branches) only ever appears as a plain
            // operation; texture nodes are ordinary block contents.
            let inst = node.as_operation().map(|op| op.inst);

            if inst == Some(Instruction::MARK_LABEL) {
                let op = node.as_operation().expect("mark label is an operation");
                let label_id = op.dests.first().map_or(0, |d| d.value);
                let handle = *labels
                    .entry(label_id)
                    .or_insert_with(|| new_handle(&mut arena, &mut next_edge, &mut branch_edge));
                place(handle, &arena, &mut next_edge, &mut order, &mut current);
                needs_new_block = false;
                continue;
            }

            if needs_new_block {
                let handle = new_handle(&mut arena, &mut next_edge, &mut branch_edge);
                place(handle, &arena, &mut next_edge, &mut order, &mut current);
            }

            let is_branch = matches!(
                inst,
                Some(
                    Instruction::BRANCH
                        | Instruction::BRANCH_IF_TRUE
                        | Instruction::BRANCH_IF_FALSE
                )
            );

            let label_id = if is_branch {
                node.as_operation()
                    .and_then(|op| op.dests.first().map(|d| d.value))
            } else {
                None
            };

            let cur = current.expect("a block is always current here");
            arena[cur].operations.push(node);

            if is_branch {
                if let Some(lid) = label_id {
                    let target = *labels.entry(lid).or_insert_with(|| {
                        new_handle(&mut arena, &mut next_edge, &mut branch_edge)
                    });
                    branch_edge[cur] = Some(target);
                }
                needs_new_block = true;
            } else {
                needs_new_block = false;
            }
        }

        // Assign final program-order indices and wire the edges.
        let mut index_of: Vec<Option<usize>> = vec![None; arena.len()];
        for (i, &h) in order.iter().enumerate() {
            index_of[h] = Some(i);
        }

        let mut blocks: Vec<BasicBlock> = Vec::with_capacity(order.len());
        for (i, &h) in order.iter().enumerate() {
            let mut blk = std::mem::take(&mut arena[h]);
            blk.index = i;
            blocks.push(blk);
        }
        for (i, &h) in order.iter().enumerate() {
            if let Some(ni) = next_edge[h].and_then(|nh| index_of[nh]) {
                blocks[i].set_next(Some(ni));
                blocks[ni].add_predecessor(i);
            }
            if let Some(bi) = branch_edge[h].and_then(|bh| index_of[bh]) {
                blocks[i].set_branch(Some(bi));
                blocks[bi].add_predecessor(i);
            }
        }

        remove_unreachable_blocks(&mut blocks);

        Self::new(blocks)
    }
}

/// Removes all blocks not reachable from the entry block (`0`) -- including
/// unreachable cycles -- and compacts remaining block indices in O(V + E) time.
fn remove_unreachable_blocks(blocks: &mut Vec<BasicBlock>) {
    if blocks.len() <= 1 {
        return;
    }

    let mut reachable = vec![false; blocks.len()];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(idx) = stack.pop() {
        for target in [blocks[idx].next(), blocks[idx].branch()]
            .into_iter()
            .flatten()
        {
            if target < blocks.len() && !reachable[target] {
                reachable[target] = true;
                stack.push(target);
            }
        }
    }

    if reachable.iter().all(|&r| r) {
        return;
    }

    let mut remap = vec![None; blocks.len()];
    let mut next_idx = 0usize;
    for (old_idx, &is_live) in reachable.iter().enumerate() {
        if is_live {
            remap[old_idx] = Some(next_idx);
            next_idx += 1;
        }
    }

    let mut compacted = Vec::with_capacity(next_idx);
    for (old_idx, mut block) in blocks.drain(..).enumerate() {
        let Some(new_idx) = remap[old_idx] else {
            continue;
        };
        block.index = new_idx;
        let next = block.next().and_then(|n| remap.get(n).copied().flatten());
        let branch = block.branch().and_then(|b| remap.get(b).copied().flatten());
        block.set_next(next);
        block.set_branch(branch);
        block.predecessors = block
            .predecessors
            .into_iter()
            .filter_map(|p| remap.get(p).copied().flatten())
            .collect();
        compacted.push(block);
    }
    *blocks = compacted;
}

/// Returns `true` if the node is an unconditional branch, discard, or return.
#[allow(clippy::missing_const_for_fn)]
fn ends_with_unconditional(node: Option<&IrNode>) -> bool {
    if let Some(IrNode::Op(op)) = node {
        matches!(
            op.inst,
            Instruction::BRANCH | Instruction::DISCARD | Instruction::RETURN
        )
    } else {
        false
    }
}
