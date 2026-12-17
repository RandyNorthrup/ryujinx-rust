// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Control flow graph and related analysis utilities.
//!
//! The [`ControlFlowGraph`] owns the arena-based block list extracted from
//! an [`EmitterContext`](super::EmitterContext) and provides post-order
//! traversal, unreachable-block elimination, and edge splitting.

use crate::intermediate_repr::{
    BasicBlock, BasicBlockFrequency, BasicBlockId, OperandData, OperandId, OperandType,
    OperationData, OperationId,
};

// ---------------------------------------------------------------------------
// ControlFlowGraph
// ---------------------------------------------------------------------------

/// Control-flow graph for a single translation unit.
///
/// Owns all IR arenas (operands, operations, and blocks), the entry block,
/// a block intrusive list (via `list_prev` / `list_next` on each block),
/// and post-order analysis results.
pub struct ControlFlowGraph {
    /// All operands, indexed by `OperandId`.
    operands: Vec<OperandData>,
    /// All operations, indexed by `OperationId`.
    operations: Vec<OperationData>,
    /// All basic blocks, indexed by `BasicBlockId`.
    blocks: Vec<BasicBlock>,
    /// Entry block.
    entry: BasicBlockId,
    /// Head of the intrusive block list.
    blocks_first: BasicBlockId,
    /// Tail of the intrusive block list.
    blocks_last: BasicBlockId,
    /// Number of blocks in the list.
    blocks_count: usize,
    /// Post-order traversal of reachable blocks.
    post_order_blocks: Vec<BasicBlockId>,
    /// Map from block index to its post-order position.
    post_order_map: Vec<i32>,
    /// Number of local variables allocated.
    locals_count: i32,
}

impl ControlFlowGraph {
    /// Create a new control-flow graph.
    ///
    /// Takes ownership of all IR arenas. `entry` is the first block.
    /// `blocks_first` / `blocks_last` define the intrusive linked list.
    /// Calls [`update`](Self::update) to compute reachability and post-order.
    #[must_use]
    pub fn new(
        operands: Vec<OperandData>,
        operations: Vec<OperationData>,
        blocks: Vec<BasicBlock>,
        entry: BasicBlockId,
        blocks_first: BasicBlockId,
        blocks_last: BasicBlockId,
        blocks_count: usize,
        locals_count: i32,
    ) -> Self {
        let cap = blocks.len();
        let mut cfg = Self {
            operands,
            operations,
            blocks,
            entry,
            blocks_first,
            blocks_last,
            blocks_count,
            post_order_blocks: Vec::with_capacity(cap),
            post_order_map: vec![-1; cap],
            locals_count,
        };
        cfg.update();
        cfg
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// The entry block.
    #[must_use]
    pub const fn entry(&self) -> BasicBlockId {
        self.entry
    }

    /// Number of blocks in the linked list (after dead-block removal).
    #[must_use]
    pub const fn blocks_count(&self) -> usize {
        self.blocks_count
    }

    /// Head of the intrusive block list.
    #[must_use]
    pub const fn blocks_first(&self) -> BasicBlockId {
        self.blocks_first
    }

    /// Tail of the intrusive block list.
    #[must_use]
    pub const fn blocks_last(&self) -> BasicBlockId {
        self.blocks_last
    }

    /// The post-order block list (reachable blocks only).
    #[must_use]
    pub fn post_order_blocks(&self) -> &[BasicBlockId] {
        &self.post_order_blocks
    }

    /// Map from block index to post-order position (-1 = unreachable).
    #[must_use]
    pub fn post_order_map(&self) -> &[i32] {
        &self.post_order_map
    }

    /// Number of allocated local variables.
    #[must_use]
    pub const fn locals_count(&self) -> i32 {
        self.locals_count
    }

    /// Borrow a block by its ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    #[must_use]
    pub fn block(&self, id: BasicBlockId) -> &BasicBlock {
        &self.blocks[id.index() as usize]
    }

    /// Mutably borrow a block by its ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    pub fn block_mut(&mut self, id: BasicBlockId) -> &mut BasicBlock {
        &mut self.blocks[id.index() as usize]
    }

    /// Borrow the entire block arena.
    #[must_use]
    pub fn blocks(&self) -> &[BasicBlock] {
        &self.blocks
    }

    /// Mutably borrow the entire block arena.
    pub fn blocks_mut(&mut self) -> &mut [BasicBlock] {
        &mut self.blocks
    }

    /// Borrow an operand by its ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    #[must_use]
    pub fn operand(&self, id: OperandId) -> &OperandData {
        &self.operands[id.index() as usize]
    }

    /// Mutably borrow an operand by its ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    pub fn operand_mut(&mut self, id: OperandId) -> &mut OperandData {
        &mut self.operands[id.index() as usize]
    }

    /// Borrow an operation by its ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    #[must_use]
    pub fn operation(&self, id: OperationId) -> &OperationData {
        &self.operations[id.index() as usize]
    }

    /// Mutably borrow an operation by its ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    pub fn operation_mut(&mut self, id: OperationId) -> &mut OperationData {
        &mut self.operations[id.index() as usize]
    }

    /// Allocate a new constant operand in the arena and return its ID.
    pub fn alloc_const(&mut self, ty: OperandType, value: u64) -> OperandId {
        let id = OperandId::new(self.operands.len() as u32);
        self.operands.push(OperandData::new(
            crate::intermediate_repr::OperandKind::Constant,
            ty,
            value,
        ));
        id
    }

    // -----------------------------------------------------------------------
    // Local variable allocation
    // -----------------------------------------------------------------------

    /// Allocate a new local variable and return a placeholder [`OperandId`].
    ///
    /// The returned `OperandId` is the raw local number (not backed by an
    /// operand arena). Call sites that need a full operand should create
    /// one in their own arena and call `number_local` on it.
    pub const fn allocate_local(&mut self, _ty: OperandType) -> i32 {
        self.locals_count += 1;
        self.locals_count
    }

    /// Allocate a new local-variable operand in the arena and return its ID.
    ///
    /// The operand is created with `OperandKind::LocalVariable` and the
    /// given type and local number.
    #[allow(clippy::cast_sign_loss)]
    pub fn alloc_local(&mut self, ty: OperandType, local_number: i32) -> OperandId {
        let id = OperandId::new(self.operands.len() as u32);
        self.operands.push(OperandData::new(
            crate::intermediate_repr::OperandKind::LocalVariable,
            ty,
            local_number as u64,
        ));
        id
    }

    /// Append a new basic block to the arena and link it at the end of the
    /// block list, returning its [`BasicBlockId`].
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn push_block(&mut self, frequency: BasicBlockFrequency) -> BasicBlockId {
        let id = BasicBlockId::new(self.blocks.len() as u32);
        let mut block = BasicBlock::new(id.index() as i32);
        block.frequency = frequency;
        let old_last = self.blocks_last;
        block.list_prev = old_last;
        block.list_next = BasicBlockId::NONE;
        self.blocks.push(block);
        if old_last.is_none() {
            self.blocks_first = id;
        } else {
            self.blocks[old_last.index() as usize].list_next = id;
        }
        self.blocks_last = id;
        self.blocks_count += 1;
        id
    }

    /// Append an operation to `block_id`'s operation list and return its [`OperationId`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn append_operation(
        &mut self,
        block_id: BasicBlockId,
        mut op: OperationData,
    ) -> OperationId {
        let id = OperationId::new(self.operations.len() as u32);
        let old_last = self.blocks[block_id.index() as usize].operations_last;
        op.list_prev = old_last;
        op.list_next = OperationId::NONE;
        self.operations.push(op);
        if old_last.is_none() {
            self.blocks[block_id.index() as usize].operations_first = id;
        } else {
            self.operations[old_last.index() as usize].list_next = id;
        }
        self.blocks[block_id.index() as usize].operations_last = id;
        self.blocks[block_id.index() as usize].operations_count += 1;
        id
    }

    /// Add a directed CFG edge from `from` to `to`.
    pub fn add_edge(&mut self, from: BasicBlockId, to: BasicBlockId) {
        self.blocks[from.index() as usize].add_successor(to);
        self.blocks[to.index() as usize].predecessors.push(from);
    }

    // -----------------------------------------------------------------------
    // Entry update
    // -----------------------------------------------------------------------

    /// Prepend a new entry block before the current entry.
    ///
    /// Adds a successor edge from `new_entry` to the old entry, inserts
    /// `new_entry` at the head of the block list, and re-computes
    /// post-order / reachability.
    pub fn update_entry(&mut self, new_entry: BasicBlockId) {
        let old_entry = self.entry;

        // add_successor on the new block
        self.blocks[new_entry.index() as usize].add_successor(old_entry);
        self.blocks[old_entry.index() as usize]
            .predecessors
            .push(new_entry);

        // Insert at list head.
        let old_first = self.blocks_first;
        self.blocks[new_entry.index() as usize].list_next = old_first;
        self.blocks[new_entry.index() as usize].list_prev = BasicBlockId::NONE;
        if !old_first.is_none() {
            self.blocks[old_first.index() as usize].list_prev = new_entry;
        }
        self.blocks_first = new_entry;
        self.blocks_count += 1;

        self.entry = new_entry;
        self.update();
    }

    // -----------------------------------------------------------------------
    // Update (post-order + remove unreachable)
    // -----------------------------------------------------------------------

    /// Recompute post-order traversal, removing unreachable blocks.
    pub fn update(&mut self) {
        self.remove_unreachable_blocks();
        self.compute_post_order();
    }

    fn compute_post_order(&mut self) {
        let cap = self.blocks.len();
        self.post_order_blocks.clear();
        self.post_order_map.clear();
        self.post_order_map.resize(cap, -1);

        let mut visited = vec![false; cap];
        let mut stack: Vec<BasicBlockId> = Vec::new();

        let entry = self.entry;
        if entry.is_none() {
            return;
        }

        visited[entry.index() as usize] = true;
        stack.push(entry);

        let mut index: i32 = 0;

        while let Some(&block_id) = stack.last() {
            let bi = block_id.index() as usize;
            let mut pushed_child = false;

            let succ_count = self.blocks[bi].successors_count();
            for i in 0..succ_count {
                let succ = self.blocks[bi].get_successor(i);
                let si = succ.index() as usize;
                if si < visited.len() && !visited[si] {
                    visited[si] = true;
                    stack.push(succ);
                    pushed_child = true;
                    break;
                }
            }

            if !pushed_child {
                stack.pop();
                self.post_order_map[bi] = index;
                self.post_order_blocks.push(block_id);
                index += 1;
            }
        }
    }

    fn remove_unreachable_blocks(&mut self) {
        if self.entry.is_none() {
            return;
        }

        // BFS to find reachable blocks.
        let cap = self.blocks.len();
        let mut reachable = vec![false; cap];
        let mut queue: Vec<BasicBlockId> = Vec::new();

        let entry = self.entry;
        reachable[entry.index() as usize] = true;
        queue.push(entry);

        let mut qi = 0;
        while qi < queue.len() {
            let block_id = queue[qi];
            qi += 1;
            let bi = block_id.index() as usize;
            let succ_count = self.blocks[bi].successors_count();
            for i in 0..succ_count {
                let succ = self.blocks[bi].get_successor(i);
                let si = succ.index() as usize;
                if si < cap && !reachable[si] {
                    reachable[si] = true;
                    queue.push(succ);
                }
            }
        }

        // Check if any blocks need removal.
        let reachable_count = reachable.iter().filter(|&&r| r).count();
        if reachable_count >= self.blocks_count {
            return;
        }

        // Walk the intrusive list and remove unreachable blocks.
        let mut block = self.blocks_first;
        let mut new_index: i32 = 0;

        while !block.is_none() {
            let bi = block.index() as usize;
            let next = self.blocks[bi].list_next;

            if reachable[bi] {
                // Renumber.
                self.blocks[bi].index = new_index;
                new_index += 1;
            } else {
                // Remove successors.
                while self.blocks[bi].successors_count() > 0 {
                    let idx = self.blocks[bi].successors_count() - 1;
                    let succ = self.blocks[bi].remove_successor(idx);
                    // Remove from predecessor list.
                    let si = succ.index() as usize;
                    if si < self.blocks.len() {
                        self.blocks[si].predecessors.retain(|&pred| pred != block);
                    }
                }

                // Unlink from intrusive list.
                let prev = self.blocks[bi].list_prev;
                if prev.is_none() {
                    self.blocks_first = next;
                } else {
                    self.blocks[prev.index() as usize].list_next = next;
                }
                if next.is_none() {
                    self.blocks_last = prev;
                } else {
                    self.blocks[next.index() as usize].list_prev = prev;
                }
                self.blocks_count -= 1;
            }

            block = next;
        }
    }

    // -----------------------------------------------------------------------
    // Edge splitting
    // -----------------------------------------------------------------------

    /// Split the edge between `predecessor` and `successor` by inserting
    /// a new empty block.
    ///
    /// Returns the ID of the new split block.
    ///
    /// # Panics
    ///
    /// Panics if `predecessor` does not have `successor` as a successor.
    pub fn split_edge(
        &mut self,
        predecessor: BasicBlockId,
        successor: BasicBlockId,
    ) -> BasicBlockId {
        let new_id = BasicBlockId::new(self.blocks.len() as u32);
        let mut split_block = BasicBlock::new(self.blocks.len() as i32);
        split_block.frequency = BasicBlockFrequency::Default;
        self.blocks.push(split_block);

        // Redirect predecessor -> split_block.
        let pi = predecessor.index() as usize;
        let mut found = false;
        let succ_count = self.blocks[pi].successors_count();
        for i in 0..succ_count {
            if self.blocks[pi].get_successor(i) == successor {
                self.blocks[pi].set_successor(i, new_id);
                self.blocks[new_id.index() as usize]
                    .predecessors
                    .push(predecessor);
                found = true;
            }
        }
        assert!(found, "predecessor and successor are not connected");

        // Remove predecessor from successor's predecessor list.
        let si = successor.index() as usize;
        self.blocks[si].predecessors.retain(|&p| p != predecessor);

        // split_block -> successor.
        self.blocks[new_id.index() as usize].add_successor(successor);
        self.blocks[si].predecessors.push(new_id);

        // Insert in intrusive list before successor.
        let prev = self.blocks[si].list_prev;
        self.blocks[new_id.index() as usize].list_prev = prev;
        self.blocks[new_id.index() as usize].list_next = successor;
        if prev.is_none() {
            self.blocks_first = new_id;
        } else {
            self.blocks[prev.index() as usize].list_next = new_id;
        }
        self.blocks[si].list_prev = new_id;
        self.blocks_count += 1;

        new_id
    }

    // -----------------------------------------------------------------------
    // Intrusive list helpers
    // -----------------------------------------------------------------------

    /// Remove a block from the intrusive linked list.
    pub fn list_remove(&mut self, id: BasicBlockId) {
        let bi = id.index() as usize;
        let prev = self.blocks[bi].list_prev;
        let next = self.blocks[bi].list_next;

        if prev.is_none() {
            self.blocks_first = next;
        } else {
            self.blocks[prev.index() as usize].list_next = next;
        }
        if next.is_none() {
            self.blocks_last = prev;
        } else {
            self.blocks[next.index() as usize].list_prev = prev;
        }

        self.blocks[bi].list_prev = BasicBlockId::NONE;
        self.blocks[bi].list_next = BasicBlockId::NONE;
        self.blocks_count -= 1;
    }

    /// Append a block at the end of the intrusive linked list.
    pub fn list_add_last(&mut self, id: BasicBlockId) {
        let bi = id.index() as usize;
        let old_last = self.blocks_last;

        self.blocks[bi].list_prev = old_last;
        self.blocks[bi].list_next = BasicBlockId::NONE;

        if old_last.is_none() {
            self.blocks_first = id;
        } else {
            self.blocks[old_last.index() as usize].list_next = id;
        }
        self.blocks_last = id;
        self.blocks_count += 1;
    }

    /// Insert `id` before `before` in the intrusive linked list.
    pub fn list_add_before(&mut self, before: BasicBlockId, id: BasicBlockId) {
        let before_i = before.index() as usize;
        let prev = self.blocks[before_i].list_prev;

        let bi = id.index() as usize;
        self.blocks[bi].list_prev = prev;
        self.blocks[bi].list_next = before;

        if prev.is_none() {
            self.blocks_first = id;
        } else {
            self.blocks[prev.index() as usize].list_next = id;
        }
        self.blocks[before_i].list_prev = id;
        self.blocks_count += 1;
    }
}

// ---------------------------------------------------------------------------
// Iterator for walking the intrusive block list
// ---------------------------------------------------------------------------

/// Forward iterator over basic blocks in list order.
pub struct BlockListIter<'a> {
    cfg: &'a ControlFlowGraph,
    current: BasicBlockId,
}

impl Iterator for BlockListIter<'_> {
    type Item = BasicBlockId;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current.is_none() {
            return None;
        }
        let id = self.current;
        self.current = self.cfg.blocks[id.index() as usize].list_next;
        Some(id)
    }
}

/// Reverse iterator over basic blocks in list order.
pub struct BlockListIterRev<'a> {
    cfg: &'a ControlFlowGraph,
    current: BasicBlockId,
}

impl Iterator for BlockListIterRev<'_> {
    type Item = BasicBlockId;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current.is_none() {
            return None;
        }
        let id = self.current;
        self.current = self.cfg.blocks[id.index() as usize].list_prev;
        Some(id)
    }
}

impl ControlFlowGraph {
    /// Forward iterator over blocks in list order.
    #[must_use]
    pub const fn iter_blocks(&self) -> BlockListIter<'_> {
        BlockListIter {
            cfg: self,
            current: self.blocks_first,
        }
    }

    /// Reverse iterator over blocks in list order.
    #[must_use]
    pub const fn iter_blocks_rev(&self) -> BlockListIterRev<'_> {
        BlockListIterRev {
            cfg: self,
            current: self.blocks_last,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_linear_cfg() -> ControlFlowGraph {
        // b0 -> b1 -> b2
        let mut blocks = vec![BasicBlock::new(0), BasicBlock::new(1), BasicBlock::new(2)];
        let b0 = BasicBlockId::new(0);
        let b1 = BasicBlockId::new(1);
        let b2 = BasicBlockId::new(2);

        blocks[0].add_successor(b1);
        blocks[1].predecessors.push(b0);
        blocks[1].add_successor(b2);
        blocks[2].predecessors.push(b1);

        // Set up intrusive linked list.
        blocks[0].list_next = b1;
        blocks[1].list_prev = b0;
        blocks[1].list_next = b2;
        blocks[2].list_prev = b1;

        ControlFlowGraph::new(Vec::new(), Vec::new(), blocks, b0, b0, b2, 3, 0)
    }

    #[test]
    fn post_order_linear() {
        let cfg = make_linear_cfg();
        let po = cfg.post_order_blocks();
        // Post-order: b2, b1, b0
        assert_eq!(po.len(), 3);
        assert_eq!(po[0], BasicBlockId::new(2));
        assert_eq!(po[1], BasicBlockId::new(1));
        assert_eq!(po[2], BasicBlockId::new(0));
    }

    #[test]
    fn iter_blocks_forward() {
        let cfg = make_linear_cfg();
        let ids: Vec<_> = cfg.iter_blocks().collect();
        assert_eq!(
            ids,
            vec![
                BasicBlockId::new(0),
                BasicBlockId::new(1),
                BasicBlockId::new(2)
            ]
        );
    }

    #[test]
    fn iter_blocks_reverse() {
        let cfg = make_linear_cfg();
        let ids: Vec<_> = cfg.iter_blocks_rev().collect();
        assert_eq!(
            ids,
            vec![
                BasicBlockId::new(2),
                BasicBlockId::new(1),
                BasicBlockId::new(0)
            ]
        );
    }

    #[test]
    fn split_edge_inserts_block() {
        let mut cfg = make_linear_cfg();
        let b0 = BasicBlockId::new(0);
        let b1 = BasicBlockId::new(1);

        let split = cfg.split_edge(b0, b1);
        assert!(!split.is_none());

        // b0 -> split -> b1
        assert_eq!(cfg.block(b0).get_successor(0), split);
        assert_eq!(cfg.block(split).get_successor(0), b1);
        assert!(cfg.block(b1).predecessors.contains(&split));
        assert!(!cfg.block(b1).predecessors.contains(&b0));
    }

    #[test]
    fn allocate_local_increments() {
        let mut cfg = make_linear_cfg();
        let l1 = cfg.allocate_local(OperandType::I32);
        let l2 = cfg.allocate_local(OperandType::I64);
        assert_eq!(l1, 1);
        assert_eq!(l2, 2);
        assert_eq!(cfg.locals_count(), 2);
    }
}
