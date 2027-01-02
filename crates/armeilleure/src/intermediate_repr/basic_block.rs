// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Basic block and phi-operation types.
//!
//! A basic block is a straight-line sequence of operations with a single entry
//! point and at most two successors (fall-through and branch target), plus the cases
//! if it ends in a `switch`.

use super::basic_block_frequency::BasicBlockFrequency;
use super::operand::OperandId;
use super::operation::OperationId;

/// Maximum number of successors for a basic block (fall-through + branch), not
/// counting the cases of a `switch`.
const MAX_SUCCESSORS: usize = 2;

/// Index-based handle for a basic block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BasicBlockId(u32);

impl BasicBlockId {
    /// Sentinel value representing "no block".
    pub const NONE: Self = Self(u32::MAX);

    /// Create from a raw index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Raw index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }

    /// Returns `true` if this is the null/sentinel handle.
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }
}

impl Default for BasicBlockId {
    fn default() -> Self {
        Self::NONE
    }
}

/// A basic block in the control-flow graph.
///
/// Mirrors the C# `BasicBlock` class. Successor storage is inline (max 2)
/// to match the C# design that uses `Unsafe.Add` for a two-slot array. Only the cases
/// of a `switch`, which C# does not have, go on the heap.
#[derive(Debug, Clone)]
pub struct BasicBlock {
    /// Block index in the CFG (-1 if unassigned).
    pub index: i32,
    /// Execution frequency hint.
    pub frequency: BasicBlockFrequency,
    /// Previous block in the intrusive list of all blocks.
    pub list_prev: BasicBlockId,
    /// Next block in the intrusive list of all blocks.
    pub list_next: BasicBlockId,
    /// Head of the doubly-linked list of operations.
    pub operations_first: OperationId,
    /// Tail of the doubly-linked list of operations.
    pub operations_last: OperationId,
    /// Number of operations in this block.
    pub operations_count: u32,
    /// Predecessor blocks.
    pub predecessors: Vec<BasicBlockId>,
    /// Successor blocks (inline, max 2).
    successors: [BasicBlockId; MAX_SUCCESSORS],
    /// Number of successors currently stored inline.
    succ_count: usize,
    /// The successors after those, for the cases of a `switch`.
    case_successors: Vec<BasicBlockId>,
    /// Immediate dominator in the dominator tree.
    pub immediate_dominator: BasicBlockId,
    /// Dominance frontier set.
    pub dominance_frontiers: Option<Vec<BasicBlockId>>,
}

impl BasicBlock {
    /// Create a new basic block with the given index.
    #[must_use]
    pub const fn new(index: i32) -> Self {
        Self {
            index,
            frequency: BasicBlockFrequency::Default,
            list_prev: BasicBlockId::NONE,
            list_next: BasicBlockId::NONE,
            operations_first: OperationId::NONE,
            operations_last: OperationId::NONE,
            operations_count: 0,
            predecessors: Vec::new(),
            successors: [BasicBlockId::NONE; MAX_SUCCESSORS],
            succ_count: 0,
            case_successors: Vec::new(),
            immediate_dominator: BasicBlockId::NONE,
            dominance_frontiers: None,
        }
    }

    /// Number of successor blocks.
    #[must_use]
    pub fn successors_count(&self) -> usize {
        self.succ_count + self.case_successors.len()
    }

    /// Get successor at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= successors_count()`.
    #[must_use]
    pub fn get_successor(&self, index: usize) -> BasicBlockId {
        assert!(
            index < self.successors_count(),
            "successor index out of range"
        );
        if index < self.succ_count {
            self.successors[index]
        } else {
            self.case_successors[index - self.succ_count]
        }
    }

    /// Add a successor block. The predecessor list of `block_id` must be
    /// updated separately by the caller.
    ///
    /// # Panics
    ///
    /// Panics if the block already has `MAX_SUCCESSORS` successors.
    pub fn add_successor(&mut self, block_id: BasicBlockId) {
        assert!(
            self.succ_count < MAX_SUCCESSORS,
            "BasicBlock can only have {MAX_SUCCESSORS} successors"
        );
        self.successors[self.succ_count] = block_id;
        self.succ_count += 1;
    }

    /// Add the successor for the next case of the `switch` that ends the block, after
    /// those from [`add_successor`](Self::add_successor). The predecessor list of
    /// `block_id` must be updated separately by the caller.
    pub fn add_case_successor(&mut self, block_id: BasicBlockId) {
        self.case_successors.push(block_id);
    }

    /// Remove the successor at `index`.  Shifts remaining successors left.
    ///
    /// # Panics
    ///
    /// Panics if `index >= successors_count()`.
    pub fn remove_successor(&mut self, index: usize) -> BasicBlockId {
        assert!(
            index < self.successors_count(),
            "successor index out of range"
        );
        if index >= self.succ_count {
            return self.case_successors.remove(index - self.succ_count);
        }
        let old = self.successors[index];

        // Shift left if we removed the first of two.
        if index == 0 && self.succ_count == 2 {
            self.successors[0] = self.successors[1];
        }
        self.succ_count -= 1;
        self.successors[self.succ_count] = BasicBlockId::NONE;
        old
    }

    /// Replace the successor at `index` with `block_id`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= successors_count()`.
    pub fn set_successor(&mut self, index: usize, block_id: BasicBlockId) -> BasicBlockId {
        assert!(
            index < self.successors_count(),
            "successor index out of range"
        );
        let successor = if index < self.succ_count {
            &mut self.successors[index]
        } else {
            &mut self.case_successors[index - self.succ_count]
        };
        std::mem::replace(successor, block_id)
    }

    /// Get or create the dominance frontier set.
    pub fn dominance_frontiers_mut(&mut self) -> &mut Vec<BasicBlockId> {
        self.dominance_frontiers.get_or_insert_with(Vec::new)
    }
}

// ---------------------------------------------------------------------------
// PhiOperation helper
// ---------------------------------------------------------------------------

/// View into a phi operation's interleaved source array.
///
/// In the C# codebase, phi sources are stored as interleaved
/// `[block_index, value, block_index, value, ...]` pairs in a flat array.
/// This helper provides typed accessors over that layout.
pub struct PhiOperation<'a> {
    /// The underlying operation data (must be a `Phi` instruction).
    sources: &'a [OperandId],
}

/// Mutable view into a phi operation's source array.
pub struct PhiOperationMut<'a> {
    /// The underlying mutable source array.
    sources: &'a mut [OperandId],
}

impl<'a> PhiOperation<'a> {
    /// Wrap an operation's source array as a phi view.
    ///
    /// # Panics
    ///
    /// Panics if `sources.len()` is odd.
    #[must_use]
    pub fn new(sources: &'a [OperandId]) -> Self {
        debug_assert!(sources.len() % 2 == 0, "phi sources must be paired");
        Self { sources }
    }

    /// Number of (block, value) pairs.
    #[must_use]
    pub const fn sources_count(&self) -> usize {
        self.sources.len() / 2
    }

    /// Get the block-index operand for the `i`-th incoming edge.
    #[must_use]
    pub const fn get_block_operand(&self, index: usize) -> OperandId {
        self.sources[index * 2]
    }

    /// Get the value operand for the `i`-th incoming edge.
    #[must_use]
    pub const fn get_source(&self, index: usize) -> OperandId {
        self.sources[index * 2 + 1]
    }
}

impl<'a> PhiOperationMut<'a> {
    /// Wrap an operation's mutable source array as a phi view.
    ///
    /// # Panics
    ///
    /// Panics (in debug) if `sources.len()` is odd.
    #[must_use]
    pub fn new(sources: &'a mut [OperandId]) -> Self {
        debug_assert!(sources.len() % 2 == 0, "phi sources must be paired");
        Self { sources }
    }

    /// Number of (block, value) pairs.
    #[must_use]
    pub const fn sources_count(&self) -> usize {
        self.sources.len() / 2
    }

    /// Set the block-index operand for the `i`-th incoming edge.
    pub const fn set_block_operand(&mut self, index: usize, block: OperandId) {
        self.sources[index * 2] = block;
    }

    /// Set the value operand for the `i`-th incoming edge.
    pub const fn set_source(&mut self, index: usize, operand: OperandId) {
        self.sources[index * 2 + 1] = operand;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_block_successors() {
        let mut bb = BasicBlock::new(0);
        assert_eq!(bb.successors_count(), 0);

        let b1 = BasicBlockId::new(1);
        let b2 = BasicBlockId::new(2);

        bb.add_successor(b1);
        assert_eq!(bb.successors_count(), 1);
        assert_eq!(bb.get_successor(0), b1);

        bb.add_successor(b2);
        assert_eq!(bb.successors_count(), 2);
        assert_eq!(bb.get_successor(1), b2);
    }

    #[test]
    #[should_panic(expected = "can only have")]
    fn basic_block_max_successors() {
        let mut bb = BasicBlock::new(0);
        bb.add_successor(BasicBlockId::new(0));
        bb.add_successor(BasicBlockId::new(1));
        bb.add_successor(BasicBlockId::new(2)); // panic
    }

    #[test]
    fn case_successors_follow_the_default() {
        let mut bb = BasicBlock::new(0);
        bb.add_successor(BasicBlockId::new(9));
        for case in [1, 2, 1, 3] {
            bb.add_case_successor(BasicBlockId::new(case));
        }
        let successors = |bb: &BasicBlock| {
            (0..bb.successors_count())
                .map(|i| bb.get_successor(i).index())
                .collect::<Vec<_>>()
        };
        assert_eq!(successors(&bb), [9, 1, 2, 1, 3]);

        let old = bb.set_successor(3, BasicBlockId::new(4));
        assert_eq!(old, BasicBlockId::new(1));
        assert_eq!(bb.remove_successor(1), BasicBlockId::new(1));
        assert_eq!(successors(&bb), [9, 2, 4, 3]);
        assert_eq!(bb.remove_successor(0), BasicBlockId::new(9));
        assert_eq!(successors(&bb), [2, 4, 3]);
    }

    #[test]
    fn remove_first_successor_shifts() {
        let mut bb = BasicBlock::new(0);
        let b1 = BasicBlockId::new(1);
        let b2 = BasicBlockId::new(2);
        bb.add_successor(b1);
        bb.add_successor(b2);

        let removed = bb.remove_successor(0);
        assert_eq!(removed, b1);
        assert_eq!(bb.successors_count(), 1);
        assert_eq!(bb.get_successor(0), b2);
    }

    #[test]
    fn set_successor_returns_old() {
        let mut bb = BasicBlock::new(0);
        let b1 = BasicBlockId::new(1);
        let b3 = BasicBlockId::new(3);
        bb.add_successor(b1);

        let old = bb.set_successor(0, b3);
        assert_eq!(old, b1);
        assert_eq!(bb.get_successor(0), b3);
    }

    #[test]
    fn basic_block_id_sentinel() {
        assert!(BasicBlockId::NONE.is_none());
        assert!(BasicBlockId::default().is_none());
        assert!(!BasicBlockId::new(0).is_none());
    }

    #[test]
    fn phi_operation_view() {
        let sources = vec![
            OperandId::new(10), // block 0
            OperandId::new(20), // value 0
            OperandId::new(11), // block 1
            OperandId::new(21), // value 1
        ];
        let phi = PhiOperation::new(&sources);
        assert_eq!(phi.sources_count(), 2);
        assert_eq!(phi.get_block_operand(0), OperandId::new(10));
        assert_eq!(phi.get_source(0), OperandId::new(20));
        assert_eq!(phi.get_block_operand(1), OperandId::new(11));
        assert_eq!(phi.get_source(1), OperandId::new(21));
    }

    #[test]
    fn phi_operation_mut() {
        let mut sources = vec![OperandId::NONE; 4];
        let mut phi = PhiOperationMut::new(&mut sources);
        phi.set_block_operand(0, OperandId::new(5));
        phi.set_source(0, OperandId::new(6));
        assert_eq!(sources[0], OperandId::new(5));
        assert_eq!(sources[1], OperandId::new(6));
    }

    #[test]
    fn dominance_frontiers_lazy() {
        let mut bb = BasicBlock::new(0);
        assert!(bb.dominance_frontiers.is_none());
        bb.dominance_frontiers_mut().push(BasicBlockId::new(1));
        assert_eq!(bb.dominance_frontiers.as_ref().unwrap().len(), 1);
    }
}
