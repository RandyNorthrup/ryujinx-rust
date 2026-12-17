// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IR basic block.
//!
//! A basic block is a straight-line sequence of [`IrNode`]s with a single
//! entry and a single exit. Edges between blocks form the control-flow graph.

use super::instruction::Instruction;
use super::ir_node::IrNode;
use super::operation::Operation;

/// A basic block in the intermediate representation.
#[derive(Debug, Clone)]
pub struct BasicBlock {
    /// Block index within the parent function.
    pub index: usize,
    /// Ordered list of operations in this block.
    pub operations: Vec<IrNode>,
    /// Fall-through successor (index into the function's block list).
    next: Option<usize>,
    /// Branch target successor (index into the function's block list).
    branch: Option<usize>,
    /// Predecessor block indices.
    pub predecessors: Vec<usize>,
    /// Dominance frontier block indices (populated by dominance pass).
    pub dominance_frontiers: Vec<usize>,
    /// Immediate dominator block index (populated by dominance pass).
    pub immediate_dominator: Option<usize>,
}

impl BasicBlock {
    /// Creates a new empty basic block with default index 0.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            index: 0,
            operations: Vec::new(),
            next: None,
            branch: None,
            predecessors: Vec::new(),
            dominance_frontiers: Vec::new(),
            immediate_dominator: None,
        }
    }

    /// Creates a new empty basic block with the given index.
    #[must_use]
    pub fn with_index(index: usize) -> Self {
        Self {
            index,
            ..Self::new()
        }
    }

    /// Returns `true` if this block has a branch target.
    #[must_use]
    pub const fn has_branch(&self) -> bool {
        self.branch.is_some()
    }

    /// Returns `true` if this block is reachable (index 0 or has predecessors).
    #[must_use]
    pub fn reachable(&self) -> bool {
        self.index == 0 || !self.predecessors.is_empty()
    }

    /// Returns the fall-through successor index.
    #[must_use]
    pub const fn next(&self) -> Option<usize> {
        self.next
    }

    /// Returns the branch target successor index.
    #[must_use]
    pub const fn branch(&self) -> Option<usize> {
        self.branch
    }

    /// Sets the fall-through successor. Returns the old value.
    ///
    /// Caller is responsible for updating predecessor lists via
    /// [`add_predecessor`](Self::add_predecessor) /
    /// [`remove_predecessor`](Self::remove_predecessor) on affected blocks.
    pub const fn set_next(&mut self, next: Option<usize>) -> Option<usize> {
        let old = self.next;
        self.next = next;
        old
    }

    /// Sets the branch target successor. Returns the old value.
    ///
    /// Caller is responsible for updating predecessor lists on affected blocks.
    pub const fn set_branch(&mut self, branch: Option<usize>) -> Option<usize> {
        let old = self.branch;
        self.branch = branch;
        old
    }

    /// Adds `pred` to the predecessor list.
    pub fn add_predecessor(&mut self, pred: usize) {
        self.predecessors.push(pred);
    }

    /// Removes the first occurrence of `pred` from the predecessor list.
    pub fn remove_predecessor(&mut self, pred: usize) {
        if let Some(pos) = self.predecessors.iter().position(|&p| p == pred) {
            self.predecessors.remove(pos);
        }
    }

    /// Returns the last operation in the block, if any.
    #[must_use]
    pub fn last_op(&self) -> Option<&IrNode> {
        self.operations.last()
    }

    /// Appends a node to the block.
    ///
    /// If the block already ends with a control-flow instruction, the new
    /// node is inserted *before* it (matching the C# `Append` semantics).
    pub fn append(&mut self, node: IrNode) {
        if let Some(last) = self.operations.last() {
            if is_control_flow_node(last) {
                let insert_pos = self.operations.len() - 1;
                self.operations.insert(insert_pos, node);
                return;
            }
        }
        self.operations.push(node);
    }
}

impl Default for BasicBlock {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns `true` if `node` is a control-flow instruction (branch, discard, return).
const fn is_control_flow_node(node: &IrNode) -> bool {
    if let IrNode::Op(Operation { inst, .. }) = node {
        matches!(
            *inst,
            Instruction::BRANCH
                | Instruction::BRANCH_IF_FALSE
                | Instruction::BRANCH_IF_TRUE
                | Instruction::DISCARD
                | Instruction::RETURN
        )
    } else {
        false
    }
}
