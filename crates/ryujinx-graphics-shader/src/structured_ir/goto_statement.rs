// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Goto statement tracking for the goto elimination pass.

#![allow(clippy::missing_const_for_fn)]

use super::ast_node::NodeId;

/// A goto statement that needs to be eliminated.
///
/// Tracks the branch operation, the goto-temp assignment used as
/// the condition variable, and metadata about the goto target.
#[derive(Debug, Clone)]
pub struct GotoStatement {
    /// The branch operation node in the AST.
    pub goto_node: NodeId,
    /// The assignment that sets the goto condition variable.
    pub goto_temp_asg: NodeId,
    /// Whether this goto targets a loop header (backward jump).
    pub is_loop: bool,
}

impl GotoStatement {
    /// Creates a new goto statement.
    #[must_use]
    pub const fn new(goto_node: NodeId, goto_temp_asg: NodeId, is_loop: bool) -> Self {
        Self {
            goto_node,
            goto_temp_asg,
            is_loop,
        }
    }

    /// Whether this is an unconditional goto.
    #[must_use]
    pub fn is_unconditional(&self, arena: &super::ast_node::AstArena) -> bool {
        match arena.get(self.goto_node) {
            super::ast_node::AstNodeData::Operation { inst, .. } => {
                *inst == crate::ir::Instruction::BRANCH
            }
            _ => false,
        }
    }

    /// Returns the condition variable of this goto: the destination operand
    /// of the goto-temp assignment (C# `GotoStatement.Condition`, which is
    /// `Label.Destination`).
    #[must_use]
    pub fn condition(&self, arena: &super::ast_node::AstArena) -> NodeId {
        arena.assignment_destination(self.goto_temp_asg)
    }
}
