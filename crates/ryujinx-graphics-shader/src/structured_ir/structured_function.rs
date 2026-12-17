// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A single function in the structured program.

#![allow(clippy::missing_const_for_fn)]

use std::collections::HashSet;

use crate::translation::aggregate_type::AggregateType;

use super::ast_node::NodeId;

/// A structured function with its AST body and type information.
#[derive(Debug, Clone)]
pub struct StructuredFunction {
    /// Root block of the function body.
    pub main_block: NodeId,
    /// Function name.
    pub name: String,
    /// Return type.
    pub return_type: AggregateType,
    /// Input argument types.
    pub in_arguments: Vec<AggregateType>,
    /// Output argument types.
    pub out_arguments: Vec<AggregateType>,
    /// Local variable operand nodes.
    pub locals: HashSet<NodeId>,
}

impl StructuredFunction {
    /// Creates a new structured function.
    #[must_use]
    pub fn new(
        main_block: NodeId,
        name: String,
        return_type: AggregateType,
        in_arguments: Vec<AggregateType>,
        out_arguments: Vec<AggregateType>,
    ) -> Self {
        Self {
            main_block,
            name,
            return_type,
            in_arguments,
            out_arguments,
            locals: HashSet::new(),
        }
    }

    /// Returns the type of the argument at `index` (in-args first, then out-args).
    #[must_use]
    pub fn get_argument_type(&self, index: usize) -> AggregateType {
        if index < self.in_arguments.len() {
            self.in_arguments[index]
        } else {
            self.out_arguments[index - self.in_arguments.len()]
        }
    }
}
