// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Operand type resolution helpers.

#![allow(clippy::missing_const_for_fn)]

use crate::ir::OperandType;
use crate::translation::aggregate_type::AggregateType;

use super::ast_node::{AstArena, NodeId};

/// Operand type queries.
pub struct OperandInfo;

impl OperandInfo {
    /// Returns the variable type for an AST operand node.
    ///
    /// Local variables use their assigned `var_type`; all other operand
    /// types use `get_var_type_from_op_type`.
    #[must_use]
    pub fn get_var_type(arena: &AstArena, operand: NodeId) -> AggregateType {
        let op = arena.operand(operand);
        if op.op_type == OperandType::LocalVariable {
            op.var_type
        } else {
            Self::get_var_type_from_op_type(op.op_type)
        }
    }

    /// Returns the default variable type for a non-local operand type.
    ///
    /// # Panics
    /// Panics for `OperandType` variants that have no default variable type.
    #[must_use]
    pub fn get_var_type_from_op_type(op_type: OperandType) -> AggregateType {
        match op_type {
            OperandType::Argument | OperandType::Constant | OperandType::Undefined => {
                AggregateType::S32
            }
            _ => panic!("Invalid operand type {op_type:?}"),
        }
    }
}
