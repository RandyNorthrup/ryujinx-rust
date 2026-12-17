// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Maps AST operands to GLSL variable name strings.

#![allow(clippy::cast_sign_loss)]

use std::collections::HashMap;

use super::default_names;
use super::number_formatter;
use crate::ir::OperandType;
use crate::structured_ir::ast_node::{AstArena, NodeId};

/// Manages local variable names during GLSL code generation.
pub struct OperandManager {
    locals: HashMap<NodeId, String>,
}

impl OperandManager {
    /// Creates a new operand manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            locals: HashMap::new(),
        }
    }

    /// Declares a local variable and returns its GLSL name.
    pub fn declare_local(&mut self, operand: NodeId) -> String {
        let name = format!("{}_{}", default_names::LOCAL_NAME_PREFIX, self.locals.len());
        self.locals.insert(operand, name.clone());
        name
    }

    /// Returns the GLSL expression for an operand node.
    ///
    /// # Panics
    /// Panics if the operand type is unknown or a local variable was not declared.
    #[must_use]
    pub fn get_expression(&self, arena: &AstArena, operand: NodeId) -> String {
        let op = arena.operand(operand);
        match op.op_type {
            OperandType::Argument => argument_name(op.value as usize),
            OperandType::Constant => number_formatter::format_int(op.value),
            OperandType::LocalVariable => self.locals[&operand].clone(),
            OperandType::Undefined => default_names::UNDEFINED_NAME.to_owned(),
            _ => panic!("Invalid operand type {:?}", op.op_type),
        }
    }
}

/// Returns the argument name for a given index (e.g. `a0`).
#[must_use]
pub fn argument_name(arg_index: usize) -> String {
    format!("{}{arg_index}", default_names::ARGUMENT_NAME_PREFIX)
}
