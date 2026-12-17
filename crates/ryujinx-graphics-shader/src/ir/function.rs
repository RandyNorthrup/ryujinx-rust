// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IR function -- a named collection of basic blocks.

use super::basic_block::BasicBlock;

/// A function in the intermediate representation.
///
/// Contains an ordered list of [`BasicBlock`]s, a name, and metadata about
/// its argument counts and return status.
#[derive(Debug, Clone)]
pub struct IrFunction {
    /// Basic blocks in program order.
    pub blocks: Vec<BasicBlock>,
    /// Function name (for `CAL` targets).
    pub name: String,
    /// Whether the function returns a value.
    pub returns_value: bool,
    /// Number of input arguments.
    pub in_arguments_count: i32,
    /// Number of output arguments.
    pub out_arguments_count: i32,
}

impl IrFunction {
    /// Creates a new IR function.
    #[must_use]
    pub const fn new(
        blocks: Vec<BasicBlock>,
        name: String,
        returns_value: bool,
        in_arguments_count: i32,
        out_arguments_count: i32,
    ) -> Self {
        Self {
            blocks,
            name,
            returns_value,
            in_arguments_count,
            out_arguments_count,
        }
    }
}
