// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Top-level structured program information.

use std::collections::HashSet;

use super::definitions::IoDefinition;
use super::helper_functions_mask::HelperFunctionsMask;
use super::structured_function::StructuredFunction;

/// Aggregated information about a structured shader program.
#[derive(Debug, Clone)]
pub struct StructuredProgramInfo {
    /// Functions in definition order.
    pub functions: Vec<StructuredFunction>,
    /// Set of shader I/O definitions.
    pub io_definitions: HashSet<IoDefinition>,
    /// Required helper function flags.
    pub helper_functions_mask: HelperFunctionsMask,
}

impl StructuredProgramInfo {
    /// Creates an empty program info.
    #[must_use]
    pub fn new() -> Self {
        Self {
            functions: Vec::new(),
            io_definitions: HashSet::new(),
            helper_functions_mask: HelperFunctionsMask::empty(),
        }
    }
}

impl Default for StructuredProgramInfo {
    fn default() -> Self {
        Self::new()
    }
}
