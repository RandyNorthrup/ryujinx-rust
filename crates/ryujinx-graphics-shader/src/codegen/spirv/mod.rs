// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SPIR-V code generation backend.
//!
//! Translates a structured shader program (AST) into a SPIR-V binary module.

mod bda;
mod bda_coherency;
mod context;
mod declarations;
mod enum_conversion;
mod generator;
mod instructions;
mod io_map;
mod operation_result;
mod single_return;
mod types;

pub use generator::generate;
