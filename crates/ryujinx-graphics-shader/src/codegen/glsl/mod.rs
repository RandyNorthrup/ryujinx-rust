// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GLSL code generation backend.

mod context;
mod declarations;
mod default_names;
mod generator;
mod instructions;
mod io_map;
mod number_formatter;
mod operand_manager;
mod type_conversion;

pub use generator::generate;
