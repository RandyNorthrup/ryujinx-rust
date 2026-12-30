// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Optimization passes for shader IR.
//!
//! These passes simplify and improve the IR before code generation.

pub mod bindless_elimination;
pub mod bindless_to_array;
pub mod branch_elimination;
pub mod constant_folding;
pub(crate) mod def_index;
pub mod double_to_float;
pub mod global_to_storage;
pub mod optimizer;
pub mod simplification;
pub mod utils;
pub mod xmad_optimizer;
