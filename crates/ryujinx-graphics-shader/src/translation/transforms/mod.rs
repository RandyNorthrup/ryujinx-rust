// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader IR transform passes.
//!
//! Transforms modify the IR to lower or rewrite specific patterns before
//! code generation.

pub mod constant_bank_select;
pub mod draw_parameters_replace;
pub mod force_precise_enable;
pub mod geometry_to_compute;
pub mod hmma_pass;
pub mod shared_atomic_signed_cas;
pub mod shared_store_small_int_cas;
pub mod shuffle_pass;
pub mod texture_pass;
pub mod vector_component_select;
pub mod vertex_to_compute;
