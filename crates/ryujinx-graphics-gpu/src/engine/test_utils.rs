// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shared test utilities for GPU engine tests.
//!
//! The engine tests need a `Renderer` that satisfies the trait and discards
//! all host work -- which is exactly what the production record-not-render
//! backend ([`crate::null_renderer`]) is. Rather than maintaining a duplicate
//! no-op implementation here, the mock names used throughout the engine tests
//! alias the `NullRenderer` family.

#[allow(unused_imports)]
pub use crate::null_renderer::{
    NullPipeline as MockPipeline, NullProgram as MockProgram, NullRenderer as MockRenderer,
};
