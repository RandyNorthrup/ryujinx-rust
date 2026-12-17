// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IR-level optimization passes.
//!
//! These passes operate on the `ControlFlowGraph` and its arenas
//! before the IR is lowered to a backend (Cranelift, custom x86, etc.).

pub mod block_placement;
pub mod constant_folding;
pub mod optimizer;
pub mod simplification;
pub mod tail_merge;
