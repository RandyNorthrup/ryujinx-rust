// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Translation context, IR builder types, and compilation orchestration.
//!
//! This module contains:
//! - `EmitterContext` (base IR builder) and `ArmEmitterContext` (ARM-specific)
//! - `CompilerContext` / `CompilerOptions` -- compilation pipeline bundle
//! - `ControlFlowGraph` -- the IR graph and post-order analysis
//! - `Compiler` -- optimization + codegen pass dispatcher
//! - `Dominance` -- dominator tree (Rice algorithm)
//! - `RegisterToLocal` -- register-to-local renaming pass
//! - `TranslatorCache` -- thread-safe function cache
//! - `TranslatorQueue` -- thread-safe re-jit request queue
//! - `GuestFunction` / `RejitRequest` / `DelegateInfo` -- support types
//! - `TranslatedFunction` / `WrapperFunction` -- compiled guest code wrapper

mod arm_emitter_context;
pub mod cache;
pub mod compiler;
mod compiler_context;
mod control_flow_graph;
pub mod dispatch;
pub mod dominance;
mod emitter_context;
pub mod guest_function;
pub mod register_to_local;
pub mod translated_function;
pub mod translator;
pub mod translator_cache;
pub mod translator_queue;

pub use arm_emitter_context::{ArmEmitterContext, CompareGuard, CurrOp};
pub use compiler::{Architecture, compile};
pub use compiler_context::{CompilerContext, CompilerOptions};
pub use control_flow_graph::{BlockListIter, BlockListIterRev, ControlFlowGraph};
pub use dispatch::{EmitError, emit_a32_instruction, emit_instruction};
pub use emitter_context::EmitterContext;
pub use guest_function::{DelegateInfo, GuestFunction, RejitRequest};
pub use translated_function::{TranslatedFunction, WrapperFunction};
pub use translator::{TranslateError, Translator};
pub use translator_cache::TranslatorCache;
pub use translator_queue::TranslatorQueue;

#[cfg(test)]
mod tests;
