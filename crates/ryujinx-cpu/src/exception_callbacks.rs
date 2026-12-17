// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Exception callback types for CPU interrupt/trap handling.
//!
//! Mirrors the C# `ExceptionCallbacks` struct. All callbacks are optional
//! (wrapped in `Option`). When `None`, the CPU continues executing as if
//! nothing happened.

use std::sync::Arc;

/// Exception callback without additional arguments.
///
/// Called with the execution context for the thread that triggered the exception.
pub type ExceptionCallbackNoArgs = Arc<dyn Fn(&dyn super::ExecutionContext) + Send + Sync>;

/// Exception callback with address and immediate operand.
///
/// Called with the execution context, the faulting instruction address,
/// and the instruction's immediate value (or the instruction word itself
/// for undefined instructions).
pub type ExceptionCallback = Arc<dyn Fn(&dyn super::ExecutionContext, u64, i32) + Send + Sync>;

/// Stores handlers for the various CPU exceptions.
#[derive(Clone, Default)]
pub struct ExceptionCallbacks {
    /// Handler for CPU interrupts triggered via
    /// [`ExecutionContext::request_interrupt`](super::ExecutionContext::request_interrupt).
    pub interrupt: Option<ExceptionCallbackNoArgs>,

    /// Handler for ARM BRK (software breakpoint) instructions.
    pub break_: Option<ExceptionCallback>,

    /// Handler for single-step debug events.
    pub step: Option<ExceptionCallbackNoArgs>,

    /// Handler for ARM SVC (supervisor call) instructions.
    pub supervisor: Option<ExceptionCallback>,

    /// Handler for undefined ARM instructions.
    pub undefined: Option<ExceptionCallback>,
}

impl ExceptionCallbacks {
    /// Create a new set of exception callbacks with all handlers unset.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}
