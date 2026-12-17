// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Exception callback type aliases.
//!
//! Mirrors the C# `ExceptionCallback` and `ExceptionCallbackNoArgs` delegates.
//! These are stored inside [`super::ExecutionContext`] and invoked by the JIT
//! runtime on supervisor calls, breakpoints, interrupts, and single-step events.

/// Callback invoked without address/id parameters (interrupts, step).
pub type ExceptionCallbackNoArgs = Box<dyn Fn(&mut super::ExecutionContext) + Send>;

/// Callback invoked with an address and an immediate/opcode value
/// (breakpoints, supervisor calls, undefined instructions).
pub type ExceptionCallback = Box<dyn Fn(&mut super::ExecutionContext, u64, i32) + Send>;
