// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Code generation backends and shared infrastructure.
//!
//! This module contains:
//! - Linking / relocation types ([`linking`])
//! - Stack unwinding metadata ([`unwinding`])
//! - The [`CompiledFunction`](compiled_function::CompiledFunction) output type
//! - IR optimization passes ([`optimizations`])
//! - Shared Cranelift IR lowering ([`cranelift_lowering`])
//! - The entry point of guest functions for host code ([`host_entry`])
//! - `x86_64` backend using Cranelift ([`x86`])
//! - ARM64 backend using Cranelift ([`arm64`])

pub mod arm64;
pub mod compiled_function;
pub mod cranelift_lowering;
pub mod host_entry;
pub mod intrinsic_helpers;
pub mod linking;
pub mod optimizations;
pub mod unwinding;
pub mod x86;
