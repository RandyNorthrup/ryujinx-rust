// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `x86_64` code generation backend using Cranelift.
//!
//! This module lowers the `ARMeilleure` IR into Cranelift IR, which then
//! handles register allocation and native code emission for `x86_64`.

pub mod code_generator;

pub use code_generator::generate;
