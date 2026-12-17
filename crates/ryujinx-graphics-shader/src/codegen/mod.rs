// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader code generation backends (GLSL, SPIR-V).

pub mod glsl;
pub mod spirv;

mod parameters;
pub use parameters::CodeGenParameters;
