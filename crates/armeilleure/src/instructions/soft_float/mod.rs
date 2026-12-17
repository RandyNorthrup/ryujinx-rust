// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Software floating-point implementation.
//!
//! Mirrors the C# `SoftFloat*` classes -- provides software float
//! operations for ARM FP instructions that cannot use hardware paths.

#![allow(dead_code)]
#![allow(unused_imports)]

mod base;
pub mod jit;
mod soft_float16;
mod soft_float16_32;
mod soft_float16_64;
mod soft_float32;
mod soft_float32_16;
mod soft_float64;
mod soft_float64_16;

pub use base::*;
pub use soft_float16::*;
pub use soft_float16_32::*;
pub use soft_float16_64::*;
pub use soft_float32::*;
pub use soft_float32_16::*;
pub use soft_float64::*;
pub use soft_float64_16::*;
