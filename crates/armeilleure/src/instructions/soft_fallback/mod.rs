// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Software fallback routines for ARM SIMD/crypto instructions.
//!
//! These functions are called from JIT code (via `extern "C"`) when a
//! hardware-accelerated path is unavailable.  They mirror the C#
//! `SoftFallback` partial class.

#![allow(dead_code)]
#![allow(unused_imports)]

mod aes;
mod count;
mod crc32;
mod polynomial;
mod saturation;
mod sha1;
mod sha256;
mod shr_imm64;
mod table;

pub use aes::*;
pub use count::*;
pub use crc32::*;
pub use polynomial::*;
pub use saturation::*;
pub use sha1::*;
pub use sha256::*;
pub use shr_imm64::*;
pub use table::*;
