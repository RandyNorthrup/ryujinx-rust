// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! BC7 texture encoder types.

pub mod bc7;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod bc7_simd;
pub mod encode_mode;

pub use bc7::{encode_bc7, query_encoded_size};
pub use encode_mode::EncodeMode;
