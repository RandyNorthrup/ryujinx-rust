// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Common types for the Horizon OS emulation layer.
//!
//! This crate provides the fundamental types shared across the Horizon
//! kernel and service implementations: result codes, kernel error
//! constants, thread context and syscall traits, and scope guards.
//!
//! Corresponds to C# `Ryujinx.Horizon.Common`.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

mod result;
mod result_names;

pub mod external_event;
pub mod kernel_result;
pub mod scope_guard;
pub mod syscall_api;
pub mod thread_context;

pub use result::Result;
pub use scope_guard::ScopeGuard;
