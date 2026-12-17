// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Common utilities, data structures, and abstractions for the Ryujinx emulator.
//!
//! This crate provides the foundational building blocks shared across all other
//! Ryujinx crates: logging integration, configuration types, specialized
//! collections, bit manipulation, hashing, performance counters, and
//! platform-specific helpers.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// unsafe_code is allowed in this crate for FFI / low-level ops in specific modules.

pub mod collections;
pub mod configuration;
pub mod extensions;
pub mod hash;
pub mod logging;
pub mod memory;
pub mod performance_counter;
pub mod pools;
pub mod precise_sleep;
pub mod system_interop;
pub mod utilities;

mod async_work_queue;
mod reactive_object;
mod release_information;
mod shared_constants;
mod title_ids;

pub use async_work_queue::AsyncWorkQueue;
pub use reactive_object::{ReactiveEvent, ReactiveObject};
pub use release_information::ReleaseInformation;
pub use shared_constants::SharedConstants;
pub use title_ids::TitleIds;

/// The standard error type for this crate.
pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// The standard result type for this crate.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    #[test]
    fn crate_loads() {
        // Verifies the crate compiles and links.
    }
}
