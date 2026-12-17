// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Common data structures shared across the `ARMeilleure` crate.
//!
//! - [`AddressTable`] -- multi-level radix tree for guest address lookup
//! - [`AddressTableLevel`] / presets -- level descriptors and preset configs
//! - [`EntryTable`] -- page-based stable-index allocator
//! - [`Counter`] -- instrumentation counter backed by an [`EntryTable`]

pub mod address_table;
pub mod address_table_level;
pub mod address_table_presets;
pub mod counter;
pub mod entry_table;

pub use address_table::AddressTable;
pub use address_table_level::AddressTableLevel;
pub use counter::Counter;
pub use entry_table::EntryTable;
