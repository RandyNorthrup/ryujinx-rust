// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Crate stub for the Ryujinx emulator.
//!
//! This crate may contain unsafe code in specific modules where FFI
//! or low-level operations require it. All unsafe blocks must include
//! a SAFETY comment explaining the invariants.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// Note: unsafe_code is allowed in this crate for FFI / low-level ops.
// Individual modules should use #![deny(unsafe_code)] where possible.

#[cfg(test)]
mod tests {
    #[test]
    fn crate_loads() {
        // Placeholder: verifies the crate compiles and links.
    }
}
