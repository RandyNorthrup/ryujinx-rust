// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NVIDIA Tegra Host1x command processor.
//!
//! Implements the Host1x command stream decoder, syncpoint management,
//! and THI (Tegra Host Interface) device wrapping. This is the central
//! command submission engine in the Tegra `SoC` used by the Nintendo Switch.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]
// The command-stream decoder and register/syncpoint indexing use intentional
// fixed-width casts (method offsets, word counts, register values) that mirror
// the hardware protocol; the cast lints flag these by design.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]

mod class_id;
mod devices;
mod host1x_class;
mod host1x_device;
mod opcode;
mod syncpt_incr_manager;
mod thi_device;

pub use class_id::ClassId;
pub use host1x_class::Host1xClass;
pub use host1x_device::Host1xDevice;

#[cfg(test)]
mod tests {
    #[test]
    fn crate_loads() {
        // Verify the crate compiles and links.
    }
}
