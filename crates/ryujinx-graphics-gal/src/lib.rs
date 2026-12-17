// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Graphics Abstraction Layer for the Ryujinx emulator.
//!
//! Defines the traits, enums, and value types that backends (Vulkan, OpenGL)
//! implement to provide GPU rendering to the emulator core.
//!
//! Corresponds to C# `Ryujinx.Graphics.GAL`.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

pub mod enums;
pub mod format;
pub mod multithreading;
pub mod traits;
pub mod types;

// Re-export the most commonly used items at crate root.
pub use enums::*;
pub use format::Format;
pub use traits::*;
pub use types::*;

#[cfg(test)]
mod tests;
