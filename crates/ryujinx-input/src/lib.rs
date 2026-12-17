// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Input abstraction for the Ryujinx port: the host-independent input
//! identifiers and state snapshots a backend produces and the HLE `hid` service
//! maps onto npad state. Port of the core of C# `Ryujinx.Input`.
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

pub mod backends;
pub mod button;
pub mod driver;
pub mod dsu;
pub mod key;
pub mod snapshot;

pub use button::{GamepadButtonInputId, MotionInputId, MouseButton, StickInputId};
pub use driver::{Gamepad, GamepadDriver, GamepadFeaturesFlag, Keyboard, Mouse};
pub use dsu::{DsuMotionClient, DsuMotionSample};
pub use key::Key;
pub use snapshot::{GamepadStateSnapshot, KeyboardStateSnapshot, MouseStateSnapshot};
