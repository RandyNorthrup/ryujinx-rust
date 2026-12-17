// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The hardware-device abstraction the audio managers and renderer drive.
//! Mirrors C# `Ryujinx.Audio.Integration`.

mod driver;
mod error;
mod event;
mod memory;
mod session;

pub use driver::{Direction, HardwareDeviceDriver};
pub use error::AudioError;
pub use event::ResetEvent;
pub use memory::AudioMemoryManager;
pub use session::HardwareDeviceSession;
