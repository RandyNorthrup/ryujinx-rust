// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The HID (`hid`) service and the npad shared-memory state it exposes. Port of
//! C# `Ryujinx.HLE.HOS.Services.Hid`.
//!
//! The guest reads controller input from a shared-memory block the emulator
//! fills each frame: per-npad [`RingLifo`] sample rings of
//! [`NpadCommonState`]. This module is being built
//! bottom-up: the sample ring and npad state first, then the shared-memory
//! layout and the `hid` IPC service.

pub mod devices;
pub mod irsensor;
pub mod mapping;
pub mod npad;
pub mod npad_devices;
pub mod ring_lifo;
pub mod service;
pub mod shared_memory;

pub use devices::{KeyboardState, MouseState, TouchPoint};
pub use irsensor::{HidDebugServer, HidbusServer, IrSensorServer, IrSensorSystemServer};
pub use mapping::{GamepadInput, JoystickPosition, map_snapshot};
pub use npad::{AnalogStickState, NpadAttribute, NpadButton, NpadCommonState};
pub use npad_devices::{MotionInput, NpadDevices, controller_type, npad_id_to_index};
pub use ring_lifo::{RING_LIFO_ENTRIES, RingLifo, SampledState};
pub use service::{HidServer, HidState, HidSystemServer, VibrationValue};
pub use shared_memory::{HidSharedMemory, NPAD_COUNT, NpadStyleTag, SHARED_MEMORY_SIZE};
