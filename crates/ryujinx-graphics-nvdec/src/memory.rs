// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The guest-memory accessor the NVDEC engine reads from and writes to.
//!
//! Re-exported from [`ryujinx_graphics_device`], where the trait is shared with
//! the VIC engine (and bridges to the real `DeviceMemoryManager`).

pub use ryujinx_graphics_device::DeviceMemory;
