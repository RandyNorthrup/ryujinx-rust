// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Device registry mapping class IDs to device state instances.

use std::collections::HashMap;

use crate::class_id::ClassId;
use crate::thi_device::ThiDevice;

/// Wrapper enum for heterogeneous device storage.
pub enum DeviceEntry {
    /// A THI-wrapped device.
    Thi(ThiDevice),
}

impl DeviceEntry {
    /// Read a register at byte `offset`.
    #[allow(dead_code)]
    pub(crate) fn read(&self, offset: i32) -> i32 {
        match self {
            Self::Thi(d) => d.read(offset),
        }
    }

    /// Write to a register at byte `offset`.
    pub(crate) fn write(&mut self, offset: i32, data: i32) {
        match self {
            Self::Thi(d) => d.write(offset, data),
        }
    }

    /// Forward `create_context` to the underlying THI device.
    pub(crate) fn create_context(&mut self) -> Option<i64> {
        match self {
            Self::Thi(d) => d.create_context(),
        }
    }

    /// Forward `destroy_context` to the underlying THI device.
    pub(crate) fn destroy_context(&mut self, id: i64) {
        match self {
            Self::Thi(d) => d.destroy_context(id),
        }
    }

    /// Forward `bind_context` to the underlying THI device.
    pub(crate) fn bind_context(&mut self, id: i64) {
        match self {
            Self::Thi(d) => d.bind_context(id),
        }
    }
}

/// Simple device registry. Maps `ClassId` to device entries.
pub struct Devices {
    devices: HashMap<ClassId, DeviceEntry>,
}

impl Devices {
    /// Create an empty device registry.
    pub(crate) fn new() -> Self {
        Self {
            devices: HashMap::new(),
        }
    }

    /// Register a THI-wrapped device.
    pub(crate) fn register_thi(&mut self, class_id: ClassId, device: ThiDevice) {
        self.devices.insert(class_id, DeviceEntry::Thi(device));
    }

    /// Get a reference to a device entry by class ID.
    #[allow(dead_code)]
    pub(crate) fn get(&self, class_id: ClassId) -> Option<&DeviceEntry> {
        self.devices.get(&class_id)
    }

    /// Get a mutable reference to a device entry by class ID.
    pub(crate) fn get_mut(&mut self, class_id: ClassId) -> Option<&mut DeviceEntry> {
        self.devices.get_mut(&class_id)
    }
}
