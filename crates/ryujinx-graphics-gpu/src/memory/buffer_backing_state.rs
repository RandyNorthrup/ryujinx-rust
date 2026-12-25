// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_gal::SystemMemoryType;
use ryujinx_graphics_gal::enums::BufferAccess;

/// Type of backing memory.
///
/// Ordered by ascending priority when merging multiple buffer backing states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum BufferBackingType {
    /// Host (system) memory.
    HostMemory = 0,
    /// Device (GPU) local memory.
    DeviceMemory = 1,
    /// Device local memory with flush support.
    DeviceMemoryWithFlush = 2,
}

/// Size threshold above which large buffers start device-local.
const DEVICE_LOCAL_SIZE_THRESHOLD: usize = 256 * 1024;

const SET_COUNT_THRESHOLD: i32 = 100;
const WRITE_COUNT_THRESHOLD: i32 = 50;
const FLUSH_COUNT_THRESHOLD: i32 = 5;
const DEVICE_LOCAL_FORCE_EXPIRY: i32 = 100;

/// Tracks buffer usage to decide what memory heap buffer memory is placed on.
///
/// Dedicated GPUs prefer certain resources to be device local, and if data
/// needs to be read back, host memory may be preferable.
#[derive(Debug, Clone)]
pub struct BufferBackingState {
    system_memory_type: SystemMemoryType,
    active_type: BufferBackingType,
    desired_type: BufferBackingType,
    can_swap: bool,

    set_count: i32,
    write_count: i32,
    flush_count: i32,
    flush_temp: i32,
    last_flush_write: i32,
    device_local_force_count: i32,

    #[allow(dead_code)]
    size: usize,
}

impl BufferBackingState {
    /// Creates a new backing state.
    #[must_use]
    pub const fn new(system_memory_type: SystemMemoryType, size: usize, stage_raw: u8) -> Self {
        let can_swap = !matches!(
            system_memory_type,
            SystemMemoryType::BackendManaged | SystemMemoryType::UnifiedMemory
        );

        let mut desired_type = BufferBackingType::HostMemory;
        let mut device_local_force_count = 0;

        if can_swap {
            use super::buffer_stage::buffer_stage_masks;

            let storage_flags = stage_raw & buffer_stage_masks::STORAGE_MASK;

            if size > DEVICE_LOCAL_SIZE_THRESHOLD {
                desired_type = BufferBackingType::DeviceMemory;
            }

            if storage_flags != 0 {
                let raw_stage = stage_raw & buffer_stage_masks::STAGE_MASK;

                if raw_stage == super::BufferStage::Fragment as u8 {
                    desired_type = BufferBackingType::DeviceMemory;

                    if storage_flags != buffer_stage_masks::STORAGE_READ {
                        device_local_force_count = DEVICE_LOCAL_FORCE_EXPIRY;
                    }
                }
            }
        }

        Self {
            system_memory_type,
            active_type: BufferBackingType::HostMemory,
            desired_type,
            can_swap,
            set_count: 0,
            write_count: 0,
            flush_count: 0,
            flush_temp: 0,
            last_flush_write: -1,
            device_local_force_count,
            size,
        }
    }

    /// Returns `true` if the backend picks the memory of buffers without a hint.
    #[must_use]
    pub const fn is_backend_managed(&self) -> bool {
        matches!(self.system_memory_type, SystemMemoryType::BackendManaged)
    }

    /// Returns `true` if the active type is device-local.
    #[must_use]
    pub const fn is_device_local(&self) -> bool {
        !matches!(self.active_type, BufferBackingType::HostMemory)
    }

    /// Returns the currently active backing type.
    #[must_use]
    pub const fn active_type(&self) -> BufferBackingType {
        self.active_type
    }

    /// Returns the desired backing type.
    #[must_use]
    pub const fn desired_type(&self) -> BufferBackingType {
        self.desired_type
    }

    /// Combines state from another backing state (for buffer migration).
    pub fn combine_state(&mut self, other: &Self) {
        self.set_count += other.set_count;
        self.write_count += other.write_count;
        self.flush_count += other.flush_count;
        self.flush_temp += other.flush_temp;
        self.last_flush_write = -1;
        self.device_local_force_count = self
            .device_local_force_count
            .max(other.device_local_force_count);
        self.can_swap &= other.can_swap;
        self.desired_type = self.desired_type.max(other.desired_type);
    }

    /// Records a data set operation.
    pub const fn record_set(&mut self) {
        self.set_count += 1;
    }

    /// Records a write operation.
    pub const fn record_write(&mut self) {
        self.write_count += 1;
    }

    /// Records a flush operation.
    pub const fn record_flush(&mut self) {
        self.flush_count += 1;
    }

    /// Returns `true` if the desired type differs from the active type.
    #[must_use]
    pub const fn should_change_backing(&self) -> bool {
        !matches!(
            (&self.desired_type, &self.active_type),
            (BufferBackingType::HostMemory, BufferBackingType::HostMemory)
                | (
                    BufferBackingType::DeviceMemory,
                    BufferBackingType::DeviceMemory
                )
                | (
                    BufferBackingType::DeviceMemoryWithFlush,
                    BufferBackingType::DeviceMemoryWithFlush
                )
        )
    }

    /// Checks if usage from the given stage warrants a backing change.
    ///
    /// Tracks writes and storage usage, then returns whether a swap is needed.
    pub fn should_change_backing_for_stage(&mut self, stage_raw: u8) -> bool {
        if !self.can_swap {
            return false;
        }

        use super::buffer_stage::buffer_stage_masks;

        let storage_flags = stage_raw & buffer_stage_masks::STORAGE_MASK;

        if storage_flags != 0 && storage_flags != buffer_stage_masks::STORAGE_READ {
            // Storage write.
            self.write_count += 1;

            let raw_stage = stage_raw & buffer_stage_masks::STAGE_MASK;

            if raw_stage == super::BufferStage::Fragment as u8 {
                self.desired_type = self.desired_type.max(BufferBackingType::DeviceMemory);
                self.device_local_force_count = DEVICE_LOCAL_FORCE_EXPIRY;
            }
        }

        self.should_change_backing()
    }

    /// Switches the active type to the desired type and returns the
    /// corresponding `BufferAccess` flags.
    ///
    /// A backend that manages memory itself cannot know that the guest reads the
    /// buffer back, so it is told to keep it in host memory if `read_back`.
    pub fn switch_access(&mut self, sparse_compatible: bool, read_back: bool) -> BufferAccess {
        let mut access = if sparse_compatible {
            BufferAccess::SPARSE_COMPATIBLE
        } else {
            BufferAccess::DEFAULT
        };

        if self.is_backend_managed() {
            if read_back {
                access |= BufferAccess::HOST_MEMORY;
            }
        } else {
            match self.desired_type {
                BufferBackingType::HostMemory => access |= BufferAccess::HOST_MEMORY,
                BufferBackingType::DeviceMemory => access |= BufferAccess::DEVICE_MEMORY,
                BufferBackingType::DeviceMemoryWithFlush => {
                    access |= BufferAccess::DEVICE_MEMORY_MAPPED;
                }
            }
        }

        self.active_type = self.desired_type;

        access
    }

    /// Evaluates whether a swap to a different backing type is needed.
    ///
    /// Returns `true` if the active type changed.
    pub fn evaluate_swap(&mut self) -> bool {
        if !self.can_swap {
            return false;
        }

        let old = self.active_type;

        if self.device_local_force_count > 0 {
            self.device_local_force_count -= 1;
            self.active_type = self.desired_type;
        } else if self.flush_count > FLUSH_COUNT_THRESHOLD {
            self.active_type = BufferBackingType::HostMemory;
        } else if self.write_count > WRITE_COUNT_THRESHOLD || self.set_count > SET_COUNT_THRESHOLD {
            self.active_type = self.desired_type;
        }

        // Reset counters.
        self.set_count = 0;
        self.write_count = 0;
        self.flush_count = 0;

        self.active_type != old
    }
}
