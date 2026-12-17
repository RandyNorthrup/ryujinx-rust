// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU device register I/O abstraction layer.
//!
//! Provides the register read/write infrastructure used by all GPU engine
//! subsystems (Host1x, Nvdec, Vic, GPU). Includes a 2-level page table
//! for GPU virtual address translation and a generic register file backed
//! by a `repr(C)` state struct with per-register callbacks.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// GPU virtual-address translation and register indexing rely on intentional
// fixed-width casts (VA/PA <-> host index, i32 register offsets); these cast
// lints flag bit-accurate behavior by design and are allowed crate-wide.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]

mod device_memory;
mod device_memory_manager;
mod device_state;

pub use device_memory::DeviceMemory;
pub use device_memory_manager::DeviceMemoryManager;
pub use device_state::{DeviceState, RegisterField, RwCallback};

use std::time::Duration;

/// Register file read/write interface.
///
/// Core abstraction for any device's 32-bit register bank.
/// Offsets are byte offsets (always 4-byte aligned in practice).
pub trait IDeviceState: Send + Sync {
    /// Read a 32-bit register at byte `offset`.
    fn read(&self, offset: i32) -> i32;
    /// Write `data` to a 32-bit register at byte `offset`.
    fn write(&mut self, offset: i32, data: i32);
}

/// Extended device state with execution context management.
///
/// Used by GPU engines that support multiple execution contexts
/// (e.g., GPU channels, Nvdec decode sessions).
pub trait IDeviceStateWithContext: IDeviceState {
    /// Create a new execution context. Returns a context ID.
    fn create_context(&mut self) -> i64;
    /// Destroy the execution context identified by `id`.
    fn destroy_context(&mut self, id: i64);
    /// Bind the execution context identified by `id` as current.
    fn bind_context(&mut self, id: i64);
}

/// Syncpoint synchronization manager.
///
/// Abstracts NVIDIA Host1x syncpoint primitives -- hardware sync
/// counters used for CPU-GPU and engine-engine synchronization.
pub trait SynchronizationManager: Send + Sync {
    /// Atomically increment syncpoint `id`, returning the new value.
    fn increment_syncpoint(&self, id: u32) -> u32;
    /// Read the current value of syncpoint `id`.
    fn get_syncpoint_value(&self, id: u32) -> u32;
    /// Block until syncpoint `id` >= `threshold`, or `timeout` elapses.
    /// Returns `true` if the condition was met, `false` on timeout.
    fn wait_on_syncpoint(&self, id: u32, threshold: u32, timeout: Duration) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_loads() {
        // Verify the crate compiles and links.
    }

    struct MockDevice {
        registers: [i32; 4],
    }

    impl IDeviceState for MockDevice {
        fn read(&self, offset: i32) -> i32 {
            let idx = offset as usize / 4;
            self.registers.get(idx).copied().unwrap_or(0)
        }
        fn write(&mut self, offset: i32, data: i32) {
            let idx = offset as usize / 4;
            if let Some(r) = self.registers.get_mut(idx) {
                *r = data;
            }
        }
    }

    #[test]
    fn mock_device_read_write() {
        let mut dev = MockDevice { registers: [0; 4] };
        dev.write(0, 42);
        dev.write(4, 99);
        assert_eq!(dev.read(0), 42);
        assert_eq!(dev.read(4), 99);
        assert_eq!(dev.read(8), 0);
    }
}
