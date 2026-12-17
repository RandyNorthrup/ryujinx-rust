// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Guest-memory access for the audio backends. The Switch references its sample
//! data by guest address; a backend copies samples in/out through this trait.
//! Corresponds to the audio subsystem's use of C# `IVirtualMemoryManager`.

/// Reads and writes guest memory holding audio sample data.
///
/// Implemented by the HLE layer over the guest address space; backends use it to
/// fetch the samples a game queued (output) and to deliver captured samples
/// (input). All methods take `&self`: the implementor provides interior
/// synchronization (the audio thread and game thread both access guest memory).
pub trait AudioMemoryManager: Send + Sync {
    /// Reads `data.len()` bytes of guest memory starting at `address` into `data`.
    fn read(&self, address: u64, data: &mut [u8]);

    /// Writes `data` to guest memory starting at `address`.
    fn write(&self, address: u64, data: &[u8]);
}
