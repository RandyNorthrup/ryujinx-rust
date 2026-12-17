// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Guest-memory access for the IPC services.
//!
//! A real IPC request passes large buffers by *reference*: the HIPC packet
//! carries a buffer descriptor `{ guest_address, size }` (see
//! [`crate::sf::hipc::HipcBufferDescriptor`]) and the service reads/writes the
//! bytes through the calling process's address space. [`GuestMemory`] is that
//! access seam: the live service host implements it over the process's
//! `MemoryManager`, and tests use [`SparseGuestMemory`]. With no `GuestMemory`
//! attached, the IPC services fall back to inline payloads.

use std::collections::HashMap;
use std::sync::Mutex;

/// Access to the calling guest process's memory (for resolving IPC buffer
/// descriptors to real bytes).
pub trait GuestMemory: Send + Sync {
    /// Read `size` bytes at guest `address` (absent bytes read as 0).
    fn read(&self, address: u64, size: usize) -> Vec<u8>;
    /// Write `data` at guest `address`.
    fn write(&self, address: u64, data: &[u8]);
}

/// A sparse byte-addressable [`GuestMemory`] backing (for tests and simple
/// in-process buffers). Real hosts implement [`GuestMemory`] over the kernel
/// `MemoryManager` instead.
#[derive(Debug, Default)]
pub struct SparseGuestMemory {
    bytes: Mutex<HashMap<u64, u8>>,
}

impl SparseGuestMemory {
    /// Create empty guest memory.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl GuestMemory for SparseGuestMemory {
    fn read(&self, address: u64, size: usize) -> Vec<u8> {
        let bytes = self.bytes.lock().expect("guest memory");
        (0..size)
            .map(|i| {
                let addr = address.wrapping_add(i as u64);
                bytes.get(&addr).copied().unwrap_or(0)
            })
            .collect()
    }

    fn write(&self, address: u64, data: &[u8]) {
        let mut bytes = self.bytes.lock().expect("guest memory");
        for (i, &b) in data.iter().enumerate() {
            bytes.insert(address.wrapping_add(i as u64), b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GuestMemory, SparseGuestMemory};

    #[test]
    fn sparse_memory_round_trips() {
        let mem = SparseGuestMemory::new();
        mem.write(0x8000, &[1, 2, 3, 4]);
        assert_eq!(mem.read(0x8000, 4), vec![1, 2, 3, 4]);
        // Unwritten bytes read as zero.
        assert_eq!(mem.read(0x8002, 4), vec![3, 4, 0, 0]);
        assert_eq!(mem.read(0x9000, 2), vec![0, 0]);
    }
}
