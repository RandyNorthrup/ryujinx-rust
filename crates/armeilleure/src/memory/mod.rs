// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory manager abstraction layer.
//!
//! Mirrors the C# `ARMeilleure.Memory` namespace. These traits define the
//! interface that JIT-generated code uses to access guest memory.

mod memory_manager_type;

pub use memory_manager_type::MemoryManagerType;

use crate::state::V128;

/// Trait for accessing guest virtual memory from JIT code.
///
/// Mirrors the C# `IMemoryManager` interface. Implementations handle
/// address translation, memory tracking, and page table management.
pub trait MemoryManager {
    /// Number of bits in the virtual address space.
    fn address_space_bits(&self) -> i32;

    /// Raw pointer to the page table (used by JIT for fast lookups).
    fn page_table_pointer(&self) -> *const u8;

    /// The type of memory management strategy in use.
    fn manager_type(&self) -> MemoryManagerType;

    /// Read a byte from guest memory.
    fn read_u8(&self, va: u64) -> u8;

    /// Read a 16-bit value from guest memory.
    fn read_u16(&self, va: u64) -> u16;

    /// Read a 32-bit value from guest memory.
    fn read_u32(&self, va: u64) -> u32;

    /// Read a 64-bit value from guest memory.
    fn read_u64(&self, va: u64) -> u64;

    /// Read a 128-bit vector from guest memory.
    fn read_v128(&self, va: u64) -> V128;

    /// Write a byte to guest memory.
    fn write_u8(&mut self, va: u64, value: u8);

    /// Write a 16-bit value to guest memory.
    fn write_u16(&mut self, va: u64, value: u16);

    /// Write a 32-bit value to guest memory.
    fn write_u32(&mut self, va: u64, value: u32);

    /// Write a 64-bit value to guest memory.
    fn write_u64(&mut self, va: u64, value: u64);

    /// Write a 128-bit vector to guest memory.
    fn write_v128(&mut self, va: u64, value: V128);

    /// Bulk-read `dst.len()` bytes from guest virtual address `va`.
    fn read_bytes(&self, va: u64, dst: &mut [u8]) {
        for (i, byte) in dst.iter_mut().enumerate() {
            *byte = self.read_u8(va.wrapping_add(i as u64));
        }
    }

    /// Bulk-write `src` bytes to guest virtual address `va`.
    fn write_bytes(&mut self, va: u64, src: &[u8]) {
        for (i, &byte) in src.iter().enumerate() {
            self.write_u8(va.wrapping_add(i as u64), byte);
        }
    }

    /// Check if a virtual address is mapped.
    fn is_mapped(&self, va: u64) -> bool;

    /// Signal memory tracking for a region (called before access).
    fn signal_memory_tracking(&self, va: u64, size: u64, write: bool);

    /// Atomically reads a 4-byte-aligned 32-bit little-endian guest word with
    /// `Acquire` ordering. Returns `None` if unmapped or misaligned.
    fn atomic_load_u32(&self, va: u64) -> Option<u32> {
        if (va & 3) != 0 || !self.is_mapped(va) {
            return None;
        }
        Some(self.read_u32(va))
    }

    /// Atomically stores a 4-byte-aligned 32-bit little-endian guest word with
    /// `Release` ordering. Returns `false` if unmapped or misaligned.
    fn atomic_store_u32(&mut self, va: u64, value: u32) -> bool {
        if (va & 3) != 0 || !self.is_mapped(va) {
            return false;
        }
        self.write_u32(va, value);
        true
    }

    /// Atomically compares and exchanges a 4-byte-aligned 32-bit little-endian
    /// guest word (`AcqRel` / `Acquire`). Returns `None` if unmapped or
    /// misaligned, `Some(Ok(prev))` on swap, or `Some(Err(observed))` on
    /// mismatch.
    fn atomic_compare_exchange_u32(
        &mut self,
        va: u64,
        current: u32,
        new: u32,
    ) -> Option<Result<u32, u32>> {
        if (va & 3) != 0 || !self.is_mapped(va) {
            return None;
        }
        let observed = self.read_u32(va);
        if observed == current {
            self.write_u32(va, new);
            Some(Ok(observed))
        } else {
            Some(Err(observed))
        }
    }
}

/// JIT memory block -- a region of memory with RW/RX/RWX mapping support.
///
/// Mirrors the C# `IJitMemoryBlock` interface.
pub trait JitMemoryBlock {
    /// Raw pointer to the memory block.
    fn pointer(&self) -> *mut u8;

    /// Commit memory at the given offset.
    fn commit(&self, offset: u64, size: u64);

    /// Map a region as read-write.
    fn map_as_rw(&self, offset: u64, size: u64);

    /// Map a region as read-execute.
    fn map_as_rx(&self, offset: u64, size: u64);

    /// Map a region as read-write-execute.
    fn map_as_rwx(&self, offset: u64, size: u64);
}

/// JIT memory allocator -- allocates and reserves JIT memory blocks.
///
/// Mirrors the C# `IJitMemoryAllocator` interface.
pub trait JitMemoryAllocator {
    /// The type of memory block returned by this allocator.
    type Block: JitMemoryBlock;

    /// Allocate a committed memory block of the given size.
    fn allocate(&self, size: u64) -> Self::Block;

    /// Reserve (but don't commit) a memory block of the given size.
    fn reserve(&self, size: u64) -> Self::Block;
}

/// Error type for invalid memory accesses.
#[derive(Debug, Clone)]
pub struct InvalidAccessError {
    /// The virtual address that caused the error.
    pub address: u64,
}

impl InvalidAccessError {
    /// Create a new error for the given address.
    #[must_use]
    pub const fn new(address: u64) -> Self {
        Self { address }
    }
}

impl std::fmt::Display for InvalidAccessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Invalid memory access at virtual address 0x{:016X}.",
            self.address
        )
    }
}

impl std::error::Error for InvalidAccessError {}
