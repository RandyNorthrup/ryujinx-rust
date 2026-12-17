// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory management, page tables, tracking, and platform-specific allocation.
//!
//! This crate corresponds to C# `Ryujinx.Memory`. It provides:
//! - Virtual memory management abstractions (`VirtualMemoryManager` trait)
//! - Physical memory blocks with platform-specific backing (`MemoryBlock`)
//! - Multi-level page tables for address translation (`PageTable`)
//! - Dirty-page tracking for GPU synchronization (`tracking` module)
//! - Address range management (`range` module)
//! - Platform-specific memory allocation (Unix mmap, Windows `VirtualAlloc`)

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// Note: unsafe_code is allowed in this crate for FFI / low-level ops.
// Individual modules should use #![deny(unsafe_code)] where possible.

pub mod address_space_manager;
pub mod constants;
pub mod enums;
pub mod errors;
pub mod memory_block;
pub mod native_memory_manager;
pub mod page_table;
mod platform;
pub mod range;
pub mod sparse_memory_block;
pub mod tracking;
pub mod writable_region;

/// Callback invoked when an invalid memory access is detected.
/// Returns `true` if the access was handled and execution should continue.
pub type InvalidAccessHandler = Box<dyn Fn(u64) -> bool + Send + Sync>;

/// Interface for reference-counted resources.
pub trait RefCounted: Send + Sync {
    /// Increment the reference count.
    fn increment_reference_count(&self);
    /// Decrement the reference count. The resource may be freed if it reaches zero.
    fn decrement_reference_count(&self);
}

/// Interface for blocks that support write operations with optional tracking.
pub trait WritableBlock: Send + Sync {
    /// Write data at the given virtual address.
    fn write(&self, va: u64, data: &[u8]);
    /// Write data without triggering memory tracking.
    fn write_untracked(&self, va: u64, data: &[u8]);
}

/// Main trait for virtual memory management and address translation.
///
/// Corresponds to C# `IVirtualMemoryManager`.
#[allow(clippy::module_name_repetitions)]
pub trait VirtualMemoryManager: WritableBlock {
    /// Whether this manager uses private allocations (copy-on-write).
    fn uses_private_allocations(&self) -> bool;

    /// Map a virtual address range to a physical address range.
    fn map(&mut self, va: u64, pa: u64, size: u64, flags: enums::MemoryMapFlags);

    /// Map a foreign host pointer into the virtual address space.
    fn map_foreign(&mut self, va: u64, host_pointer: usize, size: u64);

    /// Unmap a virtual address range.
    fn unmap(&mut self, va: u64, size: u64);

    /// Read a value of type T from the given virtual address.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the memory at `va` contains a validly
    /// initialized value of type `T`.
    unsafe fn read_val<T: Copy>(&self, va: u64) -> T;

    /// Read bytes from virtual memory into the provided buffer.
    fn read(&self, va: u64, data: &mut [u8]);

    /// Write a value of type T to the given virtual address.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the memory at `va` is mapped and
    /// large enough to hold a value of type `T`.
    unsafe fn write_val<T: Copy>(&self, va: u64, value: T);

    /// Get a read-only span of bytes from the given virtual address.
    ///
    /// If `tracked` is true, read tracking is triggered on the region.
    fn get_span(&self, va: u64, size: usize, tracked: bool) -> Vec<u8>;

    /// Get host memory regions backing the given virtual address range.
    fn get_host_regions(&self, va: u64, size: u64) -> Vec<range::HostMemoryRange>;

    /// Get physical memory regions backing the given virtual address range.
    fn get_physical_regions(&self, va: u64, size: u64) -> Vec<range::MemoryRange>;

    /// Check if a virtual address is mapped.
    fn is_mapped(&self, va: u64) -> bool;

    /// Check if a contiguous virtual memory range is mapped.
    fn is_range_mapped(&self, va: u64, size: u64) -> bool;

    /// Write data, returning `true` if the data actually changed.
    ///
    /// This triggers read tracking for redundancy checks.
    fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool;

    /// Signal that memory tracking detected an access on the given region.
    ///
    /// Should be called before a read/write to trigger tracking callbacks.
    fn signal_memory_tracking(
        &self,
        va: u64,
        size: u64,
        write: bool,
        precise: bool,
        exempt_id: Option<i32>,
    );

    /// Get a writable region from the given virtual address.
    ///
    /// If `tracked` is true, write tracking is triggered on the region.
    fn get_writable_region(
        &self,
        va: u64,
        size: usize,
        tracked: bool,
    ) -> writable_region::WritableRegion;
}

/// Re-export commonly used types.
pub use constants::*;
pub use enums::*;
pub use errors::*;
