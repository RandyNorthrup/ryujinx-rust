// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Address range types for memory management.
//!
//! Corresponds to C# `Ryujinx.Memory.Range` namespace.

mod host_memory_range;
mod memory_range;
mod multi_range;
mod multi_range_list;
mod non_overlapping_range_list;
mod range_list;

pub use host_memory_range::HostMemoryRange;
pub use memory_range::MemoryRange;
pub use multi_range::MultiRange;
pub use multi_range_list::{MultiRangeItem, MultiRangeList};
pub use non_overlapping_range_list::{NonOverlappingRange, NonOverlappingRangeList};
pub use range_list::{RangeItem, RangeList};

/// Base trait for all address ranges.
///
/// Corresponds to C# `IRange`.
pub trait AddressRange {
    /// Start address of the range.
    fn address(&self) -> u64;
    /// Size of the range in bytes.
    fn size(&self) -> u64;
    /// Exclusive end address of the range.
    fn end_address(&self) -> u64 {
        self.address() + self.size()
    }
    /// Check if this range overlaps with a given `[address, end_address)` interval.
    fn overlaps_with(&self, address: u64, end_address: u64) -> bool {
        self.address() < end_address && address < self.end_address()
    }
}
