// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Tracked virtual memory manager trait.
//!
//! Extends [`VirtualMemoryManager`](ryujinx_memory::VirtualMemoryManager) with
//! dirty-page tracking used by the GPU for efficient synchronization.
//!
//! Corresponds to C# `Ryujinx.Cpu.IVirtualMemoryManagerTracked`.

use ryujinx_memory::VirtualMemoryManager;
use ryujinx_memory::tracking::{
    MultiRegionHandle, RegionFlags, RegionHandle, SmartMultiRegionHandle,
};

/// Virtual memory manager with tracking support for GPU synchronization.
///
/// Extends [`VirtualMemoryManager`] with read-tracked reads, untracked writes,
/// and region handle creation for dirty-page tracking.
///
/// Corresponds to C# `IVirtualMemoryManagerTracked`.
pub trait VirtualMemoryManagerTracked: VirtualMemoryManager {
    /// Read a value from virtual memory with read tracking.
    ///
    /// This triggers read-tracking notifications, allowing the GPU to detect
    /// when memory regions have been read by the CPU.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the memory at `va` contains a validly
    /// initialized value of type `T`.
    unsafe fn read_tracked_val<T: Copy>(&self, va: u64) -> T;

    /// Write data to virtual memory without triggering write tracking.
    ///
    /// Used for GPU-initiated writes that should not trigger CPU tracking
    /// notifications. Note: this is also available via
    /// [`WritableBlock::write_untracked`](ryujinx_memory::WritableBlock::write_untracked)
    /// through the supertrait chain.
    fn write_untracked(&self, va: u64, data: &[u8]);

    /// Begin tracking a single region.
    ///
    /// Returns a [`RegionHandle`] that monitors dirty state of the virtual
    /// address range `[address, address + size)`.
    fn begin_tracking(&self, address: u64, size: u64, id: i32, flags: RegionFlags) -> RegionHandle;

    /// Begin granular tracking over a large region.
    ///
    /// Returns a [`MultiRegionHandle`] that splits the region into
    /// sub-regions of the given `granularity`. Existing `handles` may be
    /// reused to inherit dirty state.
    fn begin_granular_tracking(
        &self,
        address: u64,
        size: u64,
        handles: Option<Vec<RegionHandle>>,
        granularity: u64,
        id: i32,
        flags: RegionFlags,
    ) -> MultiRegionHandle;

    /// Begin smart granular tracking over a large region.
    ///
    /// Returns a [`SmartMultiRegionHandle`] that lazily creates tracking
    /// handles only for sub-regions that are actually accessed.
    fn begin_smart_granular_tracking(
        &self,
        address: u64,
        size: u64,
        granularity: u64,
        id: i32,
    ) -> SmartMultiRegionHandle;
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_memory::range::HostMemoryRange;
    use ryujinx_memory::{WritableBlock, enums};

    /// Mock implementation for testing trait compilation.
    struct MockTrackedVmm;

    impl WritableBlock for MockTrackedVmm {
        fn write(&self, _va: u64, _data: &[u8]) {}
        fn write_untracked(&self, _va: u64, _data: &[u8]) {}
    }

    impl VirtualMemoryManager for MockTrackedVmm {
        fn uses_private_allocations(&self) -> bool {
            false
        }
        fn map(&mut self, _va: u64, _pa: u64, _size: u64, _flags: enums::MemoryMapFlags) {}
        fn map_foreign(&mut self, _va: u64, _host_pointer: usize, _size: u64) {}
        fn unmap(&mut self, _va: u64, _size: u64) {}
        unsafe fn read_val<T: Copy>(&self, _va: u64) -> T {
            unsafe { std::mem::zeroed() }
        }
        fn read(&self, _va: u64, _data: &mut [u8]) {}
        unsafe fn write_val<T: Copy>(&self, _va: u64, _value: T) {}
        fn get_span(&self, _va: u64, size: usize, _tracked: bool) -> Vec<u8> {
            vec![0; size]
        }
        fn get_host_regions(&self, _va: u64, _size: u64) -> Vec<HostMemoryRange> {
            Vec::new()
        }
        fn get_physical_regions(
            &self,
            _va: u64,
            _size: u64,
        ) -> Vec<ryujinx_memory::range::MemoryRange> {
            Vec::new()
        }
        fn is_mapped(&self, _va: u64) -> bool {
            true
        }
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn write_with_redundancy_check(&self, _va: u64, _data: &[u8]) -> bool {
            true
        }
        fn signal_memory_tracking(
            &self,
            _va: u64,
            _size: u64,
            _write: bool,
            _precise: bool,
            _exempt_id: Option<i32>,
        ) {
        }
        fn get_writable_region(
            &self,
            _va: u64,
            _size: usize,
            _tracked: bool,
        ) -> ryujinx_memory::writable_region::WritableRegion {
            unimplemented!("mock")
        }
    }

    impl VirtualMemoryManagerTracked for MockTrackedVmm {
        unsafe fn read_tracked_val<T: Copy>(&self, _va: u64) -> T {
            unsafe { std::mem::zeroed() }
        }
        fn write_untracked(&self, _va: u64, _data: &[u8]) {}
        fn begin_tracking(
            &self,
            _address: u64,
            _size: u64,
            _id: i32,
            _flags: RegionFlags,
        ) -> RegionHandle {
            unimplemented!("mock")
        }
        fn begin_granular_tracking(
            &self,
            _address: u64,
            _size: u64,
            _handles: Option<Vec<RegionHandle>>,
            _granularity: u64,
            _id: i32,
            _flags: RegionFlags,
        ) -> MultiRegionHandle {
            unimplemented!("mock")
        }
        fn begin_smart_granular_tracking(
            &self,
            _address: u64,
            _size: u64,
            _granularity: u64,
            _id: i32,
        ) -> SmartMultiRegionHandle {
            unimplemented!("mock")
        }
    }

    #[test]
    fn trait_compiles_with_generic_param() {
        fn accepts_tracked<M: VirtualMemoryManagerTracked>(vmm: &M) {
            let _ = vmm.is_mapped(0);
        }
        let mock = MockTrackedVmm;
        accepts_tracked(&mock);
    }

    #[test]
    fn write_untracked_delegates() {
        let mock = MockTrackedVmm;
        // Both WritableBlock and VirtualMemoryManagerTracked have write_untracked.
        // Verify the tracked version compiles and can be called.
        VirtualMemoryManagerTracked::write_untracked(&mock, 0x1000, &[1, 2, 3]);
    }
}
