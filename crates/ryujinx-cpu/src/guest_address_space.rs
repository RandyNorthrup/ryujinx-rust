// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A guest address space whose mapping is governed by a kernel [`KPageTable`].
//!
//! [`FlatAddressSpace`](crate::FlatAddressSpace) treats every address in its
//! range as accessible. `GuestAddressSpace` goes a step further (M6.3b): it
//! pairs the host backing buffer with a real [`KPageTable`], so a guest address
//! is "mapped" only once the page table maps it -- the same `KPageTable` the
//! Phase-5 kernel manipulates via `svcSetHeapSize` / `svcMapMemory`. The host
//! buffer provides the storage; the page table provides the policy.
//!
//! The JIT still accesses memory as `memory_base + va` (see
//! [`native_memory_base`](GuestAddressSpace::native_memory_base)); enforcing the
//! page table's permissions on JIT accesses is the guest-fault path (M6.2). The
//! [`MemoryManager`] view exposed here reports `is_mapped` from the page table.

use armeilleure::memory::{MemoryManager, MemoryManagerType};
use armeilleure::state::V128;
use ryujinx_kernel::memory::{
    AddressSpaceConfig, AddressSpaceType, KMemoryPermission, KPageList, KPageTable, MemoryState,
    NullBackend, PAGE_SIZE, create_user_address_space,
};

/// A guest address space: a host backing buffer plus the [`KPageTable`] that
/// governs which pages are mapped.
pub struct GuestAddressSpace {
    bytes: Vec<u8>,
    base: u64,
    page_table: KPageTable,
}

impl GuestAddressSpace {
    /// Create an address space whose backing buffer is `pages` pages long,
    /// based at the layout's heap-region start (where heap allocations live).
    ///
    /// # Panics
    ///
    /// Panics if the default address-space layout cannot be built (it always
    /// can) or if `pages` is zero.
    #[must_use]
    pub fn new(pages: usize) -> Self {
        assert!(pages > 0, "address space must have at least one page");
        let layout = create_user_address_space(&AddressSpaceConfig {
            as_type: AddressSpaceType::Addr64Bit,
            addr_space_start: 0,
            addr_space_end: 0x80_0000_0000,
            code_address: 0x800_0000,
            code_size: 0x10_0000,
            memory_12gib: false,
            reserved_address_space_size: u64::MAX,
            enable_alias_region_extra_size: false,
            aslr_offsets: [0; 4],
        })
        .expect("default address-space layout is always valid");
        let base = layout.heap_region_start;
        Self {
            bytes: vec![0; pages * PAGE_SIZE as usize],
            base,
            page_table: KPageTable::new(layout, Box::new(NullBackend)),
        }
    }

    /// Lowest guest virtual address backed by this space (the heap base).
    #[must_use]
    pub const fn guest_base(&self) -> u64 {
        self.base
    }

    /// The value to install as the JIT's `NativeContext` memory base so a guest
    /// VA `va` is accessed at `&bytes[va - base]` (`host_ptr - base`).
    #[must_use]
    pub fn native_memory_base(&self) -> u64 {
        (self.bytes.as_ptr() as u64).wrapping_sub(self.base)
    }

    /// The governing page table (e.g. for `svc` handlers to map/unmap).
    #[must_use]
    pub const fn page_table(&self) -> &KPageTable {
        &self.page_table
    }

    /// Mutable access to the governing page table.
    pub const fn page_table_mut(&mut self) -> &mut KPageTable {
        &mut self.page_table
    }

    /// Map `pages` heap pages at guest address `va` with `permission`.
    ///
    /// Mirrors what the kernel does for `svcSetHeapSize`: it records the mapping
    /// in the page table (the host storage already exists in the buffer).
    ///
    /// # Errors
    ///
    /// Returns the kernel error code if the range is invalid or already mapped.
    pub fn map_heap(
        &mut self,
        va: u64,
        pages: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let mut list = KPageList::new();
        // Physical backing is the host buffer itself; the null backend ignores
        // the physical address, and the block manager only needs the count.
        list.add_range(va, pages);
        self.page_table
            .map_pages(va, &list, MemoryState::HEAP, permission)
    }

    /// `true` if `va` lies within the backing buffer.
    fn in_range(&self, va: u64) -> bool {
        va >= self.base && (va - self.base) < self.bytes.len() as u64
    }

    /// Byte offset of `va` into the backing buffer (callers ensure it is mapped).
    fn offset(&self, va: u64) -> usize {
        usize::try_from(va - self.base).expect("offset fits in usize")
    }
}

impl MemoryManager for GuestAddressSpace {
    fn address_space_bits(&self) -> i32 {
        let top = self.base + self.bytes.len() as u64;
        i32::try_from(64 - top.leading_zeros()).unwrap_or(64)
    }

    fn page_table_pointer(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    fn manager_type(&self) -> MemoryManagerType {
        MemoryManagerType::SoftwarePageTable
    }

    fn read_u8(&self, va: u64) -> u8 {
        self.bytes[self.offset(va)]
    }

    fn read_u16(&self, va: u64) -> u16 {
        let o = self.offset(va);
        u16::from_le_bytes([self.bytes[o], self.bytes[o + 1]])
    }

    fn read_u32(&self, va: u64) -> u32 {
        let o = self.offset(va);
        u32::from_le_bytes(core::array::from_fn(|i| self.bytes[o + i]))
    }

    fn read_u64(&self, va: u64) -> u64 {
        let o = self.offset(va);
        u64::from_le_bytes(core::array::from_fn(|i| self.bytes[o + i]))
    }

    fn read_v128(&self, va: u64) -> V128 {
        V128::from_u64(self.read_u64(va), self.read_u64(va + 8))
    }

    fn write_u8(&mut self, va: u64, value: u8) {
        let o = self.offset(va);
        self.bytes[o] = value;
    }

    fn write_u16(&mut self, va: u64, value: u16) {
        let o = self.offset(va);
        self.bytes[o..o + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn write_u32(&mut self, va: u64, value: u32) {
        let o = self.offset(va);
        self.bytes[o..o + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn write_u64(&mut self, va: u64, value: u64) {
        let o = self.offset(va);
        self.bytes[o..o + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn write_v128(&mut self, va: u64, value: V128) {
        self.write_u64(va, value.get_u64_e0());
        self.write_u64(va + 8, value.get_u64_e1());
    }

    /// Reports the page table's view: an address is mapped only if it is within
    /// the backing buffer *and* the [`KPageTable`] has it mapped.
    fn is_mapped(&self, va: u64) -> bool {
        self.in_range(va) && !self.page_table.is_unmapped(va, PAGE_SIZE)
    }

    fn signal_memory_tracking(&self, _va: u64, _size: u64, _write: bool) {}
}

#[cfg(test)]
mod tests {
    use super::GuestAddressSpace;
    use armeilleure::memory::MemoryManager;
    use ryujinx_kernel::memory::{KMemoryPermission, PAGE_SIZE};

    #[test]
    fn page_table_governs_is_mapped() {
        let mut space = GuestAddressSpace::new(8);
        let base = space.guest_base();

        // Nothing is mapped until the page table maps it.
        assert!(!space.is_mapped(base), "unmapped before map_heap");

        space
            .map_heap(base, 2, KMemoryPermission::READ_AND_WRITE)
            .expect("map two heap pages");

        assert!(space.is_mapped(base), "mapped after map_heap");
        assert!(space.is_mapped(base + PAGE_SIZE), "second page mapped");
        assert!(
            !space.is_mapped(base + 2 * PAGE_SIZE),
            "page past the mapping stays unmapped"
        );
    }

    #[test]
    fn storage_round_trips_in_mapped_region() {
        let mut space = GuestAddressSpace::new(4);
        let base = space.guest_base();
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map one page");

        space.write_u64(base + 0x20, 0x0BAD_F00D_DEAD_BEEF);
        assert_eq!(space.read_u64(base + 0x20), 0x0BAD_F00D_DEAD_BEEF);
    }

    #[test]
    fn native_memory_base_translates_to_buffer_start() {
        let space = GuestAddressSpace::new(2);
        // memory_base + guest_base == host buffer start.
        let host_start = space.native_memory_base().wrapping_add(space.guest_base());
        assert_eq!(host_start, space.page_table_pointer() as u64);
    }
}
