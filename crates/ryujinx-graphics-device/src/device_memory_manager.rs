// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Two-level page table translating GPU virtual addresses to CPU physical
//! addresses, with scatter-gather read/write through an underlying
//! `VirtualMemoryManager`.

use ryujinx_memory::{VirtualMemoryManager, WritableBlock};

/// Bits for the level-0 page table index.
const PT_LVL0_BITS: u32 = 10;
/// Bits for the level-1 page table index.
const PT_LVL1_BITS: u32 = 10;
/// Bits for the page offset.
pub const PT_PAGE_BITS: u32 = 12;
/// Page size in bytes (4 KiB).
pub const PAGE_SIZE: usize = 1 << PT_PAGE_BITS;
/// Page offset mask.
pub const PAGE_MASK: u64 = (PAGE_SIZE as u64) - 1;
/// Sentinel value for unmapped page table entries.
pub const PTE_UNMAPPED: u64 = u64::MAX;
/// Total address space bits (L0 + L1 + page offset = 32).
const ADDRESS_SPACE_BITS: u32 = PT_LVL0_BITS + PT_LVL1_BITS + PT_PAGE_BITS;

const PT_LVL0_SIZE: usize = 1 << PT_LVL0_BITS;
const PT_LVL1_SIZE: usize = 1 << PT_LVL1_BITS;
const PT_LVL0_MASK: u64 = (PT_LVL0_SIZE as u64) - 1;
const PT_LVL1_MASK: u64 = (PT_LVL1_SIZE as u64) - 1;

/// GPU virtual address to CPU physical address translator.
///
/// Uses a 2-level page table (10+10+12 = 32-bit address space with 4 KiB
/// pages). L1 tables are lazily allocated on first map. Read/write
/// operations translate through the page table then delegate to the
/// backing `VirtualMemoryManager`.
pub struct DeviceMemoryManager<M: VirtualMemoryManager> {
    page_table: Vec<Option<Box<[u64; PT_LVL1_SIZE]>>>,
    physical: M,
}

impl<M: VirtualMemoryManager> DeviceMemoryManager<M> {
    /// Create a new device memory manager backed by `physical_memory`.
    #[must_use]
    pub fn new(physical_memory: M) -> Self {
        Self {
            page_table: (0..PT_LVL0_SIZE).map(|_| None).collect(),
            physical: physical_memory,
        }
    }

    /// Reference to the backing physical memory manager.
    #[must_use]
    pub const fn physical(&self) -> &M {
        &self.physical
    }

    /// Read a value of type `T` from GPU virtual address `va`.
    ///
    /// # Safety
    ///
    /// `T` must be valid for any bit pattern (plain old data).
    #[must_use]
    pub unsafe fn read_val<T: Copy + Default>(&self, va: u64) -> T {
        let size = std::mem::size_of::<T>();
        if size == 0 {
            return T::default();
        }
        if self.is_contiguous(va, size) {
            let pa = self.translate(va);
            if pa == PTE_UNMAPPED {
                return T::default();
            }
            // SAFETY: caller guarantees T is valid for any bit pattern.
            return unsafe { self.physical.read_val(pa) };
        }
        // Scatter-gather slow path.
        let mut buf = vec![0u8; size];
        self.read_impl(va, &mut buf);
        let mut val = T::default();
        // SAFETY: T is Copy + plain old data.
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.as_ptr(),
                std::ptr::addr_of_mut!(val).cast::<u8>(),
                size,
            );
        }
        val
    }

    /// Read `size` bytes starting at GPU virtual address `va`.
    #[must_use]
    pub fn get_span(&self, va: u64, size: usize) -> Vec<u8> {
        if self.is_contiguous(va, size) {
            let pa = self.translate(va);
            if pa == PTE_UNMAPPED {
                return vec![0u8; size];
            }
            return self.physical.get_span(pa, size, false);
        }
        let mut buf = vec![0u8; size];
        self.read_impl(va, &mut buf);
        buf
    }

    /// Write a value of type `T` to GPU virtual address `va`.
    ///
    /// # Safety
    ///
    /// `T` must be plain old data.
    pub unsafe fn write_val<T: Copy>(&self, va: u64, value: T) {
        let size = std::mem::size_of::<T>();
        if size == 0 {
            return;
        }
        // SAFETY: value is Copy, pointer is valid for size bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts(std::ptr::addr_of!(value).cast::<u8>(), size) };
        self.write_bytes(va, bytes);
    }

    /// Write raw bytes to GPU virtual address `va`.
    pub fn write_bytes(&self, va: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let mut offset = 0usize;
        let mut current_va = va;
        while offset < data.len() {
            let pa = self.translate(current_va);
            if pa == PTE_UNMAPPED {
                // Skip unmapped pages.
                let page_remaining = PAGE_SIZE - (current_va as usize & (PAGE_SIZE - 1));
                let chunk = page_remaining.min(data.len() - offset);
                offset += chunk;
                current_va += chunk as u64;
                continue;
            }
            let page_remaining = PAGE_SIZE - (current_va as usize & (PAGE_SIZE - 1));
            let chunk = page_remaining.min(data.len() - offset);
            self.physical.write(pa, &data[offset..offset + chunk]);
            offset += chunk;
            current_va += chunk as u64;
        }
    }

    /// Map `size` bytes from physical address `pa` to GPU virtual address `va`.
    ///
    /// Both `pa` and `va` must be page-aligned. `size` must be a multiple
    /// of the page size.
    #[allow(clippy::similar_names)] // current_va / current_pa mirror the hardware VA/PA pair
    pub fn map(&mut self, pa: u64, va: u64, size: u64) {
        let mut current_va = va;
        let mut current_pa = pa;
        let end = va + size;
        while current_va < end {
            self.set_pte(current_va, Self::pack_pte(current_pa));
            current_va += PAGE_SIZE as u64;
            current_pa += PAGE_SIZE as u64;
        }
    }

    /// Unmap `size` bytes starting at GPU virtual address `va`.
    pub fn unmap(&mut self, va: u64, size: u64) {
        let mut current_va = va;
        let end = va + size;
        while current_va < end {
            self.set_pte(current_va, PTE_UNMAPPED);
            current_va += PAGE_SIZE as u64;
        }
    }

    /// Check if `va` is mapped.
    #[must_use]
    pub fn is_mapped(&self, va: u64) -> bool {
        self.translate(va) != PTE_UNMAPPED
    }

    /// Translate GPU virtual address to CPU physical address.
    ///
    /// Returns `PTE_UNMAPPED` if the address is not mapped.
    #[must_use]
    pub fn translate(&self, va: u64) -> u64 {
        let pte = self.get_pte(va);
        if pte == PTE_UNMAPPED {
            return PTE_UNMAPPED;
        }
        Self::unpack_pa_from_pte(pte) | (va & PAGE_MASK)
    }

    // -- private helpers --

    fn read_impl(&self, va: u64, data: &mut [u8]) {
        let mut offset = 0usize;
        let mut current_va = va;
        while offset < data.len() {
            let pa = self.translate(current_va);
            let page_remaining = PAGE_SIZE - (current_va as usize & (PAGE_SIZE - 1));
            let chunk = page_remaining.min(data.len() - offset);
            if pa == PTE_UNMAPPED {
                data[offset..offset + chunk].fill(0);
            } else {
                let span = self.physical.get_span(pa, chunk, false);
                data[offset..offset + chunk].copy_from_slice(&span);
            }
            offset += chunk;
            current_va += chunk as u64;
        }
    }

    #[inline]
    fn is_contiguous(&self, va: u64, size: usize) -> bool {
        if size == 0 {
            return true;
        }
        let end_va = va + size as u64 - 1;
        // If start and end are in the same page, it's contiguous.
        if (va >> PT_PAGE_BITS) == (end_va >> PT_PAGE_BITS) {
            return true;
        }
        // Check all pages are contiguous in physical space.
        let mut current_va = va;
        let mut expected_pa = self.translate(va);
        if expected_pa == PTE_UNMAPPED {
            return false;
        }
        expected_pa &= !PAGE_MASK; // Page-align.
        loop {
            current_va = (current_va + PAGE_SIZE as u64) & !PAGE_MASK;
            if current_va > end_va {
                return true;
            }
            expected_pa += PAGE_SIZE as u64;
            let pa = self.translate(current_va) & !PAGE_MASK;
            if pa != expected_pa {
                return false;
            }
        }
    }

    const fn validate_address(va: u64) -> bool {
        va < (1u64 << ADDRESS_SPACE_BITS)
    }

    fn get_pte(&self, va: u64) -> u64 {
        if !Self::validate_address(va) {
            return PTE_UNMAPPED;
        }
        let l0_idx = ((va >> (PT_LVL1_BITS + PT_PAGE_BITS)) & PT_LVL0_MASK) as usize;
        let l1_idx = ((va >> PT_PAGE_BITS) & PT_LVL1_MASK) as usize;
        self.page_table[l0_idx]
            .as_ref()
            .map_or(PTE_UNMAPPED, |l1| l1[l1_idx])
    }

    fn set_pte(&mut self, va: u64, pte: u64) {
        if !Self::validate_address(va) {
            return;
        }
        let l0_idx = ((va >> (PT_LVL1_BITS + PT_PAGE_BITS)) & PT_LVL0_MASK) as usize;
        let l1_idx = ((va >> PT_PAGE_BITS) & PT_LVL1_MASK) as usize;
        let l1 =
            self.page_table[l0_idx].get_or_insert_with(|| Box::new([PTE_UNMAPPED; PT_LVL1_SIZE]));
        l1[l1_idx] = pte;
    }

    #[inline]
    const fn pack_pte(pa: u64) -> u64 {
        pa
    }

    #[inline]
    const fn unpack_pa_from_pte(pte: u64) -> u64 {
        pte & !PAGE_MASK
    }
}

impl<M: VirtualMemoryManager> WritableBlock for DeviceMemoryManager<M> {
    fn write(&self, va: u64, data: &[u8]) {
        self.write_bytes(va, data);
    }

    fn write_untracked(&self, _va: u64, _data: &[u8]) {
        // Not supported for device memory.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, RwLock};

    // Minimal mock implementing VirtualMemoryManager.
    struct MockPhysical {
        mem: Arc<RwLock<Vec<u8>>>,
    }

    impl MockPhysical {
        fn new(size: usize) -> Self {
            Self {
                mem: Arc::new(RwLock::new(vec![0u8; size])),
            }
        }
    }

    impl WritableBlock for MockPhysical {
        fn write(&self, va: u64, data: &[u8]) {
            let mut mem = self.mem.write().unwrap();
            let start = va as usize;
            let end = start + data.len();
            if end <= mem.len() {
                mem[start..end].copy_from_slice(data);
            }
        }
        fn write_untracked(&self, va: u64, data: &[u8]) {
            self.write(va, data);
        }
    }

    impl VirtualMemoryManager for MockPhysical {
        fn uses_private_allocations(&self) -> bool {
            false
        }
        fn map(
            &mut self,
            _va: u64,
            _pa: u64,
            _size: u64,
            _flags: ryujinx_memory::enums::MemoryMapFlags,
        ) {
        }
        fn map_foreign(&mut self, _va: u64, _host_pointer: usize, _size: u64) {}
        fn unmap(&mut self, _va: u64, _size: u64) {}
        unsafe fn read_val<T: Copy>(&self, va: u64) -> T {
            let mem = self.mem.read().unwrap();
            let start = va as usize;
            // SAFETY: T is Copy, zeroed is valid for test mocks.
            let mut val = unsafe { std::mem::zeroed::<T>() };
            let size = std::mem::size_of::<T>();
            if start + size <= mem.len() {
                // SAFETY: size is checked, pointers are valid.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        mem[start..].as_ptr(),
                        std::ptr::addr_of_mut!(val).cast::<u8>(),
                        size,
                    );
                }
            }
            val
        }
        fn read(&self, va: u64, data: &mut [u8]) {
            let mem = self.mem.read().unwrap();
            let start = va as usize;
            let end = start + data.len();
            if end <= mem.len() {
                data.copy_from_slice(&mem[start..end]);
            }
        }
        unsafe fn write_val<T: Copy>(&self, va: u64, value: T) {
            let size = std::mem::size_of::<T>();
            // SAFETY: value is Copy, pointer is valid for size bytes.
            let bytes =
                unsafe { std::slice::from_raw_parts(std::ptr::addr_of!(value).cast::<u8>(), size) };
            WritableBlock::write(self, va, bytes);
        }
        fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let mem = self.mem.read().unwrap();
            let start = va as usize;
            if start + size <= mem.len() {
                mem[start..start + size].to_vec()
            } else {
                vec![0u8; size]
            }
        }
        fn get_host_regions(
            &self,
            _va: u64,
            _size: u64,
        ) -> Vec<ryujinx_memory::range::HostMemoryRange> {
            vec![]
        }
        fn get_physical_regions(
            &self,
            _va: u64,
            _size: u64,
        ) -> Vec<ryujinx_memory::range::MemoryRange> {
            vec![]
        }
        fn is_mapped(&self, va: u64) -> bool {
            (va as usize) < self.mem.read().unwrap().len()
        }
        fn is_range_mapped(&self, va: u64, size: u64) -> bool {
            ((va + size) as usize) <= self.mem.read().unwrap().len()
        }
        fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
            let mut mem = self.mem.write().unwrap();
            let s = va as usize;
            if s + data.len() <= mem.len() && mem[s..s + data.len()] == *data {
                return false;
            }
            if s + data.len() <= mem.len() {
                mem[s..s + data.len()].copy_from_slice(data);
            }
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

    #[test]
    fn map_translate_unmap() {
        let phys = MockPhysical::new(0x10000);
        let mut dmm = DeviceMemoryManager::new(phys);

        // Initially unmapped.
        assert_eq!(dmm.translate(0x1000), PTE_UNMAPPED);
        assert!(!dmm.is_mapped(0x1000));

        // Map GPU VA 0x1000 -> PA 0x2000, 1 page.
        dmm.map(0x2000, 0x1000, PAGE_SIZE as u64);
        assert!(dmm.is_mapped(0x1000));
        assert_eq!(dmm.translate(0x1000), 0x2000);
        assert_eq!(dmm.translate(0x1100), 0x2100); // Within same page.

        // Unmap.
        dmm.unmap(0x1000, PAGE_SIZE as u64);
        assert!(!dmm.is_mapped(0x1000));
        assert_eq!(dmm.translate(0x1000), PTE_UNMAPPED);
    }

    #[test]
    fn write_read_through_page_table() {
        let phys = MockPhysical::new(0x10000);
        let mut dmm = DeviceMemoryManager::new(phys);

        // Map GPU VA 0x0 -> PA 0x4000, 2 pages.
        dmm.map(0x4000, 0x0, 2 * PAGE_SIZE as u64);

        // Write data.
        dmm.write_bytes(0x0, &[1, 2, 3, 4]);
        let span = dmm.get_span(0x0, 4);
        assert_eq!(span, vec![1, 2, 3, 4]);
    }

    #[test]
    fn read_val_basic() {
        let phys = MockPhysical::new(0x10000);
        let mut dmm = DeviceMemoryManager::new(phys);
        dmm.map(0x0, 0x0, PAGE_SIZE as u64);

        unsafe {
            dmm.write_val::<u32>(0x0, 0xDEAD_BEEF);
            let val: u32 = dmm.read_val(0x0);
            assert_eq!(val, 0xDEAD_BEEF);
        }
    }

    #[test]
    fn out_of_address_space_returns_unmapped() {
        let phys = MockPhysical::new(0x1000);
        let dmm = DeviceMemoryManager::new(phys);
        // VA beyond 32-bit address space.
        assert_eq!(dmm.translate(1u64 << 33), PTE_UNMAPPED);
    }

    #[test]
    fn multi_page_map() {
        let phys = MockPhysical::new(0x10000);
        let mut dmm = DeviceMemoryManager::new(phys);

        // Map 4 pages.
        dmm.map(0x1000, 0x0, 4 * PAGE_SIZE as u64);
        for i in 0..4u64 {
            let va = i * PAGE_SIZE as u64;
            let expected_pa = 0x1000 + i * PAGE_SIZE as u64;
            assert_eq!(dmm.translate(va), expected_pa);
        }
    }

    #[test]
    fn writable_block_trait() {
        let phys = MockPhysical::new(0x10000);
        let mut dmm = DeviceMemoryManager::new(phys);
        dmm.map(0x0, 0x0, PAGE_SIZE as u64);

        // Use trait method.
        WritableBlock::write(&dmm, 0x0, &[0xAA, 0xBB]);
        let span = dmm.get_span(0x0, 2);
        assert_eq!(span, vec![0xAA, 0xBB]);
    }
}
