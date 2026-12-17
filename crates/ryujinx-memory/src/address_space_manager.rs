// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Address space manager with page-table-based virtual memory.
//!
//! Corresponds to C# `Ryujinx.Memory.AddressSpaceManager`.

use crate::constants::PAGE_SIZE;
use crate::enums::MemoryMapFlags;
use crate::errors::{MemoryError, MemoryResult};
use crate::memory_block::MemoryBlock;
use crate::page_table::PageTable;
use crate::range::{HostMemoryRange, MemoryRange};

/// Concrete virtual memory manager that maps virtual addresses to
/// physical addresses in a backing `MemoryBlock` via a page table.
///
/// Corresponds to C# `AddressSpaceManager`.
pub struct AddressSpaceManager {
    backing: MemoryBlock,
    page_table: PageTable<u64>,
    address_space_size: u64,
    address_space_bits: u32,
}

impl AddressSpaceManager {
    /// Create a new address space manager.
    ///
    /// # Errors
    ///
    /// Returns an error if the backing memory cannot be allocated.
    pub fn new(backing: MemoryBlock, address_space_bits: u32) -> MemoryResult<Self> {
        let address_space_size =
            1_u64
                .checked_shl(address_space_bits)
                .ok_or(MemoryError::OutOfRange {
                    address: 0,
                    size: 0,
                    limit: u64::MAX,
                })?;

        let page_table = PageTable::new(address_space_bits);

        Ok(Self {
            backing,
            page_table,
            address_space_size,
            address_space_bits,
        })
    }

    /// Number of address bits in this address space.
    #[must_use]
    pub const fn address_space_bits(&self) -> u32 {
        self.address_space_bits
    }

    /// Size of the address space in bytes.
    #[must_use]
    pub const fn address_space_size(&self) -> u64 {
        self.address_space_size
    }

    /// Map a virtual address range to a physical offset in the backing memory.
    ///
    /// # Errors
    ///
    /// Returns an error if the address range is invalid.
    pub fn map(&mut self, va: u64, pa: u64, size: u64, _flags: MemoryMapFlags) -> MemoryResult<()> {
        self.assert_valid_address_and_size(va, size)?;

        let mut offset = 0_u64;
        while offset < size {
            self.page_table.map(va + offset, pa + offset);
            offset += PAGE_SIZE as u64;
        }
        Ok(())
    }

    /// Unmap a virtual address range.
    ///
    /// # Errors
    ///
    /// Returns an error if the address range is invalid.
    pub fn unmap(&mut self, va: u64, size: u64) -> MemoryResult<()> {
        self.assert_valid_address_and_size(va, size)?;

        let mut offset = 0_u64;
        while offset < size {
            self.page_table.unmap(va + offset);
            offset += PAGE_SIZE as u64;
        }
        Ok(())
    }

    /// Check if a virtual address is mapped.
    #[must_use]
    pub fn is_mapped(&self, va: u64) -> bool {
        let pa = self.page_table.read(va);
        pa != 0
    }

    /// Check if an entire range is mapped.
    #[must_use]
    pub fn is_range_mapped(&self, va: u64, size: u64) -> bool {
        let mut offset = 0_u64;
        while offset < size {
            if !self.is_mapped(va + offset) {
                return false;
            }
            offset += PAGE_SIZE as u64;
        }
        true
    }

    /// Read bytes from the virtual address space.
    ///
    /// # Errors
    ///
    /// Returns an error if the address is not mapped or out of range.
    pub fn read(&self, va: u64, data: &mut [u8]) -> MemoryResult<()> {
        self.assert_valid_address_and_size(va, data.len() as u64)?;

        let mut offset = 0_usize;
        let total = data.len();

        while offset < total {
            #[allow(clippy::cast_possible_truncation)]
            let page_offset = ((va + offset as u64) & (PAGE_SIZE as u64 - 1)) as usize;
            let chunk = (PAGE_SIZE - page_offset).min(total - offset);
            let pa = self.translate(va + offset as u64)?;

            #[allow(clippy::cast_possible_truncation)]
            self.backing
                .read(pa as usize, &mut data[offset..offset + chunk]);
            offset += chunk;
        }
        Ok(())
    }

    /// Write bytes to the virtual address space.
    ///
    /// # Errors
    ///
    /// Returns an error if the address is not mapped or out of range.
    pub fn write(&self, va: u64, data: &[u8]) -> MemoryResult<()> {
        self.assert_valid_address_and_size(va, data.len() as u64)?;

        let mut offset = 0_usize;
        let total = data.len();

        while offset < total {
            #[allow(clippy::cast_possible_truncation)]
            let page_offset = ((va + offset as u64) & (PAGE_SIZE as u64 - 1)) as usize;
            let chunk = (PAGE_SIZE - page_offset).min(total - offset);
            let pa = self.translate(va + offset as u64)?;

            #[allow(clippy::cast_possible_truncation)]
            self.backing
                .write(pa as usize, &data[offset..offset + chunk]);
            offset += chunk;
        }
        Ok(())
    }

    /// Get physical regions backing a virtual address range.
    ///
    /// # Errors
    ///
    /// Returns an error if the address range is invalid.
    ///
    /// # Panics
    ///
    /// Panics if internal state is inconsistent (should not happen).
    pub fn get_physical_regions(&self, va: u64, size: u64) -> MemoryResult<Vec<MemoryRange>> {
        self.assert_valid_address_and_size(va, size)?;

        let mut regions = Vec::new();
        let mut current_pa: Option<u64> = None;
        let mut current_size = 0_u64;
        let mut offset = 0_u64;

        while offset < size {
            let pa = self.page_table.read(va + offset);
            if pa == 0 {
                // Unmapped page -- flush any accumulated range
                if current_pa.is_some() {
                    regions.push(MemoryRange::new(current_pa.unwrap(), current_size));
                    current_pa = None;
                    current_size = 0;
                }
                regions.push(MemoryRange::unmapped(PAGE_SIZE as u64));
            } else if current_pa.is_some_and(|cp| cp + current_size == pa) {
                current_size += PAGE_SIZE as u64;
            } else {
                if let Some(cp) = current_pa {
                    regions.push(MemoryRange::new(cp, current_size));
                }
                current_pa = Some(pa);
                current_size = PAGE_SIZE as u64;
            }
            offset += PAGE_SIZE as u64;
        }

        if let Some(cp) = current_pa {
            regions.push(MemoryRange::new(cp, current_size));
        }

        Ok(regions)
    }

    /// Get host memory regions (pointer-based) for a virtual address range.
    ///
    /// # Errors
    ///
    /// Returns an error if the address range is invalid.
    pub fn get_host_regions(&self, va: u64, size: u64) -> MemoryResult<Vec<HostMemoryRange>> {
        let physical = self.get_physical_regions(va, size)?;
        let base = self.backing.pointer() as usize;

        Ok(physical
            .iter()
            .filter(|r| !r.is_unmapped())
            .map(|r| {
                use crate::range::AddressRange;
                #[allow(clippy::cast_possible_truncation)]
                let addr = base + r.address() as usize;
                HostMemoryRange::new(addr, r.size())
            })
            .collect())
    }

    /// Translate a virtual address to a physical address.
    fn translate(&self, va: u64) -> MemoryResult<u64> {
        let page_va = va & !(PAGE_SIZE as u64 - 1);
        let pa = self.page_table.read(page_va);
        if pa == 0 {
            return Err(MemoryError::InvalidRegion {
                address: va,
                size: 1,
            });
        }
        Ok(pa + (va - page_va))
    }

    /// Validate address and size are within the address space.
    fn assert_valid_address_and_size(&self, va: u64, size: u64) -> MemoryResult<()> {
        let end = va.checked_add(size).ok_or(MemoryError::OutOfRange {
            address: va,
            size,
            limit: self.address_space_size,
        })?;
        if end > self.address_space_size {
            return Err(MemoryError::OutOfRange {
                address: va,
                size,
                limit: self.address_space_size,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::MemoryAllocationFlags;

    fn make_manager(backing_size: usize, bits: u32) -> AddressSpaceManager {
        let backing = MemoryBlock::new(backing_size, MemoryAllocationFlags::NONE).unwrap();
        AddressSpaceManager::new(backing, bits).unwrap()
    }

    #[test]
    fn map_and_read_write() {
        let mut mgr = make_manager(0x10000, 36);
        // Map VA 0x1000 -> PA 0x1000 (offset in backing); PA=0 is the unmapped sentinel
        mgr.map(0x1000, 0x1000, 0x1000, MemoryMapFlags::NONE)
            .unwrap();

        mgr.write(0x1000, &[1, 2, 3, 4]).unwrap();
        let mut buf = [0u8; 4];
        mgr.read(0x1000, &mut buf).unwrap();
        assert_eq!(buf, [1, 2, 3, 4]);
    }

    #[test]
    fn unmapped_read_fails() {
        let mgr = make_manager(0x10000, 36);
        let mut buf = [0u8; 4];
        assert!(mgr.read(0x1000, &mut buf).is_err());
    }

    #[test]
    fn is_mapped() {
        let mut mgr = make_manager(0x10000, 36);
        assert!(!mgr.is_mapped(0x1000));
        mgr.map(0x1000, 0x1000, 0x1000, MemoryMapFlags::NONE)
            .unwrap();
        assert!(mgr.is_mapped(0x1000));
    }

    #[test]
    fn unmap() {
        let mut mgr = make_manager(0x10000, 36);
        mgr.map(0x1000, 0x1000, 0x1000, MemoryMapFlags::NONE)
            .unwrap();
        mgr.unmap(0x1000, 0x1000).unwrap();
        assert!(!mgr.is_mapped(0x1000));
    }

    #[test]
    fn physical_regions() {
        use crate::range::AddressRange;

        let mut mgr = make_manager(0x10000, 36);
        mgr.map(0x1000, 0x2000, 0x2000, MemoryMapFlags::NONE)
            .unwrap();
        let regions = mgr.get_physical_regions(0x1000, 0x2000).unwrap();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].address(), 0x2000);
        assert_eq!(regions[0].size(), 0x2000);
    }

    #[test]
    fn is_range_mapped() {
        let mut mgr = make_manager(0x10000, 36);
        mgr.map(0x1000, 0x1000, 0x3000, MemoryMapFlags::NONE)
            .unwrap();
        assert!(mgr.is_range_mapped(0x1000, 0x3000));
        assert!(!mgr.is_range_mapped(0x1000, 0x4000));
    }

    #[test]
    fn cross_page_read_write() {
        let mut mgr = make_manager(0x10000, 36);
        // Map two pages: VA 0x1000 -> PA 0x1000, VA 0x2000 -> PA 0x2000
        mgr.map(0x1000, 0x1000, 0x2000, MemoryMapFlags::NONE)
            .unwrap();

        let data = vec![0xAB_u8; 8];
        // Write across page boundary
        mgr.write(0x1FFC, &data).unwrap();
        let mut buf = [0u8; 8];
        mgr.read(0x1FFC, &mut buf).unwrap();
        assert_eq!(buf, [0xAB; 8]);
    }

    #[test]
    fn address_space_size_and_bits() {
        let mgr = make_manager(0x10000, 36);
        assert_eq!(mgr.address_space_bits(), 36);
        assert_eq!(mgr.address_space_size(), 1_u64 << 36);
    }

    #[test]
    fn write_to_unmapped_fails() {
        let mgr = make_manager(0x10000, 36);
        assert!(mgr.write(0x1000, &[1, 2, 3]).is_err());
    }

    #[test]
    fn out_of_range_map_fails() {
        let mut mgr = make_manager(0x10000, 36);
        let limit = 1_u64 << 36;
        assert!(
            mgr.map(limit, 0x1000, 0x1000, MemoryMapFlags::NONE)
                .is_err()
        );
    }

    #[test]
    fn get_host_regions() {
        let mut mgr = make_manager(0x10000, 36);
        mgr.map(0x1000, 0x1000, 0x1000, MemoryMapFlags::NONE)
            .unwrap();
        let host_regions = mgr.get_host_regions(0x1000, 0x1000).unwrap();
        assert_eq!(host_regions.len(), 1);
        assert_eq!(host_regions[0].size, 0x1000);
    }

    #[test]
    fn physical_regions_with_gap() {
        use crate::range::AddressRange;

        let mut mgr = make_manager(0x10000, 36);
        // Map page 0x1000 -> PA 0x1000, skip 0x2000, map 0x3000 -> PA 0x3000
        mgr.map(0x1000, 0x1000, 0x1000, MemoryMapFlags::NONE)
            .unwrap();
        mgr.map(0x3000, 0x3000, 0x1000, MemoryMapFlags::NONE)
            .unwrap();
        let regions = mgr.get_physical_regions(0x1000, 0x3000).unwrap();
        // Should have mapped, unmapped, mapped.
        assert!(regions.len() >= 2);
        assert!(!regions[0].is_unmapped());
        assert_eq!(regions[0].address(), 0x1000);
    }
}
