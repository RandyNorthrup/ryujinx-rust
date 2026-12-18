// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shared, transfer, and code memory objects (M5.2). Mirrors C#
//! `KSharedMemory`/`KTransferMemory`/`KCodeMemory`.
//!
//! Each owns a [`KPageList`] of physical pages and maps it into a process's
//! [`KPageTable`] with the appropriate [`MemoryState`], validating size and
//! permissions. The block-state map and the backend mapping are handled by the
//! page table.

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

use super::page_list::KPageList;
use super::page_table::KPageTable;
use super::{KMemoryPermission, MemoryState, PAGE_SIZE};

const fn pages_for(size: u64) -> u64 {
    size.div_ceil(PAGE_SIZE)
}

/// Shared memory: a page range mappable into multiple processes, with distinct
/// owner and non-owner permissions.
#[derive(Debug, Clone)]
pub struct KSharedMemory {
    page_list: KPageList,
    owner_pid: u64,
    owner_permission: KMemoryPermission,
    user_permission: KMemoryPermission,
}

impl KSharedMemory {
    /// Creates a shared-memory object backed by `page_list`.
    #[must_use]
    pub const fn new(
        page_list: KPageList,
        owner_pid: u64,
        owner_permission: KMemoryPermission,
        user_permission: KMemoryPermission,
    ) -> Self {
        Self {
            page_list,
            owner_pid,
            owner_permission,
            user_permission,
        }
    }

    /// Physical pages backing this shared-memory object.
    #[must_use]
    pub const fn page_list(&self) -> &KPageList {
        &self.page_list
    }

    /// Maps the shared memory into `process_pid`'s page table at `address`.
    ///
    /// # Errors
    ///
    /// [`kernel_result::INVALID_SIZE`] if `size` doesn't match the page list, or
    /// [`kernel_result::INVALID_PERMISSION`] if `permission` doesn't match the
    /// owner/user permission, plus any page-table error.
    pub fn map_into_process(
        &self,
        page_table: &mut KPageTable,
        address: u64,
        size: u64,
        process_pid: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        if self.page_list.pages_count() != pages_for(size) {
            return Err(kernel_result::INVALID_SIZE);
        }
        let expected = if process_pid == self.owner_pid {
            self.owner_permission
        } else {
            self.user_permission
        };
        if permission != expected {
            return Err(kernel_result::INVALID_PERMISSION);
        }
        page_table.map_pages(
            address,
            &self.page_list,
            MemoryState::SHARED_MEMORY,
            permission,
        )
    }

    /// Unmaps the shared memory from a process page table.
    ///
    /// # Errors
    ///
    /// [`kernel_result::INVALID_SIZE`] if `size` doesn't match, plus page-table
    /// errors.
    pub fn unmap_from_process(
        &self,
        page_table: &mut KPageTable,
        address: u64,
        size: u64,
    ) -> Result<(), ResultCode> {
        if self.page_list.pages_count() != pages_for(size) {
            return Err(kernel_result::INVALID_SIZE);
        }
        page_table
            .unmap_pages(
                address,
                self.page_list.pages_count(),
                MemoryState::SHARED_MEMORY,
            )
            .map(|_| ())
    }
}

/// Transfer memory: a process donates a range of its own memory for another to
/// borrow.
#[derive(Debug, Clone)]
pub struct KTransferMemory {
    creator_pid: u64,
    address: u64,
    size: u64,
    page_list: KPageList,
    permission: KMemoryPermission,
    is_mapped: bool,
}

impl KTransferMemory {
    /// Creates a transfer-memory object backed by `page_list`.
    #[must_use]
    pub const fn new(
        creator_pid: u64,
        page_list: KPageList,
        permission: KMemoryPermission,
    ) -> Self {
        Self {
            creator_pid,
            address: 0,
            size: 0,
            page_list,
            permission,
            is_mapped: false,
        }
    }

    /// Creates a transfer-memory object borrowed from the creator's
    /// `[address, address + size)` virtual range so closing its handle can
    /// restore the creator's page-table permissions and clear
    /// `MemoryAttribute::BORROWED`.
    #[must_use]
    pub const fn new_borrowed(
        creator_pid: u64,
        address: u64,
        size: u64,
        page_list: KPageList,
        permission: KMemoryPermission,
    ) -> Self {
        Self {
            creator_pid,
            address,
            size,
            page_list,
            permission,
            is_mapped: false,
        }
    }

    /// The pid of the process that created the transfer memory.
    #[must_use]
    pub const fn creator_pid(&self) -> u64 {
        self.creator_pid
    }

    /// Virtual address in the creator's address space (`0` if unattached).
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// Byte size of the borrowed range (`0` if unattached).
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// `true` if currently mapped into a borrower.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        self.is_mapped
    }

    /// Physical pages backing this transfer-memory object.
    #[must_use]
    pub const fn page_list(&self) -> &KPageList {
        &self.page_list
    }

    /// Permission granted to the borrower of this transfer-memory object.
    #[must_use]
    pub const fn permission(&self) -> KMemoryPermission {
        self.permission
    }

    /// Maps the transfer memory into a borrower's page table.
    ///
    /// # Errors
    ///
    /// [`kernel_result::INVALID_SIZE`] on size mismatch,
    /// [`kernel_result::INVALID_STATE`] if already mapped, plus page-table errors.
    pub fn map_into_process(
        &mut self,
        page_table: &mut KPageTable,
        address: u64,
        size: u64,
    ) -> Result<(), ResultCode> {
        if self.page_list.pages_count() != pages_for(size) {
            return Err(kernel_result::INVALID_SIZE);
        }
        if self.is_mapped {
            return Err(kernel_result::INVALID_STATE);
        }
        page_table.map_pages(
            address,
            &self.page_list,
            MemoryState::TRANSFER_MEMORY,
            self.permission,
        )?;
        self.is_mapped = true;
        Ok(())
    }

    /// Unmaps the transfer memory from a borrower's page table.
    ///
    /// # Errors
    ///
    /// [`kernel_result::INVALID_SIZE`] on size mismatch, plus page-table errors.
    pub fn unmap_from_process(
        &mut self,
        page_table: &mut KPageTable,
        address: u64,
        size: u64,
    ) -> Result<(), ResultCode> {
        if self.page_list.pages_count() != pages_for(size) {
            return Err(kernel_result::INVALID_SIZE);
        }
        page_table.unmap_pages(
            address,
            self.page_list.pages_count(),
            MemoryState::TRANSFER_MEMORY,
        )?;
        self.is_mapped = false;
        Ok(())
    }
}

/// Code memory: a page range a process borrows and aliases as writable +
/// executable views for dynamic JIT code (e.g. *Super Mario 3D All-Stars*
/// N64/GC/Wii emulators, NSO, homebrew). Mirrors C# `KCodeMemory`.
#[derive(Debug, Clone)]
pub struct KCodeMemory {
    owner_pid: u64,
    address: u64,
    page_list: KPageList,
    is_mapped: bool,
    is_owner_mapped: bool,
}

impl KCodeMemory {
    /// Creates a code-memory object backed by `page_list`.
    #[must_use]
    pub const fn new(owner_pid: u64, page_list: KPageList) -> Self {
        Self {
            owner_pid,
            address: 0,
            page_list,
            is_mapped: false,
            is_owner_mapped: false,
        }
    }

    /// Creates a code-memory object borrowed from `[address, address + size)`
    /// in `owner_pid`'s address space (for `svcCreateCodeMemory`).
    #[must_use]
    pub const fn new_borrowed(owner_pid: u64, address: u64, page_list: KPageList) -> Self {
        Self {
            owner_pid,
            address,
            page_list,
            is_mapped: false,
            is_owner_mapped: false,
        }
    }

    /// The owning process pid.
    #[must_use]
    pub const fn owner_pid(&self) -> u64 {
        self.owner_pid
    }

    /// The original source address in the owner process.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// The byte size of this code-memory region.
    #[must_use]
    pub fn size_bytes(&self) -> u64 {
        self.page_list.pages_count() * PAGE_SIZE
    }

    /// Whether the writable (`Map`) alias is currently mapped.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        self.is_mapped
    }

    /// Whether the owner (`MapToOwner`) alias is currently mapped.
    #[must_use]
    pub const fn is_owner_mapped(&self) -> bool {
        self.is_owner_mapped
    }

    /// Maps the code memory writable (`CodeMemoryOperation::Map`) at `address`.
    ///
    /// # Errors
    ///
    /// [`kernel_result::INVALID_SIZE`] if `size` mismatches the backing pages,
    /// [`kernel_result::INVALID_STATE`] if already mapped, plus page-table errors.
    pub fn map(
        &mut self,
        page_table: &mut KPageTable,
        address: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        if self.page_list.pages_count() != size.div_ceil(PAGE_SIZE) {
            return Err(kernel_result::INVALID_SIZE);
        }
        if self.is_mapped {
            return Err(kernel_result::INVALID_STATE);
        }
        page_table.map_pages(
            address,
            &self.page_list,
            MemoryState::CODE_WRITABLE,
            permission,
        )?;
        self.is_mapped = true;
        Ok(())
    }

    /// Maps the code memory read-only / executable into its owner
    /// (`CodeMemoryOperation::MapToOwner`) at `address`.
    ///
    /// # Errors
    ///
    /// [`kernel_result::INVALID_SIZE`] if `size` mismatches the backing pages,
    /// [`kernel_result::INVALID_STATE`] if already owner-mapped, plus page-table errors.
    pub fn map_to_owner(
        &mut self,
        page_table: &mut KPageTable,
        address: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        if self.page_list.pages_count() != size.div_ceil(PAGE_SIZE) {
            return Err(kernel_result::INVALID_SIZE);
        }
        if self.is_owner_mapped {
            return Err(kernel_result::INVALID_STATE);
        }
        page_table.map_pages(
            address,
            &self.page_list,
            MemoryState::CODE_READ_ONLY,
            permission,
        )?;
        self.is_owner_mapped = true;
        Ok(())
    }

    /// Unmaps the writable (`CodeMemoryOperation::Unmap`) alias at `address`.
    ///
    /// # Errors
    ///
    /// [`kernel_result::INVALID_SIZE`] if `size` mismatches, plus page-table errors.
    pub fn unmap(
        &mut self,
        page_table: &mut KPageTable,
        address: u64,
        size: u64,
    ) -> Result<(), ResultCode> {
        if self.page_list.pages_count() != size.div_ceil(PAGE_SIZE) {
            return Err(kernel_result::INVALID_SIZE);
        }
        page_table.unmap_pages(
            address,
            self.page_list.pages_count(),
            MemoryState::CODE_WRITABLE,
        )?;
        self.is_mapped = false;
        Ok(())
    }

    /// Unmaps the owner (`CodeMemoryOperation::UnmapFromOwner`) alias at `address`.
    ///
    /// # Errors
    ///
    /// [`kernel_result::INVALID_SIZE`] if `size` mismatches, plus page-table errors.
    pub fn unmap_from_owner(
        &mut self,
        page_table: &mut KPageTable,
        address: u64,
        size: u64,
    ) -> Result<(), ResultCode> {
        if self.page_list.pages_count() != size.div_ceil(PAGE_SIZE) {
            return Err(kernel_result::INVALID_SIZE);
        }
        page_table.unmap_pages(
            address,
            self.page_list.pages_count(),
            MemoryState::CODE_READ_ONLY,
        )?;
        self.is_owner_mapped = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{KSharedMemory, KTransferMemory};
    use crate::memory::address_space::{
        AddressSpaceConfig, AddressSpaceType, create_user_address_space,
    };
    use crate::memory::page_list::KPageList;
    use crate::memory::page_table::{KPageTable, NullBackend};
    use crate::memory::{KMemoryPermission, MemoryState};

    fn table() -> KPageTable {
        let cfg = AddressSpaceConfig {
            as_type: AddressSpaceType::Addr64Bit,
            addr_space_start: 0,
            addr_space_end: 0x80_0000_0000,
            code_address: 0x800_0000,
            code_size: 0x20_0000,
            memory_12gib: false,
            reserved_address_space_size: u64::MAX,
            enable_alias_region_extra_size: false,
            aslr_offsets: [0; 4],
        };
        KPageTable::new(
            create_user_address_space(&cfg).unwrap(),
            Box::new(NullBackend),
        )
    }

    fn page_list(base: u64, pages: u64) -> KPageList {
        let mut list = KPageList::new();
        list.add_range(base, pages);
        list
    }

    #[test]
    fn shared_memory_maps_with_owner_permission() {
        let shmem = KSharedMemory::new(
            page_list(0x8010_0000, 3),
            1,
            KMemoryPermission::READ_AND_WRITE,
            KMemoryPermission::READ,
        );
        let mut pt = table();
        let addr = pt.layout().tls_io_region_start;

        // Owner gets owner permission.
        shmem
            .map_into_process(&mut pt, addr, 0x3000, 1, KMemoryPermission::READ_AND_WRITE)
            .unwrap();
        assert_eq!(pt.query_memory(addr).state, MemoryState::SHARED_MEMORY);

        shmem.unmap_from_process(&mut pt, addr, 0x3000).unwrap();
        assert_eq!(pt.query_memory(addr).state, MemoryState::UNMAPPED);
    }

    #[test]
    fn shared_memory_rejects_wrong_permission_and_size() {
        let shmem = KSharedMemory::new(
            page_list(0x8010_0000, 3),
            1,
            KMemoryPermission::READ_AND_WRITE,
            KMemoryPermission::READ,
        );
        let mut pt = table();
        let addr = pt.layout().tls_io_region_start;
        // A non-owner asking for owner permission is rejected.
        assert!(
            shmem
                .map_into_process(
                    &mut pt,
                    addr,
                    0x3000,
                    999,
                    KMemoryPermission::READ_AND_WRITE
                )
                .is_err()
        );
        // Wrong size is rejected.
        assert!(
            shmem
                .map_into_process(&mut pt, addr, 0x2000, 1, KMemoryPermission::READ_AND_WRITE)
                .is_err()
        );
    }

    #[test]
    fn transfer_memory_tracks_mapping() {
        let mut tmem = KTransferMemory::new(
            1,
            page_list(0x8020_0000, 2),
            KMemoryPermission::READ_AND_WRITE,
        );
        let mut pt = table();
        let addr = pt.layout().tls_io_region_start;
        assert!(!tmem.is_mapped());
        tmem.map_into_process(&mut pt, addr, 0x2000).unwrap();
        assert!(tmem.is_mapped());
        // Double-map is rejected.
        assert!(tmem.map_into_process(&mut pt, addr, 0x2000).is_err());
        tmem.unmap_from_process(&mut pt, addr, 0x2000).unwrap();
        assert!(!tmem.is_mapped());
    }
}
