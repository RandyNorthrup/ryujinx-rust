// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The per-process page table: virtual address-space operations over the memory
//! block map and a physical-mapping backend. Mirrors the core of C#
//! `KPageTableBase`/`KPageTable`.
//!
//! The low-level physical mapping (which in Ryujinx is done through
//! `IVirtualMemoryManager`) is abstracted behind [`PageTableBackend`], so the
//! kernel-side bookkeeping (region validation, the [`KMemoryBlockManager`] state
//! map, queries) is testable in isolation and later bound to `ryujinx-memory`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

use super::{
    AddressSpaceLayout, KMemoryBlockManager, KMemoryInfo, KMemoryPermission, KPageList, KPageNode,
    MemoryAttribute, MemoryState, PAGE_SIZE,
};

/// The physical-mapping operations a [`KPageTable`] delegates to.
///
/// A real implementation maps guest pages via `ryujinx-memory` (bound in
/// Phase 6); before then a [`NullBackend`] handles the kernel-side bookkeeping
/// alone.
pub trait PageTableBackend: core::fmt::Debug + Send {
    /// Maps the physical pages of `page_list` at virtual address `va`.
    ///
    /// # Errors
    ///
    /// Returns a kernel error code if the backend cannot perform the mapping.
    fn map_pages(
        &mut self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode>;

    /// Maps freshly-allocated, unaliased physical pages (e.g. from
    /// `svcMapPhysicalMemory`) at virtual address `va`. Backends may optimize
    /// this with coarsened host mappings while preserving exact `get_physical_regions`
    /// and aliasing semantics if a page is later aliased via `map_pages`.
    ///
    /// # Errors
    ///
    /// Returns a kernel error code if the backend cannot perform the mapping.
    fn map_fresh_pages(
        &mut self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        self.map_pages(va, page_list, permission)
    }

    /// Unmaps `pages_count` pages at virtual address `va`.
    ///
    /// # Errors
    ///
    /// Returns a kernel error code if the backend cannot perform the unmap.
    fn unmap(&mut self, va: u64, pages_count: u64) -> Result<(), ResultCode>;

    /// Changes the permission of `pages_count` pages at `va`.
    ///
    /// # Errors
    ///
    /// Returns a kernel error code if the backend cannot reprotect.
    fn reprotect(
        &mut self,
        va: u64,
        pages_count: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode>;

    /// Recovers the physical page runs currently backing
    /// `[va, va + pages_count * page)`.
    ///
    /// Used by the memory-aliasing operations (`svcMapMemory`/`svcUnmapMemory`)
    /// to find the pages of a source range so the same physical memory can be
    /// re-mapped at a second virtual address. A bookkeeping-only backend (such as
    /// [`NullBackend`]) that does not track a physical mapping returns an empty
    /// list, which the kernel treats as "cannot alias" rather than silently
    /// succeeding. Mirrors C# `KPageTableBase.GetPhysicalRegions`.
    fn get_physical_regions(&self, va: u64, pages_count: u64) -> KPageList;
}

/// The masked state/permission/attribute expectations for a
/// [`KPageTable::check_range`] query. Mirrors the C# `CheckRange` mask/expected
/// argument pairs (all values are raw bits).
struct RangeExpectation {
    state_mask: u32,
    state_expected: u32,
    perm_mask: u32,
    perm_expected: u32,
    attr_mask: u8,
    attr_expected: u8,
    /// Attribute bits ignored when comparing blocks for uniformity and cleared
    /// from the returned attribute (the C# `attributeIgnoreMask`).
    attr_ignore: u8,
}

/// A forward cursor over the physical page runs of a [`KPageList`], handing out
/// sub-lists of an exact page count and splitting a run where a request falls in
/// its middle. Used by [`KPageTable::map_physical_memory`] to distribute one
/// flat allocation across several unmapped virtual sub-ranges, mirroring the
/// `srcPa`/`srcPaPages` walk in C# `KPageTableBase.MapPhysicalMemory`.
struct PageListCursor<'a> {
    nodes: &'a [KPageNode],
    /// Index of the run currently being consumed.
    index: usize,
    /// Pages already taken from `nodes[index]`.
    offset_pages: u64,
}

impl<'a> PageListCursor<'a> {
    fn new(list: &'a KPageList) -> Self {
        Self {
            nodes: list.nodes(),
            index: 0,
            offset_pages: 0,
        }
    }

    /// Takes the next `count` pages as a [`KPageList`] (coalesced where the
    /// physical runs are adjacent). The caller guarantees enough pages remain.
    fn take(&mut self, mut count: u64) -> KPageList {
        let mut out = KPageList::new();
        while count > 0 {
            let Some(node) = self.nodes.get(self.index) else {
                break;
            };
            let available = node.pages_count - self.offset_pages;
            let take = available.min(count);
            out.add_range(node.address + self.offset_pages * PAGE_SIZE, take);
            self.offset_pages += take;
            count -= take;
            if self.offset_pages == node.pages_count {
                self.index += 1;
                self.offset_pages = 0;
            }
        }
        out
    }
}

/// A backend that performs no physical mapping -- used for the kernel-side
/// bookkeeping before the CPU address space is bound (Phase 6). All operations
/// succeed without touching any real memory.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullBackend;

impl PageTableBackend for NullBackend {
    fn map_pages(
        &mut self,
        _va: u64,
        _page_list: &KPageList,
        _permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        Ok(())
    }
    fn unmap(&mut self, _va: u64, _pages_count: u64) -> Result<(), ResultCode> {
        Ok(())
    }
    fn reprotect(
        &mut self,
        _va: u64,
        _pages_count: u64,
        _permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        Ok(())
    }
    fn get_physical_regions(&self, _va: u64, _pages_count: u64) -> KPageList {
        // Bookkeeping-only: no physical mapping is tracked, so no pages can be
        // recovered. The kernel rejects aliasing against this backend.
        KPageList::new()
    }
}

/// Synchronized inner state of a [`KPageTable`].
#[derive(Debug)]
struct KPageTableInner {
    layout: AddressSpaceLayout,
    block_manager: KMemoryBlockManager,
    backend: Box<dyn PageTableBackend>,
}

/// A per-process page table: address-space region layout, the memory block-state
/// map, and a (boxed) physical-mapping backend.
///
/// The block map and physical backend live behind an `Arc<Mutex<_>>` so pure
/// memory-management SVCs (`0x01..0x06`, `0x2A..0x2D`, `0x90..0x91`) can run
/// host `mmap`/`munmap`/`mprotect` operations concurrently without holding the
/// global kernel scheduler lock.
#[derive(Debug)]
pub struct KPageTable {
    layout: AddressSpaceLayout,
    inner: Arc<Mutex<KPageTableInner>>,
}

#[allow(clippy::needless_pass_by_ref_mut)]
impl KPageTable {
    /// Creates a page table for the given address-space `layout`, backed by
    /// `backend`. The whole space starts unmapped.
    #[must_use]
    pub fn new(layout: AddressSpaceLayout, backend: Box<dyn PageTableBackend>) -> Self {
        let block_manager =
            KMemoryBlockManager::new(layout.addr_space_start, layout.addr_space_end);
        Self {
            layout,
            inner: Arc::new(Mutex::new(KPageTableInner {
                layout,
                block_manager,
                backend,
            })),
        }
    }

    /// Returns a second handle referencing the same underlying page table and
    /// backend lock, allowing decoupled memory SVCs to operate without locking
    /// `KernelContext`.
    #[must_use]
    pub fn shared_clone(&self) -> Self {
        Self {
            layout: self.layout,
            inner: Arc::clone(&self.inner),
        }
    }

    fn lock_inner(&self) -> MutexGuard<'_, KPageTableInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The address-space layout.
    #[must_use]
    pub const fn layout(&self) -> &AddressSpaceLayout {
        &self.layout
    }

    /// Returns the memory info for the block containing `address`, or a
    /// `Reserved` descriptor for the unreachable region past the address space.
    #[must_use]
    pub fn query_memory(&self, address: u64) -> KMemoryInfo {
        self.lock_inner().query_memory(address)
    }

    /// Maps the pages of `page_list` at `address`, recording them with `state`
    /// and `permission`. The range must be valid for `state` and unmapped.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not valid for
    /// the state or is not currently unmapped, or a backend error.
    pub fn map_pages(
        &mut self,
        address: u64,
        page_list: &KPageList,
        state: MemoryState,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        self.lock_inner()
            .map_pages(address, page_list, state, permission)
    }

    /// Unmaps `pages_count` pages at `address`, which must currently all have
    /// `state_expected`, returning the physical page runs that were backing the
    /// range (so the caller can return them to the physical memory pool).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is out of bounds
    /// or does not have the expected state, or a backend error.
    pub fn unmap_pages(
        &mut self,
        address: u64,
        pages_count: u64,
        state_expected: MemoryState,
    ) -> Result<KPageList, ResultCode> {
        self.lock_inner()
            .unmap_pages(address, pages_count, state_expected)
    }

    /// `svcMapMemory`: aliases the `size` bytes at `src` to the unmapped `dst`,
    /// so the same physical pages back both addresses.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the ranges are not in the
    /// required states, [`kernel_result::INVALID_MEM_RANGE`] if the backend
    /// cannot recover `src`'s physical pages, or a backend error.
    pub fn map_memory(&mut self, dst: u64, src: u64, size: u64) -> Result<(), ResultCode> {
        self.lock_inner().map_memory(dst, src, size)
    }

    /// `svcCreateTransferMemory`: borrow the creator's `[address, size)` pages for
    /// a transfer-memory object.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is invalid,
    /// [`kernel_result::INVALID_MEM_RANGE`] if its physical pages cannot be
    /// recovered, or a backend error.
    pub fn borrow_transfer_memory(
        &mut self,
        address: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<KPageList, ResultCode> {
        self.lock_inner()
            .borrow_transfer_memory(address, size, permission)
    }

    /// Restores a range previously borrowed by [`Self::borrow_transfer_memory`].
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not a
    /// currently borrowed transfer-memory region, or a backend reprotect error.
    pub fn unborrow_transfer_memory(&mut self, address: u64, size: u64) -> Result<(), ResultCode> {
        self.lock_inner().unborrow_transfer_memory(address, size)
    }

    /// Returns `true` iff every page in `[address, address + size)` is a
    /// `CODE_MEMORY_ALLOWED`, `READ_AND_WRITE`, attribute-free mapping eligible
    /// for `svcCreateCodeMemory`.
    #[must_use]
    pub fn can_borrow_code_memory(&self, address: u64, size: u64) -> bool {
        self.lock_inner().can_borrow_code_memory(address, size)
    }

    /// `svcCreateCodeMemory`: borrow the owner's `[address, size)` pages for a
    /// `KCodeMemory` object.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if invalid,
    /// [`kernel_result::INVALID_MEM_RANGE`] if its physical pages cannot be
    /// recovered, or a backend error.
    pub fn borrow_code_memory(&mut self, address: u64, size: u64) -> Result<KPageList, ResultCode> {
        self.lock_inner().borrow_code_memory(address, size)
    }

    /// Restores a range previously borrowed by [`Self::borrow_code_memory`].
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not a
    /// currently borrowed code-memory region, or a backend reprotect error.
    pub fn unborrow_code_memory(&mut self, address: u64, size: u64) -> Result<(), ResultCode> {
        self.lock_inner().unborrow_code_memory(address, size)
    }

    /// Returns `true` if `[address, address + size)` lies completely inside the
    /// process user address space. Mirrors C# `KPageTableBase.InsideAddrSpace`.
    #[must_use]
    pub const fn inside_addr_space(&self, address: u64, size: u64) -> bool {
        match address.checked_add(size) {
            Some(end) if end > address => {
                address >= self.layout.addr_space_start && end <= self.layout.addr_space_end
            }
            _ => false,
        }
    }

    /// `svcUnmapMemory`: the inverse of [`map_memory`](Self::map_memory).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the ranges are not in the
    /// required states, [`kernel_result::INVALID_MEM_RANGE`] if `src` and `dst`
    /// are not aliases of the same physical pages, or a backend error.
    pub fn unmap_memory(&mut self, dst: u64, src: u64, size: u64) -> Result<(), ResultCode> {
        self.lock_inner().unmap_memory(dst, src, size)
    }

    /// Finds an unmapped virtual address suitable for mapping `size` bytes of
    /// module code (`MOD_CODE_STATIC`) with `guard_size` unmapped guard pages on
    /// both sides.
    #[must_use]
    pub fn find_free_code_region(&self, size: u64, guard_size: u64) -> Option<u64> {
        self.lock_inner().find_free_code_region(size, guard_size)
    }

    /// Finds an unmapped virtual address range of `pages` pages suitable for
    /// [`MemoryState::THREAD_LOCAL`] inside the process's TLS/IO region.
    #[must_use]
    pub fn find_free_tls_region(&self, start_hint: u64, pages: u64, limit: u64) -> Option<u64> {
        self.lock_inner()
            .find_free_tls_region(start_hint, pages, limit)
    }

    /// `svcMapProcessCodeMemory`: aliases `size` bytes from `src` to unmapped `dst`
    /// as `MOD_CODE_STATIC`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] or
    /// [`kernel_result::INVALID_MEM_RANGE`] when the ranges fail validation.
    pub fn map_process_code_memory(
        &mut self,
        dst: u64,
        src: u64,
        size: u64,
    ) -> Result<(), ResultCode> {
        self.lock_inner().map_process_code_memory(dst, src, size)
    }

    /// `svcSetProcessMemoryPermission`: reprotects a mapped module-code range.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if unmapped or backend fails.
    pub fn set_process_memory_permission(
        &mut self,
        address: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        self.lock_inner()
            .set_process_memory_permission(address, size, permission)
    }

    /// `svcUnmapProcessCodeMemory`: unmaps `dst` and restores `src` to read-write.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the ranges do not match.
    pub fn unmap_process_code_memory(
        &mut self,
        dst: u64,
        src: u64,
        size: u64,
    ) -> Result<(), ResultCode> {
        self.lock_inner().unmap_process_code_memory(dst, src, size)
    }

    /// Changes the permission of `[address, address + pages*page)` to `permission`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the state does not match,
    /// or a backend error.
    pub fn reprotect(
        &mut self,
        address: u64,
        pages_count: u64,
        state_expected: MemoryState,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        self.lock_inner()
            .reprotect(address, pages_count, state_expected, permission)
    }

    /// Sets the permission of `[address, address + size)` to `permission`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not fully
    /// mapped, or a backend error.
    pub fn set_memory_permission(
        &mut self,
        address: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        self.lock_inner()
            .set_memory_permission(address, size, permission)
    }

    /// Applies `value` (masked by `mask`) to the attributes of
    /// `[address, address + size)` (`svcSetMemoryAttribute`).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not fully
    /// mapped.
    pub fn set_memory_attribute(
        &mut self,
        address: u64,
        size: u64,
        mask: MemoryAttribute,
        value: MemoryAttribute,
    ) -> Result<(), ResultCode> {
        self.lock_inner()
            .set_memory_attribute(address, size, mask, value)
    }

    /// Number of pages in `[address, address + size)` that are currently
    /// unmapped.
    #[must_use]
    pub fn unmapped_pages_in(&self, address: u64, size: u64) -> u64 {
        self.lock_inner().unmapped_pages_in(address, size)
    }

    /// `svcMapPhysicalMemory`: backs the currently-unmapped portions of the
    /// alias-region range `[address, address + size)` with `page_list`.
    ///
    /// # Errors
    ///
    /// Returns a backend error if a sub-range cannot be mapped; any sub-ranges
    /// mapped earlier in the call are rolled back before returning.
    pub fn map_physical_memory(
        &mut self,
        address: u64,
        size: u64,
        page_list: &KPageList,
    ) -> Result<(), ResultCode> {
        self.lock_inner()
            .map_physical_memory(address, size, page_list)
    }

    /// Single-pass fused `svcMapPhysicalMemory`: walks `[address, address + size)`
    /// once over the `BTreeMap` to collect unmapped spans, calls `allocate` with
    /// the total unmapped page count (skipping allocation if `0`), maps each
    /// span, and returns the newly mapped page count.
    ///
    /// # Errors
    ///
    /// Returns `(err, allocated_pages)` if allocation or mapping fails (rolling
    /// back any spans mapped earlier in the call so the caller can return
    /// `allocated_pages` to the physical memory pool).
    pub fn map_physical_memory_fused<F>(
        &mut self,
        address: u64,
        size: u64,
        allocate: F,
    ) -> Result<u64, (ResultCode, Option<KPageList>)>
    where
        F: FnOnce(u64) -> Result<KPageList, ResultCode>,
    {
        self.lock_inner()
            .map_physical_memory_fused(address, size, allocate)
    }

    /// `svcUnmapPhysicalMemory`: unmaps the `Heap` portions of
    /// `[address, address + size)` and returns the freed physical page runs.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if a block in the range is
    /// neither attribute-free `Heap` nor `Unmapped`, or a backend error.
    pub fn unmap_physical_memory(
        &mut self,
        address: u64,
        size: u64,
    ) -> Result<KPageList, ResultCode> {
        self.lock_inner().unmap_physical_memory(address, size)
    }

    /// Single-pass `svcUnmapPhysicalMemory`: validates and unmaps all `Heap`
    /// portions of `[address, address + size)` in one `BTreeMap` walk, returning
    /// `(freed_pages, unmapped_page_count)`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if a block in the range is
    /// neither attribute-free `Heap` nor `Unmapped`, or a backend error.
    pub fn unmap_physical_memory_with_count(
        &mut self,
        address: u64,
        size: u64,
    ) -> Result<(KPageList, u64), ResultCode> {
        self.lock_inner()
            .unmap_physical_memory_with_count(address, size)
    }

    /// Runs `svcSetHeapSize` atomically under the page table lock while updating
    /// `heap_size_atomic`, preserving the strict lock order
    /// `page_table -> memory_manager`.
    ///
    /// # Errors
    ///
    /// Propagates any allocation, validation, or mapping error.
    pub(crate) fn update_heap_locked<F>(
        &self,
        heap_base: u64,
        heap_size_atomic: &AtomicU64,
        new_size: u64,
        alloc_pages: F,
    ) -> Result<Option<KPageList>, (ResultCode, Option<KPageList>)>
    where
        F: FnOnce(u64) -> Result<KPageList, ResultCode>,
    {
        let mut inner = self.lock_inner();
        let current = heap_size_atomic.load(Ordering::Acquire);
        match new_size.cmp(&current) {
            std::cmp::Ordering::Greater => {
                let pages = (new_size - current) / PAGE_SIZE;
                let list = alloc_pages(pages).map_err(|err| (err, None))?;
                if let Err(err) = inner.map_pages(
                    heap_base + current,
                    &list,
                    MemoryState::HEAP,
                    KMemoryPermission::READ_AND_WRITE,
                ) {
                    drop(inner);
                    return Err((err, Some(list)));
                }
                heap_size_atomic.store(new_size, Ordering::Release);
                drop(inner);
                Ok(None)
            }
            std::cmp::Ordering::Less => {
                let pages = (current - new_size) / PAGE_SIZE;
                let res = inner
                    .unmap_pages(heap_base + new_size, pages, MemoryState::HEAP)
                    .map_err(|err| (err, None));
                if res.is_ok() {
                    heap_size_atomic.store(new_size, Ordering::Release);
                }
                drop(inner);
                res.map(Some)
            }
            std::cmp::Ordering::Equal => {
                drop(inner);
                Ok(None)
            }
        }
    }

    /// Returns `true` if every block overlapping `[address, address + size)` is
    /// currently unmapped.
    #[must_use]
    pub fn is_unmapped(&self, address: u64, size: u64) -> bool {
        self.lock_inner().is_unmapped(address, size)
    }

    /// Returns `true` if `[address, address + size)` is a valid placement for a
    /// region of `state`. Mirrors C# `CanContain`.
    #[must_use]
    pub const fn can_contain(&self, address: u64, size: u64, state: MemoryState) -> bool {
        layout_can_contain(&self.layout, address, size, state)
    }
}

const fn layout_can_contain(
    layout: &AddressSpaceLayout,
    address: u64,
    size: u64,
    state: MemoryState,
) -> bool {
    let Some((region_base, region_end)) = layout_region_bounds(layout, state) else {
        return false;
    };
    let end_addr = address + size;

    let inside_region = region_base <= address && end_addr > address && end_addr <= region_end;
    let outside_heap = end_addr <= layout.heap_region_start || address >= layout.heap_region_end;
    let outside_alias = end_addr <= layout.alias_region_start || address >= layout.alias_region_end;

    match state.index() {
        // Io, Normal, code variants, Stack, ThreadLocal, transfer, process.
        0x1 | 0x2 | 0x3 | 0x4 | 0x6 | 0x8 | 0x9 | 0xB | 0xC | 0xD | 0xE | 0xF | 0x14 | 0x15 => {
            inside_region && outside_heap && outside_alias
        }
        0x5 => inside_region && outside_alias, // Heap
        0xA | 0x11 | 0x12 => inside_region && outside_heap, // IpcBuffer 0/1/3
        0x13 => inside_region,                 // KernelStack
        _ => false,
    }
}

const fn layout_region_bounds(l: &AddressSpaceLayout, state: MemoryState) -> Option<(u64, u64)> {
    let bounds = match state.index() {
        0x1 | 0x2 | 0xC => (l.tls_io_region_start, l.tls_io_region_end), // Io/Normal/ThreadLocal
        // Code variants, shared/transfer/process memory: the whole space.
        0x3 | 0x4 | 0x6 | 0x8 | 0x9 | 0xD | 0xE | 0xF | 0x14 | 0x15 => {
            (l.addr_space_start, l.addr_space_end)
        }
        0x5 => (l.heap_region_start, l.heap_region_end), // Heap
        0xA | 0x11 | 0x12 => (l.alias_region_start, l.alias_region_end), // IpcBuffer 0/1/3
        0xB => (l.stack_region_start, l.stack_region_end), // Stack
        _ => return None,
    };
    Some(bounds)
}

impl KPageTableInner {
    fn query_memory(&self, address: u64) -> KMemoryInfo {
        if address >= self.layout.addr_space_start && address < self.layout.addr_space_end {
            if let Some(block) = self.block_manager.find_block(address) {
                return block.get_info();
            }
        }
        KMemoryInfo {
            address: self.layout.addr_space_end,
            size: self.layout.addr_space_end.wrapping_neg(),
            state: MemoryState::RESERVED,
            permission: KMemoryPermission::NONE,
            attribute: MemoryAttribute::NONE,
            source_permission: KMemoryPermission::NONE,
            ipc_ref_count: 0,
            device_ref_count: 0,
        }
    }

    /// Maps the pages of `page_list` at `address`, recording them with `state`
    /// and `permission`. The range must be valid for `state` and unmapped.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not valid for
    /// the state or is not currently unmapped, or a backend error.
    fn map_pages(
        &mut self,
        address: u64,
        page_list: &KPageList,
        state: MemoryState,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        let pages_count = page_list.pages_count();
        let size = pages_count * PAGE_SIZE;

        if !self.can_contain(address, size, state) {
            return Err(kernel_result::INVALID_MEM_STATE);
        }
        if !self.is_unmapped(address, size) {
            return Err(kernel_result::INVALID_MEM_STATE);
        }

        self.backend.map_pages(address, page_list, permission)?;
        self.block_manager.set_block_state(
            address,
            pages_count,
            permission,
            state,
            MemoryAttribute::NONE,
        );
        Ok(())
    }

    /// Unmaps `pages_count` pages at `address`, which must currently all have
    /// `state_expected`, returning the physical page runs that were backing the
    /// range (so the caller can return them to the physical memory pool).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is out of bounds
    /// or does not have the expected state, or a backend error.
    fn unmap_pages(
        &mut self,
        address: u64,
        pages_count: u64,
        state_expected: MemoryState,
    ) -> Result<KPageList, ResultCode> {
        let size = pages_count * PAGE_SIZE;
        let end_addr = address + size;
        let addr_space_pages =
            (self.layout.addr_space_end - self.layout.addr_space_start) / PAGE_SIZE;

        if self.layout.addr_space_start > address
            || addr_space_pages < pages_count
            || end_addr > self.layout.addr_space_end
        {
            return Err(kernel_result::INVALID_MEM_STATE);
        }
        if !self.range_has_state(address, size, state_expected) {
            return Err(kernel_result::INVALID_MEM_STATE);
        }

        let freed = self.backend.get_physical_regions(address, pages_count);
        self.backend.unmap(address, pages_count)?;
        self.block_manager.set_block_state(
            address,
            pages_count,
            KMemoryPermission::NONE,
            MemoryState::UNMAPPED,
            MemoryAttribute::NONE,
        );
        Ok(freed)
    }

    /// `svcMapMemory`: aliases the `size` bytes at `src` to the unmapped `dst`,
    /// so the same physical pages back both addresses. `src` must be owner-mapped
    /// (a `MapAllowed` state), read-write, and free of attributes; `dst` must be
    /// unmapped and lie in the stack region. On success `src` is marked borrowed
    /// (permission cleared) and `dst` becomes a read-write `Stack` mapping.
    /// Mirrors C# `KPageTableBase.Map`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the ranges are not in the
    /// required states, or [`kernel_result::INVALID_MEM_RANGE`] if the backend
    /// cannot recover `src`'s physical pages (e.g. a bookkeeping-only backend),
    /// or a backend error from the underlying mapping.
    fn map_memory(&mut self, dst: u64, src: u64, size: u64) -> Result<(), ResultCode> {
        let pages_count = size / PAGE_SIZE;

        let Some((src_state, _, _)) = self.check_range(
            src,
            size,
            &RangeExpectation {
                state_mask: MemoryState::MAP_ALLOWED.bits(),
                state_expected: MemoryState::MAP_ALLOWED.bits(),
                perm_mask: KMemoryPermission::all().bits(),
                perm_expected: KMemoryPermission::READ_AND_WRITE.bits(),
                attr_mask: MemoryAttribute::MASK.bits(),
                attr_expected: MemoryAttribute::NONE.bits(),
                attr_ignore: MemoryAttribute::IPC_AND_DEVICE_MAPPED.bits(),
            },
        ) else {
            return Err(kernel_result::INVALID_MEM_STATE);
        };

        if !self.is_unmapped(dst, size) || !self.can_contain(dst, size, MemoryState::STACK) {
            return Err(kernel_result::INVALID_MEM_STATE);
        }

        // Recover the physical pages backing `src`; a backend that cannot do so
        // (no real mapping) yields an empty list, which we refuse to alias.
        let pages = self.backend.get_physical_regions(src, pages_count);
        if pages.pages_count() != pages_count {
            return Err(kernel_result::INVALID_MEM_RANGE);
        }

        // Borrow `src` (revoke access) then map its pages read-write at `dst`.
        self.backend
            .reprotect(src, pages_count, KMemoryPermission::NONE)?;
        if let Err(err) = self
            .backend
            .map_pages(dst, &pages, KMemoryPermission::READ_AND_WRITE)
        {
            // Roll back the source reprotect on failure.
            let _ = self
                .backend
                .reprotect(src, pages_count, KMemoryPermission::READ_AND_WRITE);
            return Err(err);
        }

        self.block_manager.set_block_state(
            src,
            pages_count,
            KMemoryPermission::NONE,
            src_state,
            MemoryAttribute::BORROWED,
        );
        self.block_manager.set_block_state(
            dst,
            pages_count,
            KMemoryPermission::READ_AND_WRITE,
            MemoryState::STACK,
            MemoryAttribute::NONE,
        );
        Ok(())
    }

    /// `svcCreateTransferMemory`: borrow the creator's `[address, size)` pages for
    /// a transfer-memory object. They must be `TransferMemoryAllowed`, read-write,
    /// and attribute-free; their permission becomes `permission` and they are
    /// marked `Borrowed`. Returns the physical page list backing the range (the
    /// transfer memory's pages). Mirrors C# `KPageTableBase.BorrowTransferMemory`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not a
    /// transfer-memory-allowed, read-write, attribute-free range, or
    /// [`kernel_result::INVALID_MEM_RANGE`] if its physical pages cannot be
    /// recovered, or a backend error.
    fn borrow_transfer_memory(
        &mut self,
        address: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<KPageList, ResultCode> {
        let pages_count = size / PAGE_SIZE;

        let Some((state, _, _)) = self.check_range(
            address,
            size,
            &RangeExpectation {
                state_mask: MemoryState::TRANSFER_MEMORY_ALLOWED.bits(),
                state_expected: MemoryState::TRANSFER_MEMORY_ALLOWED.bits(),
                perm_mask: KMemoryPermission::all().bits(),
                perm_expected: KMemoryPermission::READ_AND_WRITE.bits(),
                attr_mask: MemoryAttribute::MASK.bits(),
                attr_expected: MemoryAttribute::NONE.bits(),
                attr_ignore: MemoryAttribute::IPC_AND_DEVICE_MAPPED.bits(),
            },
        ) else {
            return Err(kernel_result::INVALID_MEM_STATE);
        };

        let pages = self.backend.get_physical_regions(address, pages_count);
        if pages.pages_count() != pages_count {
            return Err(kernel_result::INVALID_MEM_RANGE);
        }

        // The creator gives up the range at `permission` until the borrower
        // unmaps it; mark it `Borrowed` so a later unborrow restores it.
        self.backend.reprotect(address, pages_count, permission)?;
        self.block_manager.set_block_state(
            address,
            pages_count,
            permission,
            state,
            MemoryAttribute::BORROWED,
        );
        Ok(pages)
    }

    /// Restores a range previously borrowed by [`Self::borrow_transfer_memory`] back
    /// to read-write with `MemoryAttribute::NONE` when the `KTransferMemory`
    /// handle is closed. Mirrors C# `KPageTableBase.UnborrowTransferMemory`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not a
    /// currently borrowed transfer-memory region, or a backend reprotect error.
    fn unborrow_transfer_memory(&mut self, address: u64, size: u64) -> Result<(), ResultCode> {
        let pages_count = size / PAGE_SIZE;

        let Some((state, _, _)) = self.check_range(
            address,
            size,
            &RangeExpectation {
                state_mask: MemoryState::TRANSFER_MEMORY_ALLOWED.bits(),
                state_expected: MemoryState::TRANSFER_MEMORY_ALLOWED.bits(),
                perm_mask: KMemoryPermission::NONE.bits(),
                perm_expected: KMemoryPermission::NONE.bits(),
                attr_mask: MemoryAttribute::MASK.bits(),
                attr_expected: MemoryAttribute::BORROWED.bits(),
                attr_ignore: MemoryAttribute::IPC_AND_DEVICE_MAPPED.bits(),
            },
        ) else {
            return Err(kernel_result::INVALID_MEM_STATE);
        };

        self.backend
            .reprotect(address, pages_count, KMemoryPermission::READ_AND_WRITE)?;
        self.block_manager.set_block_state(
            address,
            pages_count,
            KMemoryPermission::READ_AND_WRITE,
            state,
            MemoryAttribute::NONE,
        );
        Ok(())
    }

    /// Returns `true` iff every page in `[address, address + size)` is a
    /// `CODE_MEMORY_ALLOWED`, `READ_AND_WRITE`, attribute-free mapping eligible
    /// for `svcCreateCodeMemory`.
    #[must_use]
    fn can_borrow_code_memory(&self, address: u64, size: u64) -> bool {
        self.check_range(
            address,
            size,
            &RangeExpectation {
                state_mask: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                state_expected: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                perm_mask: KMemoryPermission::all().bits(),
                perm_expected: KMemoryPermission::READ_AND_WRITE.bits(),
                attr_mask: MemoryAttribute::MASK.bits(),
                attr_expected: MemoryAttribute::NONE.bits(),
                attr_ignore: 0,
            },
        )
        .is_some()
    }

    /// `svcCreateCodeMemory`: borrow the owner's `[address, size)` pages for a
    /// `KCodeMemory` object. The range must be `CodeMemoryAllowed`, read-write,
    /// and attribute-free; its permission becomes `None` and it is marked
    /// `Borrowed`. Mirrors C# `KPageTableBase.BorrowCodeMemory`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not a
    /// code-memory-allowed read-write region, [`kernel_result::INVALID_MEM_RANGE`]
    /// if its physical pages cannot be recovered, or a backend error.
    fn borrow_code_memory(&mut self, address: u64, size: u64) -> Result<KPageList, ResultCode> {
        let pages_count = size / PAGE_SIZE;

        let Some((state, _, _)) = self.check_range(
            address,
            size,
            &RangeExpectation {
                state_mask: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                state_expected: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                perm_mask: KMemoryPermission::all().bits(),
                perm_expected: KMemoryPermission::READ_AND_WRITE.bits(),
                attr_mask: MemoryAttribute::MASK.bits(),
                attr_expected: MemoryAttribute::NONE.bits(),
                attr_ignore: 0,
            },
        ) else {
            return Err(kernel_result::INVALID_MEM_STATE);
        };

        let pages = self.backend.get_physical_regions(address, pages_count);
        if pages.pages_count() != pages_count {
            return Err(kernel_result::INVALID_MEM_RANGE);
        }

        self.backend
            .reprotect(address, pages_count, KMemoryPermission::NONE)?;
        self.block_manager.set_block_state(
            address,
            pages_count,
            KMemoryPermission::NONE,
            state,
            MemoryAttribute::BORROWED,
        );
        Ok(pages)
    }

    /// Restores a range previously borrowed by [`Self::borrow_code_memory`] back to
    /// read-write with `MemoryAttribute::NONE` when the `KCodeMemory` handle is
    /// closed. Mirrors C# `KPageTableBase.UnborrowCodeMemory`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not a
    /// currently borrowed code-memory region, or a backend reprotect error.
    fn unborrow_code_memory(&mut self, address: u64, size: u64) -> Result<(), ResultCode> {
        let pages_count = size / PAGE_SIZE;

        let Some((state, _, _)) = self.check_range(
            address,
            size,
            &RangeExpectation {
                state_mask: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                state_expected: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                perm_mask: KMemoryPermission::NONE.bits(),
                perm_expected: KMemoryPermission::NONE.bits(),
                attr_mask: MemoryAttribute::MASK.bits(),
                attr_expected: MemoryAttribute::BORROWED.bits(),
                attr_ignore: 0,
            },
        ) else {
            return Err(kernel_result::INVALID_MEM_STATE);
        };

        self.backend
            .reprotect(address, pages_count, KMemoryPermission::READ_AND_WRITE)?;
        self.block_manager.set_block_state(
            address,
            pages_count,
            KMemoryPermission::READ_AND_WRITE,
            state,
            MemoryAttribute::NONE,
        );
        Ok(())
    }

    /// `svcUnmapMemory`: the inverse of [`map_memory`](Self::map_memory). Unmaps
    /// the `Stack` alias at `dst` and restores read-write access to the borrowed
    /// `src`. The physical pages of `src` and `dst` must match (they are aliases).
    /// Mirrors C# `KPageTableBase.Unmap`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the ranges are not in the
    /// required states, [`kernel_result::INVALID_MEM_RANGE`] if `src` and `dst`
    /// are not aliases of the same physical pages, or a backend error.
    fn unmap_memory(&mut self, dst: u64, src: u64, size: u64) -> Result<(), ResultCode> {
        let pages_count = size / PAGE_SIZE;

        let Some((src_state, _, _)) = self.check_range(
            src,
            size,
            &RangeExpectation {
                state_mask: MemoryState::MAP_ALLOWED.bits(),
                state_expected: MemoryState::MAP_ALLOWED.bits(),
                perm_mask: KMemoryPermission::all().bits(),
                perm_expected: KMemoryPermission::NONE.bits(),
                attr_mask: MemoryAttribute::MASK.bits(),
                attr_expected: MemoryAttribute::BORROWED.bits(),
                attr_ignore: MemoryAttribute::IPC_AND_DEVICE_MAPPED.bits(),
            },
        ) else {
            return Err(kernel_result::INVALID_MEM_STATE);
        };

        // `dst` must be exactly the `Stack` alias produced by `map_memory`
        // (its permission is captured but not constrained: `perm_mask` is zero).
        if self
            .check_range(
                dst,
                size,
                &RangeExpectation {
                    state_mask: u32::MAX,
                    state_expected: MemoryState::STACK.bits(),
                    perm_mask: KMemoryPermission::NONE.bits(),
                    perm_expected: KMemoryPermission::NONE.bits(),
                    attr_mask: MemoryAttribute::MASK.bits(),
                    attr_expected: MemoryAttribute::NONE.bits(),
                    attr_ignore: MemoryAttribute::IPC_AND_DEVICE_MAPPED.bits(),
                },
            )
            .is_none()
        {
            return Err(kernel_result::INVALID_MEM_STATE);
        }

        // The two ranges must be aliases of the same physical pages.
        let src_pages = self.backend.get_physical_regions(src, pages_count);
        let dst_pages = self.backend.get_physical_regions(dst, pages_count);
        if src_pages.pages_count() != pages_count || src_pages != dst_pages {
            return Err(kernel_result::INVALID_MEM_RANGE);
        }

        self.backend.unmap(dst, pages_count)?;
        self.backend
            .reprotect(src, pages_count, KMemoryPermission::READ_AND_WRITE)?;

        self.block_manager.set_block_state(
            src,
            pages_count,
            KMemoryPermission::READ_AND_WRITE,
            src_state,
            MemoryAttribute::NONE,
        );
        self.block_manager.set_block_state(
            dst,
            pages_count,
            KMemoryPermission::NONE,
            MemoryState::UNMAPPED,
            MemoryAttribute::NONE,
        );
        Ok(())
    }

    /// Finds an unmapped virtual address suitable for mapping `size` bytes of
    /// module code (`MOD_CODE_STATIC`) with `guard_size` unmapped guard pages on
    /// both sides (mirrors `RoInterface.MapCodeMemoryInProcess`).
    ///
    /// Prefers regions outside the reserved heap, alias, stack, and TLS/IO
    /// windows so dynamically loaded NROs and JIT code regions cannot collide
    /// with worker thread TLS allocation or guest stack mappings, falling back
    /// to skipping only heap/alias on compact 32-bit / 36-bit deprecated
    /// address spaces where code shares `[0x20_0000, 0x4000_0000)` with stack
    /// and TLS/IO.
    #[must_use]
    fn find_free_code_region(&self, size: u64, guard_size: u64) -> Option<u64> {
        self.find_free_code_region_inner(size, guard_size, true)
            .or_else(|| self.find_free_code_region_inner(size, guard_size, false))
    }

    fn find_free_code_region_inner(
        &self,
        size: u64,
        guard_size: u64,
        skip_stack_and_tls: bool,
    ) -> Option<u64> {
        const ALIGN: u64 = 0x1_0000; // 64 KiB alignment keeps Windows placeholder maps clean.
        if size == 0 || (size & (PAGE_SIZE - 1)) != 0 {
            return None;
        }
        let mut reserved = [
            (self.layout.heap_region_start, self.layout.heap_region_end),
            (self.layout.alias_region_start, self.layout.alias_region_end),
            if skip_stack_and_tls {
                (self.layout.stack_region_start, self.layout.stack_region_end)
            } else {
                (0, 0)
            },
            if skip_stack_and_tls {
                (
                    self.layout.tls_io_region_start,
                    self.layout.tls_io_region_end,
                )
            } else {
                (0, 0)
            },
        ];
        reserved.sort_unstable_by_key(|&(start, _)| start);
        let mut cursor = self
            .layout
            .code_region_start
            .max(self.layout.addr_space_start);
        let limit = self.layout.addr_space_end;
        while cursor < limit {
            if let Some(&(_, region_end)) = reserved
                .iter()
                .find(|&&(start, end)| start < end && cursor >= start && cursor < end)
            {
                cursor = region_end;
                continue;
            }
            let Some(block) = self.block_manager.find_block(cursor) else {
                break;
            };
            let block_end = block.end_address().min(limit);
            if block.state == MemoryState::UNMAPPED {
                // Clamp the candidate gap so it does not cross into any reserved region.
                let mut avail_end = block_end;
                for &(start, end) in &reserved {
                    if start < end && cursor < start && avail_end > start {
                        avail_end = start;
                    }
                }
                let candidate = cursor.saturating_add(guard_size).next_multiple_of(ALIGN);
                if let Some(end) = candidate
                    .checked_add(size)
                    .and_then(|e| e.checked_add(guard_size))
                {
                    if end <= avail_end
                        && candidate >= cursor.saturating_add(guard_size)
                        && self.can_contain(candidate, size, MemoryState::MOD_CODE_STATIC)
                    {
                        return Some(candidate);
                    }
                }
            }
            cursor = block_end.max(cursor.saturating_add(PAGE_SIZE));
        }
        None
    }

    /// Finds an unmapped virtual address range of `pages` pages suitable for
    /// [`MemoryState::THREAD_LOCAL`] inside the process's TLS/IO region,
    /// starting at `start_hint` and wrapping around `[tls_io_region_start,
    /// start_hint)` if needed.
    ///
    /// Mirrors C# `KPageTableBase.FindFreeArea` for `MemoryState.ThreadLocal`:
    /// skipping any occupied pages guarantees worker-thread TLS allocation can
    /// never fail just because an earlier mapping sits at the linear bump cursor.
    #[must_use]
    fn find_free_tls_region(&self, start_hint: u64, pages: u64, limit: u64) -> Option<u64> {
        let size = pages.checked_mul(PAGE_SIZE)?;
        if size == 0 {
            return None;
        }
        let region_start = self.layout.tls_io_region_start;
        let region_end = self.layout.tls_io_region_end.min(limit);
        if region_start >= region_end {
            return None;
        }
        let hint = start_hint.clamp(region_start, region_end);
        self.find_free_tls_in_range(hint, region_end, size)
            .or_else(|| self.find_free_tls_in_range(region_start, hint, size))
    }

    fn find_free_tls_in_range(&self, start: u64, end: u64, size: u64) -> Option<u64> {
        let mut cursor = start.next_multiple_of(PAGE_SIZE);
        while cursor < end {
            let Some(block) = self.block_manager.find_block(cursor) else {
                break;
            };
            let block_end = block.end_address().min(end);
            if block.state == MemoryState::UNMAPPED {
                if let Some(cand_end) = cursor.checked_add(size) {
                    if cand_end <= block_end
                        && self.can_contain(cursor, size, MemoryState::THREAD_LOCAL)
                    {
                        return Some(cursor);
                    }
                }
            }
            cursor = block_end.max(cursor.saturating_add(PAGE_SIZE));
        }
        None
    }

    /// `svcMapProcessCodeMemory`: aliases `size` bytes from `src` (a
    /// `CodeMemoryAllowed` read-write region such as heap) to unmapped `dst`
    /// as `MOD_CODE_STATIC` (initially read-write so `ldr:ro` can zero BSS
    /// before calling `set_process_memory_permission`). Mirrors C#
    /// `KPageTableBase.MapProcessCodeMemory`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] or
    /// [`kernel_result::INVALID_MEM_RANGE`] when the ranges fail validation.
    fn map_process_code_memory(&mut self, dst: u64, src: u64, size: u64) -> Result<(), ResultCode> {
        let pages_count = size / PAGE_SIZE;
        let Some((src_state, _, _)) = self.check_range(
            src,
            size,
            &RangeExpectation {
                state_mask: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                state_expected: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                perm_mask: KMemoryPermission::all().bits(),
                perm_expected: KMemoryPermission::READ_AND_WRITE.bits(),
                attr_mask: MemoryAttribute::MASK.bits(),
                attr_expected: MemoryAttribute::NONE.bits(),
                attr_ignore: MemoryAttribute::IPC_AND_DEVICE_MAPPED.bits(),
            },
        ) else {
            return Err(kernel_result::INVALID_MEM_STATE);
        };
        if !self.is_unmapped(dst, size)
            || !self.can_contain(dst, size, MemoryState::MOD_CODE_STATIC)
        {
            return Err(kernel_result::INVALID_MEM_STATE);
        }
        let pages = self.backend.get_physical_regions(src, pages_count);
        if pages.pages_count() != pages_count {
            return Err(kernel_result::INVALID_MEM_RANGE);
        }
        self.backend
            .reprotect(src, pages_count, KMemoryPermission::NONE)?;
        if let Err(err) = self
            .backend
            .map_pages(dst, &pages, KMemoryPermission::READ_AND_WRITE)
        {
            let _ = self
                .backend
                .reprotect(src, pages_count, KMemoryPermission::READ_AND_WRITE);
            return Err(err);
        }
        self.block_manager.set_block_state(
            src,
            pages_count,
            KMemoryPermission::NONE,
            src_state,
            MemoryAttribute::BORROWED,
        );
        self.block_manager.set_block_state(
            dst,
            pages_count,
            KMemoryPermission::READ_AND_WRITE,
            MemoryState::MOD_CODE_STATIC,
            MemoryAttribute::NONE,
        );
        Ok(())
    }

    /// Returns `true` iff every page in `[address, address + size)` is mapped
    /// (i.e. no sub-block has `MemoryState::UNMAPPED` and the range does not
    /// overflow).
    fn range_fully_mapped(&self, address: u64, size: u64) -> bool {
        let Some(end) = address.checked_add(size) else {
            return false;
        };
        if size == 0 {
            return true;
        }
        let mut cur = address;
        while cur < end {
            let Some(block) = self.block_manager.find_block(cur) else {
                return false;
            };
            if block.state == MemoryState::UNMAPPED {
                return false;
            }
            cur = block.end_address();
        }
        true
    }

    /// `svcSetProcessMemoryPermission`: reprotects a mapped module-code range
    /// and promotes writable segments to `MOD_CODE_MUTABLE` (mirrors C#
    /// `KPageTableBase.SetProcessMemoryPermission`).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if unmapped or backend fails.
    fn set_process_memory_permission(
        &mut self,
        address: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        if size == 0 {
            return Ok(());
        }
        if !self.range_fully_mapped(address, size) {
            return Err(kernel_result::INVALID_MEM_STATE);
        }
        let pages_count = size / PAGE_SIZE;
        let state = if permission.contains(KMemoryPermission::WRITE) {
            MemoryState::MOD_CODE_MUTABLE
        } else {
            MemoryState::MOD_CODE_STATIC
        };
        self.backend.reprotect(address, pages_count, permission)?;
        self.block_manager.set_block_state(
            address,
            pages_count,
            permission,
            state,
            MemoryAttribute::NONE,
        );
        Ok(())
    }

    /// `svcUnmapProcessCodeMemory`: unmaps `dst` (mapped via
    /// [`Self::map_process_code_memory`]) and restores `src` to read-write.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the ranges do not match.
    fn unmap_process_code_memory(
        &mut self,
        dst: u64,
        src: u64,
        size: u64,
    ) -> Result<(), ResultCode> {
        if size == 0 {
            return Ok(());
        }
        let pages_count = size / PAGE_SIZE;
        let Some((src_state, _, _)) = self.check_range(
            src,
            size,
            &RangeExpectation {
                state_mask: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                state_expected: MemoryState::CODE_MEMORY_ALLOWED.bits(),
                perm_mask: KMemoryPermission::all().bits(),
                perm_expected: KMemoryPermission::NONE.bits(),
                attr_mask: MemoryAttribute::MASK.bits(),
                attr_expected: MemoryAttribute::BORROWED.bits(),
                attr_ignore: MemoryAttribute::IPC_AND_DEVICE_MAPPED.bits(),
            },
        ) else {
            return Err(kernel_result::INVALID_MEM_STATE);
        };
        // Every page in `dst` must allow unmapping process code memory.
        let end = dst + size;
        let mut cur = dst;
        while cur < end {
            let Some(block) = self.block_manager.find_block(cur) else {
                return Err(kernel_result::INVALID_MEM_STATE);
            };
            if (block.state.bits() & MemoryState::UNMAP_PROCESS_CODE_MEMORY_ALLOWED.bits()) == 0 {
                return Err(kernel_result::INVALID_MEM_STATE);
            }
            cur = block.end_address();
        }
        self.backend.unmap(dst, pages_count)?;
        self.backend
            .reprotect(src, pages_count, KMemoryPermission::READ_AND_WRITE)?;
        self.block_manager.set_block_state(
            src,
            pages_count,
            KMemoryPermission::READ_AND_WRITE,
            src_state,
            MemoryAttribute::NONE,
        );
        self.block_manager.set_block_state(
            dst,
            pages_count,
            KMemoryPermission::NONE,
            MemoryState::UNMAPPED,
            MemoryAttribute::NONE,
        );
        Ok(())
    }

    /// Changes the permission of `[address, address + pages*page)` (which must
    /// all currently have `state_expected`) to `permission`.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the state does not match,
    /// or a backend error.
    fn reprotect(
        &mut self,
        address: u64,
        pages_count: u64,
        state_expected: MemoryState,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        let size = pages_count * PAGE_SIZE;
        if !self.range_has_state(address, size, state_expected) {
            return Err(kernel_result::INVALID_MEM_STATE);
        }
        self.backend.reprotect(address, pages_count, permission)?;
        self.block_manager.set_block_state(
            address,
            pages_count,
            permission,
            state_expected,
            MemoryAttribute::NONE,
        );
        Ok(())
    }

    /// Sets the permission of `[address, address + size)` to `permission`,
    /// preserving each block's state and attributes (`svcSetMemoryPermission`).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not fully
    /// mapped, or a backend error.
    fn set_memory_permission(
        &mut self,
        address: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ResultCode> {
        if !self.range_fully_mapped(address, size) {
            return Err(kernel_result::INVALID_MEM_STATE);
        }
        let pages_count = size / PAGE_SIZE;
        self.backend.reprotect(address, pages_count, permission)?;
        self.block_manager
            .insert_block_with(address, pages_count, |block| block.permission = permission);
        Ok(())
    }

    /// Applies `value` (masked by `mask`) to the attributes of
    /// `[address, address + size)` (`svcSetMemoryAttribute`).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the range is not fully
    /// mapped.
    fn set_memory_attribute(
        &mut self,
        address: u64,
        size: u64,
        mask: MemoryAttribute,
        value: MemoryAttribute,
    ) -> Result<(), ResultCode> {
        if !self.range_fully_mapped(address, size) {
            return Err(kernel_result::INVALID_MEM_STATE);
        }
        let pages_count = size / PAGE_SIZE;
        self.block_manager
            .insert_block_with(address, pages_count, |block| {
                block.attribute = (block.attribute & !mask) | (value & mask);
            });
        Ok(())
    }

    fn unmapped_pages_in(&self, address: u64, size: u64) -> u64 {
        let end_addr = address + size;
        let mut pages = 0u64;
        self.block_manager
            .for_each_block_in(address, end_addr, |seg_start, seg_end, block| {
                if block.state == MemoryState::UNMAPPED {
                    pages += (seg_end - seg_start) / PAGE_SIZE;
                }
                true
            });
        pages
    }

    fn map_physical_memory_fused<F>(
        &mut self,
        address: u64,
        size: u64,
        allocate: F,
    ) -> Result<u64, (ResultCode, Option<KPageList>)>
    where
        F: FnOnce(u64) -> Result<KPageList, ResultCode>,
    {
        let end_addr = address + size;
        let mut inline_spans = [(0u64, 0u64); 8];
        let mut inline_len = 0usize;
        let mut overflow_spans: Vec<(u64, u64)> = Vec::new();
        let mut total_unmapped_pages = 0u64;

        self.block_manager
            .for_each_block_in(address, end_addr, |seg_start, seg_end, block| {
                if block.state == MemoryState::UNMAPPED {
                    let pages = (seg_end - seg_start) / PAGE_SIZE;
                    total_unmapped_pages += pages;
                    if inline_len < inline_spans.len() {
                        inline_spans[inline_len] = (seg_start, pages);
                        inline_len += 1;
                    } else {
                        overflow_spans.push((seg_start, pages));
                    }
                }
                true
            });

        if total_unmapped_pages == 0 {
            return Ok(0);
        }

        let page_list = allocate(total_unmapped_pages).map_err(|err| (err, None))?;
        if inline_len == 1 && overflow_spans.is_empty() {
            let (va, chunk_pages) = inline_spans[0];
            if let Err(err) =
                self.backend
                    .map_fresh_pages(va, &page_list, KMemoryPermission::READ_AND_WRITE)
            {
                return Err((err, Some(page_list)));
            }
            self.block_manager.set_block_state(
                va,
                chunk_pages,
                KMemoryPermission::READ_AND_WRITE,
                MemoryState::HEAP,
                MemoryAttribute::NONE,
            );
            return Ok(total_unmapped_pages);
        }
        let mut cursor = PageListCursor::new(&page_list);
        let all_spans = inline_spans[..inline_len]
            .iter()
            .copied()
            .chain(overflow_spans.iter().copied());

        for (mapped_count, (va, chunk_pages)) in all_spans.enumerate() {
            let sub = cursor.take(chunk_pages);
            if let Err(err) =
                self.backend
                    .map_fresh_pages(va, &sub, KMemoryPermission::READ_AND_WRITE)
            {
                for idx in (0..mapped_count).rev() {
                    let (rva, rpages) = if idx < inline_len {
                        inline_spans[idx]
                    } else {
                        overflow_spans[idx - inline_len]
                    };
                    let _ = self.backend.unmap(rva, rpages);
                    self.block_manager.set_block_state(
                        rva,
                        rpages,
                        KMemoryPermission::NONE,
                        MemoryState::UNMAPPED,
                        MemoryAttribute::NONE,
                    );
                }
                return Err((err, Some(page_list)));
            }
            self.block_manager.set_block_state(
                va,
                chunk_pages,
                KMemoryPermission::READ_AND_WRITE,
                MemoryState::HEAP,
                MemoryAttribute::NONE,
            );
        }
        Ok(total_unmapped_pages)
    }

    fn map_physical_memory(
        &mut self,
        address: u64,
        size: u64,
        page_list: &KPageList,
    ) -> Result<(), ResultCode> {
        let end_addr = address + size;
        let mut inline_spans = [(0u64, 0u64); 8];
        let mut inline_len = 0usize;
        let mut overflow_spans: Vec<(u64, u64)> = Vec::new();

        self.block_manager
            .for_each_block_in(address, end_addr, |seg_start, seg_end, block| {
                if block.state == MemoryState::UNMAPPED {
                    let pages = (seg_end - seg_start) / PAGE_SIZE;
                    if inline_len < inline_spans.len() {
                        inline_spans[inline_len] = (seg_start, pages);
                        inline_len += 1;
                    } else {
                        overflow_spans.push((seg_start, pages));
                    }
                }
                true
            });

        let mut cursor = PageListCursor::new(page_list);
        let all_spans = inline_spans[..inline_len]
            .iter()
            .copied()
            .chain(overflow_spans.iter().copied());
        for (mapped_count, (va, chunk_pages)) in all_spans.enumerate() {
            let sub = cursor.take(chunk_pages);
            if let Err(err) =
                self.backend
                    .map_fresh_pages(va, &sub, KMemoryPermission::READ_AND_WRITE)
            {
                for idx in (0..mapped_count).rev() {
                    let (rva, rpages) = if idx < inline_len {
                        inline_spans[idx]
                    } else {
                        overflow_spans[idx - inline_len]
                    };
                    let _ = self.backend.unmap(rva, rpages);
                    self.block_manager.set_block_state(
                        rva,
                        rpages,
                        KMemoryPermission::NONE,
                        MemoryState::UNMAPPED,
                        MemoryAttribute::NONE,
                    );
                }
                return Err(err);
            }
            self.block_manager.set_block_state(
                va,
                chunk_pages,
                KMemoryPermission::READ_AND_WRITE,
                MemoryState::HEAP,
                MemoryAttribute::NONE,
            );
        }
        Ok(())
    }

    fn unmap_physical_memory(&mut self, address: u64, size: u64) -> Result<KPageList, ResultCode> {
        self.unmap_physical_memory_with_count(address, size)
            .map(|(freed, _)| freed)
    }

    fn unmap_physical_memory_with_count(
        &mut self,
        address: u64,
        size: u64,
    ) -> Result<(KPageList, u64), ResultCode> {
        let end_addr = address + size;
        let mut inline_spans = [(0u64, 0u64); 8];
        let mut inline_len = 0usize;
        let mut overflow_spans: Vec<(u64, u64)> = Vec::new();
        let mut heap_pages = 0u64;
        let mut invalid = false;

        self.block_manager
            .for_each_block_in(address, end_addr, |seg_start, seg_end, block| {
                if block.state == MemoryState::HEAP {
                    if block.attribute != MemoryAttribute::NONE {
                        invalid = true;
                        return false;
                    }
                    let pages = (seg_end - seg_start) / PAGE_SIZE;
                    heap_pages += pages;
                    if inline_len < inline_spans.len() {
                        inline_spans[inline_len] = (seg_start, pages);
                        inline_len += 1;
                    } else {
                        overflow_spans.push((seg_start, pages));
                    }
                } else if block.state != MemoryState::UNMAPPED {
                    invalid = true;
                    return false;
                }
                true
            });

        if invalid {
            return Err(kernel_result::INVALID_MEM_STATE);
        }

        let mut freed = KPageList::new();
        if heap_pages == 0 {
            return Ok((freed, 0));
        }

        let all_spans = inline_spans[..inline_len]
            .iter()
            .copied()
            .chain(overflow_spans.iter().copied());
        for (va, chunk_pages) in all_spans {
            for node in self.backend.get_physical_regions(va, chunk_pages).nodes() {
                freed.add_range(node.address, node.pages_count);
            }
            self.backend.unmap(va, chunk_pages)?;
            self.block_manager.set_block_state(
                va,
                chunk_pages,
                KMemoryPermission::NONE,
                MemoryState::UNMAPPED,
                MemoryAttribute::NONE,
            );
        }
        Ok((freed, heap_pages))
    }

    /// Returns `true` if every block overlapping `[address, address + size)` is
    /// currently unmapped.
    #[must_use]
    fn is_unmapped(&self, address: u64, size: u64) -> bool {
        self.range_has_state(address, size, MemoryState::UNMAPPED)
    }

    /// Validates that every block overlapping `[address, address + size)` is
    /// uniform and satisfies the masked `expect`ations, returning the common
    /// `(state, permission, attribute)` on success (with the ignored attribute
    /// bits cleared). Mirrors C# `KPageTableBase.CheckRange`.
    ///
    /// A block matches when `(state & state_mask) == state_expected`,
    /// `(permission & perm_mask) == perm_expected`, and
    /// `(attribute & attr_mask) == attr_expected`; in addition every block must
    /// share the first block's state/permission and, ignoring `attr_ignore`,
    /// its attributes. (Unlike the C# original, the masks are checked on every
    /// block including a single-block range, which the C# loop skips.)
    fn check_range(
        &self,
        address: u64,
        size: u64,
        expect: &RangeExpectation,
    ) -> Option<(MemoryState, KMemoryPermission, MemoryAttribute)> {
        if size == 0 {
            return None;
        }
        let end = address + size;
        let first = self.block_manager.find_block(address)?;
        let (first_state, first_perm, first_attr) =
            (first.state, first.permission, first.attribute);

        let mut current = address;
        while current < end {
            let block = self.block_manager.find_block(current)?;
            if (block.state.bits() & expect.state_mask) != expect.state_expected
                || (block.permission.bits() & expect.perm_mask) != expect.perm_expected
                || (block.attribute.bits() & expect.attr_mask) != expect.attr_expected
                || block.state != first_state
                || block.permission != first_perm
                || (first_attr.bits() | expect.attr_ignore)
                    != (block.attribute.bits() | expect.attr_ignore)
            {
                return None;
            }
            current = block.end_address();
        }
        Some((
            first_state,
            first_perm,
            MemoryAttribute::from_bits_truncate(first_attr.bits() & !expect.attr_ignore),
        ))
    }

    /// Returns `true` if every block overlapping the range has `expected` state.
    fn range_has_state(&self, address: u64, size: u64, expected: MemoryState) -> bool {
        if size == 0 {
            return true;
        }
        let end = address + size;
        let mut current = address;
        while current < end {
            let Some(block) = self.block_manager.find_block(current) else {
                return false;
            };
            if block.state != expected {
                return false;
            }
            current = block.end_address();
        }
        true
    }

    const fn can_contain(&self, address: u64, size: u64, state: MemoryState) -> bool {
        layout_can_contain(&self.layout, address, size, state)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        KMemoryPermission, KPageList, KPageTable, MemoryAttribute, MemoryState, NullBackend,
        PAGE_SIZE,
    };
    use crate::memory::address_space::{
        AddressSpaceConfig, AddressSpaceType, create_user_address_space,
    };

    fn make_table() -> KPageTable {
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
        let layout = create_user_address_space(&cfg).unwrap();
        KPageTable::new(layout, Box::new(NullBackend))
    }

    fn three_pages(base: u64) -> KPageList {
        let mut list = KPageList::new();
        list.add_range(base, 3);
        list
    }

    #[test]
    fn map_then_query_then_unmap() {
        let mut table = make_table();
        let heap_base = table.layout().heap_region_start;

        assert_eq!(table.query_memory(heap_base).state, MemoryState::UNMAPPED);
        assert!(table.is_unmapped(heap_base, 0x3000));

        table
            .map_pages(
                heap_base,
                &three_pages(0x8010_0000),
                MemoryState::HEAP,
                KMemoryPermission::READ_AND_WRITE,
            )
            .unwrap();

        let info = table.query_memory(heap_base);
        assert_eq!(info.state, MemoryState::HEAP);
        assert_eq!(info.permission, KMemoryPermission::READ_AND_WRITE);
        assert_eq!(info.size, 0x3000);
        assert!(!table.is_unmapped(heap_base, 0x3000));

        table.unmap_pages(heap_base, 3, MemoryState::HEAP).unwrap();
        assert_eq!(table.query_memory(heap_base).state, MemoryState::UNMAPPED);
    }

    #[test]
    fn set_permission_and_attribute() {
        let mut table = make_table();
        let heap_base = table.layout().heap_region_start;
        table
            .map_pages(
                heap_base,
                &three_pages(0x8010_0000),
                MemoryState::HEAP,
                KMemoryPermission::READ_AND_WRITE,
            )
            .unwrap();

        table
            .set_memory_permission(heap_base, 0x3000, KMemoryPermission::READ)
            .unwrap();
        assert_eq!(
            table.query_memory(heap_base).permission,
            KMemoryPermission::READ
        );
        // State is preserved across a permission change.
        assert_eq!(table.query_memory(heap_base).state, MemoryState::HEAP);

        table
            .set_memory_attribute(
                heap_base,
                0x3000,
                MemoryAttribute::BORROWED,
                MemoryAttribute::BORROWED,
            )
            .unwrap();
        assert!(
            table
                .query_memory(heap_base)
                .attribute
                .contains(MemoryAttribute::BORROWED)
        );

        // Operating on an unmapped range is rejected.
        assert!(
            table
                .set_memory_permission(
                    table.layout().stack_region_start,
                    0x1000,
                    KMemoryPermission::READ
                )
                .is_err()
        );
    }

    #[test]
    fn map_rejects_wrong_region_for_state() {
        let mut table = make_table();
        // Heap state at the code address is outside the heap region -> rejected.
        let result = table.map_pages(
            0x800_0000,
            &three_pages(0x8010_0000),
            MemoryState::HEAP,
            KMemoryPermission::READ_AND_WRITE,
        );
        assert!(result.is_err());
    }

    #[test]
    fn map_rejects_already_mapped() {
        let mut table = make_table();
        let heap_base = table.layout().heap_region_start;
        table
            .map_pages(
                heap_base,
                &three_pages(0x8010_0000),
                MemoryState::HEAP,
                KMemoryPermission::READ_AND_WRITE,
            )
            .unwrap();
        // Mapping over the same range again must fail (not unmapped).
        assert!(
            table
                .map_pages(
                    heap_base,
                    &three_pages(0x8020_0000),
                    MemoryState::HEAP,
                    KMemoryPermission::READ_AND_WRITE,
                )
                .is_err()
        );
    }

    /// A page-table backend that records the `va -> pa` mapping, mirroring what
    /// the real host-mapped backend tracks. Lets the aliasing operations recover
    /// physical pages without a host reservation.
    #[derive(Debug, Default)]
    struct TrackingBackend {
        map: std::collections::BTreeMap<u64, u64>,
    }

    impl super::PageTableBackend for TrackingBackend {
        fn map_pages(
            &mut self,
            va: u64,
            page_list: &KPageList,
            _permission: KMemoryPermission,
        ) -> Result<(), ryujinx_horizon_common::Result> {
            let mut current = va;
            for node in page_list.nodes() {
                for i in 0..node.pages_count {
                    self.map
                        .insert(current, node.address + i * super::PAGE_SIZE);
                    current += super::PAGE_SIZE;
                }
            }
            Ok(())
        }
        fn unmap(
            &mut self,
            va: u64,
            pages_count: u64,
        ) -> Result<(), ryujinx_horizon_common::Result> {
            for i in 0..pages_count {
                self.map.remove(&(va + i * super::PAGE_SIZE));
            }
            Ok(())
        }
        fn reprotect(
            &mut self,
            _va: u64,
            _pages_count: u64,
            _permission: KMemoryPermission,
        ) -> Result<(), ryujinx_horizon_common::Result> {
            Ok(())
        }
        fn get_physical_regions(&self, va: u64, pages_count: u64) -> KPageList {
            let mut list = KPageList::new();
            for i in 0..pages_count {
                if let Some(&pa) = self.map.get(&(va + i * super::PAGE_SIZE)) {
                    list.add_range(pa, 1);
                }
            }
            list
        }
    }

    fn tracked_table() -> KPageTable {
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
        let layout = create_user_address_space(&cfg).unwrap();
        KPageTable::new(layout, Box::new(TrackingBackend::default()))
    }

    #[test]
    fn map_memory_aliases_into_stack_then_unmaps() {
        let mut table = tracked_table();
        let heap_base = table.layout().heap_region_start;
        let stack_base = table.layout().stack_region_start;

        // Map three heap pages backed by physical pages 0x4000_0000.
        let mut pages = KPageList::new();
        pages.add_range(0x4000_0000, 3);
        table
            .map_pages(
                heap_base,
                &pages,
                MemoryState::HEAP,
                KMemoryPermission::READ_AND_WRITE,
            )
            .unwrap();

        // svcMapMemory: alias the heap range into the stack region.
        table.map_memory(stack_base, heap_base, 0x3000).unwrap();

        // The source is borrowed: state preserved, permission revoked.
        let src = table.query_memory(heap_base);
        assert_eq!(src.state, MemoryState::HEAP);
        assert_eq!(src.permission, KMemoryPermission::NONE);
        assert!(src.attribute.contains(MemoryAttribute::BORROWED));
        // The destination is a read-write Stack alias.
        let dst = table.query_memory(stack_base);
        assert_eq!(dst.state, MemoryState::STACK);
        assert_eq!(dst.permission, KMemoryPermission::READ_AND_WRITE);
        // Both virtual ranges map the very same physical pages.
        let src_phys = table
            .inner
            .lock()
            .unwrap()
            .backend
            .get_physical_regions(heap_base, 3);
        let dst_phys = table
            .inner
            .lock()
            .unwrap()
            .backend
            .get_physical_regions(stack_base, 3);
        assert_eq!(src_phys.pages_count(), 3);
        assert_eq!(src_phys, dst_phys);

        // svcUnmapMemory reverses both sides.
        table.unmap_memory(stack_base, heap_base, 0x3000).unwrap();
        assert_eq!(table.query_memory(stack_base).state, MemoryState::UNMAPPED);
        let restored = table.query_memory(heap_base);
        assert_eq!(restored.permission, KMemoryPermission::READ_AND_WRITE);
        assert!(!restored.attribute.contains(MemoryAttribute::BORROWED));
        assert!(
            table
                .inner
                .lock()
                .unwrap()
                .backend
                .get_physical_regions(stack_base, 3)
                .is_empty()
        );
    }

    #[test]
    fn borrow_transfer_memory_marks_source_borrowed_and_returns_its_pages() {
        let mut table = tracked_table();
        let heap_base = table.layout().heap_region_start;

        // Heap is a transfer-memory-allowed, read-write state.
        let mut pages = KPageList::new();
        pages.add_range(0x4000_0000, 2);
        table
            .map_pages(
                heap_base,
                &pages,
                MemoryState::HEAP,
                KMemoryPermission::READ_AND_WRITE,
            )
            .unwrap();

        // svcCreateTransferMemory borrows the range at the requested permission.
        let donated = table
            .borrow_transfer_memory(heap_base, 0x2000, KMemoryPermission::READ)
            .unwrap();
        assert_eq!(donated.pages_count(), 2);
        assert_eq!(donated, pages);

        let info = table.query_memory(heap_base);
        assert_eq!(info.state, MemoryState::HEAP, "state preserved");
        assert_eq!(
            info.permission,
            KMemoryPermission::READ,
            "reprotected to the borrow permission"
        );
        assert!(info.attribute.contains(MemoryAttribute::BORROWED));

        // An unmapped range cannot be borrowed.
        let stack_base = table.layout().stack_region_start;
        assert!(
            table
                .borrow_transfer_memory(stack_base, 0x1000, KMemoryPermission::READ)
                .is_err()
        );

        // Unborrowing restores RW + NONE and lets the same range be borrowed again.
        table.unborrow_transfer_memory(heap_base, 0x2000).unwrap();
        let restored = table.query_memory(heap_base);
        assert_eq!(restored.permission, KMemoryPermission::READ_AND_WRITE);
        assert_eq!(restored.attribute, MemoryAttribute::NONE);
        assert!(
            table
                .borrow_transfer_memory(heap_base, 0x2000, KMemoryPermission::NONE)
                .is_ok()
        );
    }

    #[test]
    fn map_memory_rejects_unmapped_or_wrong_state_source() {
        let mut table = tracked_table();
        let stack_base = table.layout().stack_region_start;
        let heap_base = table.layout().heap_region_start;
        // Source is unmapped -> rejected.
        assert!(table.map_memory(stack_base, heap_base, 0x3000).is_err());
    }

    #[test]
    fn map_memory_refuses_bookkeeping_only_backend() {
        // The NullBackend tracks no physical mapping, so aliasing must fail
        // rather than silently set up a bookkeeping-only (non-backed) alias.
        let mut table = make_table();
        let heap_base = table.layout().heap_region_start;
        let stack_base = table.layout().stack_region_start;
        table
            .map_pages(
                heap_base,
                &three_pages(0x4000_0000),
                MemoryState::HEAP,
                KMemoryPermission::READ_AND_WRITE,
            )
            .unwrap();
        assert_eq!(
            table.map_memory(stack_base, heap_base, 0x3000),
            Err(ryujinx_horizon_common::kernel_result::INVALID_MEM_RANGE)
        );
    }

    #[test]
    fn unmap_pages_returns_freed_physical_pages() {
        let mut table = tracked_table();
        let heap_base = table.layout().heap_region_start;
        let mut pages = KPageList::new();
        pages.add_range(0x4000_0000, 3);
        table
            .map_pages(
                heap_base,
                &pages,
                MemoryState::HEAP,
                KMemoryPermission::READ_AND_WRITE,
            )
            .unwrap();
        let freed = table.unmap_pages(heap_base, 3, MemoryState::HEAP).unwrap();
        assert_eq!(freed.pages_count(), 3);
        assert_eq!(freed.nodes()[0].address, 0x4000_0000);
    }

    #[test]
    fn find_free_code_region_skips_tls_and_stack_regions_in_64bit() {
        let mut table = tracked_table();
        let layout = *table.layout();
        // Fill the entire initial code region so dynamic NRO placement must
        // search beyond `code_region_end`.
        let code_pages = (layout.code_region_end - layout.code_region_start) / PAGE_SIZE;
        let mut pages = KPageList::new();
        pages.add_range(layout.code_region_start, code_pages);
        table
            .map_pages(
                layout.code_region_start,
                &pages,
                MemoryState::CODE_STATIC,
                KMemoryPermission::READ_AND_EXECUTE,
            )
            .unwrap();

        let va = table
            .find_free_code_region(0x40_0000, 0x4000)
            .expect("free code region outside reserved sub-regions");
        assert!(
            va >= layout.tls_io_region_end || va + 0x40_0000 <= layout.tls_io_region_start,
            "NRO code VA {va:#x} must not collide with TLS/IO [{:#x}, {:#x})",
            layout.tls_io_region_start,
            layout.tls_io_region_end
        );
        assert!(
            va >= layout.stack_region_end || va + 0x40_0000 <= layout.stack_region_start,
            "NRO code VA {va:#x} must not collide with stack [{:#x}, {:#x})",
            layout.stack_region_start,
            layout.stack_region_end
        );
    }

    #[test]
    fn find_free_tls_region_skips_occupied_pages_and_wraps() {
        let mut table = tracked_table();
        let tls_start = table.layout().tls_io_region_start;
        let tls_end = table.layout().tls_io_region_end;

        // Occupy the page at `tls_start + 0x1000..tls_start + 0x4000` (e.g. a
        // shared/code mapping inside the TLS/IO window).
        table
            .map_pages(
                tls_start + 0x1000,
                &three_pages(0x5000_0000),
                MemoryState::THREAD_LOCAL,
                KMemoryPermission::READ_AND_WRITE,
            )
            .unwrap();

        // Hinting at the occupied page skips past all three occupied pages.
        let found = table
            .find_free_tls_region(tls_start + 0x1000, 1, tls_end)
            .expect("free TLS page after occupied range");
        assert_eq!(found, tls_start + 0x4000);

        // Hinting past the end wraps back around to the free first page.
        let wrapped = table
            .find_free_tls_region(tls_start + 0x4000, 1, tls_start + 0x4000)
            .expect("wrapped free TLS page");
        assert_eq!(wrapped, tls_start);
    }

    #[test]
    fn map_physical_memory_fused_handles_gaps_and_shared_clone() {
        let mut table = tracked_table();
        let mut clone = table.shared_clone();
        let alias = table.layout().alias_region_start;

        // Pre-map the middle 2 pages at alias + 2..4.
        let mut mid = KPageList::new();
        mid.add_range(0x8000_0000, 2);
        table
            .map_physical_memory(alias + 2 * PAGE_SIZE, 2 * PAGE_SIZE, &mid)
            .unwrap();

        // Fused map over 6 pages via the shared clone only allocates the 4 unmapped gap pages.
        let mut requested_pages = 0u64;
        let mapped = clone
            .map_physical_memory_fused(alias, 6 * PAGE_SIZE, |pages| {
                requested_pages = pages;
                let mut list = KPageList::new();
                list.add_range(0x9000_0000, pages);
                Ok(list)
            })
            .unwrap();
        assert_eq!(requested_pages, 4);
        assert_eq!(mapped, 4);
        assert_eq!(table.unmapped_pages_in(alias, 6 * PAGE_SIZE), 0);
        assert_eq!(table.query_memory(alias).state, MemoryState::HEAP);

        // Mapping again allocates zero pages and skips the allocator closure.
        let second = clone
            .map_physical_memory_fused(alias, 6 * PAGE_SIZE, |_| {
                panic!("allocator must not be called when range is already mapped")
            })
            .unwrap();
        assert_eq!(second, 0);

        // Single-pass unmap returns all 6 physical pages and marks range unmapped.
        let (freed, count) = table
            .unmap_physical_memory_with_count(alias, 6 * PAGE_SIZE)
            .unwrap();
        assert_eq!(count, 6);
        assert_eq!(freed.pages_count(), 6);
        assert_eq!(clone.query_memory(alias).state, MemoryState::UNMAPPED);
    }
}
