// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Dirty-page tracking for GPU synchronization.
//!
//! This module provides a system for tracking which pages of virtual memory
//! have been written to, enabling efficient synchronization between the CPU
//! and GPU. The design closely follows the C# `Ryujinx.Memory.Tracking`
//! namespace.
//!
//! The key types are:
//! - [`MemoryTracking`]: Root manager that coordinates all tracking state.
//! - [`RegionHandle`]: Tracks a single contiguous virtual region.
//! - [`MultiRegionHandle`]: Bitmap-backed granular tracking over a large region.
//! - [`SmartMultiRegionHandle`]: Lazy on-demand handle creation.
//! - `VirtualRegion`: Internal split region stored in a non-overlapping list.

mod bitmap;
mod concurrent_bitmap;
mod flags;
mod multi_region_handle;
mod region_handle;
mod signals;
mod smart_multi_region_handle;
mod virtual_region;

pub use bitmap::BitMap;
pub use concurrent_bitmap::{BitmapWatcher, ConcurrentBitmap};
pub use flags::RegionFlags;
pub use multi_region_handle::{FAULT_PAGE_RING_CAP, MultiRegionHandle};
pub use region_handle::{RegionHandle, SubPageDecision, SubPageEmulateOutcome, SubPageHandler};
pub use signals::{PreciseRegionSignal, RegionSignal};
pub use smart_multi_region_handle::SmartMultiRegionHandle;

use parking_lot::{ReentrantMutex, ReentrantMutexGuard, RwLock};
use std::cell::{Cell, RefCell};
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use crate::enums::MemoryPermission;
use region_handle::RegionHandleState;
use virtual_region::{FastSignalOutcome, PreciseHandlesSnapshot, VirtualRegion};

/// Small stack-backed buffer that avoids heap allocation for up to `N` items,
/// spilling transparently to a `Vec<T>` when exceeded.
pub(crate) struct InlineBuf<T, const N: usize> {
    inline: [Option<T>; N],
    inline_len: usize,
    spill: Vec<T>,
}

impl<T, const N: usize> InlineBuf<T, N> {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            inline: [const { None }; N],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.inline_len + self.spill.len()
    }

    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.inline_len == 0
    }

    #[inline]
    pub(crate) fn push(&mut self, value: T) {
        if self.inline_len < N {
            self.inline[self.inline_len] = Some(value);
            self.inline_len += 1;
        } else {
            self.spill.push(value);
        }
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        self.inline[..self.inline_len]
            .iter()
            .filter_map(Option::as_ref)
            .chain(self.spill.iter())
    }
}

impl<T, const N: usize> IntoIterator for InlineBuf<T, N> {
    type Item = T;
    type IntoIter = std::iter::Chain<
        std::iter::Flatten<std::iter::Take<std::array::IntoIter<Option<T>, N>>>,
        std::vec::IntoIter<T>,
    >;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.inline
            .into_iter()
            .take(self.inline_len)
            .flatten()
            .chain(self.spill)
    }
}

/// Stack-backed contiguous slice buffer for `Copy` items that avoids heap
/// allocation for up to `N` items and spills into a `Vec<T>` when exceeded.
pub(crate) struct SmallCopyVec<T: Copy, const N: usize> {
    inline: [T; N],
    len: usize,
    spill: Vec<T>,
}

impl<T: Copy, const N: usize> SmallCopyVec<T, N> {
    #[inline]
    pub(crate) const fn new(default: T) -> Self {
        Self {
            inline: [default; N],
            len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0 && self.spill.is_empty()
    }

    #[inline]
    pub(crate) fn push(&mut self, value: T) {
        if self.spill.is_empty() {
            if self.len < N {
                self.inline[self.len] = value;
                self.len += 1;
                return;
            }
            self.spill.reserve(N * 2);
            self.spill.extend_from_slice(&self.inline);
        }
        self.spill.push(value);
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        if self.spill.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.spill
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        if self.spill.is_empty() {
            &mut self.inline[..self.len]
        } else {
            &mut self.spill
        }
    }
}

/// A protection update that still has to be applied, as
/// `(address, size, permission, guest)`.
pub type ReprotectUpdate = (u64, u64, MemoryPermission, bool);

/// Internal alias for batched reprotection updates.
type PendingReprotect = ReprotectUpdate;

/// The protection updates of one memory event. Up to `N` of them live on the
/// stack, so that guest write faults and single-handle arm/clear calls stay
/// off the heap.
pub(crate) struct InlinePending<const N: usize>(SmallCopyVec<PendingReprotect, N>);

impl<const N: usize> InlinePending<N> {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self(SmallCopyVec::new((0, 0, MemoryPermission::NONE, false)))
    }

    /// Adds the update of one region, if its protection changes at all.
    #[inline]
    pub(crate) fn add(&mut self, update: Option<PendingReprotect>) {
        if let Some(update) = update {
            self.0.push(update);
        }
    }

    /// Applies the updates like [`flush_batched_reprotects`].
    ///
    /// Caller MUST hold `tracking.tracking_lock`.
    #[inline]
    pub(crate) fn flush(mut self, tracking: &MemoryTrackingInner) {
        apply_batched_reprotects(tracking, self.0.as_mut_slice());
    }
}

/// Action invoked for each modified sub-region.
pub type ModifiedAction = dyn Fn(u64, u64) + Send + Sync;

/// The memory access a `pre_action` is running for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackedAccess {
    /// First accessed address.
    pub address: u64,
    /// Access size in bytes (always `1` for guest page faults).
    pub size: u64,
    /// Whether the access is a write.
    pub write: bool,
    /// `true` for a guest page fault, `false` for a software host access.
    pub guest: bool,
}

thread_local! {
    /// Access whose `pre_action`s this thread is currently running.
    static CURRENT_ACCESS: Cell<Option<TrackedAccess>> = const { Cell::new(None) };
}

/// The access that triggered the `pre_action` running on this thread, if any.
///
/// Lets a flush callback tell a genuine readback from an access that merely
/// shares a page with the flushed bytes (diagnostics).
#[must_use]
pub fn current_tracked_access() -> Option<TrackedAccess> {
    CURRENT_ACCESS.with(Cell::get)
}

/// Trait for the memory manager that tracking delegates reprotection to.
///
/// Corresponds to the subset of `IVirtualMemoryManager` used by `MemoryTracking`.
pub trait TrackableMemory: Send + Sync {
    /// Check if a virtual address range is mapped.
    fn is_range_mapped(&self, va: u64, size: u64) -> bool;
    /// Reprotect a virtual memory region for tracking.
    fn tracking_reprotect(&self, va: u64, size: u64, permission: MemoryPermission, guest: bool);
}

/// Most regions that one guest write fault makes writable: the one that was written, and
/// those behind it (see [`VirtualRegionList::signal_writes_ahead`]).
///
/// Batching up to 64 contiguous dirty-ahead regions (256 KiB) across macOS, Linux, and
/// Windows cuts sequential write-fault `mprotect` / `VirtualProtect` syscalls and TLB
/// shootdowns by up to 4x.
const MAX_WRITE_FAULT_REGIONS: usize = 64;

/// Most bytes of those regions.
const MAX_WRITE_FAULT_SIZE: u64 = (MAX_WRITE_FAULT_REGIONS as u64) * 4096;

/// Process-unique monotonic ID generator for [`MemoryTrackingInner`] so
/// per-thread host-region caches never alias across distinct tracking instances.
static NEXT_TRACKING_ID: AtomicU64 = AtomicU64::new(1);

/// Monotonic counter bumped after any [`MemoryTracking::virtual_memory_event`]
/// processes a tracked write (`write == true`), allowing O(1) BDA idle skip
/// checks to detect write faults to clean pages of volatile-mixed buffers
/// whose one-shot `dirty_watcher` is unarmed.
static GLOBAL_WRITE_FAULT_GEN: AtomicU64 = AtomicU64::new(1);

/// Current global tracked write-fault generation counter.
#[inline]
#[must_use]
pub fn global_write_fault_gen() -> u64 {
    GLOBAL_WRITE_FAULT_GEN.load(Ordering::Acquire)
}

/// Number of direct-mapped slots in the per-thread host precise-event cache.
const HOST_PRECISE_CACHE_LEN: usize = 256;
const _: () = assert!(HOST_PRECISE_CACHE_LEN == 256);

/// Parameters of a host-side (`guest == false`) `precise == true` memory event.
#[derive(Clone, Copy)]
struct HostPreciseEvent {
    address: u64,
    size: u64,
    write: bool,
    exempt_id: Option<i32>,
}

/// One direct-mapped slot caching the unique host [`VirtualRegion`] (and its
/// sole [`RegionHandleState`] when unshared) covering `[start, end)` at
/// generation `regions_gen`.
///
/// Holds only [`Weak`] references so thread-local caches never extend handle or
/// [`MemoryTrackingInner`] lifetimes.
struct HostPreciseCacheEntry {
    tracking_id: u64,
    regions_gen: u64,
    start: u64,
    end: u64,
    region: Option<Weak<VirtualRegion>>,
    sole_handle: Option<Weak<RegionHandleState>>,
}

impl HostPreciseCacheEntry {
    const EMPTY: Self = Self {
        tracking_id: 0,
        regions_gen: u64::MAX,
        start: 0,
        end: 0,
        region: None,
        sole_handle: None,
    };
}

thread_local! {
    /// Per-thread direct-mapped cache of single host `VirtualRegion`s for
    /// lock-free `precise == true, guest == false` dispatch (e.g. GPU report /
    /// counter writes landing inside a tracked buffer pool).
    static HOST_PRECISE_CACHE: RefCell<[HostPreciseCacheEntry; HOST_PRECISE_CACHE_LEN]> =
        const { RefCell::new([const { HostPreciseCacheEntry::EMPTY }; HOST_PRECISE_CACHE_LEN]) };
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn host_precise_cache_slot(address: u64, page_shift: u32) -> usize {
    const SHIFT: u32 = 64 - HOST_PRECISE_CACHE_LEN.trailing_zeros();
    ((address >> page_shift).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> SHIFT) as usize
}

/// RAII guard keeping `MemoryTrackingInner::host_regions_gen` odd while
/// `virtual_regions.write()` mutates the host region list.
struct HostRegionsGenGuard<'a>(&'a AtomicU64);

impl<'a> HostRegionsGenGuard<'a> {
    #[inline]
    fn enter(regions_gen: &'a AtomicU64) -> Self {
        regions_gen.fetch_add(1, Ordering::AcqRel);
        Self(regions_gen)
    }
}

impl Drop for HostRegionsGenGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// The handle that `region` belongs to, unless there are several.
fn sole_handle(region: &VirtualRegion) -> Option<Arc<RegionHandleState>> {
    region.sole_handle()
}

/// Number of L1 pointers in [`HostRegionPageBitmap`] (`1024 * 1 GiB = 1 TiB`
/// of 4 KiB pages, covering the entire 39-bit Switch virtual address space).
const HOST_BITMAP_L1_LEN: usize = 1024;
/// Number of 64-bit atomic words per leaf (`4096 * 64 = 262,144` pages = `1 GiB`
/// at 4 KiB page size, `32 KiB` per lazily allocated leaf).
const HOST_BITMAP_LEAF_WORDS: usize = 4096;
/// Number of pages covered by one leaf (`262,144`).
const HOST_BITMAP_LEAF_PAGES: u64 = (HOST_BITMAP_LEAF_WORDS as u64) * 64;
/// Exclusive upper bound on page index represented in [`HostRegionPageBitmap`].
const HOST_BITMAP_MAX_PAGES: u64 = (HOST_BITMAP_L1_LEN as u64) * HOST_BITMAP_LEAF_PAGES;

type HostRegionLeaf = [AtomicU64; HOST_BITMAP_LEAF_WORDS];

/// Heap-allocates a zeroed [`HostRegionLeaf`] without placing 32 KiB on the stack.
fn alloc_host_bitmap_leaf() -> *mut HostRegionLeaf {
    let mut words = Vec::with_capacity(HOST_BITMAP_LEAF_WORDS);
    words.resize_with(HOST_BITMAP_LEAF_WORDS, || AtomicU64::new(0));
    let boxed: Box<HostRegionLeaf> = words
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("leaf word count equals HOST_BITMAP_LEAF_WORDS"));
    Box::into_raw(boxed)
}

/// Lock-free 2-level sparse 1-bit-per-page presence bitmap for host-tracked
/// `VirtualRegion`s.
///
/// Writers serialize under `MemoryTrackingInner::virtual_regions.write()`, while
/// readers query [`Self::has_any`] lock-free in O(1) without touching
/// `tracking_lock` or `virtual_regions`.
struct HostRegionPageBitmap {
    l1: Box<[AtomicPtr<HostRegionLeaf>; HOST_BITMAP_L1_LEN]>,
    page_shift: u32,
    supported: bool,
}

impl HostRegionPageBitmap {
    fn new(page_size: usize) -> Self {
        let mut slots = Vec::with_capacity(HOST_BITMAP_L1_LEN);
        slots.resize_with(HOST_BITMAP_L1_LEN, || AtomicPtr::new(std::ptr::null_mut()));
        let l1: Box<[AtomicPtr<HostRegionLeaf>; HOST_BITMAP_L1_LEN]> = slots
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("L1 slot count equals HOST_BITMAP_L1_LEN"));
        let supported = page_size.is_power_of_two();
        let page_shift = if supported {
            page_size.trailing_zeros()
        } else {
            0
        };
        Self {
            l1,
            page_shift,
            supported,
        }
    }

    #[inline]
    const fn word_mask(
        word: u64,
        first_word: u64,
        last_word: u64,
        start_page: u64,
        end_page: u64,
    ) -> u64 {
        let lo = if word == first_word {
            start_page & 63
        } else {
            0
        };
        let hi = if word == last_word { end_page & 63 } else { 63 };
        (!0u64 << lo) & (!0u64 >> (63 - hi))
    }

    /// Marks every page intersecting `[va, va + size)` as present.
    ///
    /// Caller MUST hold `virtual_regions.write()`.
    #[allow(clippy::cast_possible_truncation)]
    fn set_range(&self, va: u64, size: u64) {
        if !self.supported || size == 0 {
            return;
        }
        let start_page = va >> self.page_shift;
        if start_page >= HOST_BITMAP_MAX_PAGES {
            return;
        }
        let end_page =
            (va.saturating_add(size - 1) >> self.page_shift).min(HOST_BITMAP_MAX_PAGES - 1);
        let first_word = start_page >> 6;
        let last_word = end_page >> 6;
        let mut word = first_word;
        while word <= last_word {
            let l1_idx = (word >> 12) as usize;
            let w_idx = (word & 0xFFF) as usize;
            let mut ptr = self.l1[l1_idx].load(Ordering::Relaxed);
            if ptr.is_null() {
                ptr = alloc_host_bitmap_leaf();
                self.l1[l1_idx].store(ptr, Ordering::Release);
            }
            let mask = Self::word_mask(word, first_word, last_word, start_page, end_page);
            // SAFETY: `ptr` was allocated by `alloc_host_bitmap_leaf` and lives
            // until `HostRegionPageBitmap::drop`.
            let leaf = unsafe { &*ptr };
            leaf[w_idx].fetch_or(mask, Ordering::Release);
            word += 1;
        }
    }

    /// Clears every page intersecting `[va, va + size)`.
    ///
    /// Caller MUST hold `virtual_regions.write()`.
    #[allow(clippy::cast_possible_truncation)]
    fn clear_range(&self, va: u64, size: u64) {
        if !self.supported || size == 0 {
            return;
        }
        let start_page = va >> self.page_shift;
        if start_page >= HOST_BITMAP_MAX_PAGES {
            return;
        }
        let end_page =
            (va.saturating_add(size - 1) >> self.page_shift).min(HOST_BITMAP_MAX_PAGES - 1);
        let first_word = start_page >> 6;
        let last_word = end_page >> 6;
        let mut word = first_word;
        while word <= last_word {
            let l1_idx = (word >> 12) as usize;
            let ptr = self.l1[l1_idx].load(Ordering::Relaxed);
            if ptr.is_null() {
                word = ((l1_idx as u64) + 1) << 12;
                continue;
            }
            let w_idx = (word & 0xFFF) as usize;
            let mask = Self::word_mask(word, first_word, last_word, start_page, end_page);
            // SAFETY: `ptr` was allocated by `alloc_host_bitmap_leaf` and lives
            // until `HostRegionPageBitmap::drop`.
            let leaf = unsafe { &*ptr };
            leaf[w_idx].fetch_and(!mask, Ordering::Release);
            word += 1;
        }
    }

    /// Lock-free O(1) check for whether any page in `[va, va + size)` may have
    /// a host-tracked `VirtualRegion`.
    ///
    /// Conservatively returns `true` for addresses at or above `1 TiB` (or
    /// unsupported non-power-of-two page sizes) so callers never miss a region.
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn has_any(&self, va: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        if !self.supported {
            return true;
        }
        let start_page = va >> self.page_shift;
        let end_page = va.saturating_add(size - 1) >> self.page_shift;
        if end_page >= HOST_BITMAP_MAX_PAGES {
            return true;
        }
        if start_page == end_page {
            let l1_idx = (start_page >> 18) as usize;
            let ptr = self.l1[l1_idx].load(Ordering::Acquire);
            if ptr.is_null() {
                return false;
            }
            let w_idx = ((start_page >> 6) & 0xFFF) as usize;
            let bit = 1u64 << (start_page & 63);
            // SAFETY: Non-null `ptr` was stored with `Ordering::Release` after
            // leaf initialization and stays valid until `Drop`.
            let leaf = unsafe { &*ptr };
            return (leaf[w_idx].load(Ordering::Acquire) & bit) != 0;
        }
        let first_word = start_page >> 6;
        let last_word = end_page >> 6;
        let mut word = first_word;
        while word <= last_word {
            let l1_idx = (word >> 12) as usize;
            let ptr = self.l1[l1_idx].load(Ordering::Acquire);
            if ptr.is_null() {
                word = ((l1_idx as u64) + 1) << 12;
                continue;
            }
            let w_idx = (word & 0xFFF) as usize;
            let mask = Self::word_mask(word, first_word, last_word, start_page, end_page);
            // SAFETY: Non-null `ptr` was stored with `Ordering::Release` after
            // leaf initialization and stays valid until `Drop`.
            let leaf = unsafe { &*ptr };
            if (leaf[w_idx].load(Ordering::Acquire) & mask) != 0 {
                return true;
            }
            word += 1;
        }
        false
    }
}

impl Drop for HostRegionPageBitmap {
    fn drop(&mut self) {
        for slot in &mut *self.l1 {
            let ptr = *slot.get_mut();
            if !ptr.is_null() {
                // SAFETY: Each non-null leaf pointer was created via
                // `alloc_host_bitmap_leaf` (`Box::into_raw`) and is freed once.
                drop(unsafe { Box::from_raw(ptr) });
            }
        }
    }
}

/// A sorted list of non-overlapping virtual regions.
///
/// Mirrors the subset of C# `NonOverlappingRangeList<VirtualRegion>` the
/// tracking uses (`FindOverlaps*`, `GetOrAddRegions`, `Remove`), backed by a
/// sorted `Vec` instead of the C# array + linked neighbor pointers.
struct VirtualRegionList {
    regions: Vec<Arc<VirtualRegion>>,
}

impl VirtualRegionList {
    const fn new() -> Self {
        Self {
            regions: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.regions.len()
    }

    /// Fast O(log N) existence check for any virtual region overlapping `[address, address + size)`.
    fn has_overlap(&self, address: u64, size: u64) -> bool {
        let end = address.saturating_add(size);
        let start = self.regions.partition_point(|r| r.end_address() <= address);
        self.regions
            .get(start)
            .is_some_and(|r| r.address() < end && address < r.end_address())
    }

    /// Borrow the contiguous slice of regions overlapping `[address, address + size)`.
    ///
    /// `self.regions` is maintained sorted and non-overlapping, so binary search
    /// locates the first potential overlap in O(log N) using lock-free atomic
    /// `end_address` reads.
    fn overlaps_slice(&self, address: u64, size: u64) -> &[Arc<VirtualRegion>] {
        let end = address.saturating_add(size);
        let start = self.regions.partition_point(|r| r.end_address() <= address);
        let count = self.regions[start..]
            .iter()
            .take_while(|r| r.address() < end)
            .count();
        &self.regions[start..start + count]
    }

    /// Find all regions overlapping `[address, address + size)` into a
    /// stack-backed buffer (zero heap allocation for up to 8 overlaps).
    ///
    /// Mirrors C# `FindOverlapsAsArray` (the result is an owned snapshot so
    /// no list lock is held while regions are signalled).
    fn find_overlaps_inline(&self, address: u64, size: u64) -> InlineBuf<Arc<VirtualRegion>, 8> {
        let mut result = InlineBuf::new();
        for region in self.overlaps_slice(address, size) {
            result.push(Arc::clone(region));
        }
        result
    }

    /// Marks the write-protected regions directly behind `written`, which the guest just
    /// wrote to, as written too, and adds their protection updates to `pending`. That
    /// spares the guest a fault for each if it goes on to write to them.
    ///
    /// Stops at the first one that has any other handle than those of the multi-region
    /// handle that `written` belongs to, that has a callback to run first, or that the
    /// guest is not known to write to (see [`RegionHandleState::can_dirty_ahead_with`]).
    ///
    /// Caller MUST hold `tracking_lock` until `pending` was flushed.
    fn signal_writes_ahead(
        &self,
        written: &VirtualRegion,
        pending: &mut InlinePending<MAX_WRITE_FAULT_REGIONS>,
    ) {
        let Some(written_handle) = sole_handle(written) else {
            return;
        };
        let limit = written.address().saturating_add(MAX_WRITE_FAULT_SIZE);
        let mut end = written.end_address();
        let next = self.regions.partition_point(|r| r.address() < end);
        for region in self.regions[next..]
            .iter()
            .take(MAX_WRITE_FAULT_REGIONS - 1)
        {
            if region.address() != end
                || region.end_address() > limit
                || !region.has_permission(MemoryPermission::READ)
                || !sole_handle(region)
                    .is_some_and(|handle| handle.can_dirty_ahead_with(&written_handle))
            {
                break;
            }
            // Changes nothing if a callback was registered meanwhile, which does not take
            // the tracking lock.
            let FastSignalOutcome::Handled(update) = region.try_signal_fast(true, None) else {
                break;
            };
            pending.add(update);
            end = region.end_address();
        }
    }

    /// Clamps a removed region span `[r_start, r_end)` to page-aligned bounds
    /// that do not overlap any surviving neighboring region in `self.regions`.
    fn unclamped_clear_span(
        &self,
        r_start: u64,
        r_end: u64,
        insert_pos: usize,
        page_size: u64,
    ) -> Option<(u64, u64)> {
        if r_start >= r_end || page_size == 0 || !page_size.is_power_of_two() {
            return None;
        }
        let page_mask = page_size - 1;
        let last_page = (r_end - 1) & !page_mask;
        let mut clear_start = r_start & !page_mask;
        let mut clear_end = last_page.saturating_add(page_size);
        if insert_pos > 0 {
            let prev_end = self.regions[insert_pos - 1].end_address();
            if prev_end > 0 && ((prev_end - 1) & !page_mask) == clear_start {
                clear_start = clear_start.saturating_add(page_size);
            }
        }
        if self
            .regions
            .get(insert_pos)
            .is_some_and(|next| (next.address() & !page_mask) == last_page)
        {
            clear_end = last_page;
        }
        (clear_start < clear_end).then_some((clear_start, clear_end - clear_start))
    }

    /// Remove a region from the list.
    ///
    /// Mirrors C# `NonOverlappingRangeList.Remove`. Regions in one list are
    /// sorted and non-overlapping, so binary search by base address locates
    /// the entry in O(log N).
    fn remove(&mut self, region: &VirtualRegion) {
        if let Ok(idx) = self
            .regions
            .binary_search_by_key(&region.address(), |r| r.address())
        {
            self.regions.remove(idx);
        }
    }

    /// Remove a host region from the list and clear its non-shared presence
    /// bits in `bitmap`.
    fn remove_with_bitmap(
        &mut self,
        region: &VirtualRegion,
        page_size: u64,
        bitmap: &HostRegionPageBitmap,
    ) {
        let Ok(idx) = self
            .regions
            .binary_search_by_key(&region.address(), |r| r.address())
        else {
            return;
        };
        let removed = self.regions.remove(idx);
        if let Some((clear_va, clear_size)) =
            self.unclamped_clear_span(removed.address(), removed.end_address(), idx, page_size)
        {
            bitmap.clear_range(clear_va, clear_size);
        }
    }

    /// Remove `removed` (sorted by address) in one pass over the span of the
    /// list that they cover.
    fn remove_sorted(&mut self, removed: &[Arc<VirtualRegion>]) {
        let (Some(first), Some(last)) = (removed.first(), removed.last()) else {
            return;
        };
        let start = self
            .regions
            .partition_point(|r| r.address() < first.address());
        let end = self
            .regions
            .partition_point(|r| r.address() <= last.address());
        let mut next = removed.iter().peekable();
        let kept: Vec<Arc<VirtualRegion>> = self.regions[start..end]
            .iter()
            .filter(|region| {
                while next.next_if(|r| r.address() < region.address()).is_some() {}
                next.next_if(|r| r.address() == region.address()).is_none()
            })
            .cloned()
            .collect();
        self.regions.splice(start..end, kept);
    }

    /// Remove host regions in `removed` (sorted by address) and clear their
    /// presence bits in `bitmap`, coalescing contiguous spans.
    fn remove_sorted_with_bitmap(
        &mut self,
        removed: &[Arc<VirtualRegion>],
        page_size: u64,
        bitmap: &HostRegionPageBitmap,
    ) {
        let (Some(first), Some(last)) = (removed.first(), removed.last()) else {
            return;
        };
        let start = self
            .regions
            .partition_point(|r| r.address() < first.address());
        let end = self
            .regions
            .partition_point(|r| r.address() <= last.address());
        let mut next = removed.iter().peekable();
        let mut kept = Vec::new();
        let mut removed_spans: Vec<(u64, u64)> = Vec::new();
        for region in &self.regions[start..end] {
            while next.next_if(|r| r.address() < region.address()).is_some() {}
            if next.next_if(|r| r.address() == region.address()).is_some() {
                let r_start = region.address();
                let r_end = region.end_address();
                match removed_spans.last_mut() {
                    Some(last_span) if last_span.1 == r_start => last_span.1 = r_end,
                    _ => removed_spans.push((r_start, r_end)),
                }
            } else {
                kept.push(Arc::clone(region));
            }
        }
        self.regions.splice(start..end, kept);
        for (r_start, r_end) in removed_spans {
            let insert_pos = self.regions.partition_point(|r| r.address() < r_start);
            if let Some((clear_va, clear_size)) =
                self.unclamped_clear_span(r_start, r_end, insert_pos, page_size)
            {
                bitmap.clear_range(clear_va, clear_size);
            }
        }
    }

    /// Find the regions covering `[address, address + size)`, creating and
    /// splitting regions so the result covers the range exactly with
    /// non-overlapping pieces.
    ///
    /// Mirrors C# `NonOverlappingRangeList.GetOrAddRegions`:
    /// - no overlap: one new region covering the whole range;
    /// - gaps between/around overlaps are filled with new regions;
    /// - overlaps protruding past either end are split ([`VirtualRegion::split`]
    ///   links the new half to the parent handles, as C# `Split` does).
    fn get_or_add_regions(
        &mut self,
        address: u64,
        size: u64,
        guest: bool,
    ) -> Vec<Arc<VirtualRegion>> {
        let end_address = address + size;
        let mut result = Vec::new();

        // Index of the first region that ends past `address` (first
        // potential overlap).
        let mut i = self.regions.partition_point(|r| r.end_address() <= address);

        if i == self.regions.len() || self.regions[i].address() >= end_address {
            // The region is fully unmapped. Create and add it to the range
            // list.
            let region = Arc::new(VirtualRegion::new(address, size, guest));
            result.push(Arc::clone(&region));
            self.regions.insert(i, region);
            return result;
        }

        // Exact match, no splitting required (C# `first == last` fast path;
        // an exact cover cannot coexist with other overlaps in a
        // non-overlapping list).
        if self.regions[i].address() == address && self.regions[i].size() == size {
            result.push(Arc::clone(&self.regions[i]));
            return result;
        }

        let mut last_address = address;

        while i < self.regions.len() && self.regions[i].address() < end_address {
            let mut current = Arc::clone(&self.regions[i]);

            if last_address < current.address() {
                // There is a gap between this region and the last. We need
                // to fill it.
                let fill = Arc::new(VirtualRegion::new(
                    last_address,
                    current.address() - last_address,
                    guest,
                ));
                result.push(Arc::clone(&fill));
                self.regions.insert(i, fill);
                i += 1;
            }

            if current.address() < address {
                // Split the region around our base address and take the
                // high half.
                let high = current.split(address);
                i += 1;
                self.regions.insert(i, Arc::clone(&high));
                current = high;
            }

            if current.end_address() > end_address {
                // Split the region around our end address and take the low
                // half.
                let high = current.split(end_address);
                self.regions.insert(i + 1, high);
            }

            last_address = current.end_address();
            result.push(current);
            i += 1;
        }

        if last_address < end_address {
            // There is a gap between this region and the end. We need to
            // fill it.
            let fill = Arc::new(VirtualRegion::new(
                last_address,
                end_address - last_address,
                guest,
            ));
            result.push(Arc::clone(&fill));
            self.regions.insert(i, fill);
        }

        result
    }

    /// [`Self::get_or_add_regions`] for many ranges at once, in one pass over the
    /// span of the list that they cover and with a single splice, rather than
    /// shifting the rest of the list for each new region.
    ///
    /// `ranges` are `(address, size)` pairs in ascending order of both their start
    /// and end, which may overlap but must not leave any gap in between. The list
    /// ends up the same as if each of them had been added in turn.
    fn get_or_add_regions_bulk(&mut self, ranges: &[(u64, u64)], guest: bool) -> BulkRegions {
        let (Some(&(start_address, _)), Some(&(last_address, last_size))) =
            (ranges.first(), ranges.last())
        else {
            return BulkRegions::default();
        };
        let end_address = last_address + last_size;
        debug_assert!(ranges.windows(2).all(|pair| {
            let ((a, a_size), (b, b_size)) = (pair[0], pair[1]);
            a <= b && b <= a + a_size && a + a_size <= b + b_size
        }));

        // Each range has to start and end on a region boundary.
        let mut cuts: Vec<u64> = ranges
            .iter()
            .flat_map(|&(address, size)| [address, address + size])
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        // The first cut past `address`, which must be below `end_address` and not
        // less than in the previous call.
        let mut next_cut = 0;
        let mut cut_after = |address: u64| {
            while cuts[next_cut] <= address {
                next_cut += 1;
            }
            cuts[next_cut]
        };

        let start = self
            .regions
            .partition_point(|r| r.end_address() <= start_address);
        let end = self.regions.partition_point(|r| r.address() < end_address);

        let mut regions = Vec::with_capacity(ranges.len() + (end - start));
        // Halves of the overlaps that protrude past either end.
        let mut before = None;
        let mut after = None;
        let mut covered = start_address;

        for overlap in &self.regions[start..end] {
            let mut current = Arc::clone(overlap);
            if current.address() < start_address {
                let high = current.split(start_address);
                before = Some(std::mem::replace(&mut current, high));
            }
            while covered < current.address() {
                // There is a gap between this region and the last. We need to
                // fill it.
                let fill_end = cut_after(covered).min(current.address());
                regions.push(Arc::new(VirtualRegion::new(
                    covered,
                    fill_end - covered,
                    guest,
                )));
                covered = fill_end;
            }
            while covered < end_address {
                let cut = cut_after(covered);
                if cut >= current.end_address() {
                    break;
                }
                let high = current.split(cut);
                regions.push(std::mem::replace(&mut current, high));
                covered = cut;
            }
            if covered < end_address {
                covered = current.end_address();
                regions.push(current);
            } else {
                after = Some(current);
            }
        }
        while covered < end_address {
            // There is a gap between the last region and the end. We need to
            // fill it.
            let fill_end = cut_after(covered);
            regions.push(Arc::new(VirtualRegion::new(
                covered,
                fill_end - covered,
                guest,
            )));
            covered = fill_end;
        }

        self.regions.splice(
            start..end,
            before
                .into_iter()
                .chain(regions.iter().cloned())
                .chain(after),
        );

        let (mut first, mut last) = (0, 0);
        let spans = ranges
            .iter()
            .map(|&(address, size)| {
                while regions[first].address() < address {
                    first += 1;
                }
                while regions
                    .get(last)
                    .is_some_and(|r| r.address() < address + size)
                {
                    last += 1;
                }
                first..last
            })
            .collect();
        BulkRegions { regions, spans }
    }
}

/// Regions covering many ranges (see [`VirtualRegionList::get_or_add_regions_bulk`]).
#[derive(Default)]
pub(crate) struct BulkRegions {
    /// Regions covering all of the ranges, sorted by address.
    regions: Vec<Arc<VirtualRegion>>,
    /// Span of `regions` that covers each range exactly.
    spans: Vec<Range<usize>>,
}

impl BulkRegions {
    /// The regions covering the range at `index`.
    pub(crate) fn covering(&self, index: usize) -> &[Arc<VirtualRegion>] {
        &self.regions[self.spans[index].clone()]
    }
}

/// Number of handles that [`MemoryTracking::begin_tracking_bitmap_bulk`] registers
/// before it releases the tracking lock for a moment (1 MiB of 4 KiB pages).
const BULK_TRACKING_CHUNK: usize = 256;

/// Largest gap of already-protected guest pages that a coalesced reprotect may
/// span (1 MiB).
///
/// The OS keeps pages next to each other with the same protection as one area, and
/// skips it as a whole if that does not change. Going by [`TrackableMemory`], checking
/// the pages in between and updating their flags takes well below a microsecond even
/// for that many, as opposed to some ten for another call.
const MAX_BRIDGED_GAP: u64 = 256 * 4096;

/// Maximum gap of `later_guest` (`READ`/`READ_WRITE`) pages that a `NONE` pass
/// may transiently bridge across before restoring those pages later in the same
/// flush (64 KiB).
const MAX_NONE_OVER_LATER_BRIDGED_GAP: u64 = 64 * 1024;

/// Coalesces adjacent contiguous same-`(guest, perm)` virtual region updates
/// and issues one `tracking_reprotect` call per contiguous run (cutting OS
/// `mprotect`/`VirtualProtect` syscalls and cross-core TLB shootdowns across
/// multi-page GPU buffers and render targets).
///
/// Guest runs separated by up to [`MAX_BRIDGED_GAP`] of tracked pages that
/// already carry the target permission are merged too: reapplying it there
/// changes nothing, so scattered dirty pages cost one syscall instead of one
/// each.
///
/// Caller MUST hold `tracking.tracking_lock`.
pub(crate) fn flush_batched_reprotects(
    tracking: &MemoryTrackingInner,
    pending: &mut Vec<PendingReprotect>,
) {
    apply_batched_reprotects(tracking, pending);
    pending.clear();
}

/// Checks whether `[start, end)` is completely covered by `later_guest`
/// entries (all of which have `guest == true` and `perm != NONE` and are
/// sorted by `(perm.bits(), addr)`).
fn range_covered_by_later_guest(later_guest: &[PendingReprotect], start: u64, end: u64) -> bool {
    if later_guest.is_empty() || start >= end {
        return start >= end;
    }
    let mut covered = start;
    // `later_guest` has at most a handful of distinct permission groups
    // (`READ`, `WRITE`, `READ_WRITE`), each sorted by `addr`.
    while covered < end {
        let mut advanced = false;
        let mut group_start = 0usize;
        while group_start < later_guest.len() {
            let group_perm = later_guest[group_start].2;
            let mut group_end = group_start + 1;
            while group_end < later_guest.len() && later_guest[group_end].2 == group_perm {
                group_end += 1;
            }
            let group = &later_guest[group_start..group_end];
            let pos = group.partition_point(|&(a, s, _, _)| a.saturating_add(s) <= covered);
            for &(a, s, _, _) in &group[pos..] {
                if a > covered {
                    break;
                }
                let entry_end = a.saturating_add(s);
                if entry_end > covered {
                    covered = entry_end;
                    advanced = true;
                    if covered >= end {
                        return true;
                    }
                }
            }
            group_start = group_end;
        }
        if !advanced {
            return false;
        }
    }
    true
}

/// Single deferred host-side (`guest == false`) protection update collected by
/// [`ReprotectBatch`].
pub(crate) type HostReprotectUpdate = (u64, u64, MemoryPermission);

/// Active interval stored in the normalization sweep-line max-heap, ordered
/// strictly by chronological insertion index `ord` so exact last-write-wins
/// semantics hold across arbitrary overlaps.
#[derive(Clone, Copy)]
struct ActiveReprotectSpan {
    ord: usize,
    end: u64,
    perm: MemoryPermission,
}

impl PartialEq for ActiveReprotectSpan {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.ord == other.ord
    }
}

impl Eq for ActiveReprotectSpan {}

impl Ord for ActiveReprotectSpan {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.ord.cmp(&other.ord)
    }
}

impl PartialOrd for ActiveReprotectSpan {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Chronologically tagged reprotect entry: `(start, end, perm, guest, ord)`.
type TaggedReprotect = (u64, u64, MemoryPermission, bool, usize);

/// Reusable scratch storage for normalizing overlapping batched reprotects
/// into strictly disjoint last-write-wins runs without steady-state heap allocs.
#[derive(Default)]
struct ReprotectNormScratch {
    tagged: Vec<TaggedReprotect>,
    endpoints: Vec<u64>,
    heap: BinaryHeap<ActiveReprotectSpan>,
    out: Vec<PendingReprotect>,
}

thread_local! {
    static REPROTECT_NORM_SCRATCH: RefCell<Option<ReprotectNormScratch>> =
        const { RefCell::new(None) };
}

/// Maximum gap (in guest pages) of already-`NONE` tracked guest pages that
/// [`normalize_guest_reprotects`] merges between two adjacent `NONE` spans
/// (`256` pages = `1 MiB`, still clamped within one `1 MiB` chunk).
const MAX_NONE_MERGE_GAP_PAGES: u64 = 256;

/// `1 MiB` (`1 << 20`) chunk shift (`WinChunk` on Windows, `UnixChunk` on
/// Linux): gap-bridged `NONE` merges stay strictly inside a single chunk so a
/// merged span never crosses a `WinChunk` boundary.
const NONE_MERGE_CHUNK_SHIFT: u32 = 20;

/// Appends `(seg_start, seg_len, perm, guest)` into `out[out_start..]`,
/// coalescing adjacent identical-permission spans and merging two guest `NONE`
/// spans within the same `1 MiB` chunk separated by at most
/// [`MAX_NONE_MERGE_GAP_PAGES`] pages whose current guest protection is already
/// `NONE`.
fn push_normalized_reprotect(
    tracking: &MemoryTrackingInner,
    out: &mut Vec<PendingReprotect>,
    out_start: usize,
    seg_start: u64,
    seg_len: u64,
    perm: MemoryPermission,
    guest: bool,
) {
    if let Some(last) = out[out_start..].last_mut().filter(|last| last.2 == perm) {
        let last_end = last.0.saturating_add(last.1);
        if last_end == seg_start {
            last.1 = last.1.saturating_add(seg_len);
            return;
        }
        let max_gap = MAX_NONE_MERGE_GAP_PAGES.saturating_mul(tracking.page_size as u64);
        let merged_end = seg_start.saturating_add(seg_len);
        let same_chunk = (last.0 >> NONE_MERGE_CHUNK_SHIFT)
            == (merged_end.saturating_sub(1) >> NONE_MERGE_CHUNK_SHIFT);
        if guest
            && perm == MemoryPermission::NONE
            && same_chunk
            && seg_start > last_end
            && seg_start - last_end <= max_gap
            && tracking.guest_range_has_permission(
                last_end,
                seg_start - last_end,
                MemoryPermission::NONE,
            )
        {
            last.1 = merged_end - last.0;
            return;
        }
    }
    out.push((seg_start, seg_len, perm, guest));
}

/// Normalizes a single-`guest` slice of `(start, end, perm, guest, ord)` spans
/// (sorted by `(start, ord)`, all with `start < end`) into strictly disjoint,
/// ascending runs preserving exact chronological last-write-wins semantics,
/// merging guest `NONE` runs separated by at most [`MAX_NONE_MERGE_GAP_PAGES`]
/// pages whose current guest protection is already `NONE`.
fn normalize_guest_reprotects(
    tracking: &MemoryTrackingInner,
    group: &[TaggedReprotect],
    endpoints: &mut Vec<u64>,
    heap: &mut BinaryHeap<ActiveReprotectSpan>,
    out: &mut Vec<PendingReprotect>,
) {
    if group.is_empty() {
        return;
    }
    let mut has_overlap = false;
    let mut max_end = 0u64;
    for &(start, end, _, _, _) in group {
        if start < max_end {
            has_overlap = true;
            break;
        }
        max_end = end;
    }
    let out_start = out.len();
    if !has_overlap {
        for &(start, end, perm, guest, _) in group {
            push_normalized_reprotect(tracking, out, out_start, start, end - start, perm, guest);
        }
        return;
    }

    endpoints.clear();
    endpoints.reserve(group.len().saturating_mul(2));
    for &(start, end, _, _, _) in group {
        endpoints.push(start);
        endpoints.push(end);
    }
    endpoints.sort_unstable();
    endpoints.dedup();

    heap.clear();
    let guest = group[0].3;
    let mut entry_idx = 0usize;
    for window in endpoints.windows(2) {
        let seg_start = window[0];
        let seg_end = window[1];
        while entry_idx < group.len() && group[entry_idx].0 == seg_start {
            let (_, end, perm, _, ord) = group[entry_idx];
            heap.push(ActiveReprotectSpan { ord, end, perm });
            entry_idx += 1;
        }
        while heap.peek().is_some_and(|top| top.end <= seg_start) {
            heap.pop();
        }
        if let Some(&top) = heap.peek() {
            push_normalized_reprotect(
                tracking,
                out,
                out_start,
                seg_start,
                seg_end - seg_start,
                top.perm,
                guest,
            );
        }
    }
    heap.clear();
}

/// Applies strictly disjoint protection updates, sorting by
/// `(guest, perm.bits(), addr)` so `NONE` runs execute before `READ`/`RW` and
/// bridge across intervening already-`NONE` or later-restored guest spans up
/// to [`MAX_BRIDGED_GAP`].
fn apply_disjoint_reprotects(tracking: &MemoryTrackingInner, pending: &mut [PendingReprotect]) {
    if pending.is_empty() {
        return;
    }
    if let &mut [(addr, size, perm, guest)] = pending {
        tracking.protect_virtual_region(addr, size, perm, guest);
        return;
    }
    if !pending.is_sorted_by_key(|&(addr, _, perm, guest)| (guest, perm.bits(), addr)) {
        pending.sort_unstable_by_key(|&(addr, _, perm, guest)| (guest, perm.bits(), addr));
    }
    let later_guest_start = pending
        .iter()
        .position(|&(_, _, perm, guest)| guest && perm != MemoryPermission::NONE)
        .unwrap_or(pending.len());
    let later_guest = &pending[later_guest_start..];

    let mut run_addr = pending[0].0;
    let mut run_size = pending[0].1;
    let mut run_perm = pending[0].2;
    let mut run_guest = pending[0].3;

    for &(addr, size, perm, guest) in &pending[1..] {
        let run_end = run_addr.saturating_add(run_size);
        let same_kind = guest == run_guest && perm == run_perm;
        let bridgeable = || {
            if !guest || addr <= run_end || addr - run_end > MAX_BRIDGED_GAP {
                return false;
            }
            if tracking.guest_range_has_permission(run_end, addr - run_end, perm) {
                return true;
            }
            if perm == MemoryPermission::NONE && !later_guest.is_empty() {
                let gap = addr - run_end;
                if gap > MAX_NONE_OVER_LATER_BRIDGED_GAP {
                    return false;
                }
                #[cfg(windows)]
                {
                    const WIN_CHUNK_SHIFT: u32 = 20;
                    if (run_end.saturating_sub(1) >> WIN_CHUNK_SHIFT) != (addr >> WIN_CHUNK_SHIFT) {
                        return false;
                    }
                }
                tracking.guest_range_bridgeable_for_none(run_end, addr, later_guest)
            } else {
                false
            }
        };
        if same_kind && (run_end == addr || bridgeable()) {
            run_size = addr.saturating_add(size) - run_addr;
        } else {
            tracking.protect_virtual_region(run_addr, run_size, run_perm, run_guest);
            run_addr = addr;
            run_size = size;
            run_perm = perm;
            run_guest = guest;
        }
    }
    tracking.protect_virtual_region(run_addr, run_size, run_perm, run_guest);
}

/// Does the work of [`flush_batched_reprotects`], using `pending` as scratch
/// space.
///
/// Overlapping same-`guest` entries are normalized into strictly disjoint runs
/// preserving exact chronological last-write-wins semantics so `(guest,
/// perm.bits(), addr)` grouping and `NONE` bridging always fire without
/// falling off a bridging cliff.
fn apply_batched_reprotects(tracking: &MemoryTrackingInner, pending: &mut [PendingReprotect]) {
    if pending.is_empty() {
        return;
    }
    if let &mut [(addr, size, perm, guest)] = pending {
        if size != 0 {
            tracking.protect_virtual_region(addr, size, perm, guest);
        }
        return;
    }

    // Zero-allocation fast path when host and guest entries are already
    // monotonic and disjoint (the common case for `arm_action_spans_batched`).
    let mut host_end = 0u64;
    let mut guest_end = 0u64;
    let mut already_disjoint = true;
    for &(addr, size, _, guest) in &*pending {
        if size == 0 {
            already_disjoint = false;
            break;
        }
        let prev_end = if guest { &mut guest_end } else { &mut host_end };
        if addr < *prev_end {
            already_disjoint = false;
            break;
        }
        *prev_end = addr.saturating_add(size);
    }
    if already_disjoint {
        apply_disjoint_reprotects(tracking, pending);
        return;
    }

    let mut scratch = REPROTECT_NORM_SCRATCH.with(|cell| {
        cell.try_borrow_mut().map_or_else(
            |_| ReprotectNormScratch::default(),
            |mut slot| slot.take().unwrap_or_default(),
        )
    });
    scratch.tagged.clear();
    scratch.out.clear();
    scratch.tagged.reserve(pending.len());
    for (ord, &(addr, size, perm, guest)) in pending.iter().enumerate() {
        let end = addr.saturating_add(size);
        if end > addr {
            scratch.tagged.push((addr, end, perm, guest, ord));
        }
    }
    scratch
        .tagged
        .sort_unstable_by_key(|&(start, _, _, guest, ord)| (guest, start, ord));
    let guest_split = scratch.tagged.partition_point(|e| !e.3);
    normalize_guest_reprotects(
        tracking,
        &scratch.tagged[..guest_split],
        &mut scratch.endpoints,
        &mut scratch.heap,
        &mut scratch.out,
    );
    normalize_guest_reprotects(
        tracking,
        &scratch.tagged[guest_split..],
        &mut scratch.endpoints,
        &mut scratch.heap,
        &mut scratch.out,
    );

    apply_disjoint_reprotects(tracking, &mut scratch.out);

    scratch.tagged.clear();
    scratch.endpoints.clear();
    scratch.heap.clear();
    scratch.out.clear();
    if scratch.tagged.capacity() <= 4096
        && scratch.endpoints.capacity() <= 8192
        && scratch.out.capacity() <= 4096
    {
        REPROTECT_NORM_SCRATCH.with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                *slot = Some(scratch);
            }
        });
    }
}

/// Deferred handle reprotects collected from `clear_pre_actions_in_spans`
/// while [`MemoryTracking::virtual_memory_event`] runs unlocked `pre_action`s,
/// flushed together with the faulting page's own update under a single
/// `tracking_lock` acquisition (eliminating `NONE -> READ -> RW` double
/// reprotects on `NONE` write faults and 3-way splits on `NONE` read faults).
struct VmeDeferredReprotect {
    tracking: *const MemoryTrackingInner,
    handles: Vec<Arc<RegionHandleState>>,
}

thread_local! {
    static VME_DEFERRED_REPROTECT: RefCell<Option<VmeDeferredReprotect>> =
        const { RefCell::new(None) };
}

/// Try to defer reprotecting `handle` to an enclosing
/// [`MemoryTracking::virtual_memory_event`] on this thread for the same
/// `tracking` instance. Returns `true` if deferred.
pub(crate) fn try_defer_vme_reprotect_single(
    tracking: &MemoryTrackingInner,
    handle: &Arc<RegionHandleState>,
) -> bool {
    let ptr: *const MemoryTrackingInner = tracking;
    VME_DEFERRED_REPROTECT.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            if let Some(ref mut deferred) = *slot {
                if std::ptr::eq(deferred.tracking, ptr) {
                    deferred.handles.push(Arc::clone(handle));
                    return true;
                }
            }
        }
        false
    })
}

/// Try to defer reprotecting every handle yielded by `handles` to an enclosing
/// [`MemoryTracking::virtual_memory_event`] on this thread for the same
/// `tracking` instance. Returns `true` if deferred.
pub(crate) fn try_defer_vme_reprotect_batch(
    tracking: &MemoryTrackingInner,
    handles: impl IntoIterator<Item = Arc<RegionHandleState>>,
) -> bool {
    let ptr: *const MemoryTrackingInner = tracking;
    VME_DEFERRED_REPROTECT.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            if let Some(ref mut deferred) = *slot {
                if std::ptr::eq(deferred.tracking, ptr) {
                    deferred.handles.extend(handles);
                    return true;
                }
            }
        }
        false
    })
}

/// Scoped guard installing a fresh [`VmeDeferredReprotect`] slot for
/// [`MemoryTracking::virtual_memory_event`], restoring any outer slot on exit
/// and flushing deferred handles on panic unwind so no cleared handle is ever
/// left stranded.
struct VmeDeferredReprotectGuard<'a> {
    tracking: &'a MemoryTrackingInner,
    outer: Option<VmeDeferredReprotect>,
    active: bool,
}

impl<'a> VmeDeferredReprotectGuard<'a> {
    fn enter(tracking: &'a MemoryTrackingInner) -> Self {
        let ptr: *const MemoryTrackingInner = tracking;
        let outer = VME_DEFERRED_REPROTECT.with(|cell| {
            cell.borrow_mut().replace(VmeDeferredReprotect {
                tracking: ptr,
                handles: Vec::new(),
            })
        });
        Self {
            tracking,
            outer,
            active: true,
        }
    }

    fn take_handles(mut self) -> Vec<Arc<RegionHandleState>> {
        self.active = false;
        let outer = self.outer.take();
        let taken = VME_DEFERRED_REPROTECT.with(|cell| {
            let mut slot = cell.borrow_mut();
            let prev = slot.take();
            *slot = outer;
            prev
        });
        taken.map_or_else(Vec::new, |d| d.handles)
    }
}

impl Drop for VmeDeferredReprotectGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let outer = self.outer.take();
        let taken = VME_DEFERRED_REPROTECT.with(|cell| {
            let mut slot = cell.borrow_mut();
            let prev = slot.take();
            *slot = outer;
            prev
        });
        if let Some(deferred) = taken {
            if !deferred.handles.is_empty() {
                let _relock = self.tracking.tracking_lock.lock();
                let mut pending = Vec::with_capacity(deferred.handles.len() * 2);
                for handle in deferred.handles {
                    handle.update_regions_protection_deferred(&mut pending);
                }
                flush_batched_reprotects(self.tracking, &mut pending);
            }
        }
    }
}

/// Probe result for one 4 KiB half of a sub-page emulation attempt.
enum SubPageHalfProbe {
    /// No armed `pre_action` on this half (untracked, `READ_WRITE`, or `READ`).
    Unarmed {
        any_overwrite_hit: bool,
        clear_target: Option<Arc<dyn SubPageHandler>>,
    },
    /// Every armed handle on this half has already completed AND is disjoint
    /// from the accessed sub-range.
    AlreadyCompletedDisjoint,
    /// At least one armed handle on this half hit completed GPU-written bytes.
    AlreadyCompletedHit,
    /// At least one armed handle on this half has in-flight GPU work and this
    /// sub-range can be emulated (after optional drain or non-blocking clear).
    ArmedAllowed {
        any_overwrite_hit: bool,
        clear_target: Option<Arc<dyn SubPageHandler>>,
        drain_target: Option<Arc<dyn SubPageHandler>>,
    },
}

/// Combined emulation plan across two adjacent 4 KiB halves.
struct TwoPageProbePlan {
    any_overwrite_hit: bool,
    clear_target: Option<(Arc<dyn SubPageHandler>, u64, u64)>,
    drain0: Option<Arc<dyn SubPageHandler>>,
    drain1: Option<Arc<dyn SubPageHandler>>,
    armed0: bool,
    armed1: bool,
}

/// Per-half state used when finalizing a 2-page-straddling emulated write.
struct SubPageHalfWrite<'a> {
    address: u64,
    size: u64,
    region: Option<&'a VirtualRegion>,
    handles: &'a InlineBuf<Arc<RegionHandleState>, 8>,
    was_armed: bool,
}

thread_local! {
    /// Recycled `host_pending` buffer for [`ReprotectBatch`] so batched arm
    /// flushes avoid per-batch heap allocations across calls.
    static REPROTECT_HOST_PENDING_SCRATCH: Cell<Vec<HostReprotectUpdate>> =
        const { Cell::new(Vec::new()) };
}

/// Applies deferred host-side (`guest == false`) protection updates, coalescing
/// adjacent or overlapping same-permission spans while taking a zero-sort fast
/// path for single-entry and already-ordered batches.
fn flush_host_pending(tracking: &MemoryTrackingInner, host_pending: &mut Vec<HostReprotectUpdate>) {
    if host_pending.is_empty() {
        return;
    }
    if let &[(addr, size, perm)] = host_pending.as_slice() {
        host_pending.clear();
        if size != 0 {
            tracking.protect_virtual_region(addr, size, perm, false);
        }
        return;
    }
    let first_perm = host_pending[0].2;
    let all_same_perm = host_pending[1..].iter().all(|&(_, _, p)| p == first_perm);
    if all_same_perm {
        if !host_pending.is_sorted_by_key(|&(addr, _, _)| addr) {
            host_pending.sort_unstable_by_key(|&(addr, _, _)| addr);
        }
        let mut run: Option<(u64, u64)> = None;
        for &(addr, size, _) in &*host_pending {
            if size == 0 {
                continue;
            }
            let end = addr.saturating_add(size);
            match run {
                Some((r_start, r_end)) if addr <= r_end => {
                    run = Some((r_start, r_end.max(end)));
                }
                Some((r_start, r_end)) => {
                    tracking.protect_virtual_region(r_start, r_end - r_start, first_perm, false);
                    run = Some((addr, end));
                }
                None => run = Some((addr, end)),
            }
        }
        if let Some((r_start, r_end)) = run {
            tracking.protect_virtual_region(r_start, r_end - r_start, first_perm, false);
        }
    } else {
        let mut run: Option<HostReprotectUpdate> = None;
        for &(addr, size, perm) in &*host_pending {
            if size == 0 {
                continue;
            }
            match run {
                Some((r_addr, r_size, r_perm))
                    if r_perm == perm && r_addr.saturating_add(r_size) == addr =>
                {
                    run = Some((r_addr, r_size.saturating_add(size), r_perm));
                }
                Some((r_addr, r_size, r_perm)) => {
                    tracking.protect_virtual_region(r_addr, r_size, r_perm, false);
                    run = Some((addr, size, perm));
                }
                None => run = Some((addr, size, perm)),
            }
        }
        if let Some((r_addr, r_size, r_perm)) = run {
            tracking.protect_virtual_region(r_addr, r_size, r_perm, false);
        }
    }
    host_pending.clear();
}

/// Bounding boxes of [`MemoryPermission::NONE`] entries in a batch prefix used
/// to reject non-overlapping `READ` entries in `O(1)`.
struct NoneReadBounds {
    guest_min: u64,
    guest_max: u64,
    host_min: u64,
    host_max: u64,
    host_side_min: u64,
    host_side_max: u64,
}

impl NoneReadBounds {
    fn compute(
        prefix: &[ReprotectUpdate],
        host_pending: &[HostReprotectUpdate],
        has_guest_read: bool,
        has_host_read: bool,
    ) -> Option<Self> {
        let mut guest_min = u64::MAX;
        let mut guest_max = 0u64;
        let mut host_min = u64::MAX;
        let mut host_max = 0u64;
        for &(p_addr, p_size, p_perm, p_guest) in prefix {
            if p_perm == MemoryPermission::NONE {
                let p_end = p_addr.saturating_add(p_size);
                if p_guest {
                    guest_min = guest_min.min(p_addr);
                    guest_max = guest_max.max(p_end);
                } else {
                    host_min = host_min.min(p_addr);
                    host_max = host_max.max(p_end);
                }
            }
        }
        let mut host_side_min = u64::MAX;
        let mut host_side_max = 0u64;
        if has_host_read {
            for &(p_addr, p_size, p_perm) in host_pending {
                if p_perm == MemoryPermission::NONE {
                    host_side_min = host_side_min.min(p_addr);
                    host_side_max = host_side_max.max(p_addr.saturating_add(p_size));
                }
            }
        }
        if !has_guest_read {
            guest_min = u64::MAX;
            guest_max = 0;
        }
        if !has_host_read {
            host_min = u64::MAX;
            host_max = 0;
        }
        let any_none =
            guest_min <= guest_max || host_min <= host_max || host_side_min <= host_side_max;
        any_none.then_some(Self {
            guest_min,
            guest_max,
            host_min,
            host_max,
            host_side_min,
            host_side_max,
        })
    }

    #[inline]
    fn covers_read(
        &self,
        prefix: &[ReprotectUpdate],
        host_pending: &[HostReprotectUpdate],
        addr: u64,
        end: u64,
        guest: bool,
    ) -> bool {
        if guest {
            addr >= self.guest_min
                && end <= self.guest_max
                && prefix.iter().any(|&(p_addr, p_size, p_perm, p_guest)| {
                    p_guest
                        && p_perm == MemoryPermission::NONE
                        && p_addr <= addr
                        && end <= p_addr.saturating_add(p_size)
                })
        } else {
            (addr >= self.host_min
                && end <= self.host_max
                && prefix.iter().any(|&(p_addr, p_size, p_perm, p_guest)| {
                    !p_guest
                        && p_perm == MemoryPermission::NONE
                        && p_addr <= addr
                        && end <= p_addr.saturating_add(p_size)
                }))
                || (addr >= self.host_side_min
                    && end <= self.host_side_max
                    && host_pending.iter().any(|&(p_addr, p_size, p_perm)| {
                        p_perm == MemoryPermission::NONE
                            && p_addr <= addr
                            && end <= p_addr.saturating_add(p_size)
                    }))
        }
    }
}

/// Collects the protection updates of any number of handles, so that pages next to
/// each other only take one OS call even if they belong to different handles.
///
/// Holds the tracking lock from the first update on. Until [`Self::flush`] was
/// called, or this was dropped, the guest can still write to the pages without that
/// being reported. Their content must not be looked at before that.
#[derive(Default)]
pub struct ReprotectBatch<'a> {
    tracking: Option<(&'a MemoryTrackingInner, ReentrantMutexGuard<'a, ()>)>,
    pending: Vec<(u64, u64, MemoryPermission, bool)>,
    /// Coalesced host-side (`guest == false`) protection updates from arm
    /// batches, kept separate from `pending` so `pending` avoids sorting host
    /// page-flag writes while still deferring all `tracking_reprotect` calls
    /// until [`Self::flush`].
    host_pending: Vec<HostReprotectUpdate>,
    /// O(1) mirror indicating `pending` may already hold a host (`guest == false`)
    /// update from an earlier `pending_updates` caller, avoiding an O(N) scan of
    /// `pending` on every `arm_action_spans_batched` call.
    has_host_in_pending: bool,
}

impl<'a> ReprotectBatch<'a> {
    /// Creates an empty batch, which does not lock anything yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty batch reusing an existing heap buffer's capacity
    /// alongside recycled `host_pending` capacity.
    #[must_use]
    pub fn with_pending(mut pending: Vec<ReprotectUpdate>) -> Self {
        pending.clear();
        let mut host_pending = REPROTECT_HOST_PENDING_SCRATCH
            .try_with(Cell::take)
            .unwrap_or_default();
        host_pending.clear();
        Self {
            tracking: None,
            pending,
            host_pending,
            has_host_in_pending: false,
        }
    }

    /// Flushes any pending updates and returns the cleared backing buffer so
    /// callers can recycle its heap capacity across batches.
    #[must_use]
    pub fn into_pending(mut self) -> Vec<ReprotectUpdate> {
        self.flush();
        std::mem::take(&mut self.pending)
    }

    /// Number of queued entries currently in the general `pending` list.
    #[inline]
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Drops any `READ` reprotect entries appended at `start_idx..` that are
    /// already covered by a same-`guest` [`MemoryPermission::NONE`] entry in
    /// `..start_idx` (or in `host_pending` when `!guest`), preserving monotonic
    /// disjoint ordering so `apply_batched_reprotects` stays on its zero-sort
    /// fast path.
    pub fn strip_redundant_reads_from(&mut self, start_idx: usize) {
        if (start_idx == 0 && self.host_pending.is_empty()) || start_idx >= self.pending.len() {
            return;
        }
        let mut has_guest_read = false;
        let mut has_host_read = false;
        for &(_, _, perm, guest) in &self.pending[start_idx..] {
            if perm == MemoryPermission::READ {
                if guest {
                    has_guest_read = true;
                } else {
                    has_host_read = true;
                }
                if has_guest_read && has_host_read {
                    break;
                }
            }
        }
        if !has_guest_read && !has_host_read {
            return;
        }
        let Some(bounds) = NoneReadBounds::compute(
            &self.pending[..start_idx],
            &self.host_pending,
            has_guest_read,
            has_host_read,
        ) else {
            return;
        };

        let mut write_idx = start_idx;
        let len = self.pending.len();
        for read_idx in start_idx..len {
            let entry = self.pending[read_idx];
            let (addr, size, perm, guest) = entry;
            let covered_by_none = perm == MemoryPermission::READ
                && bounds.covers_read(
                    &self.pending[..start_idx],
                    &self.host_pending,
                    addr,
                    addr.saturating_add(size),
                    guest,
                );
            if !covered_by_none {
                if write_idx != read_idx {
                    self.pending[write_idx] = entry;
                }
                write_idx += 1;
            }
        }
        self.pending.truncate(write_idx);
    }

    /// Takes the tracking lock unless that happened before, and returns the list that
    /// updates of handles that belong to `tracking` have to be added to.
    pub(crate) fn pending_updates(
        &mut self,
        tracking: &'a MemoryTrackingInner,
    ) -> &mut Vec<ReprotectUpdate> {
        if !matches!(&self.tracking, Some((current, _)) if std::ptr::eq(*current, tracking)) {
            self.flush();
            self.tracking = Some((tracking, tracking.tracking_lock.lock()));
        }
        self.has_host_in_pending = true;
        &mut self.pending
    }

    /// Takes the tracking lock unless that happened before, and returns both
    /// the guest/general `pending` list and the separate coalesced
    /// `host_pending` list, alongside an O(1) flag indicating whether `pending`
    /// may already contain a host (`guest == false`) entry.
    pub(crate) fn pending_and_host_updates_flagged(
        &mut self,
        tracking: &'a MemoryTrackingInner,
    ) -> (
        &mut Vec<ReprotectUpdate>,
        &mut Vec<HostReprotectUpdate>,
        bool,
    ) {
        if !matches!(&self.tracking, Some((current, _)) if std::ptr::eq(*current, tracking)) {
            self.flush();
            self.tracking = Some((tracking, tracking.tracking_lock.lock()));
        }
        if self.host_pending.capacity() == 0 {
            if let Ok(mut recycled) = REPROTECT_HOST_PENDING_SCRATCH.try_with(Cell::take) {
                recycled.clear();
                self.host_pending = recycled;
            }
        }
        (
            &mut self.pending,
            &mut self.host_pending,
            self.has_host_in_pending,
        )
    }

    /// Takes the tracking lock unless that happened before, and returns both
    /// the guest/general `pending` list and the separate coalesced
    /// `host_pending` list.
    #[cfg(test)]
    pub(crate) fn pending_and_host_updates(
        &mut self,
        tracking: &'a MemoryTrackingInner,
    ) -> (&mut Vec<ReprotectUpdate>, &mut Vec<HostReprotectUpdate>) {
        let (pending, host_pending, _) = self.pending_and_host_updates_flagged(tracking);
        (pending, host_pending)
    }

    /// Applies all updates and releases the tracking lock.
    pub fn flush(&mut self) {
        if let Some((tracking, _lock)) = self.tracking.take() {
            self.has_host_in_pending = false;
            flush_host_pending(tracking, &mut self.host_pending);
            if self.pending.is_empty() {
                return;
            }
            if let &[(addr, size, perm, guest)] = self.pending.as_slice() {
                self.pending.clear();
                if size != 0 {
                    tracking.protect_virtual_region(addr, size, perm, guest);
                }
                return;
            }
            flush_batched_reprotects(tracking, &mut self.pending);
        }
    }
}

impl Drop for ReprotectBatch<'_> {
    fn drop(&mut self) {
        self.flush();
        let cap = self.host_pending.capacity();
        if cap > 0 && cap <= 4096 {
            let mut buf = std::mem::take(&mut self.host_pending);
            buf.clear();
            let _ = REPROTECT_HOST_PENDING_SCRATCH.try_with(|cell| {
                let prev = cell.take();
                if buf.capacity() >= prev.capacity() {
                    cell.set(buf);
                } else {
                    cell.set(prev);
                }
            });
        }
    }
}

/// Bit shift per coarse tracked-region slot (`64 MiB`).
const COARSE_TRACKED_SHIFT: u32 = 26;
/// Byte span covered by one coarse tracked-region bit (`64 MiB`).
const COARSE_TRACKED_SPAN: u64 = 1u64 << COARSE_TRACKED_SHIFT;
/// Number of `u64` words in the coarse bitmap (`128 * 64 = 8192` slots = `512 GiB`).
const COARSE_TRACKED_WORDS: usize = 128;
/// Exclusive upper guest VA covered by [`TrackedCoarseBitmap`] (`512 GiB`).
const COARSE_TRACKED_MAX_VA: u64 = (COARSE_TRACKED_WORDS as u64) * 64 * COARSE_TRACKED_SPAN;

/// Lock-free `[AtomicU64; 128]` 64 MiB coarse presence bitmap covering both
/// host and guest tracked virtual regions across `[0, 512 GiB)`.
///
/// Gives [`MemoryTracking::map`] and [`MemoryTracking::unmap`] a ~2 ns
/// zero-lock fast-skip whenever `[va, va + size)` has no tracked regions,
/// avoiding `RwLock` atomic RMWs against the GPU thread. Writers are
/// serialized under `MemoryTrackingInner::tracking_lock`.
struct TrackedCoarseBitmap {
    words: [AtomicU64; COARSE_TRACKED_WORDS],
}

impl TrackedCoarseBitmap {
    const fn new() -> Self {
        Self {
            words: [const { AtomicU64::new(0) }; COARSE_TRACKED_WORDS],
        }
    }

    #[inline]
    const fn word_mask(
        word: usize,
        first_word: usize,
        last_word: usize,
        first_bit: u64,
        last_bit: u64,
    ) -> u64 {
        let lo = if word == first_word {
            first_bit & 63
        } else {
            0
        };
        let hi = if word == last_word { last_bit & 63 } else { 63 };
        (!0u64 << lo) & (!0u64 >> (63 - hi))
    }

    /// Marks every 64 MiB slot intersecting `[va, va + size)`.
    #[allow(clippy::cast_possible_truncation)]
    fn set_range(&self, va: u64, size: u64) {
        if size == 0 || va >= COARSE_TRACKED_MAX_VA {
            return;
        }
        let first_bit = va >> COARSE_TRACKED_SHIFT;
        let last_bit =
            va.saturating_add(size - 1).min(COARSE_TRACKED_MAX_VA - 1) >> COARSE_TRACKED_SHIFT;
        let first_word = (first_bit >> 6) as usize;
        let last_word = (last_bit >> 6) as usize;
        for (word, slot_word) in self
            .words
            .iter()
            .enumerate()
            .take(last_word + 1)
            .skip(first_word)
        {
            let mask = Self::word_mask(word, first_word, last_word, first_bit, last_bit);
            slot_word.fetch_or(mask, Ordering::Release);
        }
    }

    /// Clears a single 64 MiB slot bit once neither `virtual_regions` nor
    /// `guest_virtual_regions` overlaps that slot.
    #[allow(clippy::cast_possible_truncation)]
    fn clear_slot(&self, slot: u64) {
        let word = (slot >> 6) as usize;
        if word < COARSE_TRACKED_WORDS {
            let mask = 1u64 << (slot & 63);
            self.words[word].fetch_and(!mask, Ordering::Release);
        }
    }

    /// Lock-free O(1) check for whether `[va, va + size)` may overlap any
    /// tracked host or guest virtual region. Conservatively returns `true` for
    /// addresses at or above `512 GiB`.
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn has_any(&self, va: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let end_va = va.saturating_add(size - 1);
        if end_va >= COARSE_TRACKED_MAX_VA {
            return true;
        }
        let first_bit = va >> COARSE_TRACKED_SHIFT;
        let last_bit = end_va >> COARSE_TRACKED_SHIFT;
        let first_word = (first_bit >> 6) as usize;
        let last_word = (last_bit >> 6) as usize;
        if first_word == last_word {
            let mask = Self::word_mask(first_word, first_word, last_word, first_bit, last_bit);
            return (self.words[first_word].load(Ordering::Acquire) & mask) != 0;
        }
        for (word, slot_word) in self
            .words
            .iter()
            .enumerate()
            .take(last_word + 1)
            .skip(first_word)
        {
            let mask = Self::word_mask(word, first_word, last_word, first_bit, last_bit);
            if (slot_word.load(Ordering::Acquire) & mask) != 0 {
                return true;
            }
        }
        false
    }
}

/// Root dirty-page tracking manager.
///
/// Corresponds to C# `MemoryTracking`.
pub struct MemoryTracking {
    inner: Arc<MemoryTrackingInner>,
}

pub(crate) struct MemoryTrackingInner {
    /// Process-unique identifier for per-thread host-region cache disambiguation.
    id: u64,
    memory_manager: Box<dyn TrackableMemory>,
    page_size: usize,
    single_byte_guest_tracking: bool,
    /// Non-overlapping virtual region list (host-side tracking).
    virtual_regions: RwLock<VirtualRegionList>,
    /// Seqlock-style generation bumped to odd before any mutation to
    /// `virtual_regions` and to even once complete.
    host_regions_gen: AtomicU64,
    /// Lock-free 2-level sparse page presence bitmap mirroring `virtual_regions`.
    host_region_pages: HostRegionPageBitmap,
    /// Guest-side virtual region list (may have different protection).
    guest_virtual_regions: RwLock<VirtualRegionList>,
    /// Lock-free 64 MiB coarse presence bitmap covering both `virtual_regions`
    /// and `guest_virtual_regions` for ~2 ns `map`/`unmap` fast-skip.
    tracked_coarse_bitmap: TrackedCoarseBitmap,
    /// Frame that handles are checked in, or `0` if the owner does not report
    /// frames (see [`MemoryTracking::set_frame_number`]).
    frame_number: AtomicU32,
    /// Lock used to synchronize modifications to the region-handle hierarchy.
    ///
    /// Mirrors C# `TrackingLock` (a `Monitor`, which is reentrant per
    /// thread — hence `ReentrantMutex`: a pre-action running inside
    /// `virtual_memory_event` may call back into `reprotect` or
    /// `begin_tracking` on the same thread).
    pub(crate) tracking_lock: ReentrantMutex<()>,
}

impl MemoryTrackingInner {
    /// Get (or create) the virtual regions covering the given range,
    /// splitting existing regions as needed.
    ///
    /// Mirrors C# `MemoryTracking.GetVirtualRegionsForHandle`.
    pub(crate) fn get_virtual_regions_for_handle(
        &self,
        va: u64,
        size: u64,
        guest: bool,
    ) -> Vec<Arc<VirtualRegion>> {
        // Publish coarse presence bits BEFORE inserting so concurrent
        // lock-free `MemoryTracking::map`/`unmap` calls never miss this region.
        self.tracked_coarse_bitmap.set_range(va, size);
        if guest {
            self.guest_virtual_regions
                .write()
                .get_or_add_regions(va, size, true)
        } else {
            let mut list = self.virtual_regions.write();
            let _gen_guard = HostRegionsGenGuard::enter(&self.host_regions_gen);
            // Publish presence bits BEFORE inserting so concurrent lock-free
            // `has_host_region` queries never miss a newly tracked region.
            self.host_region_pages.set_range(va, size);
            list.get_or_add_regions(va, size, false)
        }
    }

    /// [`Self::get_virtual_regions_for_handle`] for many handles, taking the list
    /// lock once (see [`VirtualRegionList::get_or_add_regions_bulk`] for what
    /// `ranges` has to look like).
    pub(crate) fn get_virtual_regions_for_handles(
        &self,
        ranges: &[(u64, u64)],
        guest: bool,
    ) -> BulkRegions {
        let (Some(&(va, _)), Some(&(last_va, last_size))) = (ranges.first(), ranges.last()) else {
            return BulkRegions::default();
        };
        let size = last_va + last_size - va;
        // Publish the presence bits of all ranges BEFORE inserting any region, for
        // the same reasons as above.
        self.tracked_coarse_bitmap.set_range(va, size);
        if guest {
            self.guest_virtual_regions
                .write()
                .get_or_add_regions_bulk(ranges, true)
        } else {
            let mut list = self.virtual_regions.write();
            let _gen_guard = HostRegionsGenGuard::enter(&self.host_regions_gen);
            self.host_region_pages.set_range(va, size);
            list.get_or_add_regions_bulk(ranges, false)
        }
    }

    /// Clears any 64 MiB coarse bitmap slots covered by `[va, va + size)` that
    /// no longer overlap any tracked host or guest virtual region.
    ///
    /// Caller MUST hold `tracking_lock`.
    fn maybe_clear_coarse_slots(&self, va: u64, size: u64) {
        if size == 0 || va >= COARSE_TRACKED_MAX_VA {
            return;
        }
        let first_slot = va >> COARSE_TRACKED_SHIFT;
        let last_slot =
            va.saturating_add(size - 1).min(COARSE_TRACKED_MAX_VA - 1) >> COARSE_TRACKED_SHIFT;
        let host = self.virtual_regions.read();
        let guest = self.guest_virtual_regions.read();
        for slot in first_slot..=last_slot {
            let slot_va = slot << COARSE_TRACKED_SHIFT;
            if !host.has_overlap(slot_va, COARSE_TRACKED_SPAN)
                && !guest.has_overlap(slot_va, COARSE_TRACKED_SPAN)
            {
                self.tracked_coarse_bitmap.clear_slot(slot);
            }
        }
    }

    /// Remove a virtual region from the range list.
    ///
    /// Mirrors C# `MemoryTracking.RemoveVirtual` (assumes the tracking lock
    /// has been acquired).
    pub(crate) fn remove_virtual(&self, region: &VirtualRegion) {
        if region.guest() {
            self.guest_virtual_regions.write().remove(region);
        } else {
            let mut list = self.virtual_regions.write();
            let _gen_guard = HostRegionsGenGuard::enter(&self.host_regions_gen);
            list.remove_with_bitmap(region, self.page_size as u64, &self.host_region_pages);
        }
        self.maybe_clear_coarse_slots(region.address(), region.size());
    }

    /// [`Self::remove_virtual`] for many regions, taking each list lock once.
    pub(crate) fn remove_virtual_batch(&self, removed: &mut [Arc<VirtualRegion>]) {
        if removed.is_empty() {
            return;
        }
        removed.sort_unstable_by_key(|r| (r.guest(), r.address()));
        let (host, guest) = removed.split_at(removed.partition_point(|r| !r.guest()));
        if !host.is_empty() {
            let mut list = self.virtual_regions.write();
            let _gen_guard = HostRegionsGenGuard::enter(&self.host_regions_gen);
            list.remove_sorted_with_bitmap(host, self.page_size as u64, &self.host_region_pages);
        }
        if !guest.is_empty() {
            self.guest_virtual_regions.write().remove_sorted(guest);
        }
        let host_r = self.virtual_regions.read();
        let guest_r = self.guest_virtual_regions.read();
        let mut last_checked_slot = u64::MAX;
        for region in &*removed {
            let va = region.address();
            let size = region.size();
            if size == 0 || va >= COARSE_TRACKED_MAX_VA {
                continue;
            }
            let first_slot = va >> COARSE_TRACKED_SHIFT;
            let last_slot =
                va.saturating_add(size - 1).min(COARSE_TRACKED_MAX_VA - 1) >> COARSE_TRACKED_SHIFT;
            for slot in first_slot..=last_slot {
                if slot == last_checked_slot {
                    continue;
                }
                last_checked_slot = slot;
                let slot_va = slot << COARSE_TRACKED_SHIFT;
                if !host_r.has_overlap(slot_va, COARSE_TRACKED_SPAN)
                    && !guest_r.has_overlap(slot_va, COARSE_TRACKED_SPAN)
                {
                    self.tracked_coarse_bitmap.clear_slot(slot);
                }
            }
        }
    }

    /// Reprotect a given virtual region through the memory manager.
    ///
    /// Mirrors C# `MemoryTracking.ProtectVirtualRegion`.
    pub(crate) fn protect_virtual_region(
        &self,
        address: u64,
        size: u64,
        permission: MemoryPermission,
        guest: bool,
    ) {
        self.memory_manager
            .tracking_reprotect(address, size, permission, guest);
    }

    /// Whether every byte of guest range `[address, address + size)` is tracked
    /// and already carries `permission`, so reapplying it there is a no-op.
    ///
    /// Caller MUST hold `tracking_lock`.
    pub(crate) fn guest_range_has_permission(
        &self,
        address: u64,
        size: u64,
        permission: MemoryPermission,
    ) -> bool {
        let end = address.saturating_add(size);
        let mut covered = address;
        let mut ok = false;
        {
            let list = self.guest_virtual_regions.read();
            let first = list.regions.partition_point(|r| r.end_address() <= address);
            for region in &list.regions[first..] {
                if region.address() > covered || !region.has_permission(permission) {
                    break;
                }
                covered = region.end_address();
                if covered >= end {
                    ok = true;
                    break;
                }
            }
        }
        ok
    }

    /// Whether every byte of tracked guest range `[address, end)` either
    /// already carries [`MemoryPermission::NONE`] or is covered by a strictly
    /// later `guest == true` entry in `later_guest` (which will restore its
    /// looser permission before `tracking_lock` is released).
    ///
    /// Caller MUST hold `tracking_lock`.
    pub(crate) fn guest_range_bridgeable_for_none(
        &self,
        address: u64,
        end: u64,
        later_guest: &[PendingReprotect],
    ) -> bool {
        let mut covered = address;
        let mut ok = false;
        {
            let list = self.guest_virtual_regions.read();
            let first = list.regions.partition_point(|r| r.end_address() <= address);
            for region in &list.regions[first..] {
                if region.address() > covered {
                    break;
                }
                let r_end = region.end_address().min(end);
                if !region.has_permission(MemoryPermission::NONE)
                    && !range_covered_by_later_guest(later_guest, covered, r_end)
                {
                    break;
                }
                covered = region.end_address();
                if covered >= end {
                    ok = true;
                    break;
                }
            }
        }
        ok
    }

    /// Alter a tracked memory region to properly capture unaligned accesses.
    /// For most memory manager modes, this does nothing.
    ///
    /// Mirrors C# `MemoryTracking.GetUnalignedSafeRegion`.
    pub(crate) const fn get_unaligned_safe_region(&self, address: u64, size: u64) -> (u64, u64) {
        if self.single_byte_guest_tracking {
            // The guest only signals the first byte of each memory access
            // with the current memory manager. To catch unaligned access
            // properly, we need to also protect the page before the address.
            (
                address - self.page_size as u64,
                size + self.page_size as u64,
            )
        } else {
            (address, size)
        }
    }

    /// Set the frame that handles are checked in (writes only when it changes).
    #[inline]
    pub fn set_frame_number(&self, frame: u32) {
        if self.frame_number.load(Ordering::Relaxed) != frame {
            self.frame_number.store(frame, Ordering::Relaxed);
        }
    }

    /// Frame that handles are checked in, or `0` if frames are not reported.
    #[inline]
    #[must_use]
    pub fn frame_number(&self) -> u32 {
        self.frame_number.load(Ordering::Relaxed)
    }
}

impl MemoryTracking {
    /// Create a new tracking instance.
    ///
    /// # Arguments
    ///
    /// * `memory_manager` - The virtual memory manager to delegate reprotection calls to.
    /// * `page_size` - Page size used for alignment.
    /// * `single_byte_guest_tracking` - If `true`, the guest signals writes for only the
    ///   first byte, requiring expanded tracking regions for unaligned access coverage.
    #[must_use]
    pub fn new(
        memory_manager: Box<dyn TrackableMemory>,
        page_size: usize,
        single_byte_guest_tracking: bool,
    ) -> Self {
        Self {
            inner: Arc::new(MemoryTrackingInner {
                id: NEXT_TRACKING_ID.fetch_add(1, Ordering::Relaxed),
                memory_manager,
                page_size,
                single_byte_guest_tracking,
                virtual_regions: RwLock::new(VirtualRegionList::new()),
                host_regions_gen: AtomicU64::new(0),
                host_region_pages: HostRegionPageBitmap::new(page_size),
                guest_virtual_regions: RwLock::new(VirtualRegionList::new()),
                tracked_coarse_bitmap: TrackedCoarseBitmap::new(),
                frame_number: AtomicU32::new(0),
                tracking_lock: ReentrantMutex::new(()),
            }),
        }
    }

    /// Report the frame that handles are checked in from now on.
    ///
    /// Whether a page is written often enough to become volatile is then judged by
    /// the frames in between, rather than by the number of checks. There can be
    /// hundreds of those in a frame, which makes a page that is written in every
    /// other frame look like it hardly ever is.
    ///
    /// `0`, the initial value, stands for not reporting frames.
    #[inline]
    pub fn set_frame_number(&self, frame: u32) {
        self.inner.set_frame_number(frame);
    }

    /// The frame last reported with [`Self::set_frame_number`].
    #[inline]
    #[must_use]
    pub fn frame_number(&self) -> u32 {
        self.inner.frame_number()
    }

    /// Lock-free O(1) check for whether `[va, va + size)` overlaps any tracked
    /// host `VirtualRegion`.
    ///
    /// Returns `false` only when no host region covers any page in `[va, va + size)`,
    /// letting precise-only host notifications skip `tracking_lock` and
    /// `virtual_regions.read()` on untracked report/semaphore pages.
    #[inline]
    #[must_use]
    pub fn has_host_region(&self, va: u64, size: u64) -> bool {
        self.inner.host_region_pages.has_any(va, size)
    }

    /// Page-align an address and size. Mirrors C# `PageAlign`.
    fn page_align(&self, address: u64, size: u64) -> (u64, u64) {
        let page_mask = self.inner.page_size as u64 - 1;
        let aligned_address = address & !page_mask;
        let aligned_size = ((address + size + page_mask) & !page_mask) - aligned_address;
        (aligned_address, aligned_size)
    }

    /// Notify tracking that a virtual range has been mapped.
    ///
    /// Mirrors C# `MemoryTracking.Map`.
    pub fn map(&self, va: u64, size: u64) {
        // Lock-free ~2 ns coarse bitmap fast-skip when `[va, va + size)` lies
        // completely outside all 64 MiB bands containing tracked regions.
        if !self.inner.tracked_coarse_bitmap.has_any(va, size) {
            return;
        }
        // Fast path: fresh guest heap/alias commits rarely overlap any
        // GPU-tracked virtual region. Checking the sorted region lists under
        // their shared read lock avoids stalling `shared.kernel.lock()` behind
        // `tracking_lock` while the GPU thread is flushing or uploading.
        // Linearizable with `RegionHandle::new` and `new_bulk`, which re-check
        // `is_range_mapped` after publishing their regions.
        if !self.inner.virtual_regions.read().has_overlap(va, size)
            && !self
                .inner
                .guest_virtual_regions
                .read()
                .has_overlap(va, size)
        {
            return;
        }

        // A mapping may mean we need to re-evaluate each VirtualRegion's
        // affected area. Find all handles that overlap with the range, we
        // need to recalculate their physical regions.
        let _lock = self.inner.tracking_lock.lock();
        let mut pending = Vec::new();

        for guest in [false, true] {
            let regions = if guest {
                &self.inner.guest_virtual_regions
            } else {
                &self.inner.virtual_regions
            };

            let overlaps = regions.read().find_overlaps_inline(va, size);

            for region in overlaps {
                // If the region has been fully remapped, signal that it has
                // been mapped again.
                let remapped = self
                    .inner
                    .memory_manager
                    .is_range_mapped(region.address(), region.size());
                if remapped {
                    region.signal_mapping_changed(true);
                }
                pending.extend(region.update_protection_deferred());
            }
        }
        flush_batched_reprotects(&self.inner, &mut pending);
    }

    /// Notify tracking that a virtual range has been unmapped.
    ///
    /// Mirrors C# `MemoryTracking.Unmap`.
    pub fn unmap(&self, va: u64, size: u64) {
        if !self.inner.tracked_coarse_bitmap.has_any(va, size) {
            return;
        }
        if !self.inner.virtual_regions.read().has_overlap(va, size)
            && !self
                .inner
                .guest_virtual_regions
                .read()
                .has_overlap(va, size)
        {
            return;
        }

        // An unmapping may mean we need to re-evaluate each VirtualRegion's
        // affected area. Find all handles that overlap with the range, we
        // need to notify them that the region was unmapped.
        let _lock = self.inner.tracking_lock.lock();

        for guest in [false, true] {
            let regions = if guest {
                &self.inner.guest_virtual_regions
            } else {
                &self.inner.virtual_regions
            };

            let overlaps = regions.read().find_overlaps_inline(va, size);

            for region in overlaps {
                region.signal_mapping_changed(false);
            }
        }
    }

    /// Begin tracking a single region.
    ///
    /// Returns a new [`RegionHandle`] that monitors the given address range.
    /// The handle's virtual regions are registered so
    /// [`Self::virtual_memory_event`] reaches its dirty flag.
    ///
    /// Mirrors C# `MemoryTracking.BeginTracking`.
    #[must_use]
    pub fn begin_tracking(
        &self,
        address: u64,
        size: u64,
        id: i32,
        flags: RegionFlags,
    ) -> RegionHandle {
        let (pa_address, pa_size) = self.page_align(address, size);
        let _lock = self.inner.tracking_lock.lock();
        let mapped = self.inner.memory_manager.is_range_mapped(address, size);
        RegionHandle::new(
            Arc::clone(&self.inner),
            pa_address,
            pa_size,
            address,
            size,
            id,
            flags,
            mapped,
        )
    }

    /// Begin tracking with a shared bitmap for the dirty flags of many handles.
    ///
    /// The handle of each of the `bits` tracks the `granularity` bytes at
    /// `address + bit * granularity`. They are passed to `add` in order, along with
    /// their bit.
    ///
    /// The tracking lock is released after every [`BULK_TRACKING_CHUNK`] handles, so
    /// that a large range does not hold up write faults until all of it is tracked.
    ///
    /// Mirrors a loop of C# `MemoryTracking.BeginTrackingBitmap`.
    #[allow(clippy::too_many_arguments, clippy::significant_drop_tightening)]
    pub(crate) fn begin_tracking_bitmap_bulk(
        &self,
        address: u64,
        granularity: u64,
        bitmap: &Arc<ConcurrentBitmap>,
        bits: Range<usize>,
        id: i32,
        flags: RegionFlags,
        mut add: impl FnMut(RegionHandle, usize),
    ) {
        let mut start = bits.start;
        while start < bits.end {
            let end = bits.end.min(start + BULK_TRACKING_CHUNK);
            let ranges: Vec<(u64, u64)> = (start..end)
                .map(|bit| self.page_align(address + bit as u64 * granularity, granularity))
                .collect();
            let lock = self.inner.tracking_lock.lock();
            let handles = RegionHandle::new_bulk(
                &self.inner,
                &ranges,
                address + start as u64 * granularity,
                granularity,
                bitmap,
                start,
                id,
                flags,
            );
            // Without this, the next chunk would usually get the lock again before
            // any thread that waits for it.
            ReentrantMutexGuard::unlock_fair(lock);
            for (bit, handle) in (start..end).zip(handles) {
                add(handle, bit);
            }
            start = end;
        }
    }

    /// Begin granular tracking using a [`MultiRegionHandle`].
    ///
    /// Mirrors C# `MemoryTracking.BeginGranularTracking`.
    #[must_use]
    pub fn begin_granular_tracking(
        &self,
        address: u64,
        size: u64,
        handles: Option<Vec<RegionHandle>>,
        granularity: u64,
        id: i32,
        flags: RegionFlags,
    ) -> MultiRegionHandle {
        MultiRegionHandle::new(self, address, size, handles, granularity, id, flags)
    }

    /// Begin smart granular tracking using a [`SmartMultiRegionHandle`].
    ///
    /// Mirrors C# `MemoryTracking.BeginSmartGranularTracking`.
    #[must_use]
    pub fn begin_smart_granular_tracking(
        &self,
        address: u64,
        size: u64,
        granularity: u64,
        id: i32,
    ) -> SmartMultiRegionHandle {
        let (address, size) = self.page_align(address, size);
        SmartMultiRegionHandle::new(self, address, size, granularity, id)
    }

    /// Records a single host [`VirtualRegion`] in the current thread's
    /// direct-mapped precise-event cache.
    ///
    /// Caller MUST hold `tracking_lock` and `virtual_regions.read()` so
    /// `regions_gen` is even and matches `region`'s exact `[start, end)` span.
    fn cache_host_precise_region(
        &self,
        address: u64,
        regions_gen: u64,
        region: &Arc<VirtualRegion>,
        sole_handle: Option<Weak<RegionHandleState>>,
    ) {
        if !self.inner.host_region_pages.supported {
            return;
        }
        let slot = host_precise_cache_slot(address, self.inner.host_region_pages.page_shift);
        let start = region.address();
        let end = region.end_address();
        let weak_region = Arc::downgrade(region);
        HOST_PRECISE_CACHE.with(|cache| {
            if let Ok(mut table) = cache.try_borrow_mut() {
                table[slot] = HostPreciseCacheEntry {
                    tracking_id: self.inner.id,
                    regions_gen,
                    start,
                    end,
                    region: Some(weak_region),
                    sole_handle,
                };
            }
        });
    }

    /// Executes prepared unlocked host `pre_action`s outside `tracking_lock`.
    fn run_host_unlocked_pre_actions(
        &self,
        event: HostPreciseEvent,
        flush_handles: InlineBuf<Arc<RegionHandleState>, 4>,
    ) {
        let outer_access = CURRENT_ACCESS.with(|access| {
            access.replace(Some(TrackedAccess {
                address: event.address,
                size: event.size,
                write: event.write,
                guest: false,
            }))
        });
        for handle in flush_handles {
            let work = {
                let _relock = self.inner.tracking_lock.lock();
                handle.prepare_unlocked_pre_action(event.address, event.size, false)
            };
            if let Some(work) = work {
                let _ = work.run();
            }
        }
        CURRENT_ACCESS.with(|access| access.set(outer_access));
    }

    /// Completes regular signaling, unlocked `pre_action` execution, and
    /// protection updates under `tracking_lock` for handles whose
    /// `try_signal_precise_only` returned `false` on the lock-free fast path,
    /// without invoking any handle's `precise_action` a second time.
    fn finish_precise_host_fallback(
        &self,
        event: HostPreciseEvent,
        cached_gen: u64,
        cached_region: &VirtualRegion,
        already_tried: &InlineBuf<Arc<RegionHandleState>, 8>,
        fallback: &InlineBuf<Arc<RegionHandleState>, 8>,
    ) {
        let lock = self.inner.tracking_lock.lock();

        if self.inner.host_regions_gen.load(Ordering::Acquire) == cached_gen {
            let needs_unlocked = fallback
                .iter()
                .any(|h| h.has_pending_or_inflight_pre_action());
            if !needs_unlocked {
                for handle in fallback.iter() {
                    handle.signal(event.address, event.size, event.write);
                }
                let mut pending = InlinePending::<8>::new();
                pending.add(cached_region.update_protection_deferred());
                pending.flush(&self.inner);
                return;
            }

            let mut flush_handles: InlineBuf<Arc<RegionHandleState>, 4> = InlineBuf::new();
            for handle in fallback.iter() {
                if handle.has_pending_or_inflight_pre_action() {
                    flush_handles.push(Arc::clone(handle));
                }
            }
            drop(lock);

            self.run_host_unlocked_pre_actions(event, flush_handles);

            let _relock = self.inner.tracking_lock.lock();
            if event.write {
                for handle in fallback.iter() {
                    handle.complete_write_signal(true);
                }
            }
            let mut pending = InlinePending::<8>::new();
            pending.add(cached_region.update_protection_deferred());
            pending.flush(&self.inner);
            return;
        }

        // `virtual_regions` changed while `try_signal_precise_only` ran (e.g.
        // re-entrant `begin_tracking` or concurrent split/add/remove). Process
        // all currently overlapping host regions without re-calling
        // `try_signal_precise_only` on handles in `already_tried`.
        self.finish_precise_host_fallback_changed(lock, event, already_tried, fallback);
    }

    /// Continuation of [`Self::finish_precise_host_fallback`] when
    /// `virtual_regions` changed concurrently with `try_signal_precise_only`.
    fn finish_precise_host_fallback_changed(
        &self,
        lock: ReentrantMutexGuard<'_, ()>,
        event: HostPreciseEvent,
        already_tried: &InlineBuf<Arc<RegionHandleState>, 8>,
        fallback: &InlineBuf<Arc<RegionHandleState>, 8>,
    ) {
        let overlaps = self
            .inner
            .virtual_regions
            .read()
            .find_overlaps_inline(event.address, event.size);
        if overlaps.is_empty() {
            return;
        }

        let mut flush_handles: InlineBuf<Arc<RegionHandleState>, 4> = InlineBuf::new();
        let mut last_flush_handles: InlineBuf<Arc<RegionHandleState>, 4> = InlineBuf::new();
        let mut handles_to_signal: InlineBuf<Arc<RegionHandleState>, 8> = InlineBuf::new();
        let mut regions_to_update: InlineBuf<Arc<VirtualRegion>, 8> = InlineBuf::new();

        for region in overlaps {
            let mut region_flush_handles: InlineBuf<Arc<RegionHandleState>, 4> = InlineBuf::new();
            let mut all_precise = true;
            for handle in region.handles_snapshot() {
                if event.exempt_id.is_some_and(|id| handle.id() == id) {
                    continue;
                }
                if already_tried.iter().any(|h| Arc::ptr_eq(h, &handle)) {
                    if !fallback.iter().any(|h| Arc::ptr_eq(h, &handle)) {
                        continue;
                    }
                } else if handle.try_signal_precise_only(event.address, event.size, event.write) {
                    continue;
                }
                all_precise = false;
                if handle.has_pending_or_inflight_pre_action() {
                    if !last_flush_handles.iter().any(|h| Arc::ptr_eq(h, &handle)) {
                        flush_handles.push(Arc::clone(&handle));
                    }
                    region_flush_handles.push(Arc::clone(&handle));
                }
                handles_to_signal.push(handle);
            }
            if !all_precise {
                regions_to_update.push(region);
            }
            last_flush_handles = region_flush_handles;
        }

        if flush_handles.is_empty() {
            for handle in handles_to_signal {
                handle.signal(event.address, event.size, event.write);
            }
            let mut pending = InlinePending::<8>::new();
            for region in regions_to_update {
                pending.add(region.update_protection_deferred());
            }
            pending.flush(&self.inner);
            return;
        }

        drop(lock);

        self.run_host_unlocked_pre_actions(event, flush_handles);

        let _relock = self.inner.tracking_lock.lock();
        if event.write {
            for handle in handles_to_signal {
                handle.complete_write_signal(true);
            }
        }
        let mut pending = InlinePending::<8>::new();
        for region in regions_to_update {
            pending.add(region.update_protection_deferred());
        }
        pending.flush(&self.inner);
    }

    /// Lock-free fast path for host-side (`guest == false`) `precise == true`
    /// events hitting a previously cached single [`VirtualRegion`].
    ///
    /// Returns `true` when the event has been completely handled (either via
    /// `precise_action` returning `true` without acquiring `tracking_lock` or
    /// `virtual_regions.read()`, or via [`Self::finish_precise_host_fallback`]
    /// without double-invoking any `precise_action`). Returns `false` only when
    /// no callback ran and the caller should proceed through the full
    /// `tracking_lock` path.
    fn try_precise_host_event_fast(&self, event: HostPreciseEvent) -> bool {
        if !self.inner.host_region_pages.supported {
            return false;
        }
        let Some(end) = event.address.checked_add(event.size) else {
            return false;
        };
        let cur_gen = self.inner.host_regions_gen.load(Ordering::Acquire);
        if (cur_gen & 1) != 0 {
            return false;
        }
        let slot = host_precise_cache_slot(event.address, self.inner.host_region_pages.page_shift);
        let cached = HOST_PRECISE_CACHE.with(|cache| {
            let Ok(table) = cache.try_borrow() else {
                return None;
            };
            let entry = &table[slot];
            if entry.tracking_id != self.inner.id
                || entry.regions_gen != cur_gen
                || event.address < entry.start
                || end > entry.end
            {
                return None;
            }
            let region = entry.region.as_ref()?.upgrade()?;
            let sole_handle = match entry.sole_handle.as_ref() {
                Some(weak) => Some(weak.upgrade()?),
                None => None,
            };
            Some((region, sole_handle))
        });
        let Some((region, sole_handle)) = cached else {
            return false;
        };

        if let Some(handle) = sole_handle {
            if event.exempt_id.is_some_and(|id| handle.id() == id) {
                return self.inner.host_regions_gen.load(Ordering::Acquire) == cur_gen;
            }
            if handle.is_unmapped() || handle.has_inflight_pre_action() {
                return false;
            }
            if handle.try_signal_precise_only(event.address, event.size, event.write) {
                return true;
            }
            let mut one: InlineBuf<Arc<RegionHandleState>, 8> = InlineBuf::new();
            one.push(handle);
            self.finish_precise_host_fallback(event, cur_gen, &region, &one, &one);
            return true;
        }

        let snapshot = region.snapshot_precise_handles(event.exempt_id);
        if self.inner.host_regions_gen.load(Ordering::Acquire) != cur_gen {
            return false;
        }
        match snapshot {
            PreciseHandlesSnapshot::Empty => true,
            PreciseHandlesSnapshot::HasPreAction => false,
            PreciseHandlesSnapshot::One(handle) => {
                if handle.is_unmapped() || handle.has_inflight_pre_action() {
                    return false;
                }
                if handle.try_signal_precise_only(event.address, event.size, event.write) {
                    return true;
                }
                let mut one: InlineBuf<Arc<RegionHandleState>, 8> = InlineBuf::new();
                one.push(handle);
                self.finish_precise_host_fallback(event, cur_gen, &region, &one, &one);
                true
            }
            PreciseHandlesSnapshot::Many(handles) => {
                if handles
                    .iter()
                    .any(|h| h.is_unmapped() || h.has_inflight_pre_action())
                {
                    return false;
                }
                let mut fallback: InlineBuf<Arc<RegionHandleState>, 8> = InlineBuf::new();
                for handle in handles.iter() {
                    if !handle.try_signal_precise_only(event.address, event.size, event.write) {
                        fallback.push(Arc::clone(handle));
                    }
                }
                if fallback.is_empty() {
                    return true;
                }
                self.finish_precise_host_fallback(event, cur_gen, &region, &handles, &fallback);
                true
            }
        }
    }

    /// Signal that a virtual memory event occurred.
    ///
    /// Overlapping virtual regions are signalled, which propagates to every
    /// attached handle (dirty flags, pre-actions) and recomputes each
    /// region's protection.
    ///
    /// Returns `true` if any tracking region consumed the event (or the
    /// range should be retried after protection restore); `false` when the
    /// access hit unmapped, untracked memory (where C# throws
    /// `InvalidMemoryRegionException`).
    ///
    /// Mirrors C# `MemoryTracking.VirtualMemoryEvent`.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn virtual_memory_event(
        &self,
        address: u64,
        size: u64,
        write: bool,
        precise: bool,
        exempt_id: Option<i32>,
        guest: bool,
    ) -> bool {
        struct WriteFaultGenGuard(bool);
        impl Drop for WriteFaultGenGuard {
            #[inline]
            fn drop(&mut self) {
                if self.0 {
                    GLOBAL_WRITE_FAULT_GEN.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        if precise && !guest && size > 0 {
            if !self.inner.host_region_pages.has_any(address, size) {
                return true;
            }
            let event = HostPreciseEvent {
                address,
                size,
                write,
                exempt_id,
            };
            if self.try_precise_host_event_fast(event) {
                if write {
                    GLOBAL_WRITE_FAULT_GEN.fetch_add(1, Ordering::SeqCst);
                }
                return true;
            }
        }

        let mut write_gen_guard = WriteFaultGenGuard(false);

        // Look up the virtual region using the region list.
        // Signal up the chain to relevant handles.
        let lock = self.inner.tracking_lock.lock();

        let regions_lock = if guest {
            &self.inner.guest_virtual_regions
        } else {
            &self.inner.virtual_regions
        };

        let overlaps: InlineBuf<Arc<VirtualRegion>, 8> = 'lookup: {
            let list = regions_lock.read();
            let overlap_slice = list.overlaps_slice(address, size);

            if overlap_slice.is_empty() {
                drop(list);
                if !precise {
                    if self.inner.memory_manager.is_range_mapped(address, size) {
                        // A page can be protected after its virtual region is
                        // removed; restore R/W so the access can be retried (C#
                        // returns true here too).
                        //
                        // `tracking_lock` has to stay held across the call, even
                        // though no region overlaps the page. Without it:
                        //   1. This thread sees no region and releases the lock.
                        //   2. Another thread registers a region on this page and
                        //      write-protects it, caching `READ` as its
                        //      `last_permission`.
                        //   3. This thread makes the page writable.
                        // Guest writes to the region then go unreported, and
                        // protecting it again is skipped because of the cached
                        // permission, so the GPU keeps using stale data.
                        //
                        // Checking a generation count afterward and protecting the
                        // page again would not help: between 3 and the check, the
                        // guest can write without a fault, and the GPU can find the
                        // region clean. Checking it before 3 only narrows the
                        // window. Registering a region takes `tracking_lock`, so
                        // holding it rules out step 2 altogether.
                        //
                        // The usual way to get here is losing a race against the
                        // removal of the region, which already restored R/W. The
                        // Windows guest memory detects that without a lock or a
                        // system call, so little is left to gain anyway.
                        let page_mask = self.inner.page_size as u64 - 1;
                        self.inner.memory_manager.tracking_reprotect(
                            address & !page_mask,
                            self.inner.page_size as u64,
                            MemoryPermission::READ_WRITE,
                            guest,
                        );
                        return true;
                    }
                    return false;
                }
                return true;
            }

            write_gen_guard.0 = write;

            // Hot zero-allocation, zero-Arc-clone fast path for non-precise
            // accesses (e.g. guest write faults) where no overlapping handle
            // has a pending/in-flight `pre_action` or user callback (`on_dirty`
            // / custom `parent_signal`) that could re-enter `MemoryTracking` or
            // drop `tracking_lock`. `regions_lock.read()` is always dropped
            // before calling `protect_virtual_region` or any fallback callback.
            if !precise {
                if overlap_slice.len() == 1 {
                    if let FastSignalOutcome::Handled(update) =
                        overlap_slice[0].try_signal_fast(write, exempt_id)
                    {
                        let mut pending = InlinePending::<MAX_WRITE_FAULT_REGIONS>::new();
                        // Without an update, another thread was faster to handle this.
                        if write && guest && exempt_id.is_none() && update.is_some() {
                            list.signal_writes_ahead(&overlap_slice[0], &mut pending);
                        }
                        drop(list);
                        pending.add(update);
                        pending.flush(&self.inner);
                        return true;
                    }
                } else if overlap_slice
                    .iter()
                    .all(|r| r.is_fast_signal_eligible(write, exempt_id))
                {
                    let mut pending = InlinePending::<8>::new();
                    let mut fallback_from: Option<usize> = None;
                    for (idx, region) in overlap_slice.iter().enumerate() {
                        match region.try_signal_fast(write, exempt_id) {
                            FastSignalOutcome::Handled(update) => pending.add(update),
                            FastSignalOutcome::NeedsFallback => {
                                fallback_from = Some(idx);
                                break;
                            }
                        }
                    }

                    let mut remaining = InlineBuf::new();
                    if let Some(start_idx) = fallback_from {
                        for region in &overlap_slice[start_idx..] {
                            remaining.push(Arc::clone(region));
                        }
                    }
                    drop(list);
                    pending.flush(&self.inner);
                    if fallback_from.is_none() {
                        return true;
                    }
                    break 'lookup remaining;
                }
            } else if overlap_slice.len() == 1 {
                // Zero-heap-alloc single-region fast path for precise events
                // (e.g. GPU counter writebacks & DMA resource writes). Snapshot
                // non-exempt handles once under `list`, skipping `InlineBuf`
                // overhead for 0 or 1 handle and skipping all `Arc` clones when
                // any handle has a pending/in-flight `pre_action`. Drop `list`
                // BEFORE invoking any callback so re-entrant callbacks can still
                // acquire `regions_lock.write()` without deadlocking.
                let snapshot = overlap_slice[0].snapshot_precise_handles(exempt_id);
                if !guest {
                    let cached_gen = self.inner.host_regions_gen.load(Ordering::Acquire);
                    let sole_handle = match (&snapshot, exempt_id) {
                        (PreciseHandlesSnapshot::One(h), None) => Some(Arc::downgrade(h)),
                        (PreciseHandlesSnapshot::HasPreAction, _)
                        | (
                            PreciseHandlesSnapshot::One(_) | PreciseHandlesSnapshot::Empty,
                            Some(_),
                        ) => overlap_slice[0].sole_handle().as_ref().map(Arc::downgrade),
                        _ => None,
                    };
                    self.cache_host_precise_region(
                        address,
                        cached_gen,
                        &overlap_slice[0],
                        sole_handle,
                    );
                }
                if !matches!(snapshot, PreciseHandlesSnapshot::HasPreAction) {
                    drop(list);
                    let actual_size = if guest && self.inner.single_byte_guest_tracking {
                        size + self.inner.page_size as u64
                    } else {
                        size
                    };
                    let mut failed: InlineBuf<Arc<RegionHandleState>, 8> = InlineBuf::new();
                    match snapshot {
                        PreciseHandlesSnapshot::Empty => {}
                        PreciseHandlesSnapshot::One(handle) => {
                            if !handle.try_signal_precise_only(address, actual_size, write) {
                                failed.push(handle);
                            }
                        }
                        PreciseHandlesSnapshot::Many(handles) => {
                            for handle in handles {
                                if !handle.try_signal_precise_only(address, actual_size, write) {
                                    failed.push(handle);
                                }
                            }
                        }
                        PreciseHandlesSnapshot::HasPreAction => unreachable!(),
                    }
                    if failed.is_empty() {
                        return true;
                    }
                    if !failed
                        .iter()
                        .any(|h| h.has_pending_or_inflight_pre_action())
                    {
                        for handle in failed {
                            handle.signal(address, actual_size, write);
                        }
                        // At least one handle fell back to regular signaling; refresh
                        // protection on the overlapping region(s) outside callbacks.
                        let mut pending = InlinePending::<8>::new();
                        {
                            let list = regions_lock.read();
                            for r in list.overlaps_slice(address, size) {
                                pending.add(r.update_protection_deferred());
                            }
                            drop(list);
                        }
                        pending.flush(&self.inner);
                        return true;
                    }
                    // At least one non-precise handle has a pending/in-flight
                    // `pre_action`: release `tracking_lock` before invoking it so
                    // `GPU.MainThread` never deadlocks on global tracking ops.
                    let mut flush_handles: InlineBuf<Arc<RegionHandleState>, 4> = InlineBuf::new();
                    let mut handles_to_dirty: InlineBuf<Arc<RegionHandleState>, 4> =
                        InlineBuf::new();
                    for handle in failed {
                        if handle.has_pending_or_inflight_pre_action() {
                            flush_handles.push(Arc::clone(&handle));
                        }
                        if write {
                            handles_to_dirty.push(handle);
                        }
                    }
                    let mut regions_to_update: InlineBuf<Arc<VirtualRegion>, 8> = InlineBuf::new();
                    {
                        let list = regions_lock.read();
                        for r in list.overlaps_slice(address, size) {
                            regions_to_update.push(Arc::clone(r));
                        }
                        drop(list);
                    }
                    drop(lock);
                    let mut completed_handles: InlineBuf<Arc<RegionHandleState>, 4> =
                        InlineBuf::new();
                    let outer_access = CURRENT_ACCESS.with(|access| {
                        access.replace(Some(TrackedAccess {
                            address,
                            size,
                            write,
                            guest,
                        }))
                    });
                    let deferred_guard = VmeDeferredReprotectGuard::enter(&self.inner);
                    for handle in flush_handles {
                        let work = {
                            let _relock = self.inner.tracking_lock.lock();
                            handle.prepare_unlocked_pre_action(address, actual_size, guest)
                        };
                        if let Some(work) = work {
                            completed_handles.push(work.run());
                        }
                    }
                    let deferred_handles = deferred_guard.take_handles();
                    CURRENT_ACCESS.with(|access| access.set(outer_access));
                    let _relock = self.inner.tracking_lock.lock();
                    for handle in handles_to_dirty {
                        handle.complete_write_signal(true);
                    }
                    if guest {
                        for handle in completed_handles {
                            handle.clear_rearmed_pre_action_if_idle();
                        }
                    }
                    if deferred_handles.is_empty() {
                        let mut pending = InlinePending::<8>::new();
                        for region in regions_to_update {
                            pending.add(region.update_protection_deferred());
                        }
                        pending.flush(&self.inner);
                    } else {
                        let mut batched = Vec::with_capacity(
                            regions_to_update.len() + deferred_handles.len() * 2,
                        );
                        for region in regions_to_update {
                            if let Some(update) = region.update_protection_deferred() {
                                batched.push(update);
                            }
                        }
                        for handle in deferred_handles {
                            handle.update_regions_protection_deferred(&mut batched);
                        }
                        flush_batched_reprotects(&self.inner, &mut batched);
                    }
                    return true;
                }
            }

            let mut collected = InlineBuf::new();
            for region in overlap_slice {
                collected.push(Arc::clone(region));
            }
            collected
        };

        let actual_size = if guest && self.inner.single_byte_guest_tracking {
            // Increase the access size to trigger handles with misaligned
            // accesses.
            size + self.inner.page_size as u64
        } else {
            size
        };

        let needs_unlocked = overlaps
            .iter()
            .any(|r| r.any_pending_or_inflight_pre_action(exempt_id));

        let mut pending = InlinePending::<8>::new();

        if !needs_unlocked {
            // Callbacks may reprotect regions themselves, so run all of them
            // before computing the updates to batch.
            let mut regions_to_update: InlineBuf<&VirtualRegion, 8> = InlineBuf::new();
            for region in overlaps.iter() {
                if region.signal_handles(address, actual_size, write, precise, exempt_id) {
                    regions_to_update.push(region);
                }
            }
            for region in regions_to_update {
                pending.add(region.update_protection_deferred());
            }
            pending.flush(&self.inner);
            return true;
        }

        // Release `tracking_lock` while any blocking `pre_action` (e.g. GPU
        // buffer `external_flush` -> `wait_sync`) executes so `GPU.MainThread`
        // never stalls on global tracking operations during guest readbacks
        // (mirrors C# `Monitor.Exit(_tracking.TrackingLock)` in `RegionHandle.Signal`).
        let mut flush_handles: InlineBuf<Arc<RegionHandleState>, 4> = InlineBuf::new();
        // Those of the previous region, as a handle may span several.
        let mut last_flush_handles: InlineBuf<Arc<RegionHandleState>, 4> = InlineBuf::new();
        let mut handles_to_dirty: InlineBuf<Arc<RegionHandleState>, 4> = InlineBuf::new();
        let mut regions_to_update: InlineBuf<Arc<VirtualRegion>, 8> = InlineBuf::new();

        for region in overlaps {
            let mut region_flush_handles = InlineBuf::new();
            let mut all_precise = true;
            for handle in region.handles_snapshot() {
                if exempt_id.is_some_and(|id| handle.id() == id) {
                    continue;
                }
                if precise && handle.try_signal_precise_only(address, actual_size, write) {
                    continue;
                }
                all_precise = false;
                if handle.has_pending_or_inflight_pre_action() {
                    if !last_flush_handles.iter().any(|h| Arc::ptr_eq(h, &handle)) {
                        flush_handles.push(Arc::clone(&handle));
                    }
                    region_flush_handles.push(Arc::clone(&handle));
                }
                if write {
                    handles_to_dirty.push(handle);
                }
            }
            if !precise || !all_precise {
                regions_to_update.push(region);
            }
            last_flush_handles = region_flush_handles;
        }

        drop(lock);

        if !flush_handles.is_empty() {
            static VME_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static VME_LOG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if *VME_DIAG.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
                let n = VME_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 15 {
                    eprintln!(
                        "[diag-vme] #{n} addr={address:#x}+{size} write={write} precise={precise} guest={guest} acts={}",
                        flush_handles.len(),
                    );
                }
            }
        }

        let mut completed_handles: InlineBuf<Arc<RegionHandleState>, 4> = InlineBuf::new();
        let outer_access = CURRENT_ACCESS.with(|access| {
            access.replace(Some(TrackedAccess {
                address,
                size,
                write,
                guest,
            }))
        });
        let deferred_guard = VmeDeferredReprotectGuard::enter(&self.inner);
        for handle in flush_handles {
            // Only taken when its turn comes. Until then, its owner can still write the
            // data back early and clear the action, which spares this thread the wait.
            // The page stays inaccessible either way: a handle demands that for as long
            // as its action is armed or running.
            let work = {
                let _relock = self.inner.tracking_lock.lock();
                handle.prepare_unlocked_pre_action(address, actual_size, guest)
            };
            if let Some(work) = work {
                completed_handles.push(work.run());
            }
        }
        let deferred_handles = deferred_guard.take_handles();
        CURRENT_ACCESS.with(|access| access.set(outer_access));

        let _relock = self.inner.tracking_lock.lock();
        for handle in handles_to_dirty {
            handle.complete_write_signal(true);
        }
        // Guarantee forward progress on guest page faults: if `GPU.MainThread`
        // concurrently re-armed `pre_action` on a handle while its unlocked
        // flush was running, clear that re-armed action before updating page
        // protection so the page lifts from `NONE` and the faulting guest
        // instruction retires without livelocking. Any newer GPU-modified range
        // (`sync_number > wait_sync`) remains tracked in `BufferModifiedRangeList`
        // and re-arms page protection at the next syncpoint/fence release.
        if guest {
            for handle in completed_handles {
                handle.clear_rearmed_pre_action_if_idle();
            }
        }
        if deferred_handles.is_empty() {
            for region in regions_to_update {
                pending.add(region.update_protection_deferred());
            }
            pending.flush(&self.inner);
        } else {
            let mut batched =
                Vec::with_capacity(regions_to_update.len() + deferred_handles.len() * 2);
            for region in regions_to_update {
                if let Some(update) = region.update_protection_deferred() {
                    batched.push(update);
                }
            }
            for handle in deferred_handles {
                handle.update_regions_protection_deferred(&mut batched);
            }
            flush_batched_reprotects(&self.inner, &mut batched);
        }

        true
    }

    /// Probe all handles attached to a single guest `VirtualRegion` half under
    /// `tracking_lock` to decide whether `[address, address + size)` can be
    /// emulated without flushing.
    fn probe_subpage_half(
        handles: &InlineBuf<Arc<RegionHandleState>, 8>,
        address: u64,
        size: u64,
        is_write: bool,
    ) -> Result<SubPageHalfProbe, SubPageEmulateOutcome> {
        let mut any_armed = false;
        let mut all_armed_completed = true;
        let mut any_overwrite_hit = false;
        let mut clear_target: Option<Arc<dyn SubPageHandler>> = None;
        let mut clear_target_count: usize = 0;
        let mut drain_target: Option<Arc<dyn SubPageHandler>> = None;
        let mut drain_target_count: usize = 0;

        for handle in handles.iter() {
            if handle.has_pending_or_inflight_pre_action() {
                any_armed = true;
                if handle.is_unmapped() || handle.has_inflight_pre_action() {
                    return Err(SubPageEmulateOutcome::MustFlush);
                }
                let Some(subpage) = handle.subpage_handler() else {
                    if !handle.overlaps_real_range(address, size) {
                        all_armed_completed = false;
                        continue;
                    }
                    return Err(SubPageEmulateOutcome::MustFlush);
                };
                match subpage.probe(address, size, is_write) {
                    SubPageDecision::AllowDisjointRead if !is_write => all_armed_completed = false,
                    SubPageDecision::AllowDisjointWrite if is_write => all_armed_completed = false,
                    SubPageDecision::AllowCompletedReadDrain if !is_write => {
                        all_armed_completed = false;
                        drain_target_count += 1;
                        if drain_target_count > 1 {
                            return Err(SubPageEmulateOutcome::MustFlush);
                        }
                        drain_target = Some(subpage);
                    }
                    SubPageDecision::AllowOverwriteHit if is_write => {
                        all_armed_completed = false;
                        any_overwrite_hit = true;
                        clear_target_count += 1;
                        if clear_target_count > 1 {
                            return Err(SubPageEmulateOutcome::MustFlush);
                        }
                        clear_target = Some(subpage);
                    }
                    SubPageDecision::AlreadyCompletedDisjoint => {}
                    SubPageDecision::AlreadyCompletedHit => {
                        return Ok(SubPageHalfProbe::AlreadyCompletedHit);
                    }
                    _ => return Err(SubPageEmulateOutcome::MustFlush),
                }
            } else if is_write && !handle.is_unmapped() && handle.overlaps_real_range(address, size)
            {
                if let Some(subpage) = handle.subpage_handler() {
                    match subpage.probe_unarmed_write(address, size) {
                        SubPageDecision::AllowDisjointWrite
                        | SubPageDecision::AlreadyCompletedDisjoint => {}
                        SubPageDecision::AllowOverwriteHit => {
                            any_overwrite_hit = true;
                            clear_target_count += 1;
                            if clear_target_count > 1 {
                                return Err(SubPageEmulateOutcome::MustFlush);
                            }
                            clear_target = Some(subpage);
                        }
                        _ => return Err(SubPageEmulateOutcome::MustFlush),
                    }
                }
            }
        }

        if !any_armed {
            return Ok(SubPageHalfProbe::Unarmed {
                any_overwrite_hit,
                clear_target,
            });
        }
        if all_armed_completed {
            return Ok(SubPageHalfProbe::AlreadyCompletedDisjoint);
        }
        Ok(SubPageHalfProbe::ArmedAllowed {
            any_overwrite_hit,
            clear_target,
            drain_target,
        })
    }

    /// Probe all handles attached to a single guest `VirtualRegion` under
    /// `tracking_lock` to decide whether `[address, address + size)` can be
    /// emulated without flushing.
    #[allow(clippy::type_complexity)]
    fn probe_subpage_handles(
        handles: &InlineBuf<Arc<RegionHandleState>, 8>,
        address: u64,
        size: u64,
        is_write: bool,
    ) -> Result<
        (
            bool,
            Option<Arc<dyn SubPageHandler>>,
            Option<Arc<dyn SubPageHandler>>,
        ),
        SubPageEmulateOutcome,
    > {
        match Self::probe_subpage_half(handles, address, size, is_write)? {
            SubPageHalfProbe::Unarmed { .. } => Err(SubPageEmulateOutcome::NotApplicable),
            SubPageHalfProbe::AlreadyCompletedDisjoint | SubPageHalfProbe::AlreadyCompletedHit => {
                Err(SubPageEmulateOutcome::AlreadyCompleted)
            }
            SubPageHalfProbe::ArmedAllowed {
                any_overwrite_hit,
                clear_target,
                drain_target,
            } => Ok((any_overwrite_hit, clear_target, drain_target)),
        }
    }

    /// Combine probe results for two adjacent 4 KiB halves into a single
    /// emulation plan, rejecting partial overwrite-clear pairs and completed
    /// hits paired with in-flight siblings.
    fn combine_two_page_probes(
        p0: SubPageHalfProbe,
        addr0: u64,
        size0: u64,
        p1: SubPageHalfProbe,
        addr1: u64,
        size1: u64,
    ) -> Result<TwoPageProbePlan, SubPageEmulateOutcome> {
        let in_flight0 = matches!(p0, SubPageHalfProbe::ArmedAllowed { .. });
        let in_flight1 = matches!(p1, SubPageHalfProbe::ArmedAllowed { .. });
        if !in_flight0 && !in_flight1 {
            let any_completed = matches!(
                p0,
                SubPageHalfProbe::AlreadyCompletedDisjoint | SubPageHalfProbe::AlreadyCompletedHit
            ) || matches!(
                p1,
                SubPageHalfProbe::AlreadyCompletedDisjoint | SubPageHalfProbe::AlreadyCompletedHit
            );
            return if any_completed {
                Err(SubPageEmulateOutcome::AlreadyCompleted)
            } else {
                Err(SubPageEmulateOutcome::NotApplicable)
            };
        }
        if matches!(p0, SubPageHalfProbe::AlreadyCompletedHit)
            || matches!(p1, SubPageHalfProbe::AlreadyCompletedHit)
        {
            return Err(SubPageEmulateOutcome::MustFlush);
        }

        let unpack = |probe: SubPageHalfProbe| match probe {
            SubPageHalfProbe::Unarmed {
                any_overwrite_hit,
                clear_target,
            } => (any_overwrite_hit, clear_target, None, false),
            SubPageHalfProbe::AlreadyCompletedDisjoint => (false, None, None, true),
            SubPageHalfProbe::ArmedAllowed {
                any_overwrite_hit,
                clear_target,
                drain_target,
            } => (any_overwrite_hit, clear_target, drain_target, true),
            SubPageHalfProbe::AlreadyCompletedHit => unreachable!(),
        };
        let (hit0, clear0, drain0, armed0) = unpack(p0);
        let (hit1, clear1, drain1, armed1) = unpack(p1);
        let clear_target = match (clear0, clear1) {
            (Some(_), Some(_)) => return Err(SubPageEmulateOutcome::MustFlush),
            (Some(c), None) => Some((c, addr0, size0)),
            (None, Some(c)) => Some((c, addr1, size1)),
            (None, None) => None,
        };
        Ok(TwoPageProbePlan {
            any_overwrite_hit: hit0 || hit1,
            clear_target,
            drain0,
            drain1,
            armed0,
            armed1,
        })
    }

    /// Snapshot the handle list of the single guest `VirtualRegion` covering
    /// `[address, address + size)` under `tracking_lock`.
    fn snapshot_single_guest_region(
        &self,
        address: u64,
        size: u64,
    ) -> Result<InlineBuf<Arc<RegionHandleState>, 8>, SubPageEmulateOutcome> {
        let list = self.inner.guest_virtual_regions.read();
        let snapshot = match list.overlaps_slice(address, size) {
            [] => Err(SubPageEmulateOutcome::NotApplicable),
            [region] => Ok(region.handles_snapshot()),
            _ => Err(SubPageEmulateOutcome::MustFlush),
        };
        drop(list);
        snapshot
    }

    /// Snapshot the optional guest `VirtualRegion`s covering two adjacent
    /// sub-page halves under `tracking_lock`.
    #[allow(clippy::type_complexity)]
    fn snapshot_two_page_regions(
        &self,
        addr0: u64,
        size0: u64,
        addr1: u64,
        size1: u64,
    ) -> Result<(Option<Arc<VirtualRegion>>, Option<Arc<VirtualRegion>>), SubPageEmulateOutcome>
    {
        let list = self.inner.guest_virtual_regions.read();
        let o0 = list.overlaps_slice(addr0, size0);
        let o1 = list.overlaps_slice(addr1, size1);
        let res = if o0.len() > 1 || o1.len() > 1 {
            Err(SubPageEmulateOutcome::MustFlush)
        } else {
            Ok((o0.first().cloned(), o1.first().cloned()))
        };
        drop(list);
        res
    }

    /// Record post-write dirty notifications for one half of a sub-page write
    /// while holding `tracking_lock`, lifting protection on an unarmed `READ`
    /// half when a handle falls back to whole-page dirtying.
    fn finish_subpage_write_half(&self, half: &SubPageHalfWrite<'_>) {
        let mut any_dirtied = false;
        for handle in half.handles.iter() {
            if !handle.is_unmapped() && handle.overlaps_real_range(half.address, half.size) {
                let absorbed = handle
                    .subpage_handler()
                    .is_some_and(|handler| handler.mark_after_write(half.address, half.size));
                if !absorbed {
                    handle.complete_write_signal(true);
                    any_dirtied = true;
                }
            }
        }
        if !half.was_armed && any_dirtied {
            if let Some(region) = half.region {
                if let Some((addr, sz, perm, guest)) = region.update_protection_deferred() {
                    self.inner.protect_virtual_region(addr, sz, perm, guest);
                }
            }
        }
    }

    /// Single-region implementation of [`Self::try_emulate_subpage`].
    fn try_emulate_subpage_single_region(
        &self,
        address: u64,
        size: u64,
        is_write: bool,
        do_io: impl FnOnce() -> bool,
    ) -> SubPageEmulateOutcome {
        let drain_handler = {
            let _lock = self.inner.tracking_lock.lock();
            let handles = match self.snapshot_single_guest_region(address, size) {
                Ok(h) => h,
                Err(outcome) => return outcome,
            };
            let (any_overwrite_hit, clear_target, drain_target) =
                match Self::probe_subpage_handles(&handles, address, size, is_write) {
                    Ok(res) => res,
                    Err(outcome) => return outcome,
                };

            if let Some(drain_handler) = drain_target {
                drain_handler
            } else {
                if !self.inner.memory_manager.is_range_mapped(address, size) {
                    return SubPageEmulateOutcome::NotApplicable;
                }
                if !is_write {
                    return if do_io() {
                        SubPageEmulateOutcome::EmulatedRead
                    } else {
                        SubPageEmulateOutcome::MustFlush
                    };
                }
                if clear_target.is_some_and(|target| !target.try_clear_before_write(address, size))
                {
                    return SubPageEmulateOutcome::MustFlush;
                }
                if !do_io() {
                    return SubPageEmulateOutcome::MustFlush;
                }
                for handle in handles {
                    if !handle.is_unmapped() && handle.overlaps_real_range(address, size) {
                        let absorbed = handle
                            .subpage_handler()
                            .is_some_and(|handler| handler.mark_after_write(address, size));
                        if !absorbed {
                            handle.complete_write_signal(true);
                        }
                    }
                }
                return if any_overwrite_hit {
                    SubPageEmulateOutcome::EmulatedWriteHit
                } else {
                    SubPageEmulateOutcome::EmulatedWrite
                };
            }
        };

        // Drain the hit read range with `tracking_lock` released so renderer I/O
        // or a shorter hit-only `wait_sync` can never deadlock against GPU work.
        if !drain_handler.drain_hit_read_unlocked(address, size) {
            return SubPageEmulateOutcome::MustFlush;
        }

        // Re-acquire `tracking_lock` and verify the drained range is now clean
        // before serving the guest load while leaving sibling in-flight work armed.
        let _lock = self.inner.tracking_lock.lock();
        let handles = match self.snapshot_single_guest_region(address, size) {
            Ok(h) => h,
            Err(outcome) => return outcome,
        };
        match Self::probe_subpage_handles(&handles, address, size, false) {
            Ok((_, _, None)) => {}
            Ok((_, _, Some(_))) => return SubPageEmulateOutcome::MustFlush,
            Err(outcome) => return outcome,
        }
        if !self.inner.memory_manager.is_range_mapped(address, size) {
            return SubPageEmulateOutcome::NotApplicable;
        }
        if do_io() {
            SubPageEmulateOutcome::EmulatedRead
        } else {
            SubPageEmulateOutcome::MustFlush
        }
    }

    /// Re-verify and serve a 2-page-straddling read after unlocked draining.
    fn finish_two_page_drained_read(
        &self,
        address: u64,
        size: u64,
        split: u64,
        do_io: impl FnOnce() -> bool,
    ) -> SubPageEmulateOutcome {
        let addr0 = address;
        let size0 = split - address;
        let addr1 = split;
        let size1 = address + size - split;

        let _lock = self.inner.tracking_lock.lock();
        let (reg0, reg1) = match self.snapshot_two_page_regions(addr0, size0, addr1, size1) {
            Ok(regs) => regs,
            Err(outcome) => return outcome,
        };
        if let (Some(r0), Some(r1)) = (&reg0, &reg1) {
            if Arc::ptr_eq(r0, r1) {
                let handles = r0.handles_snapshot();
                match Self::probe_subpage_handles(&handles, address, size, false) {
                    Ok((_, _, None)) => {}
                    Ok((_, _, Some(_))) => return SubPageEmulateOutcome::MustFlush,
                    Err(outcome) => return outcome,
                }
                if !self.inner.memory_manager.is_range_mapped(address, size) {
                    return SubPageEmulateOutcome::NotApplicable;
                }
                return if do_io() {
                    SubPageEmulateOutcome::EmulatedRead
                } else {
                    SubPageEmulateOutcome::MustFlush
                };
            }
        }
        let handles0 = reg0
            .as_deref()
            .map_or_else(InlineBuf::new, VirtualRegion::handles_snapshot);
        let handles1 = reg1
            .as_deref()
            .map_or_else(InlineBuf::new, VirtualRegion::handles_snapshot);
        let p0 = match Self::probe_subpage_half(&handles0, addr0, size0, false) {
            Ok(p) => p,
            Err(outcome) => return outcome,
        };
        let p1 = match Self::probe_subpage_half(&handles1, addr1, size1, false) {
            Ok(p) => p,
            Err(outcome) => return outcome,
        };
        match Self::combine_two_page_probes(p0, addr0, size0, p1, addr1, size1) {
            Ok(plan) if plan.drain0.is_none() && plan.drain1.is_none() => {}
            Ok(_) => return SubPageEmulateOutcome::MustFlush,
            Err(outcome) => return outcome,
        }
        if !self.inner.memory_manager.is_range_mapped(address, size) {
            return SubPageEmulateOutcome::NotApplicable;
        }
        if do_io() {
            SubPageEmulateOutcome::EmulatedRead
        } else {
            SubPageEmulateOutcome::MustFlush
        }
    }

    /// Two-page-straddling implementation of [`Self::try_emulate_subpage`].
    fn try_emulate_subpage_two_page(
        &self,
        address: u64,
        size: u64,
        split: u64,
        is_write: bool,
        do_io: impl FnOnce() -> bool,
    ) -> SubPageEmulateOutcome {
        let addr0 = address;
        let size0 = split - address;
        let addr1 = split;
        let size1 = address + size - split;

        let drains = {
            let lock = self.inner.tracking_lock.lock();
            let (reg0, reg1) = match self.snapshot_two_page_regions(addr0, size0, addr1, size1) {
                Ok(regs) => regs,
                Err(outcome) => return outcome,
            };
            if let (Some(r0), Some(r1)) = (&reg0, &reg1) {
                if Arc::ptr_eq(r0, r1) {
                    drop(lock);
                    return self.try_emulate_subpage_single_region(address, size, is_write, do_io);
                }
            }
            let handles0 = reg0
                .as_deref()
                .map_or_else(InlineBuf::new, VirtualRegion::handles_snapshot);
            let handles1 = reg1
                .as_deref()
                .map_or_else(InlineBuf::new, VirtualRegion::handles_snapshot);
            let p0 = match Self::probe_subpage_half(&handles0, addr0, size0, is_write) {
                Ok(p) => p,
                Err(outcome) => return outcome,
            };
            let p1 = match Self::probe_subpage_half(&handles1, addr1, size1, is_write) {
                Ok(p) => p,
                Err(outcome) => return outcome,
            };
            let plan = match Self::combine_two_page_probes(p0, addr0, size0, p1, addr1, size1) {
                Ok(plan) => plan,
                Err(outcome) => return outcome,
            };

            if plan.drain0.is_some() || plan.drain1.is_some() {
                (plan.drain0, plan.drain1)
            } else {
                if !self.inner.memory_manager.is_range_mapped(address, size) {
                    return SubPageEmulateOutcome::NotApplicable;
                }
                if !is_write {
                    return if do_io() {
                        SubPageEmulateOutcome::EmulatedRead
                    } else {
                        SubPageEmulateOutcome::MustFlush
                    };
                }
                if let Some((target, c_addr, c_size)) = plan.clear_target {
                    if !target.try_clear_before_write(c_addr, c_size) {
                        return SubPageEmulateOutcome::MustFlush;
                    }
                }
                if !do_io() {
                    return SubPageEmulateOutcome::MustFlush;
                }
                self.finish_subpage_write_half(&SubPageHalfWrite {
                    address: addr0,
                    size: size0,
                    region: reg0.as_deref(),
                    handles: &handles0,
                    was_armed: plan.armed0,
                });
                self.finish_subpage_write_half(&SubPageHalfWrite {
                    address: addr1,
                    size: size1,
                    region: reg1.as_deref(),
                    handles: &handles1,
                    was_armed: plan.armed1,
                });
                return if plan.any_overwrite_hit {
                    SubPageEmulateOutcome::EmulatedWriteHit
                } else {
                    SubPageEmulateOutcome::EmulatedWrite
                };
            }
        };

        if let Some(d0) = drains.0 {
            if !d0.drain_hit_read_unlocked(addr0, size0) {
                return SubPageEmulateOutcome::MustFlush;
            }
        }
        if let Some(d1) = drains.1 {
            if !d1.drain_hit_read_unlocked(addr1, size1) {
                return SubPageEmulateOutcome::MustFlush;
            }
        }

        self.finish_two_page_drained_read(address, size, split, do_io)
    }

    /// Attempt to serve a single-instruction guest access via the unprotected
    /// backing alias under `tracking_lock`, keeping `MemoryPermission::NONE`
    /// armed.
    ///
    /// `[address, address + size)` may lie within one guest page or straddle at
    /// most two adjacent guest pages; serving it directly avoids lifting page
    /// protection or stalling on GPU `wait_sync`.
    ///
    /// - Returns [`SubPageEmulateOutcome::NotApplicable`] if no handle on the
    ///   covered page(s) has a pending/in-flight `pre_action` (e.g. an ordinary
    ///   `PROT_READ` write fault or a page already lifted by a racing thread)
    ///   or any covered page is unmapped.
    /// - Returns [`SubPageEmulateOutcome::MustFlush`] if any armed handle has
    ///   an in-flight `pre_action`, an overlapping armed handle lacks a
    ///   [`SubPageHandler`] (e.g. a texture), cannot safely emulate this access
    ///   (e.g. reading GPU-written bytes or overwriting an in-flight range), or
    ///   fails non-blocking range clearing.
    /// - Returns [`SubPageEmulateOutcome::AlreadyCompleted`] when every armed
    ///   handle's guarded GPU work is already complete (or when an armed handle
    ///   was hit on already-completed GPU bytes) so the caller can fall through
    ///   to normal tracking for a zero-wait readback and protection lift.
    /// - On success, executes `do_io()` under `tracking_lock`; for writes,
    ///   non-blockingly clears any overwritten GPU-modified range BEFORE
    ///   `do_io()`, then calls [`SubPageHandler::mark_after_write`] on each
    ///   overlapping handle and falls back to `complete_write_signal(true)`
    ///   only when not absorbed inline (lifting any unarmed `READ` half when
    ///   a handle falls back to whole-page dirtying), keeping `pre_action`
    ///   armed on any `NONE` half.
    #[must_use]
    pub fn try_emulate_subpage(
        &self,
        address: u64,
        size: u64,
        is_write: bool,
        do_io: impl FnOnce() -> bool,
    ) -> SubPageEmulateOutcome {
        if size == 0 {
            return SubPageEmulateOutcome::MustFlush;
        }
        let Some(end) = address.checked_add(size) else {
            return SubPageEmulateOutcome::MustFlush;
        };
        let page_size = self.inner.page_size as u64;
        let page_mask = page_size - 1;
        let first_page = address & !page_mask;
        let last_page = (end - 1) & !page_mask;
        if first_page == last_page {
            return self.try_emulate_subpage_single_region(address, size, is_write, do_io);
        }
        if last_page != first_page.saturating_add(page_size) {
            return SubPageEmulateOutcome::MustFlush;
        }
        self.try_emulate_subpage_two_page(address, size, last_page, is_write, do_io)
    }

    /// Get the number of tracked (host) virtual regions.
    ///
    /// Mirrors C# `MemoryTracking.GetRegionCount`.
    #[must_use]
    pub fn get_region_count(&self) -> usize {
        let _lock = self.inner.tracking_lock.lock();
        self.inner.virtual_regions.read().len()
    }

    /// Return a reference to the inner tracking state (for sub-components).
    pub(crate) const fn inner(&self) -> &Arc<MemoryTrackingInner> {
        &self.inner
    }
}

/// Test helpers for downstream crate tests (enabled by `test-helpers` feature).
#[cfg(feature = "test-helpers")]
pub mod test_helpers {
    use super::{MemoryPermission, MemoryTracking, TrackableMemory};

    struct NoopMemory;

    impl TrackableMemory for NoopMemory {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn tracking_reprotect(&self, _va: u64, _size: u64, _perm: MemoryPermission, _guest: bool) {}
    }

    /// Create a [`MemoryTracking`] instance suitable for unit tests.
    #[must_use]
    pub fn make_test_tracking() -> MemoryTracking {
        MemoryTracking::new(Box::new(NoopMemory), 4096, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// One recorded `tracking_reprotect` call.
    type ReprotectCall = (u64, u64, MemoryPermission, bool);

    /// Recording mock: remembers every `tracking_reprotect` call so tests
    /// can assert on the protection recompute behavior.
    #[derive(Clone)]
    struct MockMemory {
        mapped: Arc<AtomicBool>,
        reprotects: Arc<Mutex<Vec<ReprotectCall>>>,
    }

    impl MockMemory {
        fn new() -> Self {
            Self {
                mapped: Arc::new(AtomicBool::new(true)),
                reprotects: Arc::new(Mutex::new(Vec::new())),
            }
        }

        /// Last recorded reprotect for the host region at `address`.
        fn last_protection_at(&self, address: u64) -> Option<MemoryPermission> {
            self.reprotects
                .lock()
                .iter()
                .rev()
                .find(|(a, size, _, guest)| (*a..*a + *size).contains(&address) && !guest)
                .map(|(_, _, perm, _)| *perm)
        }

        /// Last recorded reprotect for the guest region at `address`.
        fn last_guest_protection_at(&self, address: u64) -> Option<MemoryPermission> {
            self.reprotects
                .lock()
                .iter()
                .rev()
                .find(|(a, size, _, guest)| (*a..*a + *size).contains(&address) && *guest)
                .map(|(_, _, perm, _)| *perm)
        }
    }

    impl TrackableMemory for MockMemory {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            self.mapped.load(Ordering::Relaxed)
        }
        fn tracking_reprotect(&self, va: u64, size: u64, perm: MemoryPermission, guest: bool) {
            self.reprotects.lock().push((va, size, perm, guest));
        }
    }

    fn make_tracking() -> (MemoryTracking, MockMemory) {
        let mock = MockMemory::new();
        let tracking = MemoryTracking::new(Box::new(mock.clone()), 4096, false);
        (tracking, mock)
    }

    /// Drive a host-side write event, as the CPU fault handler would.
    fn write_event(tracking: &MemoryTracking, address: u64, size: u64) -> bool {
        tracking.virtual_memory_event(address, size, true, false, None, false)
    }

    #[test]
    fn create_tracking() {
        let (tracking, _) = make_tracking();
        assert_eq!(tracking.get_region_count(), 0);
    }

    #[test]
    fn page_alignment() {
        let (tracking, _) = make_tracking();
        let (addr, size) = tracking.page_align(0x1234, 0x100);
        assert_eq!(addr, 0x1000);
        assert_eq!(size, 0x1000);
    }

    #[test]
    fn begin_tracking_registers_virtual_region() {
        let (tracking, _) = make_tracking();
        let _handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        // C# GetVirtualRegionsForHandle creates one region covering the
        // handle in the (host) region list.
        assert_eq!(tracking.get_region_count(), 1);
    }

    #[test]
    fn write_event_sets_dirty_and_returns_true() {
        let (tracking, _) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        handle.reprotect(false);
        assert!(!handle.dirty());

        assert!(
            write_event(&tracking, 0x1080, 4),
            "tracked region consumes the event"
        );
        assert!(
            handle.dirty(),
            "write event reaches the handle's dirty flag"
        );
    }

    #[test]
    fn read_event_does_not_dirty() {
        let (tracking, _) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        handle.reprotect(false);

        assert!(tracking.virtual_memory_event(0x1080, 4, false, false, None, false));
        assert!(!handle.dirty(), "read events do not dirty");
    }

    #[test]
    fn reprotect_then_event_redirties() {
        let (tracking, mock) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);

        for _ in 0..3 {
            handle.reprotect(false);
            assert!(!handle.dirty());
            // Clean handle write-protects the region (C# RequiredPermission
            // == Read for a clean, mapped, action-less handle).
            assert_eq!(
                mock.last_protection_at(0x1000),
                Some(MemoryPermission::READ)
            );

            assert!(write_event(&tracking, 0x1000, 8));
            assert!(handle.dirty(), "event after reprotect re-dirties");
            // The write signal recomputes protection back to R/W.
            assert_eq!(
                mock.last_protection_at(0x1000),
                Some(MemoryPermission::READ_WRITE)
            );
        }
    }

    #[test]
    fn granular_event_dirties_only_that_subrange() {
        let (tracking, _) = make_tracking();
        let base = 0x10000_u64;
        let multi =
            tracking.begin_granular_tracking(base, 0x4000, None, 0x1000, 0, RegionFlags::NONE);

        // Consume the born-dirty state.
        multi.query_modified(&|_a, _s| {});

        // Dirty only page 2 through a write event.
        assert!(write_event(&tracking, base + 0x2000, 4));

        let ranges = Arc::new(Mutex::new(Vec::new()));
        let r = Arc::clone(&ranges);
        multi.query_modified_seq(
            base,
            0x4000,
            &move |addr, size| r.lock().push((addr, size)),
            1,
        );
        assert_eq!(*ranges.lock(), vec![(base + 0x2000, 0x1000)]);

        // Same sequence number: already checked, nothing further reported.
        let again = Arc::new(Mutex::new(Vec::new()));
        let a = Arc::clone(&again);
        multi.query_modified_seq(
            base,
            0x4000,
            &move |addr, size| a.lock().push((addr, size)),
            1,
        );
        assert!(again.lock().is_empty(), "sequence number deduplicates");
    }

    #[test]
    fn guest_write_also_dirties_following_pages_that_are_written_often() {
        const PAGE: u64 = 0x1000;
        const TOTAL_PAGES: usize = MAX_WRITE_FAULT_REGIONS + 8;
        const WRITTEN_PAGES: u64 = (MAX_WRITE_FAULT_REGIONS + 2) as u64;
        let (tracking, mock) = make_tracking();
        let base = 0x10000_u64;
        let multi = tracking.begin_granular_tracking(
            base,
            TOTAL_PAGES as u64 * PAGE,
            None,
            PAGE,
            0,
            RegionFlags::NONE,
        );
        multi.set_volatile_threshold(10);
        let consume = |sequence| {
            multi.query_modified_seq(base, TOTAL_PAGES as u64 * PAGE, &|_, _| {}, sequence);
        };
        // Returns the guest pages that a write to `page` made writable, by call.
        let write = |page: u64| -> Vec<(u64, u64)> {
            mock.reprotects.lock().clear();
            assert!(tracking.virtual_memory_event(base + page * PAGE, 4, true, false, None, true));
            let calls = mock.reprotects.lock();
            calls
                .iter()
                .filter(|(_, _, perm, guest)| *guest && *perm == MemoryPermission::READ_WRITE)
                .map(|(address, size, _, _)| ((address - base) / PAGE, size / PAGE))
                .collect()
        };
        consume(1);
        for page in 0..WRITTEN_PAGES {
            assert_eq!(write(page), [(page, 1)]);
        }
        consume(2);
        assert_eq!(write(0), [(0, 1)], "not allowed to");
        consume(3);

        RegionHandle::set_dirty_ahead(multi.handles(), true);
        assert_eq!(write(0), [(0, MAX_WRITE_FAULT_REGIONS as u64)]);
        let dirty: Vec<bool> = multi
            .handles()
            .iter()
            .map(|handle| handle.dirty())
            .collect();
        assert_eq!(
            dirty,
            [
                vec![true; MAX_WRITE_FAULT_REGIONS],
                vec![false; TOTAL_PAGES - MAX_WRITE_FAULT_REGIONS],
            ]
            .concat()
        );
        // The guest never wrote to those behind `WRITTEN_PAGES`.
        assert_eq!(
            write(MAX_WRITE_FAULT_REGIONS as u64),
            [(
                MAX_WRITE_FAULT_REGIONS as u64,
                WRITTEN_PAGES - MAX_WRITE_FAULT_REGIONS as u64
            )]
        );
    }

    #[test]
    fn overlapping_handles_both_signal() {
        let (tracking, _) = make_tracking();
        let a = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let b = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        a.reprotect(false);
        b.reprotect(false);

        assert!(write_event(&tracking, 0x1100, 4));
        assert!(a.dirty(), "first overlapping handle signalled");
        assert!(b.dirty(), "second overlapping handle signalled");
    }

    #[test]
    fn exempt_id_skips_handle() {
        let (tracking, _) = make_tracking();
        let a = tracking.begin_tracking(0x1000, 0x1000, 7, RegionFlags::NONE);
        let b = tracking.begin_tracking(0x1000, 0x1000, 8, RegionFlags::NONE);
        a.reprotect(false);
        b.reprotect(false);

        assert!(tracking.virtual_memory_event(0x1100, 4, true, false, Some(7), false));
        assert!(!a.dirty(), "exempted handle is not signalled");
        assert!(b.dirty());
    }

    #[test]
    fn drop_unregisters_handle() {
        let (tracking, mock) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        handle.reprotect(false);
        assert_eq!(tracking.get_region_count(), 1);

        drop(handle);
        assert_eq!(
            tracking.get_region_count(),
            0,
            "empty region removed on drop"
        );
        // The now-empty region was restored to R/W before removal
        // (C# RemoveHandle -> UpdateProtection with no handles left).
        assert_eq!(
            mock.last_protection_at(0x1000),
            Some(MemoryPermission::READ_WRITE)
        );

        // An event on the old range no longer reaches any region; with the
        // range unmapped it reports untracked (false). Must not crash.
        mock.mapped.store(false, Ordering::Relaxed);
        assert!(!write_event(&tracking, 0x1000, 4));
    }

    #[test]
    fn drop_of_one_overlapping_handle_keeps_other_live() {
        let (tracking, _) = make_tracking();
        let a = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let b = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        a.reprotect(false);
        b.reprotect(false);

        drop(a);
        assert_eq!(tracking.get_region_count(), 1, "region still owned by b");

        assert!(write_event(&tracking, 0x1000, 4));
        assert!(b.dirty(), "surviving handle still signalled");
    }

    #[test]
    fn second_handle_splits_existing_region() {
        let (tracking, _) = make_tracking();
        // Handle A covers two pages.
        let a = tracking.begin_tracking(0x1000, 0x2000, 0, RegionFlags::NONE);
        assert_eq!(tracking.get_region_count(), 1);

        // Handle B covers only the second page: the region must split.
        let b = tracking.begin_tracking(0x2000, 0x1000, 1, RegionFlags::NONE);
        assert_eq!(tracking.get_region_count(), 2, "region split into two");

        a.reprotect(false);
        b.reprotect(false);

        // Event on the shared page dirties both.
        assert!(write_event(&tracking, 0x2800, 4));
        assert!(a.dirty());
        assert!(b.dirty());

        a.reprotect(false);
        b.reprotect(false);

        // Event on the first page dirties only A.
        assert!(write_event(&tracking, 0x1800, 4));
        assert!(a.dirty());
        assert!(!b.dirty(), "B does not cover the first page");
    }

    #[test]
    fn register_action_fires_once_and_is_consumed() {
        let (tracking, mock) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x10, 0, RegionFlags::NONE);
        handle.reprotect(false);

        let calls = Arc::new(Mutex::new(Vec::new()));
        let c = Arc::clone(&calls);
        handle.register_action(Box::new(move |addr, size| c.lock().push((addr, size))));
        assert!(handle.has_pre_action());
        // Registering an action where none existed reprotects to NONE
        // (C# RequiredPermission == None while a pre-action is set).
        assert_eq!(
            mock.last_protection_at(0x1000),
            Some(MemoryPermission::NONE)
        );

        // Write within the page but clamped to the handle's real range.
        assert!(write_event(&tracking, 0x1000, 4));
        assert_eq!(
            *calls.lock(),
            vec![(0x1000, 4)],
            "action fired with clamped range"
        );
        assert!(!handle.has_pre_action(), "action consumed after firing");
        assert!(handle.dirty());

        // A second event does not fire the action again.
        assert!(write_event(&tracking, 0x1000, 4));
        assert_eq!(calls.lock().len(), 1);
    }

    #[test]
    fn register_action_fires_on_read_too() {
        let (tracking, _) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        handle.reprotect(false);

        let count = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&count);
        handle.register_action(Box::new(move |_a, _s| {
            c.fetch_add(1, Ordering::Relaxed);
        }));

        assert!(tracking.virtual_memory_event(0x1000, 4, false, false, None, false));
        assert_eq!(count.load(Ordering::Relaxed), 1, "pre-action fires on read");
        assert!(!handle.dirty(), "read still does not dirty");
    }

    #[test]
    fn strictest_protection_wins() {
        let (tracking, mock) = make_tracking();
        // Two handles over the same page.
        let clean = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let dirty = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);

        // One clean (write-protecting), one dirty (R/W): READ & READ_WRITE
        // == READ must win.
        clean.reprotect(false);
        assert!(dirty.dirty());
        assert_eq!(
            mock.last_protection_at(0x1000),
            Some(MemoryPermission::READ)
        );

        // A pre-action on the dirty handle demands NONE: NONE & READ == NONE.
        dirty.register_action(Box::new(|_a, _s| {}));
        assert_eq!(
            mock.last_protection_at(0x1000),
            Some(MemoryPermission::NONE)
        );
    }

    #[test]
    fn unmap_clears_dirty_and_map_restores() {
        let (tracking, _) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        assert!(handle.dirty());

        tracking.unmap(0x1000, 0x1000);
        assert!(handle.unmapped());
        assert!(!handle.dirty(), "unmap clears the dirty flag");

        tracking.map(0x1000, 0x1000);
        assert!(!handle.unmapped(), "fully remapped region signals handles");

        // Writes reach the handle again after remap.
        assert!(write_event(&tracking, 0x1000, 4));
        assert!(handle.dirty());
    }

    #[test]
    fn event_on_untracked_mapped_page_restores_protection() {
        let (tracking, mock) = make_tracking();
        // No regions at all: a mapped access restores R/W and returns true.
        assert!(write_event(&tracking, 0x5008, 4));
        assert_eq!(
            mock.last_protection_at(0x5000),
            Some(MemoryPermission::READ_WRITE)
        );
    }

    #[test]
    fn unaligned_access_flag_widens_guest_region() {
        let tracking = MemoryTracking::new(Box::new(MockMemory::new()), 4096, true);
        let handle = tracking.begin_tracking(0x2000, 0x1000, 0, RegionFlags::UNALIGNED_ACCESS);
        handle.reprotect(false);

        // Guest event on the page BEFORE the handle still signals it
        // (single-byte guest tracking widens both the guest region and the
        // access size by one page).
        assert!(tracking.virtual_memory_event(0x1000, 1, true, false, None, true));
        assert!(
            handle.dirty(),
            "widened guest region catches unaligned access"
        );
    }

    #[test]
    fn pre_action_releases_tracking_lock_and_serializes_same_handle() {
        use std::sync::Barrier;

        let (tracking, _mock) = make_tracking();
        let tracking = Arc::new(tracking);
        let h1 = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let h2 = tracking.begin_tracking(0x2000, 0x1000, 1, RegionFlags::NONE);

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let flushed = Arc::new(AtomicBool::new(false));

        let e1 = Arc::clone(&entered);
        let r1 = Arc::clone(&release);
        let f1 = Arc::clone(&flushed);
        h1.register_action(Box::new(move |_a, _s| {
            e1.wait();
            r1.wait();
            f1.store(true, Ordering::Release);
        }));

        let t_tr = Arc::clone(&tracking);
        let th_a = std::thread::spawn(move || {
            assert!(t_tr.virtual_memory_event(0x1000, 4, false, false, None, false));
        });

        // Wait until Thread A is inside `pre_action` (outside `tracking_lock`).
        entered.wait();

        // Thread B (`GPU.MainThread` equivalent) can acquire `tracking_lock`
        // and reprotect an unrelated handle without deadlocking on Thread A!
        h2.reprotect(false);
        assert!(!h2.dirty());

        // Thread C faulting on Thread A's handle must wait until `pre_action`
        // finishes flushing before returning.
        let t_tr_c = Arc::clone(&tracking);
        let f_c = Arc::clone(&flushed);
        let th_c = std::thread::spawn(move || {
            assert!(t_tr_c.virtual_memory_event(0x1000, 4, false, false, None, false));
            assert!(
                f_c.load(Ordering::Acquire),
                "concurrent waiter must observe completed pre_action flush"
            );
        });

        // Give Thread C time to enter the in-flight waiter path, then release Thread A.
        std::thread::sleep(std::time::Duration::from_millis(15));
        release.wait();

        th_a.join().expect("thread A");
        th_c.join().expect("thread C");
        assert!(flushed.load(Ordering::Acquire));
    }

    #[test]
    fn page_sibling_can_be_written_back_while_another_pre_action_waits() {
        use std::sync::Barrier;

        let (tracking, mock) = make_tracking();
        let tracking = Arc::new(tracking);
        let slow = tracking.begin_tracking(0x1000, 0x800, 0, RegionFlags::NONE);
        let sibling = tracking.begin_tracking(0x1800, 0x800, 1, RegionFlags::NONE);
        slow.reprotect(false);
        sibling.reprotect(false);

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let (e, r) = (Arc::clone(&entered), Arc::clone(&release));
        slow.register_action(Box::new(move |_, _| {
            e.wait();
            r.wait();
        }));
        let sibling_flushes = Arc::new(AtomicU32::new(0));
        let flushes = Arc::clone(&sibling_flushes);
        sibling.register_action(Box::new(move |_, _| {
            flushes.fetch_add(1, Ordering::Relaxed);
        }));

        let fault_tracking = Arc::clone(&tracking);
        let fault = std::thread::spawn(move || {
            assert!(fault_tracking.virtual_memory_event(0x1000, 1, true, false, None, true));
        });
        entered.wait();
        let is_cleared = sibling.clear_pre_action_if_idle(&|| true);
        let protection = mock.last_guest_protection_at(0x1000);
        release.wait();
        fault.join().expect("fault handler");

        assert!(is_cleared);
        assert_eq!(
            protection,
            Some(MemoryPermission::NONE),
            "the other half of the page was still being flushed"
        );
        assert_eq!(sibling_flushes.load(Ordering::Relaxed), 0);
        assert!(slow.dirty() && sibling.dirty());
        assert_eq!(
            mock.last_guest_protection_at(0x1000),
            Some(MemoryPermission::READ_WRITE)
        );
    }

    #[test]
    fn pre_action_of_a_handle_with_several_regions_runs_once_per_event() {
        let (tracking, _mock) = make_tracking();
        // The small handle splits the region of the large one into three.
        let large = Arc::new(tracking.begin_tracking(0x1000, 0x3000, 0, RegionFlags::NONE));
        let _small = tracking.begin_tracking(0x2000, 0x1000, 1, RegionFlags::NONE);
        assert_eq!(tracking.get_region_count(), 3);

        let flushes = Arc::new(AtomicU32::new(0));
        let counter = Arc::clone(&flushes);
        let weak = Arc::downgrade(&large);
        large.register_action(Box::new(move |_, _| {
            counter.fetch_add(1, Ordering::Relaxed);
            // The GPU thread may arm it again before the event is over.
            let counter = Arc::clone(&counter);
            let large = weak.upgrade().expect("owned by the test");
            large.register_action(Box::new(move |_, _| {
                counter.fetch_add(1, Ordering::Relaxed);
            }));
        }));

        assert!(tracking.virtual_memory_event(0x1000, 0x3000, false, false, None, false));
        assert_eq!(flushes.load(Ordering::Relaxed), 1);
        assert!(large.has_pre_action());
    }

    #[test]
    fn guest_fault_on_subpage_sibling_flushes_full_handle_pre_action() {
        let (tracking, mock) = make_tracking();
        // Two sub-page allocations sharing OS page 0x1000..0x2000.
        let _sibling = tracking.begin_tracking(0x1060, 0x140, 0, RegionFlags::NONE);
        let readback = tracking.begin_tracking(0x1800, 0x80, 1, RegionFlags::NONE);
        readback.reprotect(false);

        let calls = Arc::new(Mutex::new(Vec::new()));
        let c = Arc::clone(&calls);
        readback.register_action(Box::new(move |addr, sz| c.lock().push((addr, sz))));

        // A guest hardware page fault on the sibling at 0x1060 (1 byte) will
        // lift OS PAGE_NOACCESS on the entire 0x1000..0x2000 page, so the
        // readback handle's pre-action must fire over its full [0x1800, 0x1880)
        // range rather than being silently dropped.
        assert!(tracking.virtual_memory_event(0x1060, 1, true, false, None, true));
        assert_eq!(*calls.lock(), vec![(0x1800, 0x80)]);
        assert!(!readback.has_pre_action());
        assert_eq!(
            mock.last_guest_protection_at(0x1000),
            Some(MemoryPermission::READ_WRITE)
        );
    }

    #[test]
    fn host_non_overlapping_access_preserves_sibling_pre_action() {
        let (tracking, _mock) = make_tracking();
        let readback = tracking.begin_tracking(0x1800, 0x80, 1, RegionFlags::NONE);
        readback.reprotect(false);

        let calls = Arc::new(Mutex::new(Vec::new()));
        let c = Arc::clone(&calls);
        readback.register_action(Box::new(move |addr, sz| c.lock().push((addr, sz))));

        // Software host write to an unrelated offset on the same 4 KiB page
        // must not consume `readback`'s pre-action.
        assert!(tracking.virtual_memory_event(0x1060, 4, true, false, None, false));
        assert!(calls.lock().is_empty());
        assert!(readback.has_pre_action());

        // Subsequent read hitting `readback` fires the still-armed action.
        assert!(tracking.virtual_memory_event(0x1800, 16, false, false, None, false));
        assert_eq!(*calls.lock(), vec![(0x1800, 16)]);
        assert!(!readback.has_pre_action());
    }

    #[test]
    fn fast_path_handles_more_than_inline_capacity_overlaps() {
        let (tracking, mock) = make_tracking();
        // 12 separate 4 KiB pages exceeds the 8-entry inline stack capacity.
        let handles: Vec<RegionHandle> = (0..12u64)
            .map(|i| {
                let h = tracking.begin_tracking(0x10000 + i * 0x1000, 0x1000, 0, RegionFlags::NONE);
                h.reprotect(false);
                h
            })
            .collect();

        // A single multi-page write spanning all 12 regions unprotects them with
        // one call per region list.
        mock.reprotects.lock().clear();
        assert!(tracking.virtual_memory_event(0x10000, 0xC000, true, false, None, true));
        assert_eq!(
            *mock.reprotects.lock(),
            vec![(0x10000, 0xC000, MemoryPermission::READ_WRITE, true)]
        );
        for (i, h) in handles.iter().enumerate() {
            assert!(h.dirty(), "handle {i} must be marked dirty");
            assert_eq!(
                mock.last_guest_protection_at(0x10000 + i as u64 * 0x1000),
                Some(MemoryPermission::READ_WRITE)
            );
        }
    }

    #[test]
    fn virtual_memory_event_inline_pending_handles_single_and_multi_region_faults() {
        const BASE: u64 = 0x10000;

        for count in [1, 2, 8, 9, 12_u64] {
            // Non-precise events take the fast path; precise ones collect the
            // updates after running the callbacks.
            for precise in [false, true] {
                let (tracking, mock) = make_tracking();
                // A gap after each page keeps their updates from merging, except
                // for the last two.
                let address_of = |i: u64| {
                    if i > 0 && i == count - 1 {
                        BASE + (i * 2 - 1) * 0x1000
                    } else {
                        BASE + i * 0x2000
                    }
                };
                let handles: Vec<RegionHandle> = (0..count)
                    .map(|i| {
                        let h =
                            tracking.begin_tracking(address_of(i), 0x1000, 0, RegionFlags::NONE);
                        h.reprotect(false);
                        h
                    })
                    .collect();

                mock.reprotects.lock().clear();
                let size = address_of(count - 1) + 0x1000 - BASE;
                assert!(tracking.virtual_memory_event(BASE, size, true, precise, None, true));

                let mut expected: Vec<ReprotectCall> = (0..count.max(2) - 1)
                    .map(|i| {
                        (
                            BASE + i * 0x2000,
                            0x1000,
                            MemoryPermission::READ_WRITE,
                            true,
                        )
                    })
                    .collect();
                if count > 1 {
                    expected.last_mut().expect("at least one run").1 = 0x2000;
                }
                assert_eq!(
                    *mock.reprotects.lock(),
                    expected,
                    "count {count}, precise {precise}"
                );
                assert!(handles.iter().all(RegionHandle::dirty));
            }
        }

        // Only the ninth update reaches for the heap, and none get lost.
        let mut pending = InlinePending::<8>::new();
        pending.add(None);
        assert!(pending.0.is_empty());
        let update = |i: u64| (i * 0x1000, 0x1000, MemoryPermission::READ, true);
        for i in 0..8 {
            pending.add(Some(update(i)));
        }
        assert_eq!(pending.0.spill.capacity(), 0);
        assert_eq!(
            *pending.0.as_mut_slice(),
            *(0..8).map(update).collect::<Vec<_>>()
        );
        pending.add(Some(update(8)));
        assert_eq!(
            *pending.0.as_mut_slice(),
            *(0..9).map(update).collect::<Vec<_>>()
        );
    }

    #[test]
    fn host_region_bitmap_tracks_add_share_split_remove_and_oob() {
        let (tracking, _mock) = make_tracking();

        // Empty tracking has no host regions anywhere within 1 TiB.
        assert!(!tracking.has_host_region(0, 0));
        assert!(!tracking.has_host_region(0x1_0000, 0x1000));
        assert!(!tracking.has_host_region(0x80_0000_0000, 0x2000));

        // Adding a 3-page handle marks exact pages and leaves neighbors clear.
        let h1 = tracking.begin_tracking(0x1_0000, 0x3000, 1, RegionFlags::NONE);
        assert!(!tracking.has_host_region(0x0_F000, 0x1000));
        assert!(tracking.has_host_region(0x1_0000, 16));
        assert!(tracking.has_host_region(0x1_1500, 16));
        assert!(tracking.has_host_region(0x1_2FF0, 16));
        assert!(!tracking.has_host_region(0x1_3000, 0x1000));
        // Multi-page probe crossing into the tracked range returns `true`.
        assert!(tracking.has_host_region(0x0_F000, 0x2000));
        assert!(tracking.has_host_region(0x1_2000, 0x2000));

        // Second handle overlapping the middle + trailing page splits regions;
        // dropping `h1` clears only page 0x1_0000 while keeping 0x1_1000..0x1_4000.
        let h2 = tracking.begin_tracking(0x1_1000, 0x3000, 2, RegionFlags::NONE);
        assert!(tracking.has_host_region(0x1_3000, 0x1000));
        drop(h1);
        assert!(!tracking.has_host_region(0x1_0000, 0x1000));
        assert!(tracking.has_host_region(0x1_1000, 0x1000));
        assert!(tracking.has_host_region(0x1_2000, 0x1000));
        assert!(tracking.has_host_region(0x1_3000, 0x1000));

        // Dropping `h2` clears the remaining pages.
        drop(h2);
        assert!(!tracking.has_host_region(0x1_0000, 0x5000));

        // Multi-region granular handle exercises `remove_sorted_with_bitmap`.
        let multi = tracking.begin_granular_tracking(
            0x20_0000,
            0x1_0000,
            None,
            0x1000,
            3,
            RegionFlags::NONE,
        );
        assert!(tracking.has_host_region(0x20_0000, 0x1000));
        assert!(tracking.has_host_region(0x20_F000, 0x1000));
        assert!(!tracking.has_host_region(0x21_0000, 0x1000));
        drop(multi);
        assert!(!tracking.has_host_region(0x20_0000, 0x1_0000));

        // Out-of-range VA (>= 1 TiB) conservatively returns `true`.
        let one_tib = 1u64 << 40;
        assert!(tracking.has_host_region(one_tib, 0x1000));
        assert!(tracking.has_host_region(one_tib - 0x1000, 0x2000));
        assert!(!tracking.has_host_region(one_tib - 0x1000, 0x1000));
    }

    /// If another thread could take the tracking lock while a page without a
    /// region is made writable again, it could register and protect one there, and
    /// writes to it would go unnoticed.
    #[test]
    fn retired_page_restore_excludes_concurrent_registration() {
        struct LockProbe {
            tracking: Arc<Mutex<std::sync::Weak<MemoryTrackingInner>>>,
            restores: Arc<AtomicU32>,
        }

        impl TrackableMemory for LockProbe {
            fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
                true
            }
            fn tracking_reprotect(&self, _va: u64, _size: u64, perm: MemoryPermission, _: bool) {
                assert_eq!(perm, MemoryPermission::READ_WRITE);
                let tracking = self.tracking.lock().upgrade().expect("tracking is alive");
                let locked =
                    std::thread::spawn(move || tracking.tracking_lock.try_lock().is_none())
                        .join()
                        .expect("probe the lock");
                assert!(locked, "tracking_lock must be held during the restore");
                self.restores.fetch_add(1, Ordering::Relaxed);
            }
        }

        let inner = Arc::new(Mutex::new(std::sync::Weak::new()));
        let restores = Arc::new(AtomicU32::new(0));
        let tracking = MemoryTracking::new(
            Box::new(LockProbe {
                tracking: Arc::clone(&inner),
                restores: Arc::clone(&restores),
            }),
            4096,
            false,
        );
        *inner.lock() = Arc::downgrade(tracking.inner());

        assert!(tracking.virtual_memory_event(0x5123, 1, true, false, None, true));
        assert_eq!(restores.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn precise_events_batch_adjacent_protection_updates() {
        let (tracking, mock) = make_tracking();
        let handles: Vec<RegionHandle> = (0..4u64)
            .map(|i| {
                let h = tracking.begin_tracking(0x10000 + i * 0x1000, 0x1000, 0, RegionFlags::NONE);
                h.register_precise_action(Box::new(|_, _, _| false));
                h.reprotect(false);
                h
            })
            .collect();

        mock.reprotects.lock().clear();
        assert!(tracking.virtual_memory_event(0x10000, 0x4000, true, true, None, true));
        assert!(handles.iter().all(RegionHandle::dirty));
        assert_eq!(
            *mock.reprotects.lock(),
            vec![(0x10000, 0x4000, MemoryPermission::READ_WRITE, true)]
        );
    }

    #[test]
    fn map_batches_adjacent_protection_updates() {
        let (tracking, mock) = make_tracking();
        let multi =
            tracking.begin_granular_tracking(0x10000, 0x8000, None, 0x1000, 0, RegionFlags::NONE);
        multi.query_modified(&|_, _| {});

        tracking.unmap(0x10000, 0x8000);
        mock.reprotects.lock().clear();
        tracking.map(0x10000, 0x8000);

        let calls = mock.reprotects.lock().clone();
        for guest in [false, true] {
            let list: Vec<_> = calls.iter().filter(|c| c.3 == guest).collect();
            assert_eq!(list.len(), 1, "guest {guest}: {list:?}");
            assert_eq!((list[0].0, list[0].1), (0x10000, 0x8000));
        }
    }

    /// Owners such as textures only look at a handle after its dirty event, so
    /// the event has to fire for every write, however frequent.
    #[test]
    fn dirty_event_fires_for_every_consumed_write() {
        let (tracking, _) = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        handle.reprotect(false);

        let events = Arc::new(AtomicU32::new(0));
        let e = Arc::clone(&events);
        handle.register_dirty_event(Box::new(move || {
            e.fetch_add(1, Ordering::Relaxed);
        }));

        for cycle in 1..=8 {
            assert!(write_event(&tracking, 0x1000, 4));
            assert_eq!(events.load(Ordering::Relaxed), cycle);
            handle.reprotect(false);
        }
    }

    #[test]
    fn reentrant_callbacks_do_not_deadlock_on_regions_lock() {
        let (tracking, _mock) = make_tracking();
        let tracking = Arc::new(tracking);

        // 1. Re-entrant `on_dirty` callback creating a new region (acquires `regions_lock.write()`).
        let h_dirty = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        h_dirty.reprotect(false);
        let t1 = Arc::clone(&tracking);
        let spawned_a = Arc::new(Mutex::new(None));
        let sa = Arc::clone(&spawned_a);
        h_dirty.register_dirty_event(Box::new(move || {
            let extra = t1.begin_tracking(0x9000, 0x1000, 99, RegionFlags::NONE);
            *sa.lock() = Some(extra);
        }));
        assert!(write_event(&tracking, 0x1000, 4));
        assert!(spawned_a.lock().is_some());

        // 2. Re-entrant `precise_action` callback creating a new region.
        let h_precise = tracking.begin_tracking(0x2000, 0x1000, 2, RegionFlags::NONE);
        h_precise.reprotect(false);
        let t2 = Arc::clone(&tracking);
        let spawned_b = Arc::new(Mutex::new(None));
        let sb = Arc::clone(&spawned_b);
        h_precise.register_precise_action(Box::new(move |_, _, _| {
            let extra = t2.begin_tracking(0xA000, 0x1000, 100, RegionFlags::NONE);
            *sb.lock() = Some(extra);
            true
        }));
        assert!(tracking.virtual_memory_event(0x2000, 4, true, true, None, false));
        assert!(spawned_b.lock().is_some());

        // 3. Re-entrant custom `parent_signal` callback creating a new region.
        let h_parent = tracking.begin_tracking(0x3000, 0x1000, 3, RegionFlags::NONE);
        h_parent.reprotect(false);
        let t3 = Arc::clone(&tracking);
        let spawned_c = Arc::new(Mutex::new(None));
        let sc = Arc::clone(&spawned_c);
        h_parent.set_parent_dirty_signal(Box::new(move || {
            let extra = t3.begin_tracking(0xB000, 0x1000, 101, RegionFlags::NONE);
            *sc.lock() = Some(extra);
        }));
        assert!(write_event(&tracking, 0x3000, 4));
        assert!(spawned_c.lock().is_some());
    }

    struct MockSubPageHandler {
        probe_decision: Mutex<SubPageDecision>,
        unarmed_decision: Mutex<SubPageDecision>,
        clear_ok: AtomicBool,
        clear_calls: Mutex<Vec<(u64, u64)>>,
        mark_calls: Mutex<Vec<(u64, u64)>>,
    }

    impl MockSubPageHandler {
        fn new(decision: SubPageDecision) -> Arc<Self> {
            Arc::new(Self {
                probe_decision: Mutex::new(decision),
                unarmed_decision: Mutex::new(SubPageDecision::AllowDisjointWrite),
                clear_ok: AtomicBool::new(true),
                clear_calls: Mutex::new(Vec::new()),
                mark_calls: Mutex::new(Vec::new()),
            })
        }
    }

    impl SubPageHandler for MockSubPageHandler {
        fn probe(&self, _address: u64, _size: u64, _is_write: bool) -> SubPageDecision {
            *self.probe_decision.lock()
        }

        fn probe_unarmed_write(&self, _address: u64, _size: u64) -> SubPageDecision {
            *self.unarmed_decision.lock()
        }

        fn try_clear_before_write(&self, address: u64, size: u64) -> bool {
            self.clear_calls.lock().push((address, size));
            self.clear_ok.load(Ordering::Acquire)
        }

        fn mark_after_write(&self, address: u64, size: u64) -> bool {
            self.mark_calls.lock().push((address, size));
            true
        }
    }

    #[test]
    fn try_emulate_subpage_disjoint_read_and_write_preserve_prot_none() {
        let (tracking, mock) = make_tracking();
        let h_buf = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        let h_sib = tracking.begin_tracking(0x1000, 0x1000, 2, RegionFlags::NONE);
        h_buf.reprotect(false);
        h_sib.reprotect(false);

        let handler = MockSubPageHandler::new(SubPageDecision::AllowDisjointRead);
        let dyn_handler: Arc<dyn SubPageHandler> = handler.clone();
        h_buf.register_subpage_handler(dyn_handler);

        // Unarmed page returns NotApplicable (normal PROT_READ write fault).
        assert_eq!(
            tracking.try_emulate_subpage(0x1200, 4, true, || panic!("must not run")),
            SubPageEmulateOutcome::NotApplicable
        );

        // Arm pre_action on h_buf -> page becomes NONE.
        let flush_calls = Arc::new(AtomicU32::new(0));
        let fc = Arc::clone(&flush_calls);
        h_buf.register_action(Box::new(move |_, _| {
            fc.fetch_add(1, Ordering::Relaxed);
        }));
        mock.reprotects.lock().clear();

        // Disjoint read: executes do_io, does NOT fire pre_action, does NOT reprotect.
        let mut io_ran = false;
        let out = tracking.try_emulate_subpage(0x1200, 4, false, || {
            io_ran = true;
            true
        });
        assert_eq!(out, SubPageEmulateOutcome::EmulatedRead);
        assert!(io_ran);
        assert_eq!(flush_calls.load(Ordering::Relaxed), 0);
        assert!(h_buf.has_pre_action());
        assert!(!h_buf.dirty());
        assert!(mock.reprotects.lock().is_empty());

        // Disjoint write: executes do_io; h_buf absorbs exact byte range inline
        // (skipping whole-page dirtying), while overlapping non-handler h_sib
        // still gets complete_write_signal(true) and its dirty event.
        *handler.probe_decision.lock() = SubPageDecision::AllowDisjointWrite;
        let sib_dirty_events = Arc::new(AtomicU32::new(0));
        let sde = Arc::clone(&sib_dirty_events);
        h_sib.register_dirty_event(Box::new(move || {
            sde.fetch_add(1, Ordering::Relaxed);
        }));
        let out = tracking.try_emulate_subpage(0x1204, 8, true, || true);
        assert_eq!(out, SubPageEmulateOutcome::EmulatedWrite);
        assert!(h_buf.has_pre_action());
        assert!(!h_buf.dirty());
        assert!(h_sib.dirty());
        assert_eq!(sib_dirty_events.load(Ordering::Relaxed), 1);
        assert_eq!(*handler.mark_calls.lock(), vec![(0x1204, 8)]);
        assert!(handler.clear_calls.lock().is_empty());
        assert!(mock.reprotects.lock().is_empty());

        // Overwrite hit: clears range BEFORE do_io, marks dirty after.
        *handler.probe_decision.lock() = SubPageDecision::AllowOverwriteHit;
        let out = tracking.try_emulate_subpage(0x1010, 4, true, || true);
        assert_eq!(out, SubPageEmulateOutcome::EmulatedWriteHit);
        assert_eq!(*handler.clear_calls.lock(), vec![(0x1010, 4)]);
        assert_eq!(*handler.mark_calls.lock(), vec![(0x1204, 8), (0x1010, 4)]);

        // Overwrite hit when clear refuses (in-flight write-back): do_io does NOT run.
        handler.clear_ok.store(false, Ordering::Release);
        let out = tracking.try_emulate_subpage(0x1020, 4, true, || {
            panic!("do_io must not run if try_clear_before_write failed")
        });
        assert_eq!(out, SubPageEmulateOutcome::MustFlush);

        // AlreadyCompletedDisjoint when all armed handles completed -> falls through.
        *handler.probe_decision.lock() = SubPageDecision::AlreadyCompletedDisjoint;
        assert_eq!(
            tracking.try_emulate_subpage(0x1200, 4, false, || panic!("must not run")),
            SubPageEmulateOutcome::AlreadyCompleted
        );

        // Armed overlapping texture handle (no SubPageHandler) forces MustFlush.
        *handler.probe_decision.lock() = SubPageDecision::AllowDisjointRead;
        h_sib.register_action(Box::new(|_, _| {}));
        assert_eq!(
            tracking.try_emulate_subpage(0x1200, 4, false, || panic!("must not run")),
            SubPageEmulateOutcome::MustFlush
        );
    }

    #[test]
    fn try_emulate_subpage_disjoint_around_armed_texture_handle() {
        let (tracking, mock) = make_tracking();
        // 128-byte texture handle at [0x2000, 0x2080) (no SubPageHandler) sharing
        // page 0x2000 with a buffer at [0x2100, 0x2800).
        let h_tex = tracking.begin_tracking(0x2000, 0x80, 10, RegionFlags::NONE);
        let h_buf = tracking.begin_tracking(0x2100, 0x700, 11, RegionFlags::NONE);
        h_tex.reprotect(false);
        h_buf.reprotect(false);

        let handler = MockSubPageHandler::new(SubPageDecision::AllowDisjointWrite);
        let dyn_handler: Arc<dyn SubPageHandler> = handler.clone();
        h_buf.register_subpage_handler(dyn_handler);

        // Arm ONLY the 128-byte texture -> page 0x2000 becomes NONE.
        h_tex.register_action(Box::new(|_, _| {}));
        let tex_dirty_events = Arc::new(AtomicU32::new(0));
        let tde = Arc::clone(&tex_dirty_events);
        h_tex.register_dirty_event(Box::new(move || {
            tde.fetch_add(1, Ordering::Relaxed);
        }));
        mock.reprotects.lock().clear();

        // Disjoint read at 0x2200 (outside [0x2000, 0x2080)) succeeds without
        // flushing the texture or lifting NONE.
        assert_eq!(
            tracking.try_emulate_subpage(0x2200, 4, false, || true),
            SubPageEmulateOutcome::EmulatedRead
        );
        assert!(h_tex.has_pre_action());
        assert!(!h_tex.dirty());
        assert!(mock.reprotects.lock().is_empty());

        // Disjoint write at 0x2204 marks the overlapping buffer inline, leaves
        // texture clean and armed, and does not lift NONE.
        assert_eq!(
            tracking.try_emulate_subpage(0x2204, 4, true, || true),
            SubPageEmulateOutcome::EmulatedWrite
        );
        assert!(h_tex.has_pre_action());
        assert!(!h_tex.dirty());
        assert_eq!(tex_dirty_events.load(Ordering::Relaxed), 0);
        assert!(!h_buf.dirty());
        assert_eq!(*handler.mark_calls.lock(), vec![(0x2204, 4)]);
        assert!(mock.reprotects.lock().is_empty());

        // Access overlapping the armed texture at 0x2040 still returns MustFlush.
        assert_eq!(
            tracking.try_emulate_subpage(0x2040, 4, false, || panic!("must not run")),
            SubPageEmulateOutcome::MustFlush
        );
    }

    #[test]
    fn precise_single_region_fast_path_handles_all_precise_and_fallback() {
        let (tracking, mock) = make_tracking();

        // 1. Single-region precise write where `precise_action` returns `true`:
        //    invokes callback once with exact range and performs ZERO reprotects.
        let h1 = tracking.begin_tracking(0x4000, 0x1000, 1, RegionFlags::NONE);
        h1.reprotect(false);
        let calls_1 = Arc::new(Mutex::new(Vec::new()));
        let c1 = Arc::clone(&calls_1);
        h1.register_precise_action(Box::new(move |addr, sz, write| {
            c1.lock().push((addr, sz, write));
            true
        }));
        mock.reprotects.lock().clear();

        assert!(tracking.virtual_memory_event(0x4040, 16, true, true, None, false));
        assert_eq!(*calls_1.lock(), vec![(0x4040, 16, true)]);
        assert!(!h1.dirty());
        assert!(mock.reprotects.lock().is_empty());

        // 2. Two handles sharing one region: first `precise_action` returns `true`,
        //    second returns `false` -> second must NOT be double-invoked, falls back
        //    to regular `signal` (marking dirty + lifting protection).
        let h2 = tracking.begin_tracking(0x4000, 0x1000, 2, RegionFlags::NONE);
        h2.reprotect(false);
        let h2_calls = Arc::new(AtomicU32::new(0));
        let c2 = Arc::clone(&h2_calls);
        h2.register_precise_action(Box::new(move |_, _, _| {
            c2.fetch_add(1, Ordering::Relaxed);
            false
        }));
        calls_1.lock().clear();
        mock.reprotects.lock().clear();

        assert!(tracking.virtual_memory_event(0x4080, 16, true, true, None, false));
        assert_eq!(*calls_1.lock(), vec![(0x4080, 16, true)]);
        assert_eq!(h2_calls.load(Ordering::Relaxed), 1);
        assert!(!h1.dirty());
        assert!(h2.dirty());
        // `h1` still holds `Read` protection on `0x4000`, so the shared region
        // keeps `Read` protection (no redundant reprotect).
        assert!(mock.reprotects.lock().is_empty());

        // 2b. Single handle on its own region whose `precise_action` returns `false`:
        //     must lift region protection via the fallback refresh.
        let h_fb = tracking.begin_tracking(0x6000, 0x1000, 5, RegionFlags::NONE);
        h_fb.reprotect(false);
        h_fb.register_precise_action(Box::new(|_, _, _| false));
        mock.reprotects.lock().clear();

        assert!(tracking.virtual_memory_event(0x6040, 16, true, true, None, false));
        assert!(h_fb.dirty());
        assert!(!mock.reprotects.lock().is_empty());

        // 3. Re-entrant `begin_tracking` inside `precise_action` (acquires
        //    `regions_lock.write()`) must never deadlock on the single-region fast path.
        let tracking_arc = Arc::new(tracking);
        let h3 = tracking_arc.begin_tracking(0x8000, 0x1000, 3, RegionFlags::NONE);
        h3.reprotect(false);
        let nested_holder: Arc<Mutex<Option<RegionHandle>>> = Arc::new(Mutex::new(None));
        let nh = Arc::clone(&nested_holder);
        let t_cb = Arc::clone(&tracking_arc);
        h3.register_precise_action(Box::new(move |_, _, _| {
            *nh.lock() = Some(t_cb.begin_tracking(0x9000, 0x1000, 4, RegionFlags::NONE));
            true
        }));
        assert!(tracking_arc.virtual_memory_event(0x8020, 16, true, true, None, false));
        assert!(nested_holder.lock().is_some());
    }

    #[test]
    fn try_emulate_subpage_drains_hit_read_unlocked_while_keeping_page_armed() {
        struct DrainMockHandler {
            drained: AtomicBool,
            drain_calls: AtomicU32,
        }

        impl SubPageHandler for DrainMockHandler {
            fn probe(&self, _address: u64, _size: u64, is_write: bool) -> SubPageDecision {
                if is_write {
                    SubPageDecision::MustFlush
                } else if self.drained.load(Ordering::Acquire) {
                    SubPageDecision::AllowDisjointRead
                } else {
                    SubPageDecision::AllowCompletedReadDrain
                }
            }
            fn probe_unarmed_write(&self, _address: u64, _size: u64) -> SubPageDecision {
                SubPageDecision::AllowDisjointWrite
            }
            fn try_clear_before_write(&self, _address: u64, _size: u64) -> bool {
                false
            }
            fn drain_hit_read_unlocked(&self, _address: u64, _size: u64) -> bool {
                self.drain_calls.fetch_add(1, Ordering::Relaxed);
                self.drained.store(true, Ordering::Release);
                true
            }
            fn mark_after_write(&self, _address: u64, _size: u64) -> bool {
                false
            }
        }

        let (tracking, mock) = make_tracking();
        let handle = tracking.begin_tracking(0x5000, 0x1000, 1, RegionFlags::NONE);
        handle.reprotect(false);
        let handler = Arc::new(DrainMockHandler {
            drained: AtomicBool::new(false),
            drain_calls: AtomicU32::new(0),
        });
        let dyn_handler: Arc<dyn SubPageHandler> = handler.clone();
        handle.register_subpage_handler(dyn_handler);
        handle.register_action(Box::new(|_, _| {}));
        mock.reprotects.lock().clear();

        let io_ran = AtomicBool::new(false);
        assert_eq!(
            tracking.try_emulate_subpage(0x5000, 8, false, || {
                // Drain must already have landed before `do_io` reads backing.
                assert!(handler.drained.load(Ordering::Acquire));
                io_ran.store(true, Ordering::Relaxed);
                true
            }),
            SubPageEmulateOutcome::EmulatedRead
        );
        assert_eq!(handler.drain_calls.load(Ordering::Relaxed), 1);
        assert!(io_ran.load(Ordering::Relaxed));
        // Page protection stays armed (`NONE`) for sibling in-flight work.
        assert!(handle.has_pre_action());
        assert!(mock.reprotects.lock().is_empty());
    }

    #[test]
    fn precise_single_region_fast_path_handles_exempt_one_and_six_handles() {
        let (tracking, _mock) = make_tracking();

        // Single-handle region with matching `exempt_id` takes the `Empty` path.
        let single = tracking.begin_tracking(0x1_0000, 0x1000, 10, RegionFlags::NONE);
        let single_hits = Arc::new(AtomicU32::new(0));
        let sh = Arc::clone(&single_hits);
        single.register_precise_action(Box::new(move |_, _, _| {
            sh.fetch_add(1, Ordering::Relaxed);
            true
        }));
        assert!(tracking.virtual_memory_event(0x1_0010, 16, true, true, Some(10), false));
        assert_eq!(single_hits.load(Ordering::Relaxed), 0);
        assert!(tracking.virtual_memory_event(0x1_0010, 16, true, true, Some(99), false));
        assert_eq!(single_hits.load(Ordering::Relaxed), 1);

        // Six handles sharing one region stay inline (`InlineBuf<_, 8>`), skipping
        // only the exempt handle.
        let shared_hits = Arc::new(AtomicU32::new(0));
        let mut handles = Vec::new();
        for id in 1i32..=6 {
            let h = tracking.begin_tracking(0x2_0000, 0x1000, id, RegionFlags::NONE);
            let hits = Arc::clone(&shared_hits);
            h.register_precise_action(Box::new(move |_, _, _| {
                hits.fetch_add(1, Ordering::Relaxed);
                true
            }));
            handles.push(h);
        }
        assert!(tracking.virtual_memory_event(0x2_0020, 16, true, true, Some(3), false));
        assert_eq!(shared_hits.load(Ordering::Relaxed), 5);

        // Armed `pre_action` on one non-exempt handle falls back cleanly and runs
        // the `pre_action` when `precise_action` returns `false`.
        let pre_hits = Arc::new(AtomicU32::new(0));
        let ph = Arc::clone(&pre_hits);
        let fallback_h = tracking.begin_tracking(0x3_0000, 0x1000, 20, RegionFlags::NONE);
        fallback_h.register_precise_action(Box::new(|_, _, _| false));
        fallback_h.register_action(Box::new(move |_, _| {
            ph.fetch_add(1, Ordering::Relaxed);
        }));
        assert!(tracking.virtual_memory_event(0x3_0040, 16, true, true, None, false));
        assert_eq!(pre_hits.load(Ordering::Relaxed), 1);
        drop(handles);
    }

    #[test]
    fn host_precise_fast_path_skips_tracking_lock_on_cached_hit() {
        let (tracking, _mock) = make_tracking();
        let tracking = Arc::new(tracking);
        let handle = tracking.begin_tracking(0x4_0000, 0x1000, 1, RegionFlags::NONE);
        handle.reprotect(false);

        let calls = Arc::new(AtomicU32::new(0));
        let lock_was_free = Arc::new(AtomicBool::new(false));
        let calls_cb = Arc::clone(&calls);
        let free_cb = Arc::clone(&lock_was_free);
        let inner_weak = Arc::downgrade(tracking.inner());
        handle.register_precise_action(Box::new(move |_, _, write| {
            assert!(write);
            let n = calls_cb.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 2 {
                let inner = inner_weak.upgrade().expect("tracking alive");
                let unlocked = std::thread::spawn(move || inner.tracking_lock.try_lock().is_some())
                    .join()
                    .expect("probe lock");
                free_cb.store(unlocked, Ordering::Release);
            }
            true
        }));

        // First call populates the per-thread cache; second hits lock-free without `tracking_lock`.
        assert!(tracking.virtual_memory_event(0x4_0040, 16, true, true, None, false));
        assert!(tracking.virtual_memory_event(0x4_0080, 16, true, true, None, false));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(
            lock_was_free.load(Ordering::Acquire),
            "cached host precise hit must invoke precise_action without holding tracking_lock"
        );
    }

    #[test]
    fn host_precise_cache_preserves_dirty_and_pre_action_fallbacks() {
        let (tracking, mock) = make_tracking();

        // 1. Plain handle without `precise_action`: cached fallback still dirties & lifts protection.
        let h_plain = tracking.begin_tracking(0x10_0000, 0x1000, 1, RegionFlags::NONE);
        h_plain.reprotect(false);
        assert!(tracking.virtual_memory_event(0x10_0040, 16, true, true, None, false));
        assert!(h_plain.dirty());
        h_plain.reprotect(false);
        mock.reprotects.lock().clear();
        assert!(tracking.virtual_memory_event(0x10_0080, 16, true, true, None, false));
        assert!(h_plain.dirty());
        assert_eq!(
            mock.last_protection_at(0x10_0000),
            Some(MemoryPermission::READ_WRITE)
        );

        // 2. Armed `pre_action` with `precise_action` returning `false`: cached fallback
        //    fires `pre_action` and invokes `precise_action` exactly once per event.
        let h_pre = tracking.begin_tracking(0x11_0000, 0x1000, 2, RegionFlags::NONE);
        let precise_calls = Arc::new(AtomicU32::new(0));
        let pre_calls = Arc::new(AtomicU32::new(0));
        let pc = Arc::clone(&precise_calls);
        h_pre.register_precise_action(Box::new(move |_, _, _| {
            pc.fetch_add(1, Ordering::Relaxed);
            false
        }));
        let pre_c = Arc::clone(&pre_calls);
        h_pre.register_action(Box::new(move |_, _| {
            pre_c.fetch_add(1, Ordering::Relaxed);
        }));
        assert!(tracking.virtual_memory_event(0x11_0020, 16, true, true, None, false));
        assert_eq!(precise_calls.load(Ordering::Relaxed), 1);
        assert_eq!(pre_calls.load(Ordering::Relaxed), 1);

        let pre_c2 = Arc::clone(&pre_calls);
        h_pre.register_action(Box::new(move |_, _| {
            pre_c2.fetch_add(1, Ordering::Relaxed);
        }));
        assert!(tracking.virtual_memory_event(0x11_0040, 16, true, true, None, false));
        assert_eq!(precise_calls.load(Ordering::Relaxed), 2);
        assert_eq!(pre_calls.load(Ordering::Relaxed), 2);

        // 3. Armed `pre_action` with `precise_action` returning `true`: keeps `pre_action` armed
        //    across both cache-fill and cached lock-free fast hit.
        let h_buf = tracking.begin_tracking(0x12_0000, 0x1000, 3, RegionFlags::NONE);
        let buf_precise = Arc::new(AtomicU32::new(0));
        let buf_pre = Arc::new(AtomicU32::new(0));
        let bp = Arc::clone(&buf_precise);
        h_buf.register_precise_action(Box::new(move |_, _, _| {
            bp.fetch_add(1, Ordering::Relaxed);
            true
        }));
        let bpre = Arc::clone(&buf_pre);
        h_buf.register_action(Box::new(move |_, _| {
            bpre.fetch_add(1, Ordering::Relaxed);
        }));
        assert!(tracking.virtual_memory_event(0x12_0010, 16, true, true, None, false));
        assert!(tracking.virtual_memory_event(0x12_0020, 16, true, true, None, false));
        assert_eq!(buf_precise.load(Ordering::Relaxed), 2);
        assert_eq!(buf_pre.load(Ordering::Relaxed), 0);
        assert!(h_buf.has_pre_action());
        // Matching `exempt_id` skips the cached sole handle cleanly.
        assert!(tracking.virtual_memory_event(0x12_0020, 16, true, true, Some(3), false));
        assert_eq!(buf_precise.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn host_precise_cache_invalidates_on_add_split_drop_and_reentrancy() {
        let (tracking, _mock) = make_tracking();
        let tracking = Arc::new(tracking);

        // 1. Adding a second overlapping handle invalidates the cached sole-handle entry,
        //    and subsequent hits exercise the cached multi-handle fast path.
        let h_buf1 = tracking.begin_tracking(0x13_0000, 0x1000, 3, RegionFlags::NONE);
        let buf1_precise = Arc::new(AtomicU32::new(0));
        let bp1 = Arc::clone(&buf1_precise);
        h_buf1.register_precise_action(Box::new(move |_, _, _| {
            bp1.fetch_add(1, Ordering::Relaxed);
            true
        }));
        assert!(tracking.virtual_memory_event(0x13_0010, 16, true, true, None, false));

        let h_buf2 = tracking.begin_tracking(0x13_0000, 0x1000, 4, RegionFlags::NONE);
        let buf2_precise = Arc::new(AtomicU32::new(0));
        let bp2 = Arc::clone(&buf2_precise);
        h_buf2.register_precise_action(Box::new(move |_, _, _| {
            bp2.fetch_add(1, Ordering::Relaxed);
            true
        }));
        assert!(tracking.virtual_memory_event(0x13_0020, 16, true, true, None, false));
        assert!(tracking.virtual_memory_event(0x13_0030, 16, true, true, None, false));
        assert_eq!(buf1_precise.load(Ordering::Relaxed), 3);
        assert_eq!(buf2_precise.load(Ordering::Relaxed), 2);

        // 2. Splitting a 2-page cached region invalidates the cache, and a cross-region write
        //    signals both halves.
        let h_wide = tracking.begin_tracking(0x14_0000, 0x2000, 5, RegionFlags::NONE);
        h_wide.reprotect(false);
        assert!(tracking.virtual_memory_event(0x14_0010, 16, true, true, None, false));
        assert!(h_wide.dirty());

        let h_hi = tracking.begin_tracking(0x14_1000, 0x1000, 6, RegionFlags::NONE);
        h_wide.reprotect(false);
        h_hi.reprotect(false);
        assert!(tracking.virtual_memory_event(0x14_0FF8, 16, true, true, None, false));
        assert!(h_wide.dirty());
        assert!(h_hi.dirty());

        // 3. Dropping a cached handle invalidates the entry; replacement handle at the same VA
        //    is reached immediately.
        let h_drop = tracking.begin_tracking(0x15_0000, 0x1000, 7, RegionFlags::NONE);
        assert!(tracking.virtual_memory_event(0x15_0040, 16, true, true, None, false));
        drop(h_drop);
        assert!(tracking.virtual_memory_event(0x15_0040, 16, true, true, None, false));
        let h_repl = tracking.begin_tracking(0x15_0000, 0x1000, 8, RegionFlags::NONE);
        h_repl.reprotect(false);
        assert!(tracking.virtual_memory_event(0x15_0040, 16, true, true, None, false));
        assert!(h_repl.dirty());

        // 4. Re-entrant `begin_tracking` inside `precise_action` returning `false` on a cached
        //    hit exercises `finish_precise_host_fallback_changed` without double-invocation.
        let h_reent = tracking.begin_tracking(0x16_0000, 0x1000, 9, RegionFlags::NONE);
        let reent_calls = Arc::new(AtomicU32::new(0));
        let spawned: Arc<Mutex<Option<RegionHandle>>> = Arc::new(Mutex::new(None));
        let rc = Arc::clone(&reent_calls);
        let sp = Arc::clone(&spawned);
        let tr_cb = Arc::clone(&tracking);
        h_reent.register_precise_action(Box::new(move |_, _, _| {
            let n = rc.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 2 {
                *sp.lock() = Some(tr_cb.begin_tracking(0x17_0000, 0x1000, 10, RegionFlags::NONE));
            }
            false
        }));
        h_reent.reprotect(false);
        assert!(tracking.virtual_memory_event(0x16_0010, 16, true, true, None, false));
        assert_eq!(reent_calls.load(Ordering::Relaxed), 1);
        assert!(h_reent.dirty());
        h_reent.reprotect(false);
        assert!(tracking.virtual_memory_event(0x16_0020, 16, true, true, None, false));
        assert_eq!(reent_calls.load(Ordering::Relaxed), 2);
        assert!(h_reent.dirty());
        assert!(spawned.lock().is_some());
    }

    #[test]
    fn apply_batched_reprotects_preserves_last_write_wins_and_coalesces_by_perm() {
        let (tracking, mock) = make_tracking();
        // Track 4 consecutive pages (`0x1000..0x5000`) so `guest_virtual_regions`
        // holds all of them; leave page 3 (`0x4000`) at `READ` outside `pending`.
        let handles: Vec<_> = (0u64..4)
            .map(|p| tracking.begin_tracking(0x1000 + p * 0x1000, 0x1000, 1, RegionFlags::NONE))
            .collect();
        for h in &handles {
            h.reprotect(false);
        }

        // Case 1: duplicate address `0x2000` transitions `NONE -> READ` (last
        // write wins = `READ`), sitting between `0x1000 (NONE)` and
        // `0x3000 (NONE)`. `NONE` runs coalesce into one call `(0x1000, 0x3000)`
        // and `0x2000` is immediately restored to `READ` in the same flush.
        mock.reprotects.lock().clear();
        {
            let _lock = tracking.inner().tracking_lock.lock();
            let mut pending = vec![
                (0x1000, 0x1000, MemoryPermission::NONE, true),
                (0x2000, 0x1000, MemoryPermission::NONE, true),
                (0x3000, 0x1000, MemoryPermission::NONE, true),
                (0x2000, 0x1000, MemoryPermission::READ, true),
            ];
            apply_batched_reprotects(tracking.inner(), &mut pending);
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![
                (0x1000, 0x3000, MemoryPermission::NONE, true),
                (0x2000, 0x1000, MemoryPermission::READ, true),
            ]
        );
        assert_eq!(
            mock.last_guest_protection_at(0x1000),
            Some(MemoryPermission::NONE)
        );
        assert_eq!(
            mock.last_guest_protection_at(0x2000),
            Some(MemoryPermission::READ)
        );
        assert_eq!(
            mock.last_guest_protection_at(0x3000),
            Some(MemoryPermission::NONE)
        );

        // Case 2: duplicate address `0x1000` transitions `READ -> NONE` (last
        // write wins = `NONE`), while `0x2000` is NOT in `pending` (stays
        // `READ`). `0x1000 (NONE)` and `0x3000 (NONE)` must NOT bridge across
        // untouched `0x2000`, and `READ` spans must never bridge across `NONE`.
        mock.reprotects.lock().clear();
        {
            let _lock = tracking.inner().tracking_lock.lock();
            let mut pending = vec![
                (0x1000, 0x1000, MemoryPermission::READ, true),
                (0x1000, 0x1000, MemoryPermission::NONE, true),
                (0x3000, 0x1000, MemoryPermission::NONE, true),
                (0x4000, 0x1000, MemoryPermission::READ, true),
            ];
            apply_batched_reprotects(tracking.inner(), &mut pending);
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![
                (0x1000, 0x1000, MemoryPermission::NONE, true),
                (0x3000, 0x1000, MemoryPermission::NONE, true),
                (0x4000, 0x1000, MemoryPermission::READ, true),
            ]
        );
        drop(handles);
    }

    #[test]
    fn apply_batched_reprotects_normalizes_overlapping_ranges_and_bridges_none() {
        let (tracking, mock) = make_tracking();
        let handles: Vec<_> = (0u64..6)
            .map(|p| tracking.begin_tracking(0x1000 + p * 0x1000, 0x1000, 1, RegionFlags::NONE))
            .collect();
        for h in &handles {
            h.reprotect(false);
        }

        // Case A: earlier wider `NONE` span `[0x1000, 0x5000)` punched in the
        // middle by a later narrower `READ` span `[0x2000, 0x3000)` plus an
        // adjacent `NONE` span `[0x5000, 0x6000)`. Normalization splits into
        // disjoint runs, keeps `NONE` before `READ`, and bridges `[0x1000, 0x6000)`
        // into ONE `NONE` call + ONE `READ` restore on `0x2000`.
        mock.reprotects.lock().clear();
        {
            let _lock = tracking.inner().tracking_lock.lock();
            let mut pending = vec![
                (0x1000, 0x4000, MemoryPermission::NONE, true),
                (0x2000, 0x1000, MemoryPermission::READ, true),
                (0x5000, 0x1000, MemoryPermission::NONE, true),
            ];
            apply_batched_reprotects(tracking.inner(), &mut pending);
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![
                (0x1000, 0x5000, MemoryPermission::NONE, true),
                (0x2000, 0x1000, MemoryPermission::READ, true),
            ]
        );
        assert_eq!(
            mock.last_guest_protection_at(0x1000),
            Some(MemoryPermission::NONE)
        );
        assert_eq!(
            mock.last_guest_protection_at(0x2000),
            Some(MemoryPermission::READ)
        );
        assert_eq!(
            mock.last_guest_protection_at(0x3000),
            Some(MemoryPermission::NONE)
        );
        assert_eq!(
            mock.last_guest_protection_at(0x5000),
            Some(MemoryPermission::NONE)
        );

        // Case B: earlier smaller `READ` at `[0x2000, 0x3000)` completely
        // shadowed by a later wider `NONE` at `[0x1000, 0x4000)` (different
        // start addresses): chronological last-write-wins collapses to ONE
        // `(0x1000, 0x3000, NONE)` call!
        mock.reprotects.lock().clear();
        {
            let _lock = tracking.inner().tracking_lock.lock();
            let mut pending = vec![
                (0x2000, 0x1000, MemoryPermission::READ, true),
                (0x1000, 0x3000, MemoryPermission::NONE, true),
            ];
            apply_batched_reprotects(tracking.inner(), &mut pending);
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![(0x1000, 0x3000, MemoryPermission::NONE, true)]
        );
        assert_eq!(
            mock.last_guest_protection_at(0x2000),
            Some(MemoryPermission::NONE)
        );

        // Case C: partial prefix/suffix overlap where later `READ_WRITE`
        // `[0x2000, 0x4000)` overwrites the tail of earlier `READ`
        // `[0x1000, 0x3000)`.
        mock.reprotects.lock().clear();
        {
            let _lock = tracking.inner().tracking_lock.lock();
            let mut pending = vec![
                (0x1000, 0x2000, MemoryPermission::READ, true),
                (0x2000, 0x2000, MemoryPermission::READ_WRITE, true),
            ];
            apply_batched_reprotects(tracking.inner(), &mut pending);
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![
                (0x1000, 0x1000, MemoryPermission::READ, true),
                (0x2000, 0x2000, MemoryPermission::READ_WRITE, true),
            ]
        );
        drop(handles);
    }

    #[test]
    fn apply_disjoint_reprotects_caps_none_over_later_guest_bridging() {
        let (tracking, mock) = make_tracking();
        // Track 22 consecutive pages (`0x1_0000..0x2_6000`): gap of 16 pages
        // (64 KiB) vs 17 pages (68 KiB) of `later_guest` (`READ`) pages.
        let handles: Vec<_> = (0u64..22)
            .map(|p| tracking.begin_tracking(0x1_0000 + p * 0x1000, 0x1000, 1, RegionFlags::NONE))
            .collect();
        for h in &handles {
            h.reprotect(false);
        }

        // 1. Gap of 16 `later_guest` pages (exactly 64 KiB) within one 1 MiB
        //    chunk bridges into ONE `NONE` call + ONE `READ` restore.
        mock.reprotects.lock().clear();
        {
            let _lock = tracking.inner().tracking_lock.lock();
            let mut pending = vec![
                (0x1_0000, 0x1000, MemoryPermission::NONE, true),
                (0x1_1000, 0x1_0000, MemoryPermission::READ, true),
                (0x2_1000, 0x1000, MemoryPermission::NONE, true),
            ];
            apply_batched_reprotects(tracking.inner(), &mut pending);
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![
                (0x1_0000, 0x1_2000, MemoryPermission::NONE, true),
                (0x1_1000, 0x1_0000, MemoryPermission::READ, true),
            ]
        );

        // 2. Gap of 17 `later_guest` pages (68 KiB > 64 KiB) must NOT bridge,
        //    so `later_guest` pages are never transiently marked `NONE`.
        mock.reprotects.lock().clear();
        {
            let _lock = tracking.inner().tracking_lock.lock();
            let mut pending = vec![
                (0x1_0000, 0x1000, MemoryPermission::NONE, true),
                (0x1_1000, 0x1_1000, MemoryPermission::READ, true),
                (0x2_2000, 0x1000, MemoryPermission::NONE, true),
            ];
            apply_batched_reprotects(tracking.inner(), &mut pending);
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![
                (0x1_0000, 0x1000, MemoryPermission::NONE, true),
                (0x2_2000, 0x1000, MemoryPermission::NONE, true),
                (0x1_1000, 0x1_1000, MemoryPermission::READ, true),
            ]
        );

        // 3. Gap of 17 pages that ALREADY carry `NONE` (68 KiB <= 1 MiB) still
        //    bridges cleanly without touching any `later_guest` chunk.
        for h in &handles[1..18] {
            h.register_action(Box::new(|_, _| {}));
        }
        mock.reprotects.lock().clear();
        {
            let _lock = tracking.inner().tracking_lock.lock();
            let mut pending = vec![
                (0x1_0000, 0x1000, MemoryPermission::NONE, true),
                (0x2_2000, 0x1000, MemoryPermission::NONE, true),
                (0x2_4000, 0x1000, MemoryPermission::READ, true),
            ];
            apply_batched_reprotects(tracking.inner(), &mut pending);
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![
                (0x1_0000, 0x1_3000, MemoryPermission::NONE, true),
                (0x2_4000, 0x1000, MemoryPermission::READ, true),
            ]
        );

        // 4. On Windows, `NONE`-over-`later_guest` must NEVER bridge across a
        //    1 MiB (`0x10_0000`) `WinChunk` boundary even for a 4 KiB gap.
        #[cfg(windows)]
        {
            let chunk_handles: Vec<_> = [0x0F_E000u64, 0x0F_F000, 0x10_0000, 0x10_1000]
                .into_iter()
                .map(|a| tracking.begin_tracking(a, 0x1000, 2, RegionFlags::NONE))
                .collect();
            for h in &chunk_handles {
                h.reprotect(false);
            }
            mock.reprotects.lock().clear();
            {
                let _lock = tracking.inner().tracking_lock.lock();
                let mut pending = vec![
                    (0x0F_E000, 0x1000, MemoryPermission::NONE, true),
                    (0x0F_F000, 0x1000, MemoryPermission::READ, true),
                    (0x10_0000, 0x1000, MemoryPermission::NONE, true),
                ];
                apply_batched_reprotects(tracking.inner(), &mut pending);
            }
            assert_eq!(
                *mock.reprotects.lock(),
                vec![
                    (0x0F_E000, 0x1000, MemoryPermission::NONE, true),
                    (0x10_0000, 0x1000, MemoryPermission::NONE, true),
                    (0x0F_F000, 0x1000, MemoryPermission::READ, true),
                ]
            );
            drop(chunk_handles);
        }

        drop(handles);
    }

    #[test]
    fn try_emulate_subpage_handles_two_page_straddling_accesses() {
        struct SimpleSubPage {
            decision: SubPageDecision,
            absorb_write: bool,
            mark_calls: Mutex<Vec<(u64, u64)>>,
        }

        impl SubPageHandler for SimpleSubPage {
            fn probe(&self, _address: u64, _size: u64, _is_write: bool) -> SubPageDecision {
                self.decision
            }
            fn probe_unarmed_write(&self, _address: u64, _size: u64) -> SubPageDecision {
                SubPageDecision::AllowDisjointWrite
            }
            fn try_clear_before_write(&self, _address: u64, _size: u64) -> bool {
                true
            }
            fn mark_after_write(&self, address: u64, size: u64) -> bool {
                self.mark_calls.lock().push((address, size));
                self.absorb_write
            }
        }

        let (tracking, mock) = make_tracking();
        // Page 0 (`0x1000`): unarmed `READ` region (plain handle without SubPageHandler).
        // Page 1 (`0x2000`): armed `NONE` region with disjoint-write/read `SubPageHandler`.
        let h_read = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        h_read.reprotect(false);
        let h_none = tracking.begin_tracking(0x2000, 0x1000, 2, RegionFlags::NONE);
        h_none.reprotect(false);
        let sub_write = Arc::new(SimpleSubPage {
            decision: SubPageDecision::AllowDisjointWrite,
            absorb_write: true,
            mark_calls: Mutex::new(Vec::new()),
        });
        let dyn_write: Arc<dyn SubPageHandler> = sub_write.clone();
        h_none.register_subpage_handler(dyn_write);
        h_none.register_action(Box::new(|_, _| {}));
        mock.reprotects.lock().clear();

        // 16-byte write straddling `[0x1FF8, 0x2008)`:
        // - Half 0 (`READ`): dirties `h_read` and lifts `0x1000` to `READ_WRITE`.
        // - Half 1 (`NONE`): absorbs `[0x2000, 0x2008)` inline and keeps `0x2000` armed (`NONE`).
        let io_ran = AtomicBool::new(false);
        assert_eq!(
            tracking.try_emulate_subpage(0x1FF8, 16, true, || {
                io_ran.store(true, Ordering::Relaxed);
                true
            }),
            SubPageEmulateOutcome::EmulatedWrite
        );
        assert!(io_ran.load(Ordering::Relaxed));
        assert!(h_read.dirty());
        assert_eq!(
            mock.last_guest_protection_at(0x1000),
            Some(MemoryPermission::READ_WRITE)
        );
        assert!(h_none.has_pre_action());
        assert_eq!(*sub_write.mark_calls.lock(), vec![(0x2000, 8)]);

        // 8-byte read straddling `[0x2FFC, 0x3004)` where page 1 (`0x2000`) is
        // `NONE` (disjoint read allowed) and page 2 (`0x3000`) is untracked `RW`.
        let sub_read = Arc::new(SimpleSubPage {
            decision: SubPageDecision::AllowDisjointRead,
            absorb_write: true,
            mark_calls: Mutex::new(Vec::new()),
        });
        let dyn_read: Arc<dyn SubPageHandler> = sub_read;
        h_none.register_subpage_handler(dyn_read);
        mock.reprotects.lock().clear();
        assert_eq!(
            tracking.try_emulate_subpage(0x2FFC, 8, false, || true),
            SubPageEmulateOutcome::EmulatedRead
        );
        assert!(h_none.has_pre_action());
        assert!(mock.reprotects.lock().is_empty());

        // Unmapped range returns `NotApplicable` without calling `do_io`.
        mock.mapped.store(false, Ordering::Release);
        assert_eq!(
            tracking.try_emulate_subpage(0x2FFC, 8, false, || panic!("must not run")),
            SubPageEmulateOutcome::NotApplicable
        );
        mock.mapped.store(true, Ordering::Release);

        // 3-page span is rejected (`MustFlush`).
        assert_eq!(
            tracking.try_emulate_subpage(0x1FF8, 0x2010, false, || panic!("must not run")),
            SubPageEmulateOutcome::MustFlush
        );
    }

    #[test]
    fn vme_deferred_reprotect_avoids_double_reprotect_on_none_write_and_coalesces_read() {
        let (tracking, mock) = make_tracking();
        let multi = Arc::new(tracking.begin_granular_tracking(
            0x1_0000,
            0x4000,
            None,
            0x1000,
            1,
            RegionFlags::NONE,
        ));
        multi.query_modified(&|_, _| {});

        // Arm all 4 pages with a pre_action that lifts sibling pages inside VME.
        let m_cb = Arc::clone(&multi);
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(move |_, _| {
            m_cb.clear_pre_actions_in_spans(&[(0x1_0000, 0x4000)], &|_, _| true);
        });
        multi.arm_action_spans(&[(0x1_0000, 0x4000)], &action);

        // 1. Guest WRITE fault on page 1 (`0x1_1004`): page 1 transitions
        //    directly `NONE -> READ_WRITE` (never `NONE -> READ -> RW`), while
        //    sibling clean pages lift to `READ` in the same batched flush.
        mock.reprotects.lock().clear();
        assert!(tracking.virtual_memory_event(0x1_1004, 1, true, false, None, true));
        let guest_calls: Vec<_> = mock
            .reprotects
            .lock()
            .iter()
            .copied()
            .filter(|&(_, _, _, guest)| guest)
            .collect();
        assert!(
            !guest_calls.iter().any(|&(a, s, perm, _)| {
                perm == MemoryPermission::READ && a <= 0x1_1000 && a + s > 0x1_1000
            }),
            "faulted write page must never be reprotected to READ before READ_WRITE: {guest_calls:?}"
        );
        assert_eq!(
            mock.last_guest_protection_at(0x1_1000),
            Some(MemoryPermission::READ_WRITE)
        );
        assert_eq!(
            mock.last_guest_protection_at(0x1_0000),
            Some(MemoryPermission::READ)
        );
        assert_eq!(
            mock.last_guest_protection_at(0x1_2000),
            Some(MemoryPermission::READ)
        );
        assert_eq!(
            mock.last_guest_protection_at(0x1_3000),
            Some(MemoryPermission::READ)
        );

        // 2. Re-arm all 4 clean pages and take a guest READ fault on page 1:
        //    faulted page + all siblings coalesce into ONE single `READ` call.
        multi.query_modified(&|_, _| {});
        multi.arm_action_spans(&[(0x1_0000, 0x4000)], &action);
        mock.reprotects.lock().clear();
        assert!(tracking.virtual_memory_event(0x1_1004, 1, false, false, None, true));
        let guest_calls: Vec<_> = mock
            .reprotects
            .lock()
            .iter()
            .copied()
            .filter(|&(_, _, _, guest)| guest)
            .collect();
        assert_eq!(
            guest_calls,
            vec![(0x1_0000, 0x4000, MemoryPermission::READ, true)]
        );
    }

    #[test]
    fn coarse_tracked_bitmap_tracks_and_clears_64mib_slots() {
        let (tracking, _) = make_tracking();
        let slot1_va = COARSE_TRACKED_SPAN;
        let slot2_va = COARSE_TRACKED_SPAN * 2;

        // Untracked 64 MiB slots start clear for the ~2 ns map/unmap fast-skip.
        assert!(!tracking.inner.tracked_coarse_bitmap.has_any(0, 0x1000));
        assert!(
            !tracking
                .inner
                .tracked_coarse_bitmap
                .has_any(slot1_va, 0x2000)
        );
        // Addresses at or above 512 GiB conservatively return true.
        assert!(
            tracking
                .inner
                .tracked_coarse_bitmap
                .has_any(COARSE_TRACKED_MAX_VA, 0x1000)
        );

        // Tracking a region sets ONLY its 64 MiB slot while neighbors stay clear.
        let handle = tracking.begin_tracking(slot1_va, 0x2000, 0, RegionFlags::NONE);
        assert!(
            tracking
                .inner
                .tracked_coarse_bitmap
                .has_any(slot1_va, 0x2000)
        );
        assert!(!tracking.inner.tracked_coarse_bitmap.has_any(0, 0x1000));
        assert!(
            !tracking
                .inner
                .tracked_coarse_bitmap
                .has_any(slot2_va, 0x1000)
        );

        // Unmap and map notifications still reach the tracked handle.
        tracking.unmap(slot1_va, 0x2000);
        assert!(handle.unmapped());
        tracking.map(slot1_va, 0x2000);
        assert!(!handle.unmapped());

        // Dropping the last handle in the 64 MiB slot clears the coarse bit.
        drop(handle);
        assert!(
            !tracking
                .inner
                .tracked_coarse_bitmap
                .has_any(slot1_va, 0x2000)
        );
    }

    #[test]
    fn reprotect_batch_flush_single_entry_fast_path_and_host_pending_coalescing() {
        let (tracking, mock) = make_tracking();
        let handles: Vec<_> = (0u64..4)
            .map(|p| tracking.begin_tracking(0x1000 + p * 0x1000, 0x1000, 1, RegionFlags::NONE))
            .collect();
        for h in &handles {
            h.reprotect(false);
        }

        // 1. Single-entry fast path for both `host_pending` and `pending`.
        mock.reprotects.lock().clear();
        {
            let mut batch = ReprotectBatch::new();
            let (pending, host_pending) = batch.pending_and_host_updates(tracking.inner());
            host_pending.push((0x1000, 0x1000, MemoryPermission::NONE));
            pending.push((0x1000, 0x1000, MemoryPermission::NONE, true));
            batch.flush();
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![
                (0x1000, 0x1000, MemoryPermission::NONE, false),
                (0x1000, 0x1000, MemoryPermission::NONE, true),
            ]
        );

        // 2. Out-of-order adjacent same-perm `host_pending` entries coalesce
        //    into one host `protect_virtual_region` call, while a gapped entry
        //    stays separate.
        mock.reprotects.lock().clear();
        {
            let mut batch = ReprotectBatch::new();
            let (_, host_pending) = batch.pending_and_host_updates(tracking.inner());
            host_pending.push((0x2000, 0x1000, MemoryPermission::NONE));
            host_pending.push((0x1000, 0x1000, MemoryPermission::NONE));
            host_pending.push((0x4000, 0x1000, MemoryPermission::NONE));
            batch.flush();
        }
        assert_eq!(
            *mock.reprotects.lock(),
            vec![
                (0x1000, 0x2000, MemoryPermission::NONE, false),
                (0x4000, 0x1000, MemoryPermission::NONE, false),
            ]
        );

        // 3. `strip_redundant_reads_from` short-circuits when no `READ` exists,
        //    drops covered guest and host `READ`s, and keeps out-of-box `READ`s.
        {
            let mut batch = ReprotectBatch::new();
            let (pending, host_pending) = batch.pending_and_host_updates(tracking.inner());
            host_pending.push((0x1000, 0x2000, MemoryPermission::NONE));
            pending.push((0x1000, 0x2000, MemoryPermission::NONE, true));
            let start = pending.len();
            pending.push((0x1000, 0x1000, MemoryPermission::READ, true));
            pending.push((0x2000, 0x1000, MemoryPermission::READ, false));
            pending.push((0x4000, 0x1000, MemoryPermission::READ, true));
            pending.push((0x3000, 0x1000, MemoryPermission::READ_WRITE, true));
            batch.strip_redundant_reads_from(start);
            assert_eq!(
                batch.pending,
                vec![
                    (0x1000, 0x2000, MemoryPermission::NONE, true),
                    (0x4000, 0x1000, MemoryPermission::READ, true),
                    (0x3000, 0x1000, MemoryPermission::READ_WRITE, true),
                ]
            );
            // Calling again when `start_idx..` has no `READ` is a fast no-op.
            batch.strip_redundant_reads_from(batch.pending.len() - 1);
            assert_eq!(batch.pending.len(), 3);
        }
        drop(handles);
    }

    #[test]
    fn normalize_guest_reprotects_merges_none_across_up_to_256_already_none_gap_pages() {
        const { assert!(MAX_NONE_MERGE_GAP_PAGES == 256) };
        let (tracking, _mock) = make_tracking();
        // Track 256 pages covering one full 1 MiB chunk (`0x10_0000..0x20_0000`):
        // - page 0 (`0x10_0000`), page 17 (`0x11_1000`), page 255 (`0x1F_F000`) left at `READ`
        // - pages 1..=16 (`0x10_1000..0x11_1000`, 16-page `NONE` gap) armed to `NONE`
        // - pages 18..=254 (`0x11_2000..0x1F_F000`, 237-page `NONE` gap) armed to `NONE`
        let handles: Vec<_> = (0u64..256)
            .map(|p| tracking.begin_tracking(0x10_0000 + p * 0x1000, 0x1000, 1, RegionFlags::NONE))
            .collect();
        for h in &handles {
            h.reprotect(false);
        }
        for idx in (1usize..=16).chain(18usize..=254) {
            handles[idx].register_action(Box::new(|_, _| {}));
        }

        // Also track 3 pages straddling a 1 MiB (`0x10_0000`) `WinChunk` boundary
        // with the middle page (`0x0F_F000`) armed to `NONE`.
        let boundary_handles: Vec<_> = [0x0F_E000u64, 0x0F_F000, 0x10_0000]
            .into_iter()
            .map(|addr| tracking.begin_tracking(addr, 0x1000, 2, RegionFlags::NONE))
            .collect();
        for h in &boundary_handles {
            h.reprotect(false);
        }
        boundary_handles[1].register_action(Box::new(|_, _| {}));

        let mut endpoints = Vec::new();
        let mut heap = BinaryHeap::new();
        let mut out = Vec::new();

        {
            let _lock = tracking.inner().tracking_lock.lock();

            // 1. Gap of 16 already-`NONE` pages (`0x10_1000..0x11_1000`, 64 KiB) merges into 1 span.
            let group_16 = [
                (0x10_0000, 0x10_1000, MemoryPermission::NONE, true, 0),
                (0x11_1000, 0x11_2000, MemoryPermission::NONE, true, 1),
            ];
            normalize_guest_reprotects(
                tracking.inner(),
                &group_16,
                &mut endpoints,
                &mut heap,
                &mut out,
            );
            assert_eq!(
                out,
                vec![(0x10_0000, 0x1_2000, MemoryPermission::NONE, true)]
            );

            // 2. Large intra-chunk gap of 237 already-`NONE` pages (`0x11_2000..0x1F_F000`)
            //    now merges cleanly under `MAX_NONE_MERGE_GAP_PAGES == 256` within the 1 MiB chunk.
            out.clear();
            let group_237 = [
                (0x11_1000, 0x11_2000, MemoryPermission::NONE, true, 0),
                (0x1F_F000, 0x20_0000, MemoryPermission::NONE, true, 1),
            ];
            normalize_guest_reprotects(
                tracking.inner(),
                &group_237,
                &mut endpoints,
                &mut heap,
                &mut out,
            );
            assert_eq!(
                out,
                vec![(0x11_1000, 0xE_F000, MemoryPermission::NONE, true)]
            );

            // 3. Gap containing a non-`NONE` (`READ`) page (`0x11_1000`) must NOT merge.
            out.clear();
            let group_read_gap = [
                (0x11_0000, 0x11_1000, MemoryPermission::NONE, true, 0),
                (0x11_2000, 0x11_3000, MemoryPermission::NONE, true, 1),
            ];
            normalize_guest_reprotects(
                tracking.inner(),
                &group_read_gap,
                &mut endpoints,
                &mut heap,
                &mut out,
            );
            assert_eq!(
                out,
                vec![
                    (0x11_0000, 0x1000, MemoryPermission::NONE, true),
                    (0x11_2000, 0x1000, MemoryPermission::NONE, true),
                ]
            );

            // 4. Overlapping input + 2-page already-`NONE` gap merges cleanly in sweep path.
            out.clear();
            let group_overlap = [
                (0x10_0000, 0x10_2000, MemoryPermission::NONE, true, 0),
                (0x10_1000, 0x10_2000, MemoryPermission::NONE, true, 1),
                (0x10_4000, 0x10_5000, MemoryPermission::NONE, true, 2),
            ];
            normalize_guest_reprotects(
                tracking.inner(),
                &group_overlap,
                &mut endpoints,
                &mut heap,
                &mut out,
            );
            assert_eq!(out, vec![(0x10_0000, 0x5000, MemoryPermission::NONE, true)]);

            // 5. Host (`guest == false`) `NONE` spans never bridge across guest `NONE` gaps.
            out.clear();
            let group_host = [
                (0x10_0000, 0x10_1000, MemoryPermission::NONE, false, 0),
                (0x10_2000, 0x10_3000, MemoryPermission::NONE, false, 1),
            ];
            normalize_guest_reprotects(
                tracking.inner(),
                &group_host,
                &mut endpoints,
                &mut heap,
                &mut out,
            );
            assert_eq!(
                out,
                vec![
                    (0x10_0000, 0x1000, MemoryPermission::NONE, false),
                    (0x10_2000, 0x1000, MemoryPermission::NONE, false),
                ]
            );

            // 6. Never bridge across a 1 MiB (`0x10_0000`) `WinChunk` boundary even
            //    for a 1-page already-`NONE` gap.
            out.clear();
            let group_boundary = [
                (0x0F_E000, 0x0F_F000, MemoryPermission::NONE, true, 0),
                (0x10_0000, 0x10_1000, MemoryPermission::NONE, true, 1),
            ];
            normalize_guest_reprotects(
                tracking.inner(),
                &group_boundary,
                &mut endpoints,
                &mut heap,
                &mut out,
            );
            assert_eq!(
                out,
                vec![
                    (0x0F_E000, 0x1000, MemoryPermission::NONE, true),
                    (0x10_0000, 0x1000, MemoryPermission::NONE, true),
                ]
            );
        }
        drop(boundary_handles);
        drop(handles);
    }

    #[test]
    fn snapshot_precise_handles_allows_pending_pre_action_and_runs_precise_action() {
        let (tracking, _mock) = make_tracking();
        let addr = 0x30_0000u64;
        let h1 = tracking.begin_tracking(addr, 0x1000, 1, RegionFlags::NONE);
        let h2 = tracking.begin_tracking(addr, 0x1000, 2, RegionFlags::NONE);
        let pre_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pre_hits_c = Arc::clone(&pre_hits);
        h1.register_action(Box::new(move |_, _| {
            pre_hits_c.fetch_add(1, Ordering::Relaxed);
        }));
        let precise_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let p1 = Arc::clone(&precise_hits);
        h1.register_precise_action(Box::new(move |_, _, _| {
            p1.fetch_add(1, Ordering::Relaxed);
            true
        }));
        let p2 = Arc::clone(&precise_hits);
        h2.register_precise_action(Box::new(move |_, _, _| {
            p2.fetch_add(1, Ordering::Relaxed);
            true
        }));

        // First call populates `HOST_PRECISE_CACHE`; second call hits the
        // lock-free `try_precise_host_event_fast` -> `snapshot_precise_handles`
        // path even though `h1` has a pending (non-inflight) `pre_action`.
        assert!(tracking.virtual_memory_event(addr, 16, true, true, None, false));
        assert!(tracking.virtual_memory_event(addr, 16, true, true, None, false));
        assert_eq!(precise_hits.load(Ordering::Relaxed), 4);
        assert_eq!(pre_hits.load(Ordering::Relaxed), 0);
        assert!(h1.has_pre_action());
        drop(h2);
        drop(h1);
    }

    /// Address, size, permission and handle IDs of a region.
    type RegionSnapshot = (u64, u64, MemoryPermission, Vec<i32>);

    /// Every host and guest region, after checking that both lists are sorted,
    /// without overlaps, and that the presence bits match them.
    fn region_snapshot(tracking: &MemoryTracking, pages: Range<u64>) -> [Vec<RegionSnapshot>; 2] {
        let inner = tracking.inner();
        let snapshot = [&inner.virtual_regions, &inner.guest_virtual_regions].map(|list| {
            let list = list.read();
            for pair in list.regions.windows(2) {
                assert!(pair[0].end_address() <= pair[1].address());
            }
            list.regions
                .iter()
                .map(|region| {
                    assert!(
                        inner
                            .tracked_coarse_bitmap
                            .has_any(region.address(), region.size())
                    );
                    (
                        region.address(),
                        region.size(),
                        region.last_permission(),
                        region.handles_snapshot().iter().map(|h| h.id()).collect(),
                    )
                })
                .collect::<Vec<_>>()
        });
        for page in pages {
            let tracked = snapshot[0]
                .iter()
                .any(|&(address, size, ..)| (address..address + size).contains(&(page * 0x1000)));
            assert_eq!(
                tracking.has_host_region(page * 0x1000, 0x1000),
                tracked,
                "presence bit of page {page:#x}"
            );
        }
        snapshot
    }

    /// Pages `(start, count)` tracked before the pages in `BULK_PAGES`. They touch,
    /// protrude past, lie within, and overlap each other within those.
    const EXISTING_PAGES: [(u64, u64); 9] = [
        (0xF0, 4),
        (0xFE, 5),
        (0x108, 1),
        (0x10A, 0x40),
        (0x120, 0x10),
        (0x1FF, 2),
        (0x280, 0x100),
        (0x2FF, 0x20),
        (0x395, 9),
    ];

    /// 664 pages, which take three chunks.
    const BULK_PAGES: Range<u64> = 0x100..0x398;

    #[test]
    fn bulk_registration_matches_registering_one_page_at_a_time() {
        let checked_pages = 0xE0..0x3C0;
        for (single_byte, flags) in [
            (false, RegionFlags::NONE),
            (true, RegionFlags::UNALIGNED_ACCESS),
        ] {
            let setup = || {
                let mock = MockMemory::new();
                let tracking = MemoryTracking::new(Box::new(mock.clone()), 4096, single_byte);
                let existing: Vec<RegionHandle> = (100..)
                    .zip(EXISTING_PAGES)
                    .map(|(id, (page, count))| {
                        let handle =
                            tracking.begin_tracking(page * 0x1000, count * 0x1000, id, flags);
                        handle.reprotect(id % 2 == 0);
                        handle
                    })
                    .collect();
                (tracking, mock, existing)
            };
            let (single_tracking, single_mock, single_existing) = setup();
            let (bulk_tracking, bulk_mock, bulk_existing) = setup();
            let before = region_snapshot(&single_tracking, checked_pages.clone());
            assert_eq!(
                region_snapshot(&bulk_tracking, checked_pages.clone()),
                before
            );

            let single: Vec<RegionHandle> = BULK_PAGES
                .map(|page| single_tracking.begin_tracking(page * 0x1000, 0x1000, 7, flags))
                .collect();
            let bulk = bulk_tracking.begin_granular_tracking(
                BULK_PAGES.start * 0x1000,
                (BULK_PAGES.end - BULK_PAGES.start) * 0x1000,
                None,
                0x1000,
                7,
                flags,
            );
            assert_eq!(bulk.handles().len(), single.len());
            let registered = region_snapshot(&single_tracking, checked_pages.clone());
            assert_eq!(
                region_snapshot(&bulk_tracking, checked_pages.clone()),
                registered
            );
            assert_ne!(registered, before);
            for (a, b) in single.iter().zip(bulk.handles()) {
                assert_eq!((a.address(), a.size()), (b.address(), b.size()));
                assert!(a.dirty() && b.dirty());
            }

            // Protecting the pages and then writing to some of them has to have the
            // same effect on the new handles as well as the existing ones.
            for (a, b) in single.iter().zip(bulk.handles()) {
                a.reprotect(false);
                b.reprotect(false);
            }
            for handle in single_existing.iter().chain(&bulk_existing) {
                handle.reprotect(false);
            }
            for (page, guest) in [0xFE, 0x100, 0x108, 0x12F, 0x1FF, 0x200, 0x397, 0x39A]
                .into_iter()
                .flat_map(|page| [(page, false), (page + 3, true)])
            {
                assert_eq!(
                    single_tracking.virtual_memory_event(
                        page * 0x1000,
                        4,
                        true,
                        false,
                        None,
                        guest
                    ),
                    bulk_tracking.virtual_memory_event(page * 0x1000, 4, true, false, None, guest),
                );
                for (a, b) in single.iter().zip(bulk.handles()) {
                    assert_eq!(a.dirty(), b.dirty(), "page {:#x}", a.address() / 0x1000);
                }
                for (a, b) in single_existing.iter().zip(&bulk_existing) {
                    assert_eq!(a.dirty(), b.dirty(), "existing handle {}", a.id());
                }
            }
            assert!(single.iter().any(RegionHandle::dirty));
            assert!(!single.iter().all(RegionHandle::dirty));
            for page in checked_pages.clone() {
                let address = page * 0x1000;
                assert_eq!(
                    (
                        single_mock.last_protection_at(address),
                        single_mock.last_guest_protection_at(address),
                    ),
                    (
                        bulk_mock.last_protection_at(address),
                        bulk_mock.last_guest_protection_at(address),
                    ),
                    "protection of page {page:#x}"
                );
            }

            drop(single);
            drop(bulk);
            assert_eq!(
                region_snapshot(&bulk_tracking, checked_pages.clone()),
                region_snapshot(&single_tracking, checked_pages.clone())
            );
            drop(single_existing);
            drop(bulk_existing);
            assert_eq!(
                region_snapshot(&bulk_tracking, checked_pages.clone()),
                [vec![], vec![]]
            );
            assert!(
                !bulk_tracking
                    .inner()
                    .tracked_coarse_bitmap
                    .has_any(0, 0x40_0000)
            );
        }
    }

    #[test]
    fn bulk_registration_covers_ranges_that_share_pages() {
        // Handles that are not a multiple of the page size start and end on the same
        // pages as their neighbors.
        for granularity in [0x800_u64, 0x1800] {
            let (single_tracking, _) = make_tracking();
            let (bulk_tracking, _) = make_tracking();
            let size = 0x12_0000_u64;
            let _single: Vec<RegionHandle> = (0..size / granularity)
                .map(|i| {
                    single_tracking.begin_tracking(
                        0x4000 + i * granularity,
                        granularity,
                        0,
                        RegionFlags::NONE,
                    )
                })
                .collect();
            let _bulk = bulk_tracking.begin_granular_tracking(
                0x4000,
                size,
                None,
                granularity,
                0,
                RegionFlags::NONE,
            );
            assert_eq!(
                region_snapshot(&bulk_tracking, 0..0x140),
                region_snapshot(&single_tracking, 0..0x140)
            );
        }
    }

    #[test]
    fn bulk_registration_inherits_around_existing_handles() {
        let (tracking, _) = make_tracking();
        let fired = Arc::new(AtomicU32::new(0));

        // A matching page, and a larger clean handle with an action, both of them
        // with more than a chunk of new pages around.
        let page = tracking.begin_tracking(0x12C * 0x1000, 0x1000, 1, RegionFlags::NONE);
        page.reprotect(false);
        let large = tracking.begin_tracking(0x280 * 0x1000, 0x180 * 0x1000, 2, RegionFlags::NONE);
        large.reprotect(false);
        let counter = Arc::clone(&fired);
        large.register_action(Box::new(move |_, _| {
            counter.fetch_add(1, Ordering::Relaxed);
        }));

        let multi = tracking.begin_granular_tracking(
            0,
            0x600 * 0x1000,
            Some(vec![page, large]),
            0x1000,
            0,
            RegionFlags::NONE,
        );
        assert_eq!(multi.handles().len(), 0x600);
        for (i, handle) in multi.handles().iter().enumerate() {
            assert_eq!(handle.address(), i as u64 * 0x1000);
            assert_eq!(handle.size(), 0x1000);
            let inherited_clean = i == 0x12C || (0x280..0x400).contains(&i);
            assert_eq!(handle.dirty(), !inherited_clean, "page {i:#x}");
        }
        let [host, guest] = region_snapshot(&tracking, 0..0x610);
        for regions in [host, guest] {
            assert_eq!(regions.len(), 0x600);
            assert!(regions.iter().all(|(_, size, _, ids)| {
                // The larger handle is gone from all of its pages.
                *size == 0x1000 && ids.len() == 1 && ids[0] != 2
            }));
        }

        assert!(write_event(&tracking, 0x27F * 0x1000, 4));
        assert_eq!(fired.load(Ordering::Relaxed), 0);
        assert!(write_event(&tracking, 0x3FF * 0x1000, 4));
        assert_eq!(fired.load(Ordering::Relaxed), 1);
        assert!(multi.handles()[0x3FF].dirty());

        drop(multi);
        assert_eq!(region_snapshot(&tracking, 0..0x610), [vec![], vec![]]);
    }

    /// Mock where the mapping of one page changes right after it was queried a
    /// number of times, like by another thread in the middle of a registration.
    struct RemappingMemory {
        page: u64,
        mapped: AtomicBool,
        queries_left: AtomicU32,
    }

    impl TrackableMemory for RemappingMemory {
        fn is_range_mapped(&self, va: u64, size: u64) -> bool {
            if !(va..va + size).contains(&(self.page * 0x1000)) {
                return true;
            }
            let mapped = self.mapped.load(Ordering::Relaxed);
            if self.queries_left.fetch_sub(1, Ordering::Relaxed) == 1 {
                self.mapped.store(!mapped, Ordering::Relaxed);
            }
            mapped
        }
        fn tracking_reprotect(&self, _: u64, _: u64, _: MemoryPermission, _: bool) {}
    }

    #[test]
    fn bulk_registration_notices_mapping_changes_in_the_meantime() {
        // Queries before publishing: one for the whole chunk, and one more for each
        // page if that is not entirely mapped.
        for (mapped_before, queries) in [(true, 1), (false, 2)] {
            let page = 300;
            let tracking = MemoryTracking::new(
                Box::new(RemappingMemory {
                    page,
                    mapped: AtomicBool::new(mapped_before),
                    queries_left: AtomicU32::new(queries),
                }),
                4096,
                false,
            );
            let multi = tracking.begin_granular_tracking(
                0,
                600 * 0x1000,
                None,
                0x1000,
                0,
                RegionFlags::NONE,
            );
            for (i, handle) in multi.handles().iter().enumerate() {
                let unmapped = mapped_before && i as u64 == page;
                assert_eq!(handle.unmapped(), unmapped, "page {i}");
                assert!(handle.dirty(), "page {i}");
            }
        }
    }

    #[test]
    fn bulk_registration_keeps_unmapped_pages_clean() {
        let (tracking, mock) = make_tracking();
        mock.mapped.store(false, Ordering::Relaxed);
        let multi =
            tracking.begin_granular_tracking(0, 600 * 0x1000, None, 0x1000, 0, RegionFlags::NONE);
        assert!(multi.handles().iter().all(|h| h.unmapped() && !h.dirty()));

        mock.mapped.store(true, Ordering::Relaxed);
        tracking.map(0, 600 * 0x1000);
        assert!(multi.handles().iter().all(|h| !h.unmapped() && !h.dirty()));
        for page in [0, 255, 256, 599] {
            assert!(write_event(&tracking, page * 0x1000, 4));
            assert!(multi.handles()[usize::try_from(page).unwrap()].dirty());
        }
    }

    #[test]
    fn write_faults_during_bulk_registration_are_not_lost() {
        const PAGES: u64 = 0x800;

        let (tracking, _) = make_tracking();
        let existing: Vec<RegionHandle> = (0..PAGES / 8)
            .map(|i| tracking.begin_tracking(i * 0x8000, 0x3000, 1, RegionFlags::NONE))
            .collect();
        for _ in 0..8 {
            for handle in &existing {
                handle.reprotect(false);
            }
            let start = std::sync::Barrier::new(3);
            let multi = std::thread::scope(|scope| {
                for guest in [false, true] {
                    let (tracking, start) = (&tracking, &start);
                    scope.spawn(move || {
                        start.wait();
                        for i in 0..PAGES / 8 {
                            // Hits an existing handle, which has to be consumed
                            // no matter how far the registration is.
                            let address = i * 0x8000 + u64::from(guest) * 0x1000;
                            assert!(
                                tracking.virtual_memory_event(address, 4, true, false, None, guest)
                            );
                        }
                    });
                }
                start.wait();
                tracking.begin_granular_tracking(
                    0,
                    PAGES * 0x1000,
                    None,
                    0x1000,
                    0,
                    RegionFlags::NONE,
                )
            });
            assert!(existing.iter().all(RegionHandle::dirty));
            assert!(multi.handles().iter().all(|h| h.dirty()));

            let [host, guest] = region_snapshot(&tracking, 0..PAGES + 8);
            for regions in [host, guest] {
                assert_eq!(regions.len() as u64, PAGES);
                for (page, (address, size, _, ids)) in regions.into_iter().enumerate() {
                    assert_eq!((address, size), (page as u64 * 0x1000, 0x1000));
                    let expected: &[i32] = if page % 8 < 3 { &[1, 0] } else { &[0] };
                    assert_eq!(ids, expected, "page {page:#x}");
                }
            }
        }
    }

    /// Mock that takes a while to check whether a range is mapped.
    struct SlowMemory {
        queries: Arc<AtomicU32>,
    }

    impl TrackableMemory for SlowMemory {
        fn is_range_mapped(&self, _: u64, _: u64) -> bool {
            self.queries.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            true
        }
        fn tracking_reprotect(&self, _: u64, _: u64, _: MemoryPermission, _: bool) {}
    }

    #[test]
    fn bulk_registration_lets_waiting_threads_in_between_chunks() {
        const CHUNKS: u32 = 64;

        let queries = Arc::new(AtomicU32::new(0));
        let tracking = MemoryTracking::new(
            Box::new(SlowMemory {
                queries: Arc::clone(&queries),
            }),
            4096,
            false,
        );
        let multi = std::thread::scope(|scope| {
            scope.spawn(|| {
                while queries.load(Ordering::SeqCst) == 0 {
                    std::thread::yield_now();
                }
                let _lock = tracking.inner().tracking_lock.lock();
                assert!(
                    queries.load(Ordering::SeqCst) < CHUNKS * 2,
                    "had to wait for the whole registration"
                );
            });
            tracking.begin_granular_tracking(
                0,
                u64::from(CHUNKS) * BULK_TRACKING_CHUNK as u64 * 0x1000,
                None,
                0x1000,
                0,
                RegionFlags::NONE,
            )
        });
        // One query for each chunk before and after publishing it.
        assert_eq!(queries.load(Ordering::SeqCst), CHUNKS * 2);
        assert_eq!(multi.handles().len(), CHUNKS as usize * BULK_TRACKING_CHUNK);
    }
}
