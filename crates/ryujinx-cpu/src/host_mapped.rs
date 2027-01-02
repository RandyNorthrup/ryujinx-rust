// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host-mapped guest address space with a shared backing store (M6.3 + M6.5).
//!
//! This is the real `MemoryManagerHostMapped`-style backend: guest physical
//! memory lives in a single shared **backing object** (an anonymous `memfd`),
//! and a contiguous host-virtual **reservation** covers the guest virtual
//! address range with `PROT_NONE` reserved holes. Mapping a range
//! (`KPageTable::map_pages` -> [`HostPageTableBackend`]) maps the backing object
//! at the page's physical offset into the reservation at the page's virtual
//! address, with `MAP_SHARED | MAP_FIXED`; unmapping restores the `PROT_NONE`
//! reserved hole. Because the backing object is shared, the **same physical page
//! can be mapped at two virtual addresses** -- which is exactly what the
//! memory-aliasing syscalls (`svcMapMemory`/`svcUnmapMemory`) need.
//!
//! The JIT reads/writes guest memory as `memory_base + va` (see
//! [`native_memory_base`](HostMappedAddressSpace::native_memory_base)); a mapped
//! page is plain shared memory reached with no per-access checks, and the
//! kernel demand-pages it (the `memfd` page is faulted in lazily by the OS).
//! Accesses to unmapped (reserved-hole) addresses fault as genuine guest access
//! violations.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use armeilleure::memory::{MemoryManager, MemoryManagerType};
use armeilleure::state::V128;
use ryujinx_kernel::memory::{
    AddressSpaceConfig, AddressSpaceLayout, AddressSpaceType, KMemoryPermission, KPageList,
    KPageTable, MemoryState, PAGE_SIZE, PageTableBackend, create_user_address_space,
};

const PAGE: usize = PAGE_SIZE as usize;

/// Two-level lock-free `va_page -> backing_pa` page table (1024 pages = 4 MiB
/// per L2 leaf) so host GPU reads/writes through `backing_base` and `is_mapped`
/// queries pay O(1) array loads with zero mutex locks and zero heap allocations.
const BACKING_L2_BITS: usize = 10;
const BACKING_L2_LEN: usize = 1 << BACKING_L2_BITS;
const BACKING_L2_MASK: usize = BACKING_L2_LEN - 1;
const UNMAPPED_PA: u64 = u64::MAX;

struct AtomicBackingTable {
    l1: Box<[AtomicPtr<[AtomicU64; BACKING_L2_LEN]>]>,
}

impl AtomicBackingTable {
    fn new(reservation_bytes: usize) -> Self {
        let total_pages = reservation_bytes.div_ceil(PAGE);
        let l1_len = total_pages.div_ceil(BACKING_L2_LEN).max(1);
        let l1 = (0..l1_len)
            .map(|_| AtomicPtr::new(std::ptr::null_mut()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { l1 }
    }

    #[inline]
    fn get_page(&self, va_page_idx: usize) -> u64 {
        let l1_idx = va_page_idx >> BACKING_L2_BITS;
        let Some(slot) = self.l1.get(l1_idx) else {
            return UNMAPPED_PA;
        };
        let l2 = slot.load(Ordering::Acquire);
        if l2.is_null() {
            return UNMAPPED_PA;
        }
        // SAFETY: L2 leaves live until `Drop` of `AtomicBackingTable`.
        unsafe { (*l2)[va_page_idx & BACKING_L2_MASK].load(Ordering::Acquire) }
    }

    /// Records `pages` contiguous mappings
    /// `start_va_page + i -> start_pa + i * PAGE_SIZE`, hoisting the L1 leaf
    /// lookup/allocation once per `BACKING_L2_LEN` (4 MiB) leaf instead of per
    /// 4 KiB page. Caller MUST hold `HostReservation::map_write_lock`.
    fn set_contiguous_run_locked(&self, start_va_page: usize, start_pa: u64, pages: usize) {
        let mut cur_page = start_va_page;
        let mut cur_pa = start_pa;
        let mut rem = pages;
        while rem > 0 {
            let l1_idx = cur_page >> BACKING_L2_BITS;
            let Some(slot) = self.l1.get(l1_idx) else {
                return;
            };
            let mut l2 = slot.load(Ordering::Relaxed);
            if l2.is_null() {
                let leaf = Box::new([const { AtomicU64::new(UNMAPPED_PA) }; BACKING_L2_LEN]);
                l2 = Box::into_raw(leaf);
                slot.store(l2, Ordering::Release);
            }
            let l2_off = cur_page & BACKING_L2_MASK;
            let run = (BACKING_L2_LEN - l2_off).min(rem);
            // SAFETY: `l2` is a live boxed L2 leaf, writers are serialized under
            // `map_write_lock`, and `l2_off + run <= BACKING_L2_LEN`.
            let slice = unsafe { &(&*l2)[l2_off..l2_off + run] };
            for entry in slice {
                entry.store(cur_pa, Ordering::Release);
                cur_pa += PAGE_SIZE;
            }
            cur_page += run;
            rem -= run;
        }
    }

    /// Returns `true` if every page in `[start_page, start_page + count)` is
    /// currently mapped (leaf-hoisted over `BACKING_L2_LEN` = 1024-page leaves).
    fn are_all_pages_mapped(&self, start_page: usize, count: usize) -> bool {
        let mut cur = start_page;
        let Some(end) = start_page.checked_add(count) else {
            return false;
        };
        while cur < end {
            let l1_idx = cur >> BACKING_L2_BITS;
            let l2_start = cur & BACKING_L2_MASK;
            let chunk = (BACKING_L2_LEN - l2_start).min(end - cur);
            let Some(slot) = self.l1.get(l1_idx) else {
                return false;
            };
            let l2 = slot.load(Ordering::Acquire);
            if l2.is_null() {
                return false;
            }
            // SAFETY: `l2` is a live boxed L2 leaf until `Drop`.
            let slice = unsafe { &(&*l2)[l2_start..l2_start + chunk] };
            if slice
                .iter()
                .any(|entry| entry.load(Ordering::Acquire) == UNMAPPED_PA)
            {
                return false;
            }
            cur += chunk;
        }
        true
    }

    /// The entries of pages `start..end`, which must share a leaf, or `None` if
    /// none of them was ever mapped. Only the holder of
    /// `HostReservation::map_write_lock` may store to them.
    fn leaf_entries(&self, start: usize, end: usize) -> Option<&[AtomicU64]> {
        let l2 = self
            .l1
            .get(start >> BACKING_L2_BITS)?
            .load(Ordering::Acquire);
        if l2.is_null() {
            return None;
        }
        let first = start & BACKING_L2_MASK;
        // SAFETY: `l2` is a live boxed L2 leaf until `Drop`.
        Some(unsafe { &(&*l2)[first..first + (end - start)] })
    }

    /// Returns `true` if any page in `[start_page, start_page + count)` is
    /// currently mapped.
    #[cfg(unix)]
    fn has_any_mapped_in_pages(&self, start_page: usize, count: usize) -> bool {
        let mut cur = start_page;
        let end = start_page.saturating_add(count);
        while cur < end {
            let l1_idx = cur >> BACKING_L2_BITS;
            let l2_start = cur & BACKING_L2_MASK;
            let chunk = (BACKING_L2_LEN - l2_start).min(end - cur);
            let Some(slot) = self.l1.get(l1_idx) else {
                return false;
            };
            let l2 = slot.load(Ordering::Acquire);
            if !l2.is_null() {
                // SAFETY: `l2` is a live boxed L2 leaf until `Drop`.
                let slice = unsafe { &(&*l2)[l2_start..l2_start + chunk] };
                if slice
                    .iter()
                    .any(|entry| entry.load(Ordering::Acquire) != UNMAPPED_PA)
                {
                    return true;
                }
            }
            cur += chunk;
        }
        false
    }
}

impl Drop for AtomicBackingTable {
    fn drop(&mut self) {
        for slot in &mut self.l1 {
            let l2 = *slot.get_mut();
            if !l2.is_null() {
                // SAFETY: allocated with `Box::into_raw` in
                // `set_contiguous_run_locked`.
                unsafe {
                    drop(Box::from_raw(l2));
                }
            }
        }
    }
}

/// Host page protection: an `mprotect` mask on Unix, a `PAGE_*` constant on
/// Windows.
#[cfg(unix)]
type HostProt = libc::c_int;
#[cfg(windows)]
type HostProt = u32;

/// Host protection constant for fully readable and writable (untracked) pages.
#[cfg(unix)]
const HOST_PROT_RW: HostProt = libc::PROT_READ | libc::PROT_WRITE;
#[cfg(windows)]
const HOST_PROT_RW: HostProt = windows_sys::Win32::System::Memory::PAGE_READWRITE;

/// The host protection of pages without any access.
#[cfg(unix)]
const HOST_PROT_RO: HostProt = libc::PROT_READ;
#[cfg(windows)]
const HOST_PROT_RO: HostProt = windows_sys::Win32::System::Memory::PAGE_READONLY;

#[cfg(unix)]
const HOST_PROT_NONE: HostProt = libc::PROT_NONE;
#[cfg(windows)]
const HOST_PROT_NONE: HostProt = windows_sys::Win32::System::Memory::PAGE_NOACCESS;

#[cfg(test)]
thread_local! {
    /// When non-zero, counts down OS unmap steps on this thread and simulates
    /// an OS refusal when it reaches 1 (leaving 0 afterward).
    static FAIL_UNMAP_STEP: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn take_injected_unmap_failure() -> bool {
    FAIL_UNMAP_STEP.with(|cell| {
        let n = cell.get();
        if n == 0 {
            false
        } else {
            cell.set(n - 1);
            n == 1
        }
    })
}

/// Two-bit protection tags stored per page in [`AtomicProtTable`].
const PROT_TAG_RW: u64 = 0b00;
const PROT_TAG_RO: u64 = 0b01;
const PROT_TAG_NOACCESS: u64 = 0b10;
/// The page is unmapped, its protection is being changed right now, or the last
/// change failed. Never satisfies a query, so callers fall back to the locks.
const PROT_TAG_MIXED: u64 = 0b11;

/// Bytes of guest VA described by one `AtomicU64` of an [`AtomicProtTable`]
/// (32 pages of two bits each).
const PROT_WORD_SPAN: u64 = 32 * PAGE_SIZE;
/// Words per lazily allocated [`AtomicProtTable`] leaf (128 MiB of guest VA).
const PROT_LEAF_LEN: usize = 1024;
/// Maximum run of already-matching intermediate pages (`1 MiB` = 256 pages)
/// bridged into a single OS `mprotect`/`VirtualProtect` syscall by
/// [`HostReservation::reprotect_span`], matching `ReprotectBatch`'s
/// `MAX_BRIDGED_GAP` so coalesced GPU reprotects are never split back into
/// per-page TLB shootdowns.
const MAX_REPROTECT_BRIDGED_GAP_PAGES: usize = 256;
/// Process-wide diagnostic count of OS page-protection syscalls (`mprotect` /
/// `VirtualProtect`) issued by [`HostReservation::reprotect_span`].
static REPROTECT_SYSCALLS: AtomicU64 = AtomicU64::new(0);

/// Two-level lock-free shadow of the host protection of every guest page, so a
/// protection change that would change nothing costs a few atomic loads instead
/// of the reservation lock and an `mprotect`/`VirtualProtect` call.
///
/// Queries need no lock. The writer of a word must be its only writer: it holds
/// the mapping lock of the `HostReservation` (`unix_mappings`/`win_segments`)
/// exclusively, or shared together with the `prot_stripes` entry covering the
/// word.
struct AtomicProtTable {
    l1: Box<[AtomicPtr<[AtomicU64; PROT_LEAF_LEN]>]>,
}

impl AtomicProtTable {
    fn new(reservation_bytes: usize) -> Self {
        let leaf_bytes = PROT_WORD_SPAN as usize * PROT_LEAF_LEN;
        let l1_len = reservation_bytes.div_ceil(leaf_bytes).max(1);
        let l1 = (0..l1_len)
            .map(|_| AtomicPtr::new(std::ptr::null_mut()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { l1 }
    }

    #[cfg(unix)]
    const fn tag_of(prot: HostProt) -> u64 {
        // Named, because `PROT_READ | PROT_WRITE` as a pattern means "either".
        const READ_WRITE: HostProt = libc::PROT_READ | libc::PROT_WRITE;
        match prot {
            READ_WRITE => PROT_TAG_RW,
            libc::PROT_READ => PROT_TAG_RO,
            libc::PROT_NONE => PROT_TAG_NOACCESS,
            _ => PROT_TAG_MIXED,
        }
    }

    #[cfg(windows)]
    const fn tag_of(prot: HostProt) -> u64 {
        use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};
        match prot {
            PAGE_READWRITE => PROT_TAG_RW,
            PAGE_READONLY => PROT_TAG_RO,
            PAGE_NOACCESS => PROT_TAG_NOACCESS,
            _ => PROT_TAG_MIXED,
        }
    }

    /// `tag` repeated for all 32 pages of a word.
    const fn splat(tag: u64) -> u64 {
        tag * 0x5555_5555_5555_5555
    }

    /// Index of every word covering the page-aligned, non-empty span
    /// `[start, end)`, with a mask of the bits belonging to the span.
    fn words(start: u64, end: u64) -> impl Iterator<Item = (usize, u64)> {
        (start / PROT_WORD_SPAN..end.div_ceil(PROT_WORD_SPAN)).map(move |index| {
            let word_start = index * PROT_WORD_SPAN;
            let lo = start.saturating_sub(word_start) / PAGE_SIZE;
            let hi = (end - word_start).min(PROT_WORD_SPAN) / PAGE_SIZE;
            let mask = (u64::MAX >> (64 - 2 * (hi - lo))) << (2 * lo);
            (index as usize, mask)
        })
    }

    #[inline]
    fn word(&self, index: usize) -> u64 {
        let Some(slot) = self.l1.get(index / PROT_LEAF_LEN) else {
            return Self::splat(PROT_TAG_MIXED);
        };
        let leaf = slot.load(Ordering::Acquire);
        if leaf.is_null() {
            return Self::splat(PROT_TAG_MIXED);
        }
        // SAFETY: leaves live until `Drop` of `AtomicProtTable`.
        unsafe { (*leaf)[index % PROT_LEAF_LEN].load(Ordering::Acquire) }
    }

    /// Whether every page of the non-empty span `[start, end)` is mapped and
    /// carries `prot`, so that applying it again would change nothing.
    #[inline]
    fn is_range_prot(&self, start: u64, end: u64, prot: HostProt) -> bool {
        let tag = Self::tag_of(prot);
        start < end
            && tag != PROT_TAG_MIXED
            && Self::words(start, end)
                .all(|(index, mask)| (self.word(index) ^ Self::splat(tag)) & mask == 0)
    }

    /// Records `prot` for `[start, end)`.
    fn set_range_locked(&self, start: u64, end: u64, prot: HostProt) {
        self.set_tag_locked(start, end, Self::tag_of(prot));
    }

    /// Makes `[start, end)` fail every query until its protection is recorded
    /// again.
    fn invalidate_range_locked(&self, start: u64, end: u64) {
        self.set_tag_locked(start, end, PROT_TAG_MIXED);
    }

    fn set_tag_locked(&self, start: u64, end: u64, tag: u64) {
        if start >= end {
            return;
        }
        for (index, mask) in Self::words(start, end) {
            let Some(slot) = self.l1.get(index / PROT_LEAF_LEN) else {
                return;
            };
            let mut leaf = slot.load(Ordering::Acquire);
            if leaf.is_null() {
                if tag == PROT_TAG_MIXED {
                    // A missing leaf already reads as mixed.
                    continue;
                }
                leaf = Self::install_leaf(slot);
            }
            // SAFETY: leaves live until `Drop` of `AtomicProtTable`.
            let word = unsafe { &(*leaf)[index % PROT_LEAF_LEN] };
            let bits = (word.load(Ordering::Relaxed) & !mask) | (Self::splat(tag) & mask);
            word.store(bits, Ordering::Release);
        }
    }

    /// Installs an all-mixed leaf in `slot`, or returns the one another thread
    /// installed first: a leaf spans several stripes, so its creation can race.
    #[cold]
    fn install_leaf(
        slot: &AtomicPtr<[AtomicU64; PROT_LEAF_LEN]>,
    ) -> *mut [AtomicU64; PROT_LEAF_LEN] {
        let fresh = Box::into_raw(Box::new(
            [const { AtomicU64::new(Self::splat(PROT_TAG_MIXED)) }; PROT_LEAF_LEN],
        ));
        match slot.compare_exchange(
            std::ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => fresh,
            Err(installed) => {
                // SAFETY: `fresh` came from `Box::into_raw` and was never shared.
                unsafe { drop(Box::from_raw(fresh)) };
                installed
            }
        }
    }

    /// Calls `f(run_start, run_end)` for every maximal run of pages in
    /// `[start, end)` that is not known to carry `prot`. That includes all mixed
    /// pages, and every page if the table cannot represent `prot`.
    ///
    /// `f` may update the run it is given: pages are not looked at again once
    /// they have been reported.
    ///
    /// Production callers use [`Self::for_each_differing_run_bridged`], so only
    /// tests need this unbridged variant.
    #[cfg(test)]
    fn for_each_differing_run(
        &self,
        start: u64,
        end: u64,
        prot: HostProt,
        mut f: impl FnMut(u64, u64),
    ) {
        let tag = Self::tag_of(prot);
        let mut run_start = None;
        let mut va = start;
        while va < end {
            let index = va / PROT_WORD_SPAN;
            let word = self.word(index as usize);
            let word_end = ((index + 1) * PROT_WORD_SPAN).min(end);
            while va < word_end {
                let page_tag = (word >> (2 * (va % PROT_WORD_SPAN / PAGE_SIZE))) & 0b11;
                if page_tag != tag || tag == PROT_TAG_MIXED {
                    run_start.get_or_insert(va);
                } else if let Some(run_start) = run_start.take() {
                    f(run_start, va);
                }
                va += PAGE_SIZE;
            }
        }
        if let Some(run_start) = run_start {
            f(run_start, end);
        }
    }

    /// Calls `f(run_start, run_end)` for runs of pages in `[start, end)` that
    /// are not known to carry `prot`, merging consecutive differing runs whose
    /// intervening already-matching gap is at most `max_gap_pages` pages.
    ///
    /// Leading and trailing already-matching pages are always trimmed. Setting
    /// `max_gap_pages == 0` reproduces unbridged per-gap splitting.
    ///
    /// `f` may update the run it is given: pages are not looked at again once
    /// they have been reported.
    fn for_each_differing_run_bridged(
        &self,
        start: u64,
        end: u64,
        prot: HostProt,
        max_gap_pages: usize,
        mut f: impl FnMut(u64, u64),
    ) {
        let tag = Self::tag_of(prot);
        let max_gap_bytes = (max_gap_pages as u64).saturating_mul(PAGE_SIZE);
        let splat_tag = Self::splat(tag);
        let mut run_start: Option<u64> = None;
        let mut last_diff_end: u64 = 0;
        let mut va = start;
        while va < end {
            let index = va / PROT_WORD_SPAN;
            let word = self.word(index as usize);
            let word_end = ((index + 1) * PROT_WORD_SPAN).min(end);
            if tag != PROT_TAG_MIXED && word == splat_tag {
                if let Some(rs) = run_start {
                    if word_end - last_diff_end > max_gap_bytes {
                        f(rs, last_diff_end);
                        run_start = None;
                    }
                }
                va = word_end;
                continue;
            }
            while va < word_end {
                let page_tag = (word >> (2 * (va % PROT_WORD_SPAN / PAGE_SIZE))) & 0b11;
                if page_tag != tag || tag == PROT_TAG_MIXED {
                    run_start.get_or_insert(va);
                    last_diff_end = va + PAGE_SIZE;
                } else if let Some(rs) = run_start {
                    if va + PAGE_SIZE - last_diff_end > max_gap_bytes {
                        f(rs, last_diff_end);
                        run_start = None;
                    }
                }
                va += PAGE_SIZE;
            }
        }
        if let Some(rs) = run_start {
            f(rs, last_diff_end);
        }
    }

    /// Calls `f(run_start, run_end, prot)` for every maximal run of pages in
    /// `[start, end)` sharing a known protection. Mixed pages are skipped.
    fn for_each_known_run(&self, start: u64, end: u64, mut f: impl FnMut(u64, u64, HostProt)) {
        let mut emit = |run_start: u64, run_end: u64, tag: u64| match tag {
            PROT_TAG_RW => f(run_start, run_end, HOST_PROT_RW),
            PROT_TAG_RO => f(run_start, run_end, HOST_PROT_RO),
            PROT_TAG_NOACCESS => f(run_start, run_end, HOST_PROT_NONE),
            _ => {}
        };
        let mut run_start = start;
        let mut run_tag = PROT_TAG_MIXED;
        let mut va = start;
        while va < end {
            let index = va / PROT_WORD_SPAN;
            let word = self.word(index as usize);
            let word_end = ((index + 1) * PROT_WORD_SPAN).min(end);
            if word == Self::splat(run_tag) {
                va = word_end;
                continue;
            }
            while va < word_end {
                let tag = (word >> (2 * (va % PROT_WORD_SPAN / PAGE_SIZE))) & 0b11;
                if tag != run_tag {
                    emit(run_start, va, run_tag);
                    run_start = va;
                    run_tag = tag;
                }
                va += PAGE_SIZE;
            }
        }
        emit(run_start, end, run_tag);
    }
}

impl Drop for AtomicProtTable {
    fn drop(&mut self) {
        for slot in &mut self.l1 {
            let leaf = *slot.get_mut();
            if !leaf.is_null() {
                // SAFETY: allocated with `Box::into_raw` in `install_leaf`.
                unsafe {
                    drop(Box::from_raw(leaf));
                }
            }
        }
    }
}

/// Number of `HostReservation::prot_stripes`, each covering one `1 MiB` slot of
/// guest VA in every 64.
const PROT_STRIPE_COUNT: usize = 64;
/// Size of a stripe slot (`1 MiB`, the size of a full Windows chunk view).
const PROT_STRIPE_SHIFT: u32 = 20;

// Two threads holding different stripes must never write the same table word.
const _: () = assert!((1u64 << PROT_STRIPE_SHIFT) % PROT_WORD_SPAN == 0);

/// Bit set of the stripes covering the non-empty span `[start, end)`.
const fn prot_stripe_mask(start: u64, end: u64) -> u64 {
    let first = start >> PROT_STRIPE_SHIFT;
    let count = ((end - 1) >> PROT_STRIPE_SHIFT) - first + 1;
    if count >= PROT_STRIPE_COUNT as u64 {
        return u64::MAX;
    }
    (u64::MAX >> (64 - count)).rotate_left((first % PROT_STRIPE_COUNT as u64) as u32)
}

/// Translates a kernel permission to an `mmap`/`mprotect` protection mask. Guest
/// execute permission is not propagated to the host: the JIT translates guest
/// code rather than executing these pages directly.
#[cfg(unix)]
const fn prot_of(permission: KMemoryPermission) -> libc::c_int {
    let mut prot = 0;
    if permission.contains(KMemoryPermission::READ) {
        prot |= libc::PROT_READ;
    }
    if permission.contains(KMemoryPermission::WRITE) {
        prot |= libc::PROT_WRITE;
    }
    if prot == 0 { libc::PROT_NONE } else { prot }
}

/// Translates a kernel permission to a Win32 `PAGE_*` protection constant.
/// Guest execute permission is not propagated to the host: the JIT translates
/// guest code rather than executing these pages directly.
#[cfg(windows)]
const fn win_prot_of(permission: KMemoryPermission) -> u32 {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};
    if permission.contains(KMemoryPermission::WRITE) {
        PAGE_READWRITE
    } else if permission.contains(KMemoryPermission::READ) {
        PAGE_READONLY
    } else {
        PAGE_NOACCESS
    }
}

/// Translates a [`ryujinx_memory::MemoryPermission`] to a Win32 `PAGE_*`
/// protection constant (never grants execute).
#[cfg(windows)]
const fn win_prot_of_mem_perm(permission: ryujinx_memory::MemoryPermission) -> u32 {
    use ryujinx_memory::MemoryPermission;
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};
    if permission.contains(MemoryPermission::WRITE) {
        PAGE_READWRITE
    } else if permission.contains(MemoryPermission::READ) {
        PAGE_READONLY
    } else {
        PAGE_NOACCESS
    }
}

/// Win32 `MEM_COALESCE_PLACEHOLDERS` flag for `VirtualFree`.
#[cfg(windows)]
const WIN_MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;

/// Windows `MapViewOfFile3` / `VirtualFree(MEM_PRESERVE_PLACEHOLDER)`
/// allocation granularity (`64 KiB` = 16 pages).
#[cfg(windows)]
const WIN_ALLOC_GRANULARITY: u64 = 0x1_0000;

/// Maximum / preferred granularity of coarsened `1 MiB` (`256`-page) pre-mapped
/// chunk views (`WinChunk` on Windows, `UnixChunk` on Linux).
const CHUNK_SHIFT: u32 = 20;
const CHUNK_SIZE: u64 = 1u64 << CHUNK_SHIFT;

/// Windows `MapViewOfFile3` chunk granularity alias (`1 MiB`).
#[cfg(windows)]
const WIN_CHUNK_SIZE: u64 = CHUNK_SIZE;
/// Sparse `SEC_RESERVE` section tail reserved for chunk views (`8 GiB`
/// virtual span, zero host RAM until individual chunks are committed).
#[cfg(windows)]
const WIN_CHUNK_POOL_SIZE: usize = 0x2_0000_0000;
/// Sparse `memfd` tail reserved for Linux `1 MiB` `mprotect` chunk views
/// (`8 GiB` virtual span, zero host RAM until pages are touched). Disabled on
/// macOS POSIX `shm_open` (`0`), which falls back cleanly to direct `mmap`.
#[cfg(target_os = "linux")]
const UNIX_CHUNK_POOL_SIZE: usize = 0x2_0000_0000;
#[cfg(all(unix, not(target_os = "linux")))]
const UNIX_CHUNK_POOL_SIZE: usize = 0;

/// One contiguous sub-region of a Windows placeholder reservation.
///
/// The map of `start -> WinSegment` partitions `[0, reservation.size)`:
/// - `backing_pa: None` represents a `MEM_RESERVE_PLACEHOLDER` range (adjacent
///   unmapped placeholders are always coalesced both in the map and in the OS).
/// - `backing_pa: Some(pa)` represents a live `MapViewOfFile3` view at section
///   offset `pa` (either a standalone mapping or a `64 KiB..=1 MiB` [`PageChunk`]
///   view when `is_chunk` is `true`).
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
struct WinSegment {
    end: u64,
    backing_pa: Option<u64>,
    is_chunk: bool,
}

#[cfg(windows)]
impl WinSegment {
    /// An unmapped placeholder ending at `end`.
    const fn hole(end: u64) -> Self {
        Self {
            end,
            backing_pa: None,
            is_chunk: false,
        }
    }
}

/// A set of page indices below `WORDS * 64`.
#[derive(Clone, Copy, Debug)]
struct PageBits<const WORDS: usize>([u64; WORDS]);

impl<const WORDS: usize> Default for PageBits<WORDS> {
    fn default() -> Self {
        Self([0; WORDS])
    }
}

impl<const WORDS: usize> PageBits<WORDS> {
    /// Index and bit mask of every word covering a part of `lo..hi`.
    fn masks(lo: usize, hi: usize) -> impl Iterator<Item = (usize, u64)> {
        (lo / 64..hi.div_ceil(64)).filter_map(move |word| {
            let from = lo.saturating_sub(word * 64);
            let to = (hi - word * 64).min(64);
            (from < to).then(|| (word, (u64::MAX >> (64 - (to - from))) << from))
        })
    }

    /// Adds `lo..hi` and returns how many of them are new.
    fn insert(&mut self, lo: usize, hi: usize) -> u32 {
        let mut added = 0;
        for (word, mask) in Self::masks(lo, hi) {
            added += (mask & !self.0[word]).count_ones();
            self.0[word] |= mask;
        }
        added
    }

    /// Removes `lo..hi` and returns how many of them were present.
    fn remove(&mut self, lo: usize, hi: usize) -> u32 {
        let mut removed = 0;
        for (word, mask) in Self::masks(lo, hi) {
            removed += (mask & self.0[word]).count_ones();
            self.0[word] &= !mask;
        }
        removed
    }

    /// The first index in `from..hi` that is present, or absent if `present` is
    /// `false`; `hi` if there is none.
    fn next(&self, from: usize, hi: usize, present: bool) -> usize {
        let mut idx = from;
        while idx < hi {
            let word = self.0[idx / 64];
            let wanted = (if present { word } else { !word }) >> (idx % 64);
            if wanted != 0 {
                return (idx + wanted.trailing_zeros() as usize).min(hi);
            }
            idx = (idx / 64 + 1) * 64;
        }
        hi
    }

    /// Whether any of `lo..hi` is present.
    fn any(&self, lo: usize, hi: usize) -> bool {
        self.next(lo, hi, true) < hi
    }

    /// Calls `f(start, end)` for every maximal run of present indices in
    /// `lo..hi`.
    fn for_each_run(&self, lo: usize, hi: usize, mut f: impl FnMut(usize, usize)) {
        let mut start = self.next(lo, hi, true);
        while start < hi {
            let end = self.next(start, hi, false);
            f(start, end);
            start = self.next(end, hi, true);
        }
    }
}

/// Live-page ledger for one `64 KiB..=1 MiB` (`16..=256`-page) pre-mapped
/// chunk view (`WinChunk` on Windows, `UnixChunk` on Linux).
///
/// Unmapped pages inside the chunk stay `PAGE_NOACCESS` / `PROT_NONE` so stray
/// guest reads or writes still raise a genuine access violation; mapped pages
/// are flipped with a single `VirtualProtect` / `mprotect` without modifying
/// OS VADs / VMAs.
#[derive(Clone, Copy, Debug)]
struct PageChunk {
    host_pa_base: u64,
    size: u64,
    live: PageBits<4>,
    live_count: u32,
}

impl PageChunk {
    fn new(host_pa_base: u64, size: u64) -> Self {
        Self {
            host_pa_base,
            size,
            live: PageBits::default(),
            live_count: 0,
        }
    }

    #[inline]
    const fn pages(&self) -> usize {
        (self.size / PAGE_SIZE) as usize
    }

    /// Marks every page index in `lo..hi` as live.
    fn set_live_range(&mut self, lo: usize, hi: usize) {
        self.live_count += self.live.insert(lo, hi);
    }

    /// Marks every page index in `lo..hi` as unmapped.
    fn clear_live_range(&mut self, lo: usize, hi: usize) {
        self.live_count -= self.live.remove(lo, hi);
    }

    /// Invokes `f(run_start, run_end)` for every maximal contiguous run of live
    /// page indices inside `[lo, hi)` (`0 <= lo <= hi <= self.pages()`).
    fn for_each_live_run(&self, lo: usize, hi: usize, f: impl FnMut(usize, usize)) {
        self.live.for_each_run(lo, hi, f);
    }
}

/// A growable list whose first `N` items live on the stack.
///
/// Used both for Windows saved-protection runs and for zero-allocation chunk
/// planning on `map_fresh`.
struct SpanList<T, const N: usize> {
    inline: [T; N],
    inline_len: usize,
    spilled: Vec<T>,
}

impl<T: Copy + Default, const N: usize> SpanList<T, N> {
    fn new() -> Self {
        Self {
            inline: [T::default(); N],
            inline_len: 0,
            spilled: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.inline_len + self.spilled.len()
    }

    fn push(&mut self, item: T) {
        if self.inline_len < N {
            self.inline[self.inline_len] = item;
            self.inline_len += 1;
        } else {
            self.spilled.push(item);
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> T {
        if idx < N {
            self.inline[idx]
        } else {
            self.spilled[idx - N]
        }
    }

    #[inline]
    fn get_mut(&mut self, idx: usize) -> &mut T {
        if idx < N {
            &mut self.inline[idx]
        } else {
            &mut self.spilled[idx - N]
        }
    }

    /// The items, in insertion order.
    fn iter(&self) -> impl Iterator<Item = T> + '_ {
        self.inline[..self.inline_len]
            .iter()
            .chain(&self.spilled)
            .copied()
    }
}

/// Flat 2-level page-indexed `kpa -> (host_pa, refcount)` table covering
/// `[0, 16 GiB)` in O(1) with zero hashing (4 MiB per lazily allocated L1 slab),
/// falling back to a `HashMap` only for higher or unaligned addresses.
type FlatKpaL1 = Box<[(u64, u32); 1024]>;

struct FlatKpaTable {
    l0: Box<[Option<FlatKpaL1>]>,
    overflow: HashMap<u64, (u64, u32)>,
}

impl FlatKpaTable {
    const L1_BITS: u32 = 10;
    const L1_LEN: usize = 1 << Self::L1_BITS;
    const L1_MASK: u64 = (Self::L1_LEN as u64) - 1;
    /// 4096 L0 slots × 4 MiB = 16 GiB of physical address space.
    const L0_LEN: usize = 4096;

    fn new() -> Self {
        let mut slots = Vec::with_capacity(Self::L0_LEN);
        slots.resize_with(Self::L0_LEN, || None);
        Self {
            l0: slots.into_boxed_slice(),
            overflow: HashMap::new(),
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        let leaves = self.l0.iter().flatten();
        let present = leaves.flat_map(|leaf| leaf.iter()).filter(|e| e.1 != 0);
        present.count() + self.overflow.len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    const fn flat_indices(kpa: u64) -> Option<(usize, usize)> {
        if (kpa & (PAGE_SIZE - 1)) != 0 {
            return None;
        }
        let page = kpa >> 12;
        let l0 = (page >> Self::L1_BITS) as usize;
        if l0 >= Self::L0_LEN {
            return None;
        }
        let l1 = (page & Self::L1_MASK) as usize;
        Some((l0, l1))
    }

    #[inline]
    fn contains_key(&self, kpa: u64) -> bool {
        if let Some((l0, l1)) = Self::flat_indices(kpa) {
            self.l0[l0].as_ref().is_some_and(|leaf| leaf[l1].1 != 0)
        } else {
            self.overflow.contains_key(&kpa)
        }
    }

    #[cfg(test)]
    #[inline]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn get_mut(&mut self, kpa: &u64) -> Option<&mut (u64, u32)> {
        if let Some((l0, l1)) = Self::flat_indices(*kpa) {
            let leaf = self.l0[l0].as_mut()?;
            if leaf[l1].1 != 0 {
                Some(&mut leaf[l1])
            } else {
                None
            }
        } else {
            self.overflow.get_mut(kpa)
        }
    }

    #[cfg(test)]
    #[inline]
    fn insert(&mut self, kpa: u64, value: (u64, u32)) {
        debug_assert!(value.1 > 0);
        if let Some((l0, l1)) = Self::flat_indices(kpa) {
            let leaf = self.l0[l0].get_or_insert_with(|| Box::new([(0, 0); Self::L1_LEN]));
            leaf[l1] = value;
        } else {
            self.overflow.insert(kpa, value);
        }
    }

    /// Checks and inserts `count` contiguous 4 KiB KPA pages starting at
    /// `(kpa_start, host_pa_start)` with refcount `1` in a single leaf-hoisted
    /// pass (one `l0[l0]` lookup per 4 MiB leaf).
    ///
    /// Returns `true` if all pages were vacant and inserted; if any page
    /// collides with an existing entry, rolls back every page inserted earlier
    /// in this run and returns `false`.
    fn try_insert_if_vacant_run(&mut self, kpa_start: u64, host_pa_start: u64, count: u64) -> bool {
        let mut inserted = 0u64;
        while inserted < count {
            let kpa = kpa_start + inserted * PAGE_SIZE;
            let host_pa = host_pa_start + inserted * PAGE_SIZE;
            if let Some((l0, l1_start)) = Self::flat_indices(kpa) {
                let rem = (count - inserted) as usize;
                let run_in_leaf = rem.min(Self::L1_LEN - l1_start);
                let leaf = self.l0[l0].get_or_insert_with(|| Box::new([(0, 0); Self::L1_LEN]));
                let slice = &mut leaf[l1_start..l1_start + run_in_leaf];
                for (i, slot) in slice.iter_mut().enumerate() {
                    if slot.1 != 0 {
                        for prev in &mut slice[..i] {
                            *prev = (0, 0);
                        }
                        self.remove_run(kpa_start, inserted);
                        return false;
                    }
                    *slot = (host_pa + (i as u64) * PAGE_SIZE, 1);
                }
                inserted += run_in_leaf as u64;
            } else {
                if self.overflow.contains_key(&kpa) {
                    self.remove_run(kpa_start, inserted);
                    return false;
                }
                self.overflow.insert(kpa, (host_pa, 1));
                inserted += 1;
            }
        }
        true
    }

    /// Removes `count` contiguous 4 KiB KPA pages starting at `kpa_start` in a
    /// leaf-hoisted pass (used to roll back committed runs on collision).
    fn remove_run(&mut self, kpa_start: u64, count: u64) {
        let mut done = 0u64;
        while done < count {
            let kpa = kpa_start + done * PAGE_SIZE;
            if let Some((l0, l1_start)) = Self::flat_indices(kpa) {
                let rem = (count - done) as usize;
                let run_in_leaf = rem.min(Self::L1_LEN - l1_start);
                if let Some(leaf) = self.l0[l0].as_mut() {
                    leaf[l1_start..l1_start + run_in_leaf].fill((0, 0));
                }
                done += run_in_leaf as u64;
            } else {
                self.overflow.remove(&kpa);
                done += 1;
            }
        }
    }

    /// Calls `f(pages, entries)` for consecutive parts of the `count` pages from
    /// `kpa_start`, one per leaf. `entries` is `None` if nothing was ever stored
    /// there, and an entry without references is vacant.
    fn for_each_part(
        &mut self,
        kpa_start: u64,
        count: u64,
        mut f: impl FnMut(u64, Option<&mut [(u64, u32)]>),
    ) {
        let mut done = 0u64;
        while done < count {
            let kpa = kpa_start + done * PAGE_SIZE;
            let pages = if let Some((l0, l1)) = Self::flat_indices(kpa) {
                let run_in_leaf = ((count - done) as usize).min(Self::L1_LEN - l1);
                let leaf = self.l0[l0].as_mut();
                f(
                    run_in_leaf as u64,
                    leaf.map(|leaf| &mut leaf[l1..l1 + run_in_leaf]),
                );
                run_in_leaf as u64
            } else {
                f(1, self.overflow.get_mut(&kpa).map(std::slice::from_mut));
                1
            };
            done += pages;
        }
    }

    /// Adds a reference to every present page among the `count` pages from
    /// `kpa_start`, and calls `f(host_pa, pages)` for each contiguous run of
    /// them, or with `None` for a run of absent ones.
    fn acquire_runs(&mut self, kpa_start: u64, count: u64, mut f: impl FnMut(Option<u64>, u64)) {
        let mut run = (None, 0u64);
        let mut add = |host_pa: Option<u64>, pages: u64| {
            if run.1 > 0 && host_pa == run.0.map(|first| first + run.1 * PAGE_SIZE) {
                run.1 += pages;
            } else {
                if run.1 > 0 {
                    f(run.0, run.1);
                }
                run = (host_pa, pages);
            }
        };
        self.for_each_part(kpa_start, count, |pages, entries| match entries {
            None => add(None, pages),
            Some(entries) => {
                for (host_pa, refcount) in entries {
                    if *refcount == 0 {
                        add(None, 1);
                    } else {
                        *refcount += 1;
                        add(Some(*host_pa), 1);
                    }
                }
            }
        });
        if run.1 > 0 {
            f(run.0, run.1);
        }
    }

    /// Drops a reference from every present page among the `count` pages from
    /// `kpa_start`. Removes those without any left, calling `freed(start, end)`
    /// for each contiguous run of their host pages.
    fn release_run(&mut self, kpa_start: u64, count: u64, mut freed: impl FnMut(u64, u64)) {
        let mut run = (0u64, 0u64);
        self.for_each_part(kpa_start, count, |_, entries| {
            for entry in entries.into_iter().flatten() {
                if entry.1 > 1 {
                    entry.1 -= 1;
                } else if entry.1 == 1 {
                    let host_pa = entry.0;
                    *entry = (0, 0);
                    if run.0 != run.1 && run.1 == host_pa {
                        run.1 += PAGE_SIZE;
                    } else {
                        if run.0 != run.1 {
                            freed(run.0, run.1);
                        }
                        run = (host_pa, host_pa + PAGE_SIZE);
                    }
                }
            }
        });
        if run.0 != run.1 {
            freed(run.0, run.1);
        }
        if !self.overflow.is_empty() {
            self.overflow.retain(|_, entry| entry.1 != 0);
        }
    }
}

/// Page protections `(start, end, prot)` held while their view is replaced.
type SavedProtections = SpanList<(u64, u64, HostProt), 4>;

/// Backing spans of chunks: `host_pa_base -> (size, ext_refs, retired)`.
type ChunkHostAllocs = BTreeMap<u64, (u64, u32, bool)>;

/// The chunk spans overlapping `[start, end)`, as `(base, pages, span)` with the
/// number of pages they have in common.
fn chunk_spans_in(
    allocs: &mut ChunkHostAllocs,
    start: u64,
    end: u64,
) -> impl Iterator<Item = (u64, u32, &mut (u64, u32, bool))> {
    // Spans do not overlap, so only the last one from before `start` can reach
    // into the range.
    let first = allocs
        .range(..=start)
        .next_back()
        .map_or(start, |(&base, _)| base);
    allocs
        .range_mut(first..end.max(first))
        .filter_map(move |(&base, span)| {
            let overlap = (base + span.0).min(end).saturating_sub(base.max(start));
            (overlap > 0).then_some((base, (overlap / PAGE_SIZE) as u32, span))
        })
}

/// Counts every page of `[start, end)` inside the chunk pool as mapped by a
/// standalone view.
fn add_chunk_ext_refs(allocs: &mut ChunkHostAllocs, start: u64, end: u64) {
    for (_, pages, span) in chunk_spans_in(allocs, start, end) {
        span.1 += pages;
    }
}

/// Drops one external reference per page of `[start, end)`, removing and
/// returning the retired spans that have none left as `(base, size)`.
fn release_chunk_spans_in(allocs: &mut ChunkHostAllocs, start: u64, end: u64) -> Vec<(u64, u64)> {
    let mut unused = Vec::new();
    for (base, pages, (size, refs, retired)) in chunk_spans_in(allocs, start, end) {
        *refs = refs.saturating_sub(pages);
        if *refs == 0 && *retired {
            unused.push((base, *size));
        }
    }
    for (base, _) in &unused {
        allocs.remove(base);
    }
    unused
}

/// Linux `1 MiB` `mprotect` chunk pool state held under
/// `HostReservation::unix_mappings`.
#[cfg(unix)]
struct UnixMappingState {
    chunks: BTreeMap<u64, PageChunk>,
    chunk_pool_base: u64,
    free_chunk_spans: BTreeMap<u64, u64>,
    chunk_host_allocs: ChunkHostAllocs,
    kpa_to_host: FlatKpaTable,
}

#[cfg(unix)]
impl UnixMappingState {
    fn new(chunk_pool_base: u64, chunk_pool_end: u64) -> Self {
        let mut free_chunk_spans = BTreeMap::new();
        if chunk_pool_end > chunk_pool_base {
            free_chunk_spans.insert(chunk_pool_base, chunk_pool_end - chunk_pool_base);
        }
        Self {
            chunks: BTreeMap::new(),
            chunk_pool_base,
            free_chunk_spans,
            chunk_host_allocs: BTreeMap::new(),
            kpa_to_host: FlatKpaTable::new(),
        }
    }

    fn alloc_chunk_pa(&mut self, size: u64) -> Option<u64> {
        let found = self
            .free_chunk_spans
            .iter()
            .find(|&(_, &span_len)| span_len >= size)
            .map(|(&start, &span_len)| (start, span_len))?;
        let (start, span_len) = found;
        self.free_chunk_spans.remove(&start);
        if span_len > size {
            self.free_chunk_spans.insert(start + size, span_len - size);
        }
        self.chunk_host_allocs.insert(start, (size, 0, false));
        Some(start)
    }

    fn release_chunk_span(&mut self, mut start: u64, mut len: u64) {
        if let Some((&prev_s, &prev_len)) = self.free_chunk_spans.range(..start).next_back() {
            if prev_s + prev_len == start {
                self.free_chunk_spans.remove(&prev_s);
                start = prev_s;
                len += prev_len;
            }
        }
        if let Some((&next_s, &next_len)) = self.free_chunk_spans.range(start + len..).next() {
            if next_s == start + len {
                self.free_chunk_spans.remove(&next_s);
                len += next_len;
            }
        }
        self.free_chunk_spans.insert(start, len);
    }

    fn retire_or_free_chunk_pa(&mut self, host_pa_base: u64) {
        let free_size = match self.chunk_host_allocs.get_mut(&host_pa_base) {
            Some((size, ext_refs, retired)) => {
                if *ext_refs == 0 {
                    Some(*size)
                } else {
                    *retired = true;
                    None
                }
            }
            None => None,
        };
        if let Some(size) = free_size {
            self.chunk_host_allocs.remove(&host_pa_base);
            self.release_chunk_span(host_pa_base, size);
        }
    }

    fn chunk_ext_refs(&self, host_pa_base: u64) -> u32 {
        self.chunk_host_allocs
            .get(&host_pa_base)
            .map_or(0, |&(_, refs, _)| refs)
    }

    /// Takes back [`add_chunk_ext_refs`], freeing retired chunks without any
    /// other reference.
    fn drop_chunk_ext_refs(&mut self, start: u64, end: u64) {
        for (base, size) in release_chunk_spans_in(&mut self.chunk_host_allocs, start, end) {
            self.release_chunk_span(base, size);
        }
    }
}

/// Windows placeholder/view partition and `64 KiB..=1 MiB` chunk pool.
///
/// Page protections live in `HostReservation::prot_table`, which can be updated
/// while this state is only locked shared.
#[cfg(windows)]
struct WinMappingState {
    segments: BTreeMap<u64, WinSegment>,
    chunks: BTreeMap<u64, PageChunk>,
    chunk_pool_base: u64,
    /// Coalesced free `64 KiB`-aligned spans (`host_pa_start -> byte_len`)
    /// inside `[chunk_pool_base, chunk_pool_end)`.
    free_chunk_spans: BTreeMap<u64, u64>,
    /// Active chunk backing spans.
    chunk_host_allocs: ChunkHostAllocs,
    /// Maps a kernel physical page (`kpa`) allocated into the chunk pool to
    /// `(host_section_offset, refcount)` so `svcMapMemory` aliasing maps the
    /// exact same host section page.
    kpa_to_host: FlatKpaTable,
}

#[cfg(windows)]
impl WinMappingState {
    fn new(size: u64, chunk_pool_base: u64, chunk_pool_end: u64) -> Self {
        let mut segments = BTreeMap::new();
        segments.insert(
            0,
            WinSegment {
                end: size,
                backing_pa: None,
                is_chunk: false,
            },
        );
        let mut free_chunk_spans = BTreeMap::new();
        if chunk_pool_end > chunk_pool_base {
            free_chunk_spans.insert(chunk_pool_base, chunk_pool_end - chunk_pool_base);
        }
        Self {
            segments,
            chunks: BTreeMap::new(),
            chunk_pool_base,
            free_chunk_spans,
            chunk_host_allocs: BTreeMap::new(),
            kpa_to_host: FlatKpaTable::new(),
        }
    }

    fn find_chunk(&self, va: u64) -> Option<(u64, &PageChunk)> {
        let (&cva, chunk) = self.chunks.range(..=va).next_back()?;
        (va < cva + chunk.size).then_some((cva, chunk))
    }

    fn alloc_chunk_pa(&mut self, size: u64) -> Option<u64> {
        debug_assert!(size > 0 && size % WIN_ALLOC_GRANULARITY == 0);
        let found = self
            .free_chunk_spans
            .iter()
            .find(|&(_, &span_len)| span_len >= size)
            .map(|(&start, &span_len)| (start, span_len))?;
        let (start, span_len) = found;
        self.free_chunk_spans.remove(&start);
        if span_len > size {
            self.free_chunk_spans.insert(start + size, span_len - size);
        }
        self.chunk_host_allocs.insert(start, (size, 0, false));
        Some(start)
    }

    fn release_chunk_span(&mut self, mut start: u64, mut len: u64) {
        if let Some((&prev_s, &prev_len)) = self.free_chunk_spans.range(..start).next_back() {
            if prev_s + prev_len == start {
                self.free_chunk_spans.remove(&prev_s);
                start = prev_s;
                len += prev_len;
            }
        }
        if let Some((&next_s, &next_len)) = self.free_chunk_spans.range(start + len..).next() {
            if next_s == start + len {
                self.free_chunk_spans.remove(&next_s);
                len += next_len;
            }
        }
        self.free_chunk_spans.insert(start, len);
    }

    fn retire_or_free_chunk_pa(&mut self, host_pa_base: u64) {
        let free_size = match self.chunk_host_allocs.get_mut(&host_pa_base) {
            Some((size, ext_refs, retired)) => {
                if *ext_refs == 0 {
                    Some(*size)
                } else {
                    *retired = true;
                    None
                }
            }
            None => None,
        };
        if let Some(size) = free_size {
            self.chunk_host_allocs.remove(&host_pa_base);
            self.release_chunk_span(host_pa_base, size);
        }
    }

    fn chunk_ext_refs(&self, host_pa_base: u64) -> u32 {
        self.chunk_host_allocs
            .get(&host_pa_base)
            .map_or(0, |&(_, refs, _)| refs)
    }

    /// Takes back [`add_chunk_ext_refs`], freeing retired chunks without any
    /// other reference.
    fn drop_chunk_ext_refs(&mut self, start: u64, end: u64) {
        for (base, size) in release_chunk_spans_in(&mut self.chunk_host_allocs, start, end) {
            self.release_chunk_span(base, size);
        }
    }
}

#[cfg(unix)]
type MappingState = UnixMappingState;
#[cfg(windows)]
type MappingState = WinMappingState;

/// Bytes of the backing object tracked by one [`DramSlab`], the size in which
/// the GPU backend imports it (`VK_EXT_external_memory_host`).
const DRAM_SLAB_SIZE: u64 = 4 * 1024 * 1024;
const DRAM_SLAB_PAGES: usize = (DRAM_SLAB_SIZE / PAGE_SIZE) as usize;

/// Whether discarded backing pages are guaranteed to read as zero. Only a hole
/// punched into the Linux `memfd` is; elsewhere the OS may keep the old contents.
const DISCARD_ZEROES: bool = cfg!(target_os = "linux");

type SlabPages = PageBits<{ DRAM_SLAB_PAGES / 64 }>;

/// What the pages of one 4 MiB slab of the backing object hold.
///
/// A page is in at most one of the sets. One that is in none was never used, or
/// its hole was punched: it reads as zero and takes up no memory.
#[derive(Default)]
struct DramSlab {
    /// GPU imports of the slab. While there are any, its pages must stay where
    /// they are: punching a hole would orphan the ones the GPU driver pinned
    /// (`pin_user_pages(FOLL_WRITE)`), and the GPU would keep using those.
    pins: u32,
    /// Pages handed to the guest, which may hold its data.
    touched: SlabPages,
    /// Freed pages with undefined contents, to be zeroed before their reuse.
    stale: SlabPages,
    /// Unused pages that read as zero but may take up memory.
    zeroed: SlabPages,
}

/// Every slab of a backing object of `backing_size` bytes, all unused.
fn dram_slabs(backing_size: usize) -> Box<[parking_lot::Mutex<Option<Box<DramSlab>>>]> {
    (0..backing_size.div_ceil(DRAM_SLAB_SIZE as usize))
        .map(|_| parking_lot::Mutex::new(None))
        .collect()
}

/// Work that a change of the mappings puts off until it has released the mapping
/// lock.
#[derive(Default)]
struct Deferred {
    /// Backing ranges `(start, end)` freed by the change.
    freed: Vec<(u64, u64)>,
    /// Guest ranges `(start, end)` outside the requested one that are no longer
    /// mapped, because Windows refused to map what was left of their view.
    #[cfg(windows)]
    lost: Vec<(u64, u64)>,
}

/// Pages with contiguous guest, host and kernel physical addresses.
#[derive(Clone, Copy)]
struct MappedRun {
    va: u64,
    host_pa: u64,
    kpa: u64,
    pages: u64,
}

impl MappedRun {
    const fn len(&self) -> u64 {
        self.pages * PAGE_SIZE
    }
}

/// Part of a new mapping with contiguous guest and host addresses.
#[derive(Clone, Copy)]
struct HostView {
    va: u64,
    host_pa: u64,
    pages: u64,
}

impl HostView {
    const fn len(&self) -> u64 {
        self.pages * PAGE_SIZE
    }
}

/// What a protection change did to the mapped pages of its span.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ReprotectOutcome {
    /// At least one page got another protection.
    changed: bool,
    /// The OS refused to change at least one page.
    refused: bool,
}

/// Appends `[start, end)` to `ranges`, or extends the last one if it ends there.
fn push_range(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    match ranges.last_mut() {
        Some(last) if last.1 == start => last.1 = end,
        _ => ranges.push((start, end)),
    }
}

/// What to do about an OS refusing a memory operation with error `code`.
const fn refusal_hint(code: Option<i32>) -> &'static str {
    #[cfg(unix)]
    match code {
        Some(libc::ENOMEM) if cfg!(target_os = "linux") => {
            "out of memory or mappings; raise the limit with `sysctl -w vm.max_map_count=1048576`"
        }
        Some(libc::ENOMEM) => "out of memory or address space; close other programs",
        _ => "unexpected error",
    }
    #[cfg(windows)]
    match code {
        // ERROR_NOT_ENOUGH_MEMORY, ERROR_NO_SYSTEM_RESOURCES,
        // ERROR_COMMITMENT_LIMIT.
        Some(8 | 1450 | 1455) => {
            "out of memory or commit charge; close other programs or enlarge the page file"
        }
        _ => "unexpected error",
    }
}

/// Logs that the OS refused `operation` on `len` bytes at `address` (a guest
/// address, or an offset for operations on the backing object). Call it before
/// anything else can overwrite the last OS error.
///
/// A refusal tends to repeat, so after the first few only every power of two is
/// logged.
#[cold]
fn report_refusal(operation: &str, address: u64, len: u64) {
    static REFUSALS: AtomicU64 = AtomicU64::new(0);

    let error = std::io::Error::last_os_error();
    let count = REFUSALS.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 16 || count.is_power_of_two() {
        tracing::error!(
            operation,
            address = format_args!("{address:#x}"),
            len = format_args!("{len:#x}"),
            %error,
            hint = refusal_hint(error.raw_os_error()),
            count,
            "the OS refused a guest memory operation"
        );
    }
}

/// How often a thread may handle the same fault in a row without any effect.
const MAX_FAULT_RETRIES: u32 = 16;

/// See [`HostReservation::fault_site`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FaultSite {
    base: usize,
    page: u64,
    mappings: u64,
    protections: u32,
}

/// What to do about a fault whose handling changed nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultVerdict {
    /// Let the guest try again: another thread may have resolved it.
    Retry,
    /// Apply the protection even though it is recorded already.
    Force,
    /// That did not help either.
    GiveUp,
}

/// Counts how often the current thread handled the same fault in a row without
/// any effect.
///
/// A thread that loses the race for a fault also changes nothing, but its next
/// fault on that page needs a new protection or mapping, which starts over.
#[derive(Clone, Copy, Debug, Default)]
struct FaultRetries {
    site: Option<FaultSite>,
    attempts: u32,
}

impl FaultRetries {
    fn record(&mut self, site: FaultSite) -> FaultVerdict {
        if self.site != Some(site) {
            self.site = Some(site);
            self.attempts = 0;
        }
        self.attempts = self.attempts.saturating_add(1);
        match self.attempts.cmp(&MAX_FAULT_RETRIES) {
            std::cmp::Ordering::Less => FaultVerdict::Retry,
            std::cmp::Ordering::Equal => FaultVerdict::Force,
            std::cmp::Ordering::Greater => FaultVerdict::GiveUp,
        }
    }

    /// Whether handling the fault at `site` was given up.
    fn exhausted(&self, site: FaultSite) -> bool {
        self.attempts > MAX_FAULT_RETRIES && self.site == Some(site)
    }
}

thread_local! {
    static FAULT_RETRIES: std::cell::Cell<FaultRetries> = const {
        std::cell::Cell::new(FaultRetries {
            site: None,
            attempts: 0,
        })
    };
}

// ---------------------------------------------------------------------------
// Host reservation + shared backing store
// ---------------------------------------------------------------------------

/// Callback invoked when guest virtual memory mappings change.
///
/// Receives `(guest_va, byte_size, mapped)` where `mapped == false` fires after
/// an unmap completes and `mapped == true` fires after a map or guest permission
/// update completes. No reservation lock is held during the call. Mirrors C#
/// `MemoryManagerHostMapped.Map`/`Unmap` notifying `MemoryTracking`.
pub type MappingObserver = dyn Fn(u64, u64, bool) + Send + Sync;

/// A host-virtual reservation backed by a shared backing object (`memfd` on
/// Unix, `SEC_RESERVE` pagefile-backed section on Windows). The reservation
/// spans the guest virtual range `[0, size)`; the backing object holds guest
/// physical memory addressed by physical offset.
struct HostReservation {
    /// Host base of the reservation; guest VA `va` lives at `base + va`.
    base: *mut u8,
    /// Unprotected host-only read/write linear view of the shared backing
    /// object (`backing_base + pa` aliases the same physical DRAM pages as
    /// `base + va` without ever being write/read-protected by GPU tracking,
    /// mirroring C# `MemoryBlock.Pointer`).
    backing_base: *mut u8,
    /// Reservation size in bytes (covers the guest VA range used).
    size: usize,
    /// Shared backing object (anonymous `memfd`); physical address = file offset.
    #[cfg(unix)]
    backing_fd: libc::c_int,
    /// Shared backing section (`CreateFileMappingW` with `SEC_RESERVE`).
    #[cfg(windows)]
    backing_handle: windows_sys::Win32::Foundation::HANDLE,
    /// Placeholder / view partition table covering `[0, size)`. Mapping and
    /// unmapping lock it exclusively; protection changes only need the views to
    /// stay in place and lock it shared.
    ///
    /// Lock order: `win_segments`, then `prot_stripes` by ascending index, then
    /// `map_write_lock`.
    #[cfg(windows)]
    win_segments: parking_lot::RwLock<WinMappingState>,
    /// Keeps the shared views and `1 MiB` chunk pool in place. Mapping,
    /// unmapping and guest permission updates lock it exclusively;
    /// [`Self::reprotect_span`] locks it shared.
    ///
    /// Lock order: `unix_mappings`, then `prot_stripes` by ascending index, then
    /// `map_write_lock`.
    #[cfg(unix)]
    unix_mappings: parking_lot::RwLock<UnixMappingState>,
    /// Serializes `lseek(SEEK_DATA / SEEK_HOLE)` queries on `backing_fd`
    /// (Linux `memfd` file offset is shared across threads).
    #[cfg(target_os = "linux")]
    backing_seek_lock: parking_lot::Mutex<()>,
    /// What every 4 MiB slab of the backing object holds and whether the GPU
    /// imported it, each allocated once it is first used. The slab locks are
    /// taken last, below every other lock here.
    dram_slabs: Box<[parking_lot::Mutex<Option<Box<DramSlab>>>]>,
    /// Bytes of freed guest memory handed back to the OS so far.
    decommitted_bytes: AtomicU64,
    /// Bytes of freed guest memory zeroed for their reuse so far.
    scrubbed_bytes: AtomicU64,
    /// Current host protection of every page, readable without any lock.
    prot_table: AtomicProtTable,
    /// Serializes protection changes to the same `1 MiB` slot of guest VA, so
    /// that the OS and `prot_table` agree on the last one. Taken with the mapping
    /// lock (`unix_mappings`/`win_segments`) held shared; an exclusive holder
    /// already excludes them all.
    prot_stripes: [parking_lot::Mutex<()>; PROT_STRIPE_COUNT],
    /// Number of protection changes in the slots of each stripe, which tells a
    /// fault caused by a new one from a fault that keeps coming back.
    prot_changes: [AtomicU32; PROT_STRIPE_COUNT],
    /// Backing object size in bytes.
    backing_size: usize,
    /// Lock-free 2-level `va_page -> host_pa` table (authority for `is_mapped`
    /// and zero-lock `backing_base` reads/writes).
    backing_table: AtomicBackingTable,
    /// Lock-free 2-level `va_page -> kernel_pa` table so `get_physical_regions`
    /// recovers exact kernel physical addresses even when fresh commits live
    /// inside coarsened `1 MiB` chunk views.
    kpa_table: AtomicBackingTable,
    /// Writer lock serializing `map`/`unmap` mutations to `backing_table`.
    map_write_lock: Mutex<()>,
    /// Monotonic generation incremented (with `Release` ordering) after every
    /// `backing_table` map/unmap mutation so lock-free backing-page pointer
    /// caches invalidate immediately on `svcMapMemory`/`svcUnmapMemory`.
    /// Always non-zero (`>= 1`).
    cpu_remap_gen: AtomicU64,
    /// Lock-free fast-check indicating at least one mapping observer has been
    /// registered (skips `OnceLock` + `Weak::upgrade` when no observers exist).
    has_mapping_observers: AtomicBool,
    /// Lock-free primary mapping-change observer (`MemoryTracking::map`/`unmap`).
    primary_mapping_observer: OnceLock<Weak<MappingObserver>>,
    /// Overflow mapping-change observers registered beyond the primary slot.
    mapping_observers: Mutex<Vec<Weak<MappingObserver>>>,
    /// Lock-free fast-check indicating `mapping_observers` is non-empty.
    has_extra_mapping_observers: AtomicBool,
}

// SAFETY: the reservation is a raw region addressed by offset; concurrent guest
// access is synchronized by the owner, and the mapping table is lock-guarded.
unsafe impl Send for HostReservation {}
unsafe impl Sync for HostReservation {}

#[cfg(unix)]
impl HostReservation {
    /// Reserves `size` bytes of host VA (`PROT_NONE` reserved hole) backed by a
    /// `backing_size`-byte shared `memfd`.
    fn new(size: usize, backing_size: usize) -> Self {
        assert!(size % PAGE == 0 && size > 0, "size must be page-aligned");
        assert!(backing_size % PAGE == 0 && backing_size > 0);

        // SAFETY: anonymous PROT_NONE reservation; no physical commit. The
        // reservation is carved into shared views by `map`.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_NONE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED, "PROT_NONE reservation failed");

        // SAFETY: create an anonymous shared backing object sized for the guest
        // physical address space; pages are faulted in lazily (sparse).
        #[cfg(target_os = "macos")]
        let backing_fd = {
            static NEXT_SHM_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT_SHM_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let name = std::ffi::CString::new(format!("/ryu_{}_{}", std::process::id(), id))
                .expect("valid POSIX shm name");
            // SAFETY: create a unique POSIX shared-memory object and immediately
            // unlink its name so the kernel reclaims it automatically on exit.
            let fd = unsafe {
                libc::shm_open(
                    name.as_ptr(),
                    libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                    0o600,
                )
            };
            if fd >= 0 {
                // SAFETY: `name` was just created above.
                unsafe { libc::shm_unlink(name.as_ptr()) };
            }
            fd
        };
        #[cfg(not(target_os = "macos"))]
        let backing_fd = unsafe {
            let name = c"ryujinx-guest-dram";
            libc::memfd_create(name.as_ptr(), 0)
        };
        assert!(backing_fd >= 0, "guest DRAM backing fd creation failed");
        let chunk_pool_base = (backing_size as u64 + CHUNK_SIZE - 1) & !(CHUNK_SIZE - 1);
        let total_backing = usize::try_from(chunk_pool_base)
            .ok()
            .and_then(|base| base.checked_add(UNIX_CHUNK_POOL_SIZE))
            .expect("backing size + chunk pool fits usize");
        let total_backing_u64 = total_backing as u64;

        // SAFETY: size the backing object; sparse until pages are written.
        let backing_off = libc::off_t::try_from(total_backing).expect("backing size fits off_t");
        let truncated = unsafe { libc::ftruncate(backing_fd, backing_off) };
        assert_eq!(truncated, 0, "ftruncate of backing object failed");

        // SAFETY: persistent unprotected host RW alias of the shared backing
        // object (pages are lazily allocated on first touch, matching `memfd`).
        let backing_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_backing,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                backing_fd,
                0,
            )
        };
        assert_ne!(
            backing_ptr,
            libc::MAP_FAILED,
            "backing RW alias mmap failed"
        );

        Self {
            base: ptr.cast::<u8>(),
            backing_base: backing_ptr.cast::<u8>(),
            size,
            backing_fd,
            unix_mappings: parking_lot::RwLock::new(UnixMappingState::new(
                chunk_pool_base,
                total_backing_u64,
            )),
            #[cfg(target_os = "linux")]
            backing_seek_lock: parking_lot::Mutex::new(()),
            dram_slabs: dram_slabs(total_backing),
            decommitted_bytes: AtomicU64::new(0),
            scrubbed_bytes: AtomicU64::new(0),
            prot_table: AtomicProtTable::new(size),
            prot_stripes: std::array::from_fn(|_| parking_lot::Mutex::new(())),
            prot_changes: std::array::from_fn(|_| AtomicU32::new(0)),
            backing_size: total_backing,
            backing_table: AtomicBackingTable::new(size),
            kpa_table: AtomicBackingTable::new(size),
            map_write_lock: Mutex::new(()),
            cpu_remap_gen: AtomicU64::new(1),
            has_mapping_observers: AtomicBool::new(false),
            primary_mapping_observer: OnceLock::new(),
            mapping_observers: Mutex::new(Vec::new()),
            has_extra_mapping_observers: AtomicBool::new(false),
        }
    }

    /// Retires any active `UnixChunk` overlapping `[req_start, req_end)` so a
    /// standalone `map()` can install arbitrary `MAP_FIXED` views without
    /// leaving stale chunk descriptors behind. All surviving live pages retain
    /// their existing `MAP_SHARED` VMA and host protections in place.
    fn retire_unix_chunks_in_range_locked(
        state: &mut UnixMappingState,
        req_start: u64,
        req_end: u64,
    ) {
        if req_start >= req_end || state.chunks.is_empty() {
            return;
        }
        let first_chunk = state
            .chunks
            .range(..=req_start)
            .next_back()
            .map_or(req_start, |(&k, _)| k);
        let chunk_vas: Vec<u64> = state
            .chunks
            .range(first_chunk..req_end)
            .filter_map(|(&cva, chunk)| (cva + chunk.size > req_start).then_some(cva))
            .collect();
        for cva in chunk_vas {
            let Some(chunk) = state.chunks.remove(&cva) else {
                continue;
            };
            chunk.for_each_live_run(0, chunk.pages(), |lo, hi| {
                add_chunk_ext_refs(
                    &mut state.chunk_host_allocs,
                    chunk.host_pa_base + (lo as u64) * PAGE_SIZE,
                    chunk.host_pa_base + (hi as u64) * PAGE_SIZE,
                );
            });
            state.retire_or_free_chunk_pa(chunk.host_pa_base);
        }
    }

    /// Maps the physical pages of `page_list` at virtual address `va`, with the
    /// given protection. The same physical pages may be mapped at more than one
    /// `va` (aliasing). Records each `va_page -> host_pa` and `va_page -> kpa`.
    fn map(
        &self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let mapped_len = page_list.pages_count().saturating_mul(PAGE_SIZE);
        if mapped_len == 0 {
            return Ok(());
        }
        self.scrub_ahead(page_list);
        let mut deferred = Deferred::default();
        let result = self.map_locked(
            &mut self.unix_mappings.write(),
            (va, va + mapped_len),
            page_list,
            prot_of(permission),
            &mut deferred,
        );
        if result.is_ok() {
            self.notify_mapping(va, mapped_len, true);
        }
        self.finish(deferred);
        result
    }

    /// [`Self::map`] for the guest range `(va, end)`, with `unix_mappings` held
    /// exclusively.
    fn map_locked(
        &self,
        state: &mut UnixMappingState,
        (va, end): (u64, u64),
        page_list: &KPageList,
        prot: HostProt,
        deferred: &mut Deferred,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        Self::retire_unix_chunks_in_range_locked(state, va, end);

        // The new references come first, in case a page is mapped over itself.
        let views = Self::acquire_views_locked(state, va, page_list);
        let overwritten = self.take_mapped_runs_locked(va, end);
        self.prot_table.invalidate_range_locked(va, end);

        let mut result = Ok(());
        for view in &views {
            result = self.map_view_locked(view.va, view.host_pa, view.pages, prot);
            if result.is_err() {
                // Neither the old mapping nor a part of the new one may remain.
                self.restore_hole_locked(va, end);
                self.release_views_locked(state, &views, page_list, deferred);
                break;
            }
        }
        self.release_runs_locked(state, &overwritten, false, &mut KPageList::new(), deferred);
        if result.is_ok() {
            self.publish_views_locked(va, &views, page_list);
        }
        self.cpu_remap_gen.fetch_add(1, Ordering::Release);
        result
    }

    /// Maps `pages_count` pages of the shared backing at physical offset `pa`
    /// over the already invalidated span at `va`, and records `prot` for it.
    ///
    /// The caller holds `unix_mappings` exclusively.
    fn map_view_locked(
        &self,
        va: u64,
        pa: u64,
        pages_count: u64,
        prot: HostProt,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let offset = libc::off_t::try_from(pa)
            .map_err(|_| ryujinx_horizon_common::kernel_result::INVALID_MEM_RANGE)?;
        // SAFETY: maps the shared backing at physical offset `pa` over the
        // reserved hole at `base + va`. MAP_FIXED atomically replaces it.
        let mapped = unsafe {
            libc::mmap(
                self.base.add(va as usize).cast(),
                pages_count as usize * PAGE,
                prot,
                libc::MAP_SHARED | libc::MAP_FIXED,
                self.backing_fd,
                offset,
            )
        };
        if mapped == libc::MAP_FAILED {
            report_refusal("mmap (guest view)", va, pages_count * PAGE_SIZE);
            return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
        }
        self.prot_table
            .set_range_locked(va, va + pages_count * PAGE_SIZE, prot);
        Ok(())
    }

    /// Maps freshly-allocated pages into coarsened `1 MiB` `UnixChunk`
    /// `PROT_NONE` views on Linux, turning small/fragmented `svcMapPhysicalMemory`
    /// commits into a single `mprotect` syscall with zero VMA splits and zero
    /// heap allocations.
    #[allow(clippy::too_many_lines, clippy::significant_drop_tightening)]
    fn map_fresh(
        &self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let total_pages = page_list.pages_count();
        if total_pages == 0 {
            return Ok(());
        }
        let total_len = total_pages.saturating_mul(PAGE_SIZE);
        let Some(va_end) = va.checked_add(total_len) else {
            return self.map(va, page_list, permission);
        };
        if va_end > self.size as u64 {
            return self.map(va, page_list, permission);
        }
        // Single contiguous `>= 1 MiB` runs map directly with one `mmap` so
        // large arenas and `decommit_physical` tests bypass the chunk pool.
        if total_len >= CHUNK_SIZE && page_list.nodes().len() == 1 {
            return self.map(va, page_list, permission);
        }

        let prot = prot_of(permission);
        {
            let mut state = self.unix_mappings.write();
            if state.free_chunk_spans.is_empty() && state.chunks.is_empty() {
                drop(state);
                return self.map(va, page_list, permission);
            }

            let mut chunks_to_create: SpanList<(u64, u64, usize), 4> = SpanList::new();
            let mut covered_chunks: SpanList<(u64, u64, u64), 4> = SpanList::new();
            let mut cursor = va;
            while cursor < va_end {
                let cva = cursor & !(CHUNK_SIZE - 1);
                let c_end = cva.saturating_add(CHUNK_SIZE).min(self.size as u64);
                let sub_s = cursor;
                let sub_e = va_end.min(c_end);
                if let Some(chunk) = state.chunks.get(&cva) {
                    if state.chunk_ext_refs(chunk.host_pa_base) > 0 {
                        drop(state);
                        return self.map(va, page_list, permission);
                    }
                    let lo = ((sub_s - cva) / PAGE_SIZE) as usize;
                    let hi = ((sub_e - cva) / PAGE_SIZE) as usize;
                    if chunk.live.any(lo, hi) {
                        drop(state);
                        return self.map(va, page_list, permission);
                    }
                    covered_chunks.push((cva, c_end, chunk.host_pa_base));
                } else {
                    if c_end - cva != CHUNK_SIZE
                        || self.backing_table.has_any_mapped_in_pages(
                            (cva / PAGE_SIZE) as usize,
                            (CHUNK_SIZE / PAGE_SIZE) as usize,
                        )
                    {
                        drop(state);
                        return self.map(va, page_list, permission);
                    }
                    let covered_idx = covered_chunks.len();
                    chunks_to_create.push((cva, CHUNK_SIZE, covered_idx));
                    covered_chunks.push((cva, c_end, 0));
                }
                cursor = sub_e;
            }

            // Materialize missing `1 MiB` `PROT_NONE` shared views.
            let mut newly_created: SpanList<u64, 4> = SpanList::new();
            for (c_start, c_size, covered_idx) in chunks_to_create.iter() {
                let mapped_host_pa = state.alloc_chunk_pa(c_size).and_then(|host_pa_base| {
                    let offset = libc::off_t::try_from(host_pa_base).ok()?;
                    // SAFETY: replaces the unmapped reserved hole `[base + c_start, +c_size)`
                    // with a `PROT_NONE` shared view of `backing_fd`.
                    let mapped = unsafe {
                        libc::mmap(
                            self.base.add(c_start as usize).cast(),
                            c_size as usize,
                            libc::PROT_NONE,
                            libc::MAP_SHARED | libc::MAP_FIXED,
                            self.backing_fd,
                            offset,
                        )
                    };
                    if mapped == libc::MAP_FAILED {
                        report_refusal("mmap (chunk view)", c_start, c_size);
                        state.retire_or_free_chunk_pa(host_pa_base);
                        None
                    } else {
                        state
                            .chunks
                            .insert(c_start, PageChunk::new(host_pa_base, c_size));
                        Some(host_pa_base)
                    }
                });
                let Some(host_pa_base) = mapped_host_pa else {
                    self.rollback_unix_chunks_locked(&mut state, &newly_created);
                    drop(state);
                    return self.map(va, page_list, permission);
                };
                covered_chunks.get_mut(covered_idx).2 = host_pa_base;
                newly_created.push(c_start);
            }

            // Single-pass leaf-hoisted check + insert into `kpa_to_host` BEFORE
            // flipping protections or publishing page tables, reusing stack
            // `covered_chunks` with zero redundant `BTreeMap` lookups.
            let kpa_inserted = {
                let kpa_to_host = &mut state.kpa_to_host;
                let mut cur_va = va;
                let mut chunk_idx = 0usize;
                let mut committed_pages = 0u64;
                let mut ok = true;
                'insert: for node in page_list.nodes() {
                    let mut rem = node.pages_count;
                    let mut kpa = node.address;
                    while rem > 0 {
                        while cur_va >= covered_chunks.get(chunk_idx).1 {
                            chunk_idx += 1;
                        }
                        let (cva, chunk_end, host_pa_base) = covered_chunks.get(chunk_idx);
                        let pages_in_chunk = ((chunk_end - cur_va) / PAGE_SIZE).min(rem);
                        let start_idx = ((cur_va - cva) / PAGE_SIZE) as usize;
                        let host_pa = host_pa_base + (start_idx as u64) * PAGE_SIZE;
                        if !kpa_to_host.try_insert_if_vacant_run(kpa, host_pa, pages_in_chunk) {
                            ok = false;
                            break 'insert;
                        }
                        committed_pages += pages_in_chunk;
                        kpa += pages_in_chunk * PAGE_SIZE;
                        cur_va += pages_in_chunk * PAGE_SIZE;
                        rem -= pages_in_chunk;
                    }
                }
                if !ok {
                    let mut to_rollback = committed_pages;
                    for rb_node in page_list.nodes() {
                        if to_rollback == 0 {
                            break;
                        }
                        let n = rb_node.pages_count.min(to_rollback);
                        kpa_to_host.remove_run(rb_node.address, n);
                        to_rollback -= n;
                    }
                }
                ok
            };
            if !kpa_inserted {
                self.rollback_unix_chunks_locked(&mut state, &newly_created);
                drop(state);
                return self.map(va, page_list, permission);
            }

            // Flip protections on the newly mapped sub-range(s).
            let mut flipped_end = va;
            let flipped = covered_chunks.iter().all(|(c_start, c_end, _)| {
                flipped_end = va_end.min(c_end);
                self.protect_span_locked(va.max(c_start), flipped_end, prot)
            });
            if !flipped {
                for (c_start, c_end, _) in covered_chunks.iter() {
                    if c_start < flipped_end {
                        self.hide_chunk_pages_locked(va.max(c_start), va_end.min(c_end));
                    }
                }
                for node in page_list.nodes() {
                    state.kpa_to_host.remove_run(node.address, node.pages_count);
                }
                self.rollback_unix_chunks_locked(&mut state, &newly_created);
                drop(state);
                return self.map(va, page_list, permission);
            }
            for (c_start, c_end, host_pa_base) in covered_chunks.iter() {
                let host_pa = |va: u64| host_pa_base + (va - c_start);
                self.claim_backing(host_pa(va.max(c_start)), host_pa(va_end.min(c_end)));
            }

            // Record live bits once per chunk and publish `backing_table` /
            // `kpa_table` with hoisted L1 leaves.
            let _table_guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
            for (cva, c_end, host_pa_base) in covered_chunks.iter() {
                let sub_s = va.max(cva);
                let sub_e = va_end.min(c_end);
                let lo = ((sub_s - cva) / PAGE_SIZE) as usize;
                let hi = ((sub_e - cva) / PAGE_SIZE) as usize;
                let chunk = state
                    .chunks
                    .get_mut(&cva)
                    .expect("UnixChunk materialized for covered_chunks entry");
                chunk.set_live_range(lo, hi);
                self.backing_table.set_contiguous_run_locked(
                    (sub_s / PAGE_SIZE) as usize,
                    host_pa_base + (sub_s - cva),
                    hi - lo,
                );
            }
            let mut cur_va_page = (va / PAGE_SIZE) as usize;
            for node in page_list.nodes() {
                let pages = node.pages_count as usize;
                self.kpa_table
                    .set_contiguous_run_locked(cur_va_page, node.address, pages);
                cur_va_page += pages;
            }
            self.cpu_remap_gen.fetch_add(1, Ordering::Release);
        }

        self.notify_mapping(va, total_len, true);
        Ok(())
    }

    /// Rolls back newly materialized empty `UnixChunk` views when `map_fresh`
    /// falls back to `self.map(...)`.
    fn rollback_unix_chunks_locked(
        &self,
        state: &mut UnixMappingState,
        newly_created: &SpanList<u64, 4>,
    ) {
        for cva in newly_created.iter() {
            let Some(&chunk) = state.chunks.get(&cva) else {
                continue;
            };
            if self.restore_hole_locked(cva, cva + chunk.size) {
                state.chunks.remove(&cva);
                state.retire_or_free_chunk_pa(chunk.host_pa_base);
            }
        }
    }

    /// Replaces whatever is mapped at `[start, end)` with an inaccessible
    /// reserved hole. Returns whether the OS accepted it.
    ///
    /// The caller holds `unix_mappings` exclusively.
    fn restore_hole_locked(&self, start: u64, end: u64) -> bool {
        self.prot_table.invalidate_range_locked(start, end);
        // SAFETY: atomically replaces a part of the reservation with an anonymous
        // `PROT_NONE` mapping.
        let mapped = unsafe {
            libc::mmap(
                self.base.add(start as usize).cast(),
                (end - start) as usize,
                libc::PROT_NONE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_FIXED | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            report_refusal("mmap (reserved hole)", start, end - start);
            return false;
        }
        true
    }

    /// Makes the pages `[start, end)` of a chunk view inaccessible, keeping the
    /// view itself. Returns whether the OS accepted it.
    ///
    /// The caller holds `unix_mappings` exclusively.
    fn hide_chunk_pages_locked(&self, start: u64, end: u64) -> bool {
        let hidden = self.protect_span_locked(start, end, libc::PROT_NONE);
        self.prot_table.invalidate_range_locked(start, end);
        hidden
    }

    /// Unmaps the pages of `[start, end)`, restoring `PROT_NONE` holes (via fast
    /// `mprotect` inside active `UnixChunk`s, tearing down empty chunks cleanly)
    /// and adding their kernel pages to `unmapped`.
    ///
    /// If the OS refuses any part, rolls back every earlier part in `[start, end)`
    /// without releasing backing references or kernel page records, and returns
    /// `false`.
    ///
    /// The caller holds `unix_mappings` exclusively.
    #[allow(clippy::too_many_lines)]
    fn unmap_range_locked(
        &self,
        state: &mut UnixMappingState,
        start: u64,
        end: u64,
        unmapped: &mut KPageList,
        deferred: &mut Deferred,
    ) -> bool {
        enum UnixUnmappedPart {
            Chunk {
                cva: u64,
                prev_chunk: PageChunk,
                removed: bool,
                start: u64,
                end: u64,
                runs: Vec<MappedRun>,
                saved: SavedProtections,
            },
            Standalone {
                runs: Vec<MappedRun>,
                saved: SavedProtections,
            },
        }

        let mut parts: Vec<UnixUnmappedPart> = Vec::new();
        let mut cursor = start;
        let mut ok = true;
        while cursor < end {
            #[cfg(test)]
            if take_injected_unmap_failure() {
                ok = false;
                break;
            }
            let cva = cursor & !(CHUNK_SIZE - 1);
            let chunk = state
                .chunks
                .get(&cva)
                .copied()
                .filter(|chunk| cursor < cva + chunk.size);
            if let Some(prev_chunk) = chunk {
                let mut updated = prev_chunk;
                let part_end = end.min(cva + prev_chunk.size);
                updated.clear_live_range(
                    ((cursor - cva) / PAGE_SIZE) as usize,
                    ((part_end - cva) / PAGE_SIZE) as usize,
                );
                let saved = self.take_protections_locked(cursor, part_end);
                // An empty chunk goes away as a whole, so its span can be recycled.
                // If that is not possible, it waits for the next pages mapped here.
                let removed = updated.live_count == 0
                    && state.chunk_ext_refs(updated.host_pa_base) == 0
                    && self.restore_hole_locked(cva, cva + updated.size);
                if !removed && !self.hide_chunk_pages_locked(cursor, part_end) {
                    for (s, e, prot) in saved.iter() {
                        self.prot_table.set_range_locked(s, e, prot);
                    }
                    ok = false;
                    break;
                }
                let runs = self.take_mapped_runs_locked(cursor, part_end);
                if removed {
                    state.chunks.remove(&cva);
                } else {
                    state.chunks.insert(cva, updated);
                }
                parts.push(UnixUnmappedPart::Chunk {
                    cva,
                    prev_chunk,
                    removed,
                    start: cursor,
                    end: part_end,
                    runs,
                    saved,
                });
                cursor = part_end;
            } else {
                let next_chunk = state.chunks.range(cursor..end).next();
                let part_end = next_chunk.map_or(end, |(&cva, _)| cva);
                let saved = self.take_protections_locked(cursor, part_end);
                if !self.restore_hole_locked(cursor, part_end) {
                    for (s, e, prot) in saved.iter() {
                        self.prot_table.set_range_locked(s, e, prot);
                    }
                    ok = false;
                    break;
                }
                let runs = self.take_mapped_runs_locked(cursor, part_end);
                parts.push(UnixUnmappedPart::Standalone { runs, saved });
                cursor = part_end;
            }
        }

        if ok {
            for part in parts {
                match part {
                    UnixUnmappedPart::Chunk {
                        prev_chunk,
                        removed,
                        runs,
                        ..
                    } => {
                        self.release_runs_locked(state, &runs, true, unmapped, deferred);
                        if removed {
                            state.retire_or_free_chunk_pa(prev_chunk.host_pa_base);
                        }
                    }
                    UnixUnmappedPart::Standalone { runs, .. } => {
                        self.release_runs_locked(state, &runs, false, unmapped, deferred);
                    }
                }
            }
            return true;
        }

        // Roll back the already-unmapped prefix so the reservation stays
        // consistent with the kernel page table on error.
        for part in parts.into_iter().rev() {
            match part {
                UnixUnmappedPart::Chunk {
                    cva,
                    prev_chunk,
                    removed,
                    start: part_start,
                    end: part_end,
                    runs,
                    saved,
                } => {
                    if removed {
                        let _ = self.map_view_locked(
                            cva,
                            prev_chunk.host_pa_base,
                            prev_chunk.size / PAGE_SIZE,
                            libc::PROT_NONE,
                        );
                    }
                    state.chunks.insert(cva, prev_chunk);
                    self.restore_mapped_runs_locked(&runs);
                    for run in &runs {
                        let _ = self.protect_span_locked(run.va, run.va + run.len(), HOST_PROT_RW);
                    }
                    for (run_s, run_e, prot) in saved.iter() {
                        let sub_s = run_s.max(part_start);
                        let sub_e = run_e.min(part_end);
                        if sub_s < sub_e {
                            let _ = self.protect_span_locked(sub_s, sub_e, prot);
                        }
                    }
                }
                UnixUnmappedPart::Standalone { runs, saved } => {
                    for run in &runs {
                        let run_end = run.va + run.len();
                        if self
                            .map_view_locked(run.va, run.host_pa, run.pages, HOST_PROT_RW)
                            .is_ok()
                        {
                            for (s, e, prot) in saved.iter() {
                                let sub_s = s.max(run.va);
                                let sub_e = e.min(run_end);
                                if sub_s < sub_e && prot != HOST_PROT_RW {
                                    let _ = self.protect_span_locked(sub_s, sub_e, prot);
                                }
                            }
                        }
                    }
                    self.restore_mapped_runs_locked(&runs);
                }
            }
        }
        false
    }

    /// Changes the protection of `pages_count` mapped pages at `va`.
    fn reprotect(
        &self,
        va: u64,
        pages_count: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let byte_len = pages_count.saturating_mul(PAGE_SIZE);
        if byte_len == 0 {
            return Ok(());
        }
        let applied = {
            let _mappings = self.unix_mappings.write();
            self.protect_span_locked(va, va.saturating_add(byte_len), prot_of(permission))
        };
        // A refused call may still have changed some of the pages.
        self.notify_mapping(va, byte_len, true);
        if applied {
            Ok(())
        } else {
            Err(ryujinx_horizon_common::kernel_result::OUT_OF_RESOURCE)
        }
    }

    /// Changes the host protection of the mapped pages in the page-aligned span
    /// covering `[va, va + len)` to a raw `mprotect` mask. The memory-tracking
    /// write-protection primitive (C# `MemoryBlock.Reprotect` as used by
    /// `MemoryTracking`); never grants `PROT_EXEC` -- the JIT does not execute
    /// from the guest reservation.
    ///
    /// Pages that already carry `prot` are skipped, as are unmapped ones:
    /// `mprotect` would succeed on the reserved hole and make it accessible.
    ///
    /// Guest write faults and GPU reprotect batches both land here, so calls for
    /// different `1 MiB` slots run in parallel, and a call that would change
    /// nothing returns without taking a lock. A page only matches the table
    /// before a concurrent change to it starts or after it finished, so skipping
    /// it has the same effect on that page as running before or after the change.
    fn reprotect_span(&self, va: u64, len: usize, prot: HostProt) -> ReprotectOutcome {
        let Some((start, end)) = self.page_span(va, len) else {
            return ReprotectOutcome::default();
        };
        if self.prot_table.is_range_prot(start, end, prot) {
            return ReprotectOutcome::default();
        }

        let _mappings = self.unix_mappings.read();
        let _stripes = self.lock_prot_stripes(start, end);
        let mut outcome = ReprotectOutcome::default();
        // Another thread may have finished the same change in the meantime, which
        // leaves no differing runs. Bridge intermediate already-matching gaps up
        // to `MAX_REPROTECT_BRIDGED_GAP_PAGES` (1 MiB) so coalesced
        // `ReprotectBatch` spans execute as one `mprotect` / TLB shootdown while
        // `for_each_mapped_run` still excludes unmapped holes.
        self.prot_table.for_each_differing_run_bridged(
            start,
            end,
            prot,
            MAX_REPROTECT_BRIDGED_GAP_PAGES,
            |run_start, run_end| {
                self.for_each_mapped_run(run_start, run_end, |start, end| {
                    REPROTECT_SYSCALLS.fetch_add(1, Ordering::Relaxed);
                    let applied = self.protect_span_locked(start, end, prot);
                    outcome.changed |= applied;
                    outcome.refused |= !applied;
                });
            },
        );
        outcome
    }

    /// Calls `f(run_start, run_end)` for every maximal run of mapped pages in the
    /// page-aligned span `[start, end)`.
    fn for_each_mapped_run(&self, start: u64, end: u64, mut f: impl FnMut(u64, u64)) {
        let mut va = start;
        while va < end {
            let run_start = va;
            let mapped = self.is_mapped(va);
            while va < end && self.is_mapped(va) == mapped {
                va += PAGE_SIZE;
            }
            if mapped {
                f(run_start, va);
            }
        }
    }

    /// Applies `prot` to the mapped pages `[start, end)` and records it in
    /// `prot_table`. Returns whether the OS accepted it.
    ///
    /// The span stays invalidated while the call is in flight, so a thread that
    /// already faulted on the new protection cannot match the old one and skip
    /// its own change. It also stays that way if the call fails, so that the
    /// next change is attempted instead of skipped.
    ///
    /// The caller holds `unix_mappings` exclusively, or shared together with the
    /// stripes covering the span.
    fn protect_span_locked(&self, start: u64, end: u64, prot: HostProt) -> bool {
        self.prot_table.invalidate_range_locked(start, end);
        // SAFETY: `[start, end)` lies within the reservation and is mapped.
        // `mprotect` is async-signal-safe.
        let rc = unsafe {
            libc::mprotect(
                self.base.add(start as usize).cast(),
                (end - start) as usize,
                prot,
            )
        };
        if rc != 0 {
            report_refusal("mprotect", start, end - start);
            return false;
        }
        self.prot_table.set_range_locked(start, end, prot);
        self.count_protection_change(start, end);
        true
    }

    /// Takes the memory of the unused backing range `[start, end)` away. Returns
    /// how many bytes the OS accepted; those read as zero from now on.
    #[cfg(target_os = "linux")]
    fn discard_backing(&self, start: u64, end: u64) -> u64 {
        let (Ok(offset), Ok(len)) = (
            libc::off_t::try_from(start),
            libc::off_t::try_from(end - start),
        ) else {
            return 0;
        };
        // SAFETY: punches a hole into `backing_fd` within `backing_size`, where
        // nothing is mapped or imported by the GPU.
        let rc = unsafe {
            libc::fallocate(
                self.backing_fd,
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                offset,
                len,
            )
        };
        if rc != 0 {
            report_refusal("fallocate(PUNCH_HOLE)", start, end - start);
            return 0;
        }
        end - start
    }

    /// Lets the OS reclaim the memory of the unused backing range
    /// `[start, end)`, whose contents are undefined from now on. Returns how many
    /// bytes it accepted: only whole host pages, which have 16 KiB on Apple
    /// Silicon.
    #[cfg(not(target_os = "linux"))]
    fn discard_backing(&self, start: u64, end: u64) -> u64 {
        // SAFETY: `sysconf` has no preconditions.
        let host_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let host_page = u64::try_from(host_page).unwrap_or(0).max(PAGE_SIZE);
        let first = start.next_multiple_of(host_page);
        let len = (end - end % host_page).saturating_sub(first);
        if len == 0 {
            return 0;
        }
        // SAFETY: the range lies within the linear view of the backing object,
        // and nothing needs its contents anymore.
        let rc = unsafe {
            libc::madvise(
                self.backing_base.add(first as usize).cast(),
                len as usize,
                libc::MADV_FREE,
            )
        };
        if rc != 0 {
            report_refusal("madvise(MADV_FREE)", first, len);
            return 0;
        }
        len
    }

    /// Reads `[pa, pa + dst.len())` directly from the Linux `memfd` via
    /// lock-free `pread(2)` so sparse/unwritten pages return zeros without
    /// triggering `shmem_fault` (`SGP_CACHE`) physical RAM allocation.
    #[cfg(target_os = "linux")]
    fn pread_backing_exact(&self, pa: u64, dst: &mut [u8]) {
        let mut done = 0usize;
        while done < dst.len() {
            let cur_pa = pa + done as u64;
            let remaining = dst.len() - done;
            let Ok(off) = libc::off_t::try_from(cur_pa) else {
                dst[done..].fill(0);
                return;
            };
            // SAFETY: `self.backing_fd` is a valid `memfd` and `dst[done..]`
            // is a valid writable buffer of `remaining` bytes.
            let rc = unsafe {
                libc::pread(
                    self.backing_fd,
                    dst.as_mut_ptr().add(done).cast(),
                    remaining,
                    off,
                )
            };
            match rc.cmp(&0) {
                std::cmp::Ordering::Greater => {
                    #[allow(clippy::cast_sign_loss)]
                    {
                        done += rc as usize;
                    }
                }
                std::cmp::Ordering::Equal => {
                    dst[done..].fill(0);
                    return;
                }
                std::cmp::Ordering::Less => {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    // SAFETY: `[cur_pa, cur_pa + remaining)` is within `backing_size`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.backing_base.add(cur_pa as usize),
                            dst.as_mut_ptr().add(done),
                            remaining,
                        );
                    }
                    return;
                }
            }
        }
    }

    /// Checks whether every byte in `[run_pa, run_pa + run_len)` is zero on
    /// Linux without faulting sparse `memfd` holes into physical `Shmem` RAM
    /// and without unbounded `lseek(SEEK_HOLE)` kernel xarray scans.
    ///
    /// Uses lock-free `mincore(2)` bounded strictly to `[run_pa, run_end)` to
    /// scan resident pages directly in RAM; non-resident sub-ranges are skipped
    /// in `O(1)` via `backing_range_has_data` (`SEEK_DATA`) when all-hole or
    /// inspected via lock-free `pread(2)` if swapped out.
    #[cfg(target_os = "linux")]
    fn is_backing_run_zero(&self, run_pa: u64, run_len: usize) -> bool {
        if run_len == 0 {
            return true;
        }
        let Some(run_end) = run_pa.checked_add(run_len as u64) else {
            return false;
        };
        if run_end > self.backing_size as u64 {
            return false;
        }
        // Fast path for completely untouched sparse regions: single `SEEK_DATA`
        // skips giant sparse holes without walking every 1 MiB `mincore` window.
        if run_len >= 64 * 1024 && !self.backing_range_has_data(run_pa, run_len) {
            return true;
        }
        let mut vec = [0u8; 256];
        let mut pread_buf = [0u8; 8 * 1024];
        let start_page = run_pa & !(PAGE_SIZE - 1);
        let end_page = (run_end + (PAGE_SIZE - 1)) & !(PAGE_SIZE - 1);
        let mut win_page = start_page;
        while win_page < end_page {
            let win_pages = (((end_page - win_page) >> 12) as usize).min(vec.len());
            let win_bytes = win_pages * PAGE;
            // SAFETY: `[self.backing_base + win_page, +win_bytes)` is a mapped
            // page-aligned slice of the `memfd` backing and `vec` has `win_pages`
            // writable bytes. `mincore(2)` never faults unallocated pages.
            let rc = unsafe {
                libc::mincore(
                    self.backing_base.add(win_page as usize).cast(),
                    win_bytes,
                    vec.as_mut_ptr(),
                )
            };
            if rc != 0 {
                let s = win_page.max(run_pa);
                let e = (win_page + win_bytes as u64).min(run_end);
                // SAFETY: `[s, e)` is within `backing_base`.
                if !unsafe {
                    raw_slice_is_zero_atomic(self.backing_base.add(s as usize), (e - s) as usize)
                } {
                    return false;
                }
                win_page += win_bytes as u64;
                continue;
            }
            let mut idx = 0usize;
            while idx < win_pages {
                let resident = (vec[idx] & 1) != 0;
                let mut next = idx + 1;
                while next < win_pages && ((vec[next] & 1) != 0) == resident {
                    next += 1;
                }
                let seg_start = (win_page + (idx as u64) * PAGE_SIZE).max(run_pa);
                let seg_end = (win_page + (next as u64) * PAGE_SIZE).min(run_end);
                if seg_end > seg_start {
                    let seg_len = (seg_end - seg_start) as usize;
                    if resident {
                        // SAFETY: every page in `[seg_start, seg_end)` is resident in RAM.
                        if !unsafe {
                            raw_slice_is_zero_atomic(
                                self.backing_base.add(seg_start as usize),
                                seg_len,
                            )
                        } {
                            return false;
                        }
                    } else if self.backing_range_has_data(seg_start, seg_len) {
                        // Non-resident pages contain swapped-out data; check via `pread`.
                        let mut cur = seg_start;
                        while cur < seg_end {
                            let step = ((seg_end - cur) as usize).min(pread_buf.len());
                            self.pread_backing_exact(cur, &mut pread_buf[..step]);
                            if !slice_is_all_zero(&pread_buf[..step]) {
                                return false;
                            }
                            cur += step as u64;
                        }
                    }
                }
                idx = next;
            }
            win_page += win_bytes as u64;
        }
        true
    }

    /// Returns `true` if `[pa, pa + len)` contains any non-resident page (sparse
    /// hole or swapped-out page) in the Linux `memfd` backing (always `false` on
    /// non-Linux Unix).
    ///
    /// Uses lock-free `mincore(2)` strictly bounded to `[pa, pa + len)` — unlike
    /// `lseek(SEEK_HOLE)`, it never acquires `backing_seek_lock` and never scans
    /// gigabytes of resident xarray entries past `pa + len`.
    #[cfg_attr(
        not(target_os = "linux"),
        allow(clippy::unused_self, clippy::missing_const_for_fn)
    )]
    fn backing_range_has_hole(&self, pa: u64, len: usize) -> bool {
        #[cfg(target_os = "linux")]
        {
            let Some(end) = pa.checked_add(len as u64) else {
                return false;
            };
            if len == 0 || end > self.backing_size as u64 {
                return false;
            }
            let start_page = pa & !(PAGE_SIZE - 1);
            let end_page = (end + (PAGE_SIZE - 1)) & !(PAGE_SIZE - 1);
            let mut vec = [0u8; 256];
            let mut cur = start_page;
            while cur < end_page {
                let chunk_pages = (((end_page - cur) >> 12) as usize).min(vec.len());
                let chunk_bytes = chunk_pages * PAGE;
                // SAFETY: `[self.backing_base + cur, +chunk_bytes)` is a mapped
                // page-aligned slice of the `memfd` backing and `vec` has
                // `chunk_pages` writable bytes. `mincore(2)` never faults pages.
                let rc = unsafe {
                    libc::mincore(
                        self.backing_base.add(cur as usize).cast(),
                        chunk_bytes,
                        vec.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return false;
                }
                if vec[..chunk_pages].iter().any(|&b| (b & 1) == 0) {
                    return true;
                }
                cur += chunk_bytes as u64;
            }
            false
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (pa, len);
            false
        }
    }

    /// Returns `true` if `[pa, pa + len)` contains at least one allocated data
    /// byte in the Linux `memfd` backing (`false` when the entire range is an
    /// untouched sparse hole). Returns `true` conservatively on error or on
    /// non-Linux Unix.
    #[cfg_attr(
        not(target_os = "linux"),
        allow(clippy::unused_self, clippy::missing_const_for_fn)
    )]
    fn backing_range_has_data(&self, pa: u64, len: usize) -> bool {
        #[cfg(target_os = "linux")]
        {
            if len == 0 {
                return false;
            }
            let Some(end) = pa.checked_add(len as u64) else {
                return true;
            };
            if end > self.backing_size as u64 {
                return true;
            }
            let Ok(off) = libc::off_t::try_from(pa) else {
                return true;
            };
            let _seek_guard = self.backing_seek_lock.lock();
            // SAFETY: `self.backing_fd` is a valid `memfd` and the lock
            // serializes its file offset across threads.
            let data_off = unsafe { libc::lseek(self.backing_fd, off, libc::SEEK_DATA) };
            if data_off < 0 {
                if std::io::Error::last_os_error().raw_os_error() == Some(libc::ENXIO) {
                    return false;
                }
                return true;
            }
            #[allow(clippy::cast_sign_loss)]
            {
                (data_off as u64) < end
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (pa, len);
            true
        }
    }
}

#[cfg(windows)]
impl HostReservation {
    /// Reserves `size` bytes of host VA as a Win32 placeholder region
    /// (`VirtualAlloc2` + `MEM_RESERVE_PLACEHOLDER`) backed by a sparse
    /// `SEC_RESERVE` pagefile-backed section (`CreateFileMappingW`).
    fn new(size: usize, backing_size: usize) -> Self {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3,
            PAGE_NOACCESS, PAGE_READWRITE, SEC_RESERVE, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        assert!(size % PAGE == 0 && size > 0, "size must be page-aligned");
        assert!(backing_size % PAGE == 0 && backing_size > 0);

        // SAFETY: reserves a placeholder-compatible VA range with zero commit.
        let ptr = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        };
        assert!(
            !ptr.is_null(),
            "VirtualAlloc2 placeholder reservation failed: {}",
            std::io::Error::last_os_error()
        );

        let chunk_pool_base = (backing_size as u64 + WIN_CHUNK_SIZE - 1) & !(WIN_CHUNK_SIZE - 1);
        let total_backing = usize::try_from(chunk_pool_base)
            .ok()
            .and_then(|base| base.checked_add(WIN_CHUNK_POOL_SIZE))
            .expect("backing size + chunk pool fits usize");
        let total_backing_u64 = total_backing as u64;
        // SAFETY: anonymous sparse pagefile-backed section (SEC_RESERVE); pages
        // are committed lazily when mapped into guest views.
        let backing_handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                (total_backing_u64 >> 32) as u32,
                total_backing_u64 as u32,
                std::ptr::null(),
            )
        };
        assert!(
            !backing_handle.is_null(),
            "CreateFileMappingW(SEC_RESERVE) failed: {}",
            std::io::Error::last_os_error()
        );

        // SAFETY: persistent unprotected host RW alias of the SEC_RESERVE
        // section (no pages committed until `map_into_placeholder_locked` /
        // `map_chunk_placeholder_locked`).
        let backing_view = unsafe {
            MapViewOfFile3(
                backing_handle,
                GetCurrentProcess(),
                std::ptr::null_mut(),
                0,
                total_backing,
                0,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert!(
            !backing_view.Value.is_null(),
            "MapViewOfFile3 backing RW alias failed: {}",
            std::io::Error::last_os_error()
        );

        Self {
            base: ptr.cast::<u8>(),
            backing_base: backing_view.Value.cast::<u8>(),
            size,
            backing_handle,
            win_segments: parking_lot::RwLock::new(WinMappingState::new(
                size as u64,
                chunk_pool_base,
                total_backing_u64,
            )),
            prot_table: AtomicProtTable::new(size),
            prot_stripes: std::array::from_fn(|_| parking_lot::Mutex::new(())),
            prot_changes: std::array::from_fn(|_| AtomicU32::new(0)),
            backing_size: total_backing,
            dram_slabs: dram_slabs(total_backing),
            decommitted_bytes: AtomicU64::new(0),
            scrubbed_bytes: AtomicU64::new(0),
            backing_table: AtomicBackingTable::new(size),
            kpa_table: AtomicBackingTable::new(size),
            map_write_lock: Mutex::new(()),
            cpu_remap_gen: AtomicU64::new(1),
            has_mapping_observers: AtomicBool::new(false),
            primary_mapping_observer: OnceLock::new(),
            mapping_observers: Mutex::new(Vec::new()),
            has_extra_mapping_observers: AtomicBool::new(false),
        }
    }

    /// Maps `[start, end)`, which must lie inside one placeholder, to physical
    /// section offset `pa` and commits it: as `PAGE_NOACCESS` for the view of a
    /// chunk, otherwise as `PAGE_READWRITE`.
    ///
    /// Leaves the span invalidated in `prot_table`: the caller records the
    /// protection once it is final (see [`Self::settle_protection_locked`]).
    fn map_into_placeholder_locked(
        &self,
        segs: &mut BTreeMap<u64, WinSegment>,
        start: u64,
        end: u64,
        pa: u64,
        is_chunk: bool,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
            MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let (&ph_start, &ph_seg) = segs
            .range(..=start)
            .next_back()
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_MEM_RANGE)?;
        if ph_seg.backing_pa.is_some() || ph_seg.end < end {
            return Err(ryujinx_horizon_common::kernel_result::INVALID_MEM_RANGE);
        }
        let ph_end = ph_seg.end;

        let len = (end - start) as usize;
        // Split the covering placeholder so `[start, end)` becomes an exact
        // standalone placeholder ready for `MEM_REPLACE_PLACEHOLDER`.
        if ph_start < start || ph_end > end {
            // SAFETY: `[start, end)` lies strictly inside placeholder `[ph_start, ph_end)`.
            let ok = unsafe {
                VirtualFree(
                    self.base.add(start as usize).cast(),
                    len,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                )
            };
            if ok == 0 {
                report_refusal("VirtualFree (split placeholder)", start, end - start);
                return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
            }
            if ph_start < start {
                segs.insert(ph_start, WinSegment::hole(start));
            }
            if ph_end > end {
                segs.insert(end, WinSegment::hole(ph_end));
            }
        }

        // SAFETY: replaces the exact placeholder `[start, end)` with a shared
        // view of `backing_handle` at offset `pa`.
        let mapped = unsafe {
            MapViewOfFile3(
                self.backing_handle,
                GetCurrentProcess(),
                self.base.add(start as usize).cast(),
                pa,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        if mapped.Value.is_null() {
            report_refusal("MapViewOfFile3", start, end - start);
            segs.insert(start, WinSegment::hole(end));
            self.coalesce_around_locked(segs, start, end);
            return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
        }
        segs.insert(
            start,
            WinSegment {
                end,
                backing_pa: Some(pa),
                is_chunk,
            },
        );

        // Commit the mapped pages in the `SEC_RESERVE` section, and mirror that
        // on the unprotected backing RW view (shares the exact same section
        // pages with zero extra physical memory cost).
        let prot = if is_chunk {
            PAGE_NOACCESS
        } else {
            PAGE_READWRITE
        };
        // SAFETY: `[base + start, base + end)` is a live view of the section, and
        // `[backing_base + pa, backing_base + pa + len)` lies within the
        // `backing_size`-byte view of it.
        let committed = unsafe {
            !VirtualAlloc(self.base.add(start as usize).cast(), len, MEM_COMMIT, prot).is_null()
                && !VirtualAlloc(
                    self.backing_base.add(pa as usize).cast(),
                    len,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .is_null()
        };
        if !committed {
            report_refusal("VirtualAlloc(MEM_COMMIT)", start, end - start);
            if self.unmap_view_locked(segs, start).is_some() {
                self.coalesce_around_locked(segs, start, end);
            }
            return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
        }
        Ok(())
    }

    /// Turns the view at `va` back into a placeholder. Returns the protections
    /// its pages had, or `None` if Windows refused, which leaves it in place.
    ///
    /// The caller holds `win_segments` exclusively.
    fn unmap_view_locked(
        &self,
        segs: &mut BTreeMap<u64, WinSegment>,
        va: u64,
    ) -> Option<SavedProtections> {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let seg = segs.get_mut(&va)?;
        let saved = self.take_protections_locked(va, seg.end);
        // SAFETY: `base + va` is the exact base of a mapped view;
        // `MEM_PRESERVE_PLACEHOLDER` converts it back into a placeholder.
        let ok = unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.base.add(va as usize).cast(),
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if ok == 0 {
            report_refusal("UnmapViewOfFile2", va, seg.end - va);
            for (start, end, prot) in saved.iter() {
                self.prot_table.set_range_locked(start, end, prot);
            }
            return None;
        }
        *seg = WinSegment::hole(seg.end);
        Some(saved)
    }

    /// Maps a fresh `64 KiB`-aligned `WinChunk` view at `[chunk_va, chunk_va + chunk_size)`
    /// initially committed as `PAGE_NOACCESS` in the guest reservation and
    /// `PAGE_READWRITE` in the unprotected `backing_base` view.
    ///
    /// Returns `Some(host_pa_base)` on success, or `None` if the VA range is
    /// not an unmapped placeholder or the chunk pool / OS commit is exhausted.
    fn map_chunk_placeholder_locked(
        &self,
        state: &mut WinMappingState,
        chunk_va: u64,
        chunk_size: u64,
    ) -> Option<u64> {
        debug_assert_eq!(chunk_va & (WIN_ALLOC_GRANULARITY - 1), 0);
        debug_assert!(
            chunk_size > 0
                && chunk_size <= WIN_CHUNK_SIZE
                && (chunk_size & (WIN_ALLOC_GRANULARITY - 1)) == 0
        );
        let chunk_end = chunk_va.checked_add(chunk_size)?;
        if chunk_end > self.size as u64 {
            return None;
        }
        let host_pa_base = state.alloc_chunk_pa(chunk_size)?;
        if self
            .map_into_placeholder_locked(
                &mut state.segments,
                chunk_va,
                chunk_end,
                host_pa_base,
                true,
            )
            .is_err()
        {
            state.retire_or_free_chunk_pa(host_pa_base);
            return None;
        }
        state
            .chunks
            .insert(chunk_va, PageChunk::new(host_pa_base, chunk_size));
        Some(host_pa_base)
    }

    /// Demotes any `WinChunk` overlapping `[req_start, req_end)` into normal
    /// standalone `WinSegment` views for its live runs so a non-chunk `map()`
    /// can replace arbitrary sub-ranges without colliding with the chunk view.
    ///
    /// Returns whether none is left.
    fn demote_chunks_in_range_locked(
        &self,
        state: &mut WinMappingState,
        req_start: u64,
        req_end: u64,
        deferred: &mut Deferred,
    ) -> bool {
        if req_start >= req_end || state.chunks.is_empty() {
            return true;
        }
        let first_chunk = state
            .chunks
            .range(..=req_start)
            .next_back()
            .map_or(req_start, |(&k, _)| k);
        let chunk_vas: Vec<u64> = state
            .chunks
            .range(first_chunk..req_end)
            .filter_map(|(&cva, chunk)| (cva + chunk.size > req_start).then_some(cva))
            .collect();
        for chunk_va in chunk_vas {
            let Some(saved) = self.unmap_view_locked(&mut state.segments, chunk_va) else {
                return false;
            };
            let Some(chunk) = state.chunks.remove(&chunk_va) else {
                continue;
            };
            chunk.for_each_live_run(0, chunk.pages(), |lo, hi| {
                let start = chunk_va + (lo as u64) * PAGE_SIZE;
                let end = chunk_va + (hi as u64) * PAGE_SIZE;
                let host_pa = chunk.host_pa_base + (lo as u64) * PAGE_SIZE;
                if self.remap_locked(state, (start, end), host_pa, &saved, true, deferred) {
                    let host_end = host_pa + (end - start);
                    add_chunk_ext_refs(&mut state.chunk_host_allocs, host_pa, host_end);
                }
            });
            self.coalesce_around_locked(&mut state.segments, chunk_va, chunk_va + chunk.size);
            state.retire_or_free_chunk_pa(chunk.host_pa_base);
        }
        true
    }

    /// Maps the pages `(start, end)` of a view that was just unmapped again, at
    /// section offset `pa` and with their `saved` protections.
    ///
    /// Returns `false` if Windows refused. The guest has lost the pages then, so
    /// they are unmapped for good and accesses to them fault, instead of being
    /// retried forever. `in_chunk` is as for [`Self::release_runs_locked`].
    fn remap_locked(
        &self,
        state: &mut WinMappingState,
        (start, end): (u64, u64),
        pa: u64,
        saved: &SavedProtections,
        in_chunk: bool,
        deferred: &mut Deferred,
    ) -> bool {
        if self
            .map_into_placeholder_locked(&mut state.segments, start, end, pa, false)
            .is_ok()
        {
            self.restore_protections_locked(saved, start, end);
            return true;
        }
        let runs = self.take_mapped_runs_locked(start, end);
        self.release_runs_locked(state, &runs, in_chunk, &mut KPageList::new(), deferred);
        deferred.lost.push((start, end));
        false
    }

    /// Coalesces all maximal contiguous runs of unmapped (`backing_pa == None`)
    /// placeholders intersecting or immediately bordering `[span_start, span_end)`.
    /// Never coalesces across a live mapped view (`backing_pa.is_some()`).
    fn coalesce_around_locked(
        &self,
        segs: &mut BTreeMap<u64, WinSegment>,
        span_start: u64,
        span_end: u64,
    ) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

        let mut cursor_start = segs
            .range(..=span_start)
            .next_back()
            .map_or(span_start, |(&s, _)| s);
        if let Some((&prev_s, &prev_seg)) = segs.range(..cursor_start).next_back() {
            if prev_seg.backing_pa.is_none() && prev_seg.end == cursor_start {
                cursor_start = prev_s;
            }
        }

        let mut runs: Vec<(u64, u64, Vec<u64>)> = Vec::new();
        let mut cur_run: Option<(u64, u64, Vec<u64>)> = None;
        for (&s, &seg) in segs.range(cursor_start..) {
            if seg.backing_pa.is_none() {
                match &mut cur_run {
                    Some((_, end, keys)) if *end == s => {
                        *end = seg.end;
                        keys.push(s);
                    }
                    _ => {
                        if let Some(prev) = cur_run.take() {
                            if prev.2.len() > 1 {
                                runs.push(prev);
                            }
                        }
                        if s > span_end {
                            break;
                        }
                        cur_run = Some((s, seg.end, vec![s]));
                    }
                }
            } else {
                if let Some(prev) = cur_run.take() {
                    if prev.2.len() > 1 {
                        runs.push(prev);
                    }
                }
                if s >= span_end {
                    break;
                }
            }
        }
        if let Some(prev) = cur_run.take() {
            if prev.2.len() > 1 {
                runs.push(prev);
            }
        }

        for (r_start, r_end, keys) in runs {
            // SAFETY: `[r_start, r_end)` consists strictly of contiguous
            // adjacent unmapped placeholders within the reservation.
            let ok = unsafe {
                VirtualFree(
                    self.base.add(r_start as usize).cast(),
                    (r_end - r_start) as usize,
                    MEM_RELEASE | WIN_MEM_COALESCE_PLACEHOLDERS,
                )
            };
            if ok == 0 {
                // They stay separate until the next attempt.
                report_refusal(
                    "VirtualFree (coalesce placeholders)",
                    r_start,
                    r_end - r_start,
                );
                continue;
            }
            for k in keys {
                segs.remove(&k);
            }
            segs.insert(r_start, WinSegment::hole(r_end));
        }
    }

    /// Applies `prot` to `[start, end)`, which must lie inside one live view,
    /// and records it in `prot_table`. Returns whether the OS accepted it.
    ///
    /// The span stays invalidated while the call is in flight, so a thread that
    /// already faulted on the new protection cannot match the old one and skip
    /// its own change. It also stays that way if the call fails, so that the
    /// next change is attempted instead of skipped.
    ///
    /// The caller holds `win_segments` exclusively, or shared together with the
    /// stripes covering the span.
    fn protect_span_locked(&self, start: u64, end: u64, prot: u32) -> bool {
        use windows_sys::Win32::System::Memory::VirtualProtect;

        self.prot_table.invalidate_range_locked(start, end);
        let mut old: u32 = 0;
        // SAFETY: `[base + start, base + end)` lies inside a single live view.
        let ok = unsafe {
            VirtualProtect(
                self.base.add(start as usize).cast(),
                (end - start) as usize,
                prot,
                &raw mut old,
            )
        };
        if ok == 0 {
            report_refusal("VirtualProtect", start, end - start);
            return false;
        }
        self.prot_table.set_range_locked(start, end, prot);
        self.count_protection_change(start, end);
        true
    }

    /// Gives `[start, end)` of a freshly mapped view its final protection
    /// `prot`, where the OS currently has it at `current`. Returns whether the OS
    /// accepted it.
    ///
    /// `current` is never recorded when it differs from `prot`: a concurrent
    /// `reprotect_span` asking for `current` would skip its change, only for
    /// `prot` to be applied afterward and stick.
    fn settle_protection_locked(&self, start: u64, end: u64, current: u32, prot: u32) -> bool {
        if current == prot {
            self.prot_table.set_range_locked(start, end, prot);
            true
        } else {
            self.protect_span_locked(start, end, prot)
        }
    }

    /// Reapplies `saved` protections across `[start, end)` after a surviving
    /// view is remapped as `PAGE_READWRITE`.
    fn restore_protections_locked(&self, saved: &SavedProtections, start: u64, end: u64) {
        use windows_sys::Win32::System::Memory::PAGE_READWRITE;

        for (run_s, run_e, prot) in saved.iter() {
            let sub_s = run_s.max(start);
            let sub_e = run_e.min(end);
            if sub_s < sub_e {
                self.settle_protection_locked(sub_s, sub_e, PAGE_READWRITE, prot);
            }
        }
    }

    /// Makes the pages `[start, end)` of a chunk view inaccessible, keeping the
    /// view itself. Returns whether the OS accepted it.
    ///
    /// The caller holds `win_segments` exclusively.
    fn hide_chunk_pages_locked(&self, start: u64, end: u64) -> bool {
        use windows_sys::Win32::System::Memory::PAGE_NOACCESS;

        let hidden = self.protect_span_locked(start, end, PAGE_NOACCESS);
        self.prot_table.invalidate_range_locked(start, end);
        hidden
    }

    /// Unmaps the pages of `[start, end)`, restoring placeholder holes (or
    /// `PAGE_NOACCESS` holes inside a `1 MiB` `WinChunk`) and adding their kernel
    /// pages to `unmapped`. The rest of a partially overlapped view keeps its
    /// contents and its per-page Win32 protections recorded in `prot_table`.
    ///
    /// If Windows refuses any view, rolls back every earlier view in `[start, end)`
    /// without releasing backing references or kernel page records, and returns
    /// `false`.
    ///
    /// The caller holds `win_segments` exclusively.
    #[allow(clippy::too_many_lines)]
    fn unmap_range_locked(
        &self,
        state: &mut WinMappingState,
        start: u64,
        end: u64,
        unmapped: &mut KPageList,
        deferred: &mut Deferred,
    ) -> bool {
        enum WinUnmappedPart {
            Chunk {
                cva: u64,
                prev_chunk: PageChunk,
                removed: bool,
                start: u64,
                end: u64,
                runs: Vec<MappedRun>,
                saved: SavedProtections,
            },
            View {
                view_start: u64,
                view_end: u64,
                pa: u64,
                start: u64,
                end: u64,
                runs: Vec<MappedRun>,
                saved: SavedProtections,
            },
        }

        let mut parts: Vec<WinUnmappedPart> = Vec::new();
        let mut cursor = start;
        let mut ok = true;
        while cursor < end {
            let Some((seg_start, seg)) = state
                .segments
                .range(..=cursor)
                .next_back()
                .map(|(&seg_start, &seg)| (seg_start, seg))
                .filter(|(_, seg)| seg.end > cursor)
            else {
                // Past the end of the reservation.
                break;
            };
            let part_end = seg.end.min(end);
            if let Some(pa) = seg.backing_pa {
                #[cfg(test)]
                if take_injected_unmap_failure() {
                    ok = false;
                    break;
                }
                if seg.is_chunk {
                    let Some(prev_chunk) = state.chunks.get(&seg_start).copied() else {
                        ok = false;
                        break;
                    };
                    let mut updated = prev_chunk;
                    updated.clear_live_range(
                        ((cursor - seg_start) / PAGE_SIZE) as usize,
                        ((part_end - seg_start) / PAGE_SIZE) as usize,
                    );
                    let removed_saved = if updated.live_count == 0 {
                        self.unmap_view_locked(&mut state.segments, seg_start)
                    } else {
                        None
                    };
                    let (removed, saved) = if let Some(saved) = removed_saved {
                        (true, saved)
                    } else {
                        let saved = self.take_protections_locked(cursor, part_end);
                        if !self.hide_chunk_pages_locked(cursor, part_end) {
                            for (s, e, prot) in saved.iter() {
                                self.prot_table.set_range_locked(s, e, prot);
                            }
                            ok = false;
                            break;
                        }
                        (false, saved)
                    };
                    let runs = self.take_mapped_runs_locked(cursor, part_end);
                    if removed {
                        state.chunks.remove(&seg_start);
                    } else {
                        state.chunks.insert(seg_start, updated);
                    }
                    parts.push(WinUnmappedPart::Chunk {
                        cva: seg_start,
                        prev_chunk,
                        removed,
                        start: cursor,
                        end: part_end,
                        runs,
                        saved,
                    });
                } else {
                    let Some(saved) = self.unmap_view_locked(&mut state.segments, seg_start) else {
                        ok = false;
                        break;
                    };
                    let runs = self.take_mapped_runs_locked(cursor, part_end);
                    parts.push(WinUnmappedPart::View {
                        view_start: seg_start,
                        view_end: seg.end,
                        pa,
                        start: cursor,
                        end: part_end,
                        runs,
                        saved,
                    });
                }
            }
            cursor = part_end;
        }

        if ok {
            let mut new_holes: Option<(u64, u64)> = None;
            for part in parts {
                match part {
                    WinUnmappedPart::Chunk {
                        cva,
                        prev_chunk,
                        removed,
                        runs,
                        ..
                    } => {
                        self.release_runs_locked(state, &runs, true, unmapped, deferred);
                        if removed {
                            state.retire_or_free_chunk_pa(prev_chunk.host_pa_base);
                            let first = new_holes.map_or(cva, |(first, _)| first);
                            new_holes = Some((first, cva + prev_chunk.size));
                        }
                    }
                    WinUnmappedPart::View {
                        view_start,
                        view_end,
                        pa,
                        start: part_start,
                        end: part_end,
                        runs,
                        saved,
                    } => {
                        self.release_runs_locked(state, &runs, false, unmapped, deferred);
                        for (rest_start, rest_end) in
                            [(view_start, part_start), (part_end, view_end)]
                        {
                            if rest_start < rest_end {
                                let rest_pa = pa + (rest_start - view_start);
                                self.remap_locked(
                                    state,
                                    (rest_start, rest_end),
                                    rest_pa,
                                    &saved,
                                    false,
                                    deferred,
                                );
                            }
                        }
                        let first = new_holes.map_or(view_start, |(first, _)| first);
                        new_holes = Some((first, view_end));
                    }
                }
            }
            if let Some((first, last)) = new_holes {
                self.coalesce_around_locked(&mut state.segments, first, last);
            }
            return true;
        }

        // Roll back the already-unmapped prefix so the reservation stays
        // consistent with the kernel page table on error.
        for part in parts.into_iter().rev() {
            match part {
                WinUnmappedPart::Chunk {
                    cva,
                    prev_chunk,
                    removed,
                    start: part_start,
                    end: part_end,
                    runs,
                    saved,
                } => {
                    if removed
                        && self
                            .map_into_placeholder_locked(
                                &mut state.segments,
                                cva,
                                cva + prev_chunk.size,
                                prev_chunk.host_pa_base,
                                true,
                            )
                            .is_ok()
                    {
                        let _ = self.hide_chunk_pages_locked(cva, cva + prev_chunk.size);
                    }
                    state.chunks.insert(cva, prev_chunk);
                    self.restore_mapped_runs_locked(&runs);
                    for run in &runs {
                        let _ = self.protect_span_locked(run.va, run.va + run.len(), HOST_PROT_RW);
                    }
                    for (run_s, run_e, prot) in saved.iter() {
                        let sub_s = run_s.max(part_start);
                        let sub_e = run_e.min(part_end);
                        if sub_s < sub_e {
                            let _ = self.protect_span_locked(sub_s, sub_e, prot);
                        }
                    }
                }
                WinUnmappedPart::View {
                    view_start,
                    view_end,
                    pa,
                    runs,
                    saved,
                    ..
                } => {
                    if self
                        .map_into_placeholder_locked(
                            &mut state.segments,
                            view_start,
                            view_end,
                            pa,
                            false,
                        )
                        .is_ok()
                    {
                        self.restore_protections_locked(&saved, view_start, view_end);
                    }
                    self.restore_mapped_runs_locked(&runs);
                }
            }
        }
        false
    }

    /// Maps freshly-allocated pages into coarsened `64 KiB..=1 MiB` `WinChunk`
    /// views, turning 99.6% of small `svcMapPhysicalMemory` commits into a
    /// single `VirtualProtect` call instead of splitting Windows VADs with
    /// `MapViewOfFile3`, while also supporting arbitrary 4 KiB-sized/fragmented
    /// allocations (such as `0x2f000` or `0x1b000` next to a `64 KiB`-aligned
    /// standalone view) that Windows `MapViewOfFile3` cannot map directly.
    #[allow(clippy::too_many_lines, clippy::significant_drop_tightening)]
    fn map_fresh(
        &self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        use windows_sys::Win32::System::Memory::PAGE_NOACCESS;

        let total_pages: u64 = page_list.nodes().iter().map(|n| n.pages_count).sum();
        if total_pages == 0 {
            return Ok(());
        }
        let total_len = total_pages.saturating_mul(PAGE_SIZE);
        let Some(va_end) = va.checked_add(total_len) else {
            return self.map(va, page_list, permission);
        };
        if va_end > self.size as u64 {
            return self.map(va, page_list, permission);
        }

        // Large (`>= 1 MiB`) mappings that are completely `64 KiB`-aligned in VA,
        // length, and physical runs map directly via `self.map` so multi-hundred-MiB
        // arenas do not consume the `8 GiB` chunk pool. Any unaligned or
        // sub-64 KiB-fragmented large mapping still goes through chunks below!
        if total_len >= WIN_CHUNK_SIZE
            && (va & (WIN_ALLOC_GRANULARITY - 1)) == 0
            && (total_len & (WIN_ALLOC_GRANULARITY - 1)) == 0
            && page_list.nodes().iter().all(|n| {
                (n.address & (WIN_ALLOC_GRANULARITY - 1)) == 0
                    && ((n.pages_count.saturating_mul(PAGE_SIZE)) & (WIN_ALLOC_GRANULARITY - 1))
                        == 0
            })
            && self.map(va, page_list, permission).is_ok()
        {
            return Ok(());
        }

        let prot = win_prot_of(permission);

        {
            let mut state = self.win_segments.write();

            // Plan all existing chunks and new `64 KiB..=1 MiB` chunks needed to
            // cover `[va, va_end)` on the stack (zero heap alloc for <= 4 chunks),
            // clamping preferred `1 MiB` slots to surrounding `64 KiB`-aligned
            // placeholder boundaries.
            let mut chunks_to_create: SpanList<(u64, u64, usize), 4> = SpanList::new();
            let mut covered_chunks: SpanList<(u64, u64, u64), 4> = SpanList::new();
            let mut cursor = va;
            while cursor < va_end {
                if let Some((cva, chunk)) = state.find_chunk(cursor) {
                    let c_end = cva + chunk.size;
                    if state.chunk_ext_refs(chunk.host_pa_base) > 0 {
                        drop(state);
                        return self.map(va, page_list, permission);
                    }
                    let sub_s = cursor;
                    let sub_e = va_end.min(c_end);
                    let lo = ((sub_s - cva) / PAGE_SIZE) as usize;
                    let hi = ((sub_e - cva) / PAGE_SIZE) as usize;
                    if chunk.live.any(lo, hi) {
                        drop(state);
                        return self.map(va, page_list, permission);
                    }
                    covered_chunks.push((cva, c_end, chunk.host_pa_base));
                    cursor = sub_e;
                } else {
                    let Some((&ph_start, &ph_seg)) = state.segments.range(..=cursor).next_back()
                    else {
                        drop(state);
                        return self.map(va, page_list, permission);
                    };
                    if ph_seg.backing_pa.is_some() {
                        drop(state);
                        return self.map(va, page_list, permission);
                    }
                    let g_start = cursor & !(WIN_ALLOC_GRANULARITY - 1);
                    let g_end = g_start.saturating_add(WIN_ALLOC_GRANULARITY);
                    let aligned_ph_start = ph_start.saturating_add(WIN_ALLOC_GRANULARITY - 1)
                        & !(WIN_ALLOC_GRANULARITY - 1);
                    let aligned_ph_end = ph_seg.end & !(WIN_ALLOC_GRANULARITY - 1);
                    if aligned_ph_start > g_start || aligned_ph_end < g_end {
                        drop(state);
                        return self.map(va, page_list, permission);
                    }
                    let pref_start = cursor & !(WIN_CHUNK_SIZE - 1);
                    let pref_end = pref_start.saturating_add(WIN_CHUNK_SIZE);
                    let c_start = pref_start.max(aligned_ph_start);
                    let c_end = pref_end.min(aligned_ph_end).min(self.size as u64);
                    debug_assert!(
                        c_start <= g_start
                            && c_end >= g_end
                            && (c_start & (WIN_ALLOC_GRANULARITY - 1)) == 0
                            && (c_end & (WIN_ALLOC_GRANULARITY - 1)) == 0
                    );
                    let covered_idx = covered_chunks.len();
                    chunks_to_create.push((c_start, c_end - c_start, covered_idx));
                    covered_chunks.push((c_start, c_end, 0));
                    cursor = va_end.min(c_end);
                }
            }

            // Materialize any missing chunk(s).
            let mut newly_created: SpanList<u64, 4> = SpanList::new();
            for (c_start, c_size, covered_idx) in chunks_to_create.iter() {
                let Some(host_pa_base) =
                    self.map_chunk_placeholder_locked(&mut state, c_start, c_size)
                else {
                    // Roll back any newly-created empty chunks before falling back.
                    self.rollback_win_chunks_locked(&mut state, &newly_created);
                    drop(state);
                    return self.map(va, page_list, permission);
                };
                covered_chunks.get_mut(covered_idx).2 = host_pa_base;
                newly_created.push(c_start);
            }

            // Single-pass leaf-hoisted check + insert into `kpa_to_host` BEFORE
            // flipping protections or publishing page tables, reusing stack
            // `covered_chunks` with zero redundant `BTreeMap::range` lookups.
            let kpa_inserted = {
                let kpa_to_host = &mut state.kpa_to_host;
                let mut cur_va = va;
                let mut chunk_idx = 0usize;
                let mut committed_pages = 0u64;
                let mut ok = true;
                'insert: for node in page_list.nodes() {
                    let mut rem = node.pages_count;
                    let mut kpa = node.address;
                    while rem > 0 {
                        while cur_va >= covered_chunks.get(chunk_idx).1 {
                            chunk_idx += 1;
                        }
                        let (cva, chunk_end, host_pa_base) = covered_chunks.get(chunk_idx);
                        let pages_in_chunk = ((chunk_end - cur_va) / PAGE_SIZE).min(rem);
                        let start_idx = ((cur_va - cva) / PAGE_SIZE) as usize;
                        let host_pa = host_pa_base + (start_idx as u64) * PAGE_SIZE;
                        if !kpa_to_host.try_insert_if_vacant_run(kpa, host_pa, pages_in_chunk) {
                            ok = false;
                            break 'insert;
                        }
                        committed_pages += pages_in_chunk;
                        kpa += pages_in_chunk * PAGE_SIZE;
                        cur_va += pages_in_chunk * PAGE_SIZE;
                        rem -= pages_in_chunk;
                    }
                }
                if !ok {
                    let mut to_rollback = committed_pages;
                    for rb_node in page_list.nodes() {
                        if to_rollback == 0 {
                            break;
                        }
                        let n = rb_node.pages_count.min(to_rollback);
                        kpa_to_host.remove_run(rb_node.address, n);
                        to_rollback -= n;
                    }
                }
                ok
            };
            if !kpa_inserted {
                self.rollback_win_chunks_locked(&mut state, &newly_created);
                drop(state);
                return self.map(va, page_list, permission);
            }

            // Flip protections on the live sub-range(s) inside the chunk(s),
            // leaving all unmapped VAs at `PAGE_NOACCESS`.
            let mut flipped_end = va;
            let flipped = covered_chunks.iter().all(|(c_start, c_end, _)| {
                flipped_end = va_end.min(c_end);
                self.settle_protection_locked(va.max(c_start), flipped_end, PAGE_NOACCESS, prot)
            });
            if !flipped {
                for (c_start, c_end, _) in covered_chunks.iter() {
                    if c_start < flipped_end {
                        self.hide_chunk_pages_locked(va.max(c_start), va_end.min(c_end));
                    }
                }
                for node in page_list.nodes() {
                    state.kpa_to_host.remove_run(node.address, node.pages_count);
                }
                self.rollback_win_chunks_locked(&mut state, &newly_created);
                drop(state);
                return self.map(va, page_list, permission);
            }
            for (c_start, c_end, host_pa_base) in covered_chunks.iter() {
                let host_pa = |va: u64| host_pa_base + (va - c_start);
                self.claim_backing(host_pa(va.max(c_start)), host_pa(va_end.min(c_end)));
            }

            // Record live bits once per chunk (reusing `covered_chunks`, zero
            // `BTreeMap::range_mut` scans) and publish `backing_table` /
            // `kpa_table` with L1 leaves hoisted once per 4 MiB leaf run.
            let _table_guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
            for (cva, c_end, host_pa_base) in covered_chunks.iter() {
                let sub_s = va.max(cva);
                let sub_e = va_end.min(c_end);
                let lo = ((sub_s - cva) / PAGE_SIZE) as usize;
                let hi = ((sub_e - cva) / PAGE_SIZE) as usize;
                let chunk = state
                    .chunks
                    .get_mut(&cva)
                    .expect("chunk materialized for covered_chunks entry");
                chunk.set_live_range(lo, hi);
                self.backing_table.set_contiguous_run_locked(
                    (sub_s / PAGE_SIZE) as usize,
                    host_pa_base + (sub_s - cva),
                    hi - lo,
                );
            }
            let mut cur_va_page = (va / PAGE_SIZE) as usize;
            for node in page_list.nodes() {
                let pages = node.pages_count as usize;
                self.kpa_table
                    .set_contiguous_run_locked(cur_va_page, node.address, pages);
                cur_va_page += pages;
            }
            self.cpu_remap_gen.fetch_add(1, Ordering::Release);
        }

        self.notify_mapping(va, total_len, true);
        Ok(())
    }

    /// Rolls back newly materialized empty `WinChunk` views when `map_fresh`
    /// falls back to `self.map(...)`.
    fn rollback_win_chunks_locked(
        &self,
        state: &mut WinMappingState,
        newly_created: &SpanList<u64, 4>,
    ) {
        for cva in newly_created.iter() {
            if self.unmap_view_locked(&mut state.segments, cva).is_none() {
                continue;
            }
            if let Some(chunk) = state.chunks.remove(&cva) {
                self.coalesce_around_locked(&mut state.segments, cva, cva + chunk.size);
                state.retire_or_free_chunk_pa(chunk.host_pa_base);
            }
        }
    }

    /// Maps the physical pages of `page_list` at virtual address `va`, with the
    /// given protection.
    fn map(
        &self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let mapped_len = page_list.pages_count().saturating_mul(PAGE_SIZE);
        if mapped_len == 0 {
            return Ok(());
        }
        self.scrub_ahead(page_list);
        let mut deferred = Deferred::default();
        let result = self.map_locked(
            &mut self.win_segments.write(),
            (va, va + mapped_len),
            page_list,
            win_prot_of(permission),
            &mut deferred,
        );
        if result.is_ok() {
            self.notify_mapping(va, mapped_len, true);
        }
        self.finish(deferred);
        result
    }

    /// [`Self::map`] for the guest range `(va, end)`, with `win_segments` held
    /// exclusively.
    fn map_locked(
        &self,
        state: &mut WinMappingState,
        (va, end): (u64, u64),
        page_list: &KPageList,
        prot: u32,
        deferred: &mut Deferred,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        use ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY;
        use windows_sys::Win32::System::Memory::PAGE_READWRITE;

        // Demote any chunk overlapping the range into standalone views before
        // replacing pages.
        let demoted = self.demote_chunks_in_range_locked(state, va, end, deferred);

        // The new references come first, in case a page is mapped over itself.
        let views = Self::acquire_views_locked(state, va, page_list);
        let vacated =
            demoted && self.unmap_range_locked(state, va, end, &mut KPageList::new(), deferred);

        let mut result = if vacated { Ok(()) } else { Err(OUT_OF_MEMORY) };
        let mut mapped_end = va;
        for view in &views {
            if result.is_err() {
                break;
            }
            let view_end = view.va + view.len();
            result = self.map_into_placeholder_locked(
                &mut state.segments,
                view.va,
                view_end,
                view.host_pa,
                false,
            );
            if result.is_ok() {
                mapped_end = view_end;
                if !self.settle_protection_locked(view.va, view_end, PAGE_READWRITE, prot) {
                    result = Err(OUT_OF_MEMORY);
                }
            }
        }
        if result.is_ok() {
            self.publish_views_locked(va, &views, page_list);
        } else {
            self.unmap_range_locked(state, va, mapped_end, &mut KPageList::new(), deferred);
            self.release_views_locked(state, &views, page_list, deferred);
        }
        self.cpu_remap_gen.fetch_add(1, Ordering::Release);
        result
    }

    /// Changes the protection of `pages_count` pages at `va`.
    fn reprotect(
        &self,
        va: u64,
        pages_count: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let outcome = self.reprotect_span(va, pages_count as usize * PAGE, win_prot_of(permission));
        let byte_len = pages_count.saturating_mul(PAGE_SIZE);
        if byte_len > 0 && permission.contains(KMemoryPermission::WRITE) {
            self.notify_mapping(va, byte_len, true);
        }
        if outcome.refused {
            return Err(ryujinx_horizon_common::kernel_result::OUT_OF_RESOURCE);
        }
        Ok(())
    }

    /// Lets Windows reclaim the memory of the unused backing range
    /// `[start, end)`, whose contents are undefined from now on. Returns how many
    /// bytes it accepted.
    ///
    /// The pages keep their commit charge, which Windows cannot take back from a
    /// part of a section, but neither occupy RAM nor get written to the page file.
    fn discard_backing(&self, start: u64, end: u64) -> u64 {
        use windows_sys::Win32::System::Memory::{
            MEM_RESET, PAGE_READWRITE, VirtualAlloc, VirtualUnlock,
        };

        let len = (end - start) as usize;
        // SAFETY: the range lies within the linear view of the section, and
        // nothing needs its contents anymore.
        let reset = unsafe {
            VirtualAlloc(
                self.backing_base.add(start as usize).cast(),
                len,
                MEM_RESET,
                PAGE_READWRITE,
            )
        };
        if reset.is_null() {
            report_refusal("VirtualAlloc(MEM_RESET)", start, end - start);
            return 0;
        }
        // Unlocking pages that are not locked drops them from the working set. It
        // also reports them as an error, which is expected.
        // SAFETY: as above, and it leaves the pages mapped.
        unsafe {
            VirtualUnlock(self.backing_base.add(start as usize).cast(), len);
        }
        end - start
    }

    /// Changes the Win32 protection of all mapped views intersecting the
    /// page-aligned span covering `[va, va + len)`. Unmapped holes inside
    /// `1 MiB` `WinChunk` views always remain `PAGE_NOACCESS`.
    ///
    /// Runs that already carry `prot` are skipped.
    ///
    /// Guest write faults and GPU reprotect batches both land here, so calls for
    /// different `1 MiB` slots run in parallel, and a call that would change
    /// nothing returns without taking a lock. A page only matches the table
    /// before a concurrent change to it starts or after it finished, so skipping
    /// it has the same effect on that page as running before or after the change.
    #[allow(clippy::significant_drop_tightening)]
    fn reprotect_span(&self, va: u64, len: usize, prot: u32) -> ReprotectOutcome {
        let Some((req_start, req_end)) = self.page_span(va, len) else {
            return ReprotectOutcome::default();
        };
        if self.prot_table.is_range_prot(req_start, req_end, prot) {
            return ReprotectOutcome::default();
        }

        let state = self.win_segments.read();
        let _stripes = self.lock_prot_stripes(req_start, req_end);
        let mut outcome = ReprotectOutcome::default();
        let mut protect = |start: u64, end: u64| {
            if !self.prot_table.is_range_prot(start, end, prot) {
                REPROTECT_SYSCALLS.fetch_add(1, Ordering::Relaxed);
                let applied = self.protect_span_locked(start, end, prot);
                outcome.changed |= applied;
                outcome.refused |= !applied;
            }
        };
        // Another thread may have finished the same change in the meantime, which
        // leaves no differing runs. Bridge intermediate already-matching gaps up
        // to `MAX_REPROTECT_BRIDGED_GAP_PAGES` (1 MiB) so coalesced
        // `ReprotectBatch` spans execute as one `VirtualProtect` per mapped run
        // while `WinChunk::for_each_live_run` still excludes unmapped holes.
        self.prot_table.for_each_differing_run_bridged(
            req_start,
            req_end,
            prot,
            MAX_REPROTECT_BRIDGED_GAP_PAGES,
            |run_start, run_end| {
                let first_key = state
                    .segments
                    .range(..=run_start)
                    .next_back()
                    .map_or(run_start, |(&k, _)| k);
                for (&s, seg) in state.segments.range(first_key..run_end) {
                    let sub_s = s.max(run_start);
                    let sub_e = seg.end.min(run_end);
                    if seg.backing_pa.is_none() || sub_s >= sub_e {
                        continue;
                    }
                    if !seg.is_chunk {
                        protect(sub_s, sub_e);
                    } else if let Some(chunk) = state.chunks.get(&s) {
                        let lo = ((sub_s - s) / PAGE_SIZE) as usize;
                        let hi = ((sub_e - s) / PAGE_SIZE) as usize;
                        chunk.for_each_live_run(lo, hi, |r_lo, r_hi| {
                            protect(s + (r_lo as u64) * PAGE_SIZE, s + (r_hi as u64) * PAGE_SIZE);
                        });
                    }
                }
            },
        );
        outcome
    }
}

impl HostReservation {
    /// Page-aligned span covering `[va, va + len)`, clipped to the reservation, or
    /// `None` if that leaves nothing.
    fn page_span(&self, va: u64, len: usize) -> Option<(u64, u64)> {
        if len == 0 {
            return None;
        }
        let start = va & !(PAGE_SIZE - 1);
        let end = va
            .saturating_add(len as u64)
            .saturating_add(PAGE_SIZE - 1)
            .min(self.size as u64)
            & !(PAGE_SIZE - 1);
        (start < end).then_some((start, end))
    }

    /// Locks every stripe covering the non-empty span `[start, end)`.
    ///
    /// Going through the stripes by index takes each at most once and always in
    /// ascending order, so overlapping spans cannot deadlock.
    fn lock_prot_stripes(
        &self,
        start: u64,
        end: u64,
    ) -> [Option<parking_lot::MutexGuard<'_, ()>>; PROT_STRIPE_COUNT] {
        let mask = prot_stripe_mask(start, end);
        std::array::from_fn(|i| ((mask >> i) & 1 != 0).then(|| self.prot_stripes[i].lock()))
    }

    /// Counts a finished protection change of the non-empty span `[start, end)`.
    fn count_protection_change(&self, start: u64, end: u64) {
        let mut stripes = prot_stripe_mask(start, end);
        while stripes != 0 {
            self.prot_changes[stripes.trailing_zeros() as usize].fetch_add(1, Ordering::Release);
            stripes &= stripes - 1;
        }
    }

    /// What a fault at `va` depends on. Another fault with an equal site means
    /// that handling the first one did not help.
    fn fault_site(&self, va: u64) -> FaultSite {
        let stripe = (va >> PROT_STRIPE_SHIFT) as usize % PROT_STRIPE_COUNT;
        FaultSite {
            base: self.base as usize,
            page: va / PAGE_SIZE,
            mappings: self.cpu_remap_generation(),
            protections: self.prot_changes[stripe].load(Ordering::Acquire),
        }
    }

    /// Changes the protection of the span covering `[va, va + len)` on behalf of
    /// [`GuestMemoryView::reprotect`], and keeps the calling thread from handling
    /// the same fault forever (see [`FaultRetries`]).
    fn reprotect_guarded(&self, va: u64, len: usize, prot: HostProt) -> bool {
        let changed = self.reprotect_span(va, len, prot).changed;
        // Taking access away is no attempt to resolve a fault.
        if changed || prot == HOST_PROT_NONE {
            if changed {
                FAULT_RETRIES.set(FaultRetries::default());
            }
            return changed;
        }

        let mut retries = FAULT_RETRIES.get();
        let verdict = retries.record(self.fault_site(va));
        let mut reapplied = false;
        match verdict {
            FaultVerdict::Retry => {}
            FaultVerdict::Force => {
                reapplied = self.reapply_protection(va, len, prot);
                // The call above is no reason to start over.
                retries.site = Some(self.fault_site(va));
            }
            FaultVerdict::GiveUp => {
                if retries.attempts == MAX_FAULT_RETRIES + 1 {
                    tracing::warn!(
                        address = format_args!("{va:#x}"),
                        len = format_args!("{len:#x}"),
                        mapped = self.is_mapped(va),
                        attempts = retries.attempts,
                        "changing the protection of a guest page does not resolve its faults"
                    );
                }
            }
        }
        FAULT_RETRIES.set(retries);
        reapplied
    }

    /// Applies `prot` to the span covering `[va, va + len)` even where it is
    /// recorded already. Returns whether the OS accepted it for any page.
    fn reapply_protection(&self, va: u64, len: usize, prot: HostProt) -> bool {
        if let Some((start, end)) = self.page_span(va, len) {
            let _mappings = self.mapping_lock().write();
            self.prot_table.invalidate_range_locked(start, end);
        }
        self.reprotect_span(va, len, prot).changed
    }

    /// The lock that keeps the mapped views in place.
    const fn mapping_lock(&self) -> &parking_lot::RwLock<MappingState> {
        #[cfg(unix)]
        {
            &self.unix_mappings
        }
        #[cfg(windows)]
        {
            &self.win_segments
        }
    }

    /// Returns the recorded protections of `[start, end)` and invalidates the
    /// span, ahead of unmapping the view it lies in.
    fn take_protections_locked(&self, start: u64, end: u64) -> SavedProtections {
        let mut saved = SavedProtections::new();
        self.prot_table
            .for_each_known_run(start, end, |run_s, run_e, prot| {
                saved.push((run_s, run_e, prot));
            });
        self.prot_table.invalidate_range_locked(start, end);
        saved
    }

    /// Restores `backing_table` and `kpa_table` entries cleared by
    /// [`Self::take_mapped_runs_locked`].
    ///
    /// The caller holds the mapping lock exclusively.
    fn restore_mapped_runs_locked(&self, runs: &[MappedRun]) {
        let _table_guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
        for run in runs {
            let start_page = (run.va / PAGE_SIZE) as usize;
            let pages = run.pages as usize;
            self.backing_table
                .set_contiguous_run_locked(start_page, run.host_pa, pages);
            self.kpa_table
                .set_contiguous_run_locked(start_page, run.kpa, pages);
        }
    }

    /// Unmaps `pages_count` pages at `va` and returns the kernel physical page
    /// runs that backed the range.
    ///
    /// If the OS refuses to unmap any part of the range, rolls back any earlier
    /// unmapped prefix so the reservation stays consistent with kernel page-table
    /// bookkeeping before returning an error.
    #[allow(clippy::significant_drop_tightening)]
    fn unmap(
        &self,
        va: u64,
        pages_count: u64,
    ) -> Result<KPageList, ryujinx_horizon_common::Result> {
        let mut unmapped = KPageList::new();
        let byte_len = pages_count.saturating_mul(PAGE_SIZE);
        if byte_len == 0 {
            return Ok(unmapped);
        }
        let end = va.saturating_add(byte_len);
        let mut deferred = Deferred::default();
        let ok = {
            let mut state = self.mapping_lock().write();
            let ok = self.unmap_range_locked(&mut state, va, end, &mut unmapped, &mut deferred);
            self.cpu_remap_gen.fetch_add(1, Ordering::Release);
            ok
        };
        if !ok {
            return Err(ryujinx_horizon_common::kernel_result::OUT_OF_RESOURCE);
        }
        self.notify_mapping(va, byte_len, false);
        self.finish(deferred);
        Ok(unmapped)
    }

    /// Clears the table entries of `[start, end)` and returns them as maximal
    /// runs.
    ///
    /// The caller holds the mapping lock exclusively.
    fn take_mapped_runs_locked(&self, start: u64, end: u64) -> Vec<MappedRun> {
        let mut runs: Vec<MappedRun> = Vec::new();
        let end_page = (end / PAGE_SIZE) as usize;
        let mut page = (start / PAGE_SIZE) as usize;
        let _table_guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
        while page < end_page {
            let leaf_end = ((page | BACKING_L2_MASK) + 1).min(end_page);
            if let (Some(hosts), Some(kpas)) = (
                self.backing_table.leaf_entries(page, leaf_end),
                self.kpa_table.leaf_entries(page, leaf_end),
            ) {
                for (i, (host_entry, kpa_entry)) in hosts.iter().zip(kpas).enumerate() {
                    let host_pa = host_entry.load(Ordering::Relaxed);
                    if host_pa == UNMAPPED_PA {
                        continue;
                    }
                    let kpa = kpa_entry.load(Ordering::Relaxed);
                    host_entry.store(UNMAPPED_PA, Ordering::Release);
                    kpa_entry.store(UNMAPPED_PA, Ordering::Release);

                    let va = (page + i) as u64 * PAGE_SIZE;
                    match runs.last_mut() {
                        Some(run)
                            if run.va + run.len() == va
                                && run.host_pa + run.len() == host_pa
                                && run.kpa + run.len() == kpa =>
                        {
                            run.pages += 1;
                        }
                        _ => runs.push(MappedRun {
                            va,
                            host_pa,
                            kpa,
                            pages: 1,
                        }),
                    }
                }
            }
            page = leaf_end;
        }
        runs
    }

    /// Drops the references of `runs`, which are no longer mapped, and adds their
    /// kernel pages to `unmapped`. `in_chunk` says that they were pages of an
    /// active chunk, which hold no external reference to it.
    ///
    /// The caller holds the mapping lock exclusively.
    fn release_runs_locked(
        &self,
        state: &mut MappingState,
        runs: &[MappedRun],
        in_chunk: bool,
        unmapped: &mut KPageList,
        deferred: &mut Deferred,
    ) {
        for run in runs {
            unmapped.add_range(run.kpa, run.pages);
            // Other pages keep their contents until the kernel frees them.
            if run.host_pa < state.chunk_pool_base {
                continue;
            }
            state
                .kpa_to_host
                .release_run(run.kpa, run.pages, |start, end| {
                    self.mark_freed(start, end, &mut deferred.freed);
                });
            if !in_chunk {
                state.drop_chunk_ext_refs(run.host_pa, run.host_pa + run.len());
            }
        }
    }

    /// Plans standalone views of the pages in `page_list` from `va` on, taking a
    /// reference to those backed by a chunk so that `svcMapMemory` aliases share
    /// the exact same host page.
    ///
    /// The caller holds the mapping lock exclusively.
    fn acquire_views_locked(
        state: &mut MappingState,
        va: u64,
        page_list: &KPageList,
    ) -> Vec<HostView> {
        let mut views: Vec<HostView> = Vec::new();
        let mut va = va;
        for node in page_list.nodes() {
            let mut kpa = node.address;
            state
                .kpa_to_host
                .acquire_runs(node.address, node.pages_count, |chunk_pa, pages| {
                    let len = pages * PAGE_SIZE;
                    if let Some(start) = chunk_pa {
                        add_chunk_ext_refs(&mut state.chunk_host_allocs, start, start + len);
                    }
                    let host_pa = chunk_pa.unwrap_or(kpa);
                    match views.last_mut() {
                        Some(view) if view.host_pa + view.len() == host_pa => view.pages += pages,
                        _ => views.push(HostView { va, host_pa, pages }),
                    }
                    kpa += len;
                    va += len;
                });
        }
        views
    }

    /// Takes back [`Self::acquire_views_locked`].
    fn release_views_locked(
        &self,
        state: &mut MappingState,
        views: &[HostView],
        page_list: &KPageList,
        deferred: &mut Deferred,
    ) {
        for node in page_list.nodes() {
            state
                .kpa_to_host
                .release_run(node.address, node.pages_count, |start, end| {
                    self.mark_freed(start, end, &mut deferred.freed);
                });
        }
        for view in views {
            state.drop_chunk_ext_refs(view.host_pa, view.host_pa + view.len());
        }
    }

    /// Prepares the backing of `views`, which are mapped from `va` on, and records
    /// them in the page tables.
    ///
    /// The caller holds the mapping lock exclusively.
    fn publish_views_locked(&self, va: u64, views: &[HostView], page_list: &KPageList) {
        for view in views {
            self.claim_backing(view.host_pa, view.host_pa + view.len());
        }
        let _table_guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
        for view in views {
            self.backing_table.set_contiguous_run_locked(
                (view.va / PAGE_SIZE) as usize,
                view.host_pa,
                view.pages as usize,
            );
        }
        let mut page = (va / PAGE_SIZE) as usize;
        for node in page_list.nodes() {
            let pages = node.pages_count as usize;
            self.kpa_table
                .set_contiguous_run_locked(page, node.address, pages);
            page += pages;
        }
    }

    /// Calls `f(slab, base, lo, hi)` for every slab that the backing range
    /// `[start, end)` overlaps, with its lock held. `base` is where the slab
    /// starts and `lo..hi` are its pages inside the range.
    fn for_each_slab(
        &self,
        start: u64,
        end: u64,
        mut f: impl FnMut(&mut Option<Box<DramSlab>>, u64, usize, usize),
    ) {
        let end = end.min(self.backing_size as u64);
        let mut cursor = start;
        while cursor < end {
            let base = cursor & !(DRAM_SLAB_SIZE - 1);
            let part_end = end.min(base + DRAM_SLAB_SIZE);
            f(
                &mut self.dram_slabs[(base / DRAM_SLAB_SIZE) as usize].lock(),
                base,
                ((cursor - base) / PAGE_SIZE) as usize,
                ((part_end - base) / PAGE_SIZE) as usize,
            );
            cursor = part_end;
        }
    }

    /// Hands the backing range `[start, end)` to the guest: pages that were freed
    /// before read as zero, and those already in use keep their contents.
    ///
    /// The range must be mapped and committed, but not yet published.
    fn claim_backing(&self, start: u64, end: u64) {
        self.for_each_slab(start, end, |slab, base, lo, hi| {
            let slab = slab.get_or_insert_default();
            self.scrub_pages(slab, base, lo, hi);
            slab.zeroed.remove(lo, hi);
            slab.touched.insert(lo, hi);
        });
    }

    /// Zeroes the freed pages of `page_list` that [`Self::claim_backing`] would
    /// otherwise have to zero with the mapping lock held.
    fn scrub_ahead(&self, page_list: &KPageList) {
        let mut reused = Vec::new();
        for node in page_list.nodes() {
            let end = node
                .address
                .saturating_add(node.pages_count.saturating_mul(PAGE_SIZE));
            self.for_each_slab(node.address, end, |slab, base, lo, hi| {
                if let Some(slab) = slab {
                    slab.stale.for_each_run(lo, hi, |lo, hi| {
                        push_range(
                            &mut reused,
                            base + lo as u64 * PAGE_SIZE,
                            base + hi as u64 * PAGE_SIZE,
                        );
                    });
                }
            });
        }
        if reused.is_empty() {
            return;
        }

        // Pages that live in a chunk do not use the ones at their own address.
        let mut needed = Vec::with_capacity(reused.len());
        {
            let state = self.mapping_lock().read();
            for (start, end) in reused {
                for kpa in (start..end).step_by(PAGE) {
                    if !state.kpa_to_host.contains_key(kpa) {
                        push_range(&mut needed, kpa, kpa + PAGE_SIZE);
                    }
                }
            }
        }
        for (start, end) in needed {
            self.for_each_slab(start, end, |slab, base, lo, hi| {
                if let Some(slab) = slab {
                    self.scrub_pages(slab, base, lo, hi);
                }
            });
        }
    }

    /// Zeroes the stale ones among the pages `lo..hi` of the slab at `base`.
    fn scrub_pages(&self, slab: &mut DramSlab, base: u64, lo: usize, hi: usize) {
        let stale = slab.stale;
        stale.for_each_run(lo, hi, |lo, hi| {
            let len = (hi - lo) * PAGE;
            // SAFETY: the pages lie within the linear view of the backing object.
            // They were in use before, so they are committed, and nothing else
            // accesses them until they are claimed under the slab lock.
            unsafe {
                self.backing_base
                    .add(base as usize + lo * PAGE)
                    .write_bytes(0, len);
            }
            self.scrubbed_bytes.fetch_add(len as u64, Ordering::Relaxed);
            slab.stale.remove(lo, hi);
            slab.zeroed.insert(lo, hi);
        });
    }

    /// Gives the memory of the unused pages `lo..hi` of the slab at `base` back to
    /// the OS.
    fn discard_pages(&self, slab: &mut DramSlab, base: u64, lo: usize, hi: usize) {
        let bytes =
            self.discard_backing(base + lo as u64 * PAGE_SIZE, base + hi as u64 * PAGE_SIZE);
        if bytes == 0 {
            return;
        }
        self.decommitted_bytes.fetch_add(bytes, Ordering::Relaxed);
        slab.zeroed.remove(lo, hi);
        if DISCARD_ZEROES {
            slab.stale.remove(lo, hi);
        } else {
            slab.stale.insert(lo, hi);
        }
    }

    /// Marks the used pages of the backing range `[start, end)` as free, adding
    /// them to `freed` for [`Self::finish`].
    fn mark_freed(&self, start: u64, end: u64, freed: &mut Vec<(u64, u64)>) {
        self.for_each_slab(start, end, |slab, base, lo, hi| {
            let Some(slab) = slab else {
                return;
            };
            let touched = slab.touched;
            touched.for_each_run(lo, hi, |lo, hi| {
                slab.touched.remove(lo, hi);
                slab.stale.insert(lo, hi);
                push_range(
                    freed,
                    base + lo as u64 * PAGE_SIZE,
                    base + hi as u64 * PAGE_SIZE,
                );
            });
        });
    }

    /// Completes a change of the mappings once the mapping lock is released:
    /// reports the lost pages to the observers and hands the memory of the freed
    /// ones that were not claimed again back to the OS.
    ///
    /// Pages the GPU imported stay in place and are zeroed right away instead.
    fn finish(&self, deferred: Deferred) {
        #[cfg(windows)]
        for &(start, end) in &deferred.lost {
            self.notify_mapping(start, end - start, false);
        }

        let mut freed = deferred.freed;
        freed.sort_unstable();
        let mut runs = Vec::with_capacity(freed.len());
        for (start, end) in freed {
            push_range(&mut runs, start, end);
        }
        for (start, end) in runs {
            self.for_each_slab(start, end, |slab, base, lo, hi| {
                let Some(slab) = slab else {
                    return;
                };
                if slab.pins > 0 {
                    self.scrub_pages(slab, base, lo, hi);
                    return;
                }
                let stale = slab.stale;
                stale.for_each_run(lo, hi, |lo, hi| self.discard_pages(slab, base, lo, hi));
            });
        }
    }

    /// Takes back the memory of `pages_count` pages at physical address `pa`,
    /// which the kernel has freed. They read as zero once they are mapped again.
    fn decommit_physical(&self, pa: u64, pages_count: u64) {
        let Some(end) = pages_count
            .checked_mul(PAGE_SIZE)
            .and_then(|len| pa.checked_add(len))
        else {
            return;
        };
        let mut deferred = Deferred::default();
        self.mark_freed(pa, end, &mut deferred.freed);
        self.finish(deferred);
    }

    /// Records a GPU import of the backing range `[start, end)`, which keeps the
    /// memory of every slab it overlaps in place.
    fn pin_slabs(&self, start: u64, end: u64) {
        self.for_each_slab(start, end, |slab, _, lo, hi| {
            let slab = slab.get_or_insert_default();
            slab.pins = slab.pins.saturating_add(1);
            // The import brings in the pages that were not there yet.
            let mut absent = SlabPages::default();
            absent.insert(lo, hi);
            for present in [slab.touched, slab.stale] {
                present.for_each_run(lo, hi, |lo, hi| {
                    absent.remove(lo, hi);
                });
            }
            absent.for_each_run(lo, hi, |lo, hi| {
                slab.zeroed.insert(lo, hi);
            });
        });
    }

    /// Takes back one [`Self::pin_slabs`] of the same range. A slab without any
    /// other import gives up the memory of its unused pages.
    ///
    /// Returns `false` without doing anything if there was no such import.
    fn unpin_slabs(&self, start: u64, end: u64) -> bool {
        if start >= end || end > self.backing_size as u64 {
            return false;
        }
        let first = (start / DRAM_SLAB_SIZE) as usize;
        let last = ((end - 1) / DRAM_SLAB_SIZE) as usize;
        // Nothing else holds more than one of these locks at a time.
        let mut slabs: Vec<_> = self.dram_slabs[first..=last]
            .iter()
            .map(|slab| slab.lock())
            .collect();
        if slabs
            .iter()
            .any(|slab| slab.as_ref().is_none_or(|slab| slab.pins == 0))
        {
            return false;
        }
        for (index, slab) in (first..).zip(&mut slabs) {
            let Some(slab) = slab.as_mut() else {
                continue;
            };
            slab.pins -= 1;
            if slab.pins == 0 {
                let zeroed = slab.zeroed;
                zeroed.for_each_run(0, DRAM_SLAB_PAGES, |lo, hi| {
                    self.discard_pages(slab, index as u64 * DRAM_SLAB_SIZE, lo, hi);
                });
            }
        }
        true
    }

    /// Register an observer notified whenever guest virtual memory is mapped,
    /// unmapped, or reprotected by the kernel page table.
    fn register_mapping_observer(&self, observer: &Arc<MappingObserver>) {
        if self
            .primary_mapping_observer
            .set(Arc::downgrade(observer))
            .is_ok()
        {
            self.has_mapping_observers.store(true, Ordering::Release);
            return;
        }
        let mut observers = self
            .mapping_observers
            .lock()
            .expect("mapping_observers poisoned");
        observers.retain(|w| w.strong_count() > 0);
        observers.push(Arc::downgrade(observer));
        drop(observers);
        self.has_extra_mapping_observers
            .store(true, Ordering::Release);
        self.has_mapping_observers.store(true, Ordering::Release);
    }

    /// Notify registered observers of a mapping or permission change without
    /// holding any reservation lock (avoiding AB-BA inversions with
    /// `MemoryTracking`). Short-circuits on a single atomic load when no
    /// observers are registered, and uses the lock-free `OnceLock` primary slot
    /// on the hot path (zero mutex lock, zero heap allocation).
    #[inline]
    fn notify_mapping(&self, va: u64, size: u64, mapped: bool) {
        if size == 0 || !self.has_mapping_observers.load(Ordering::Acquire) {
            return;
        }
        if let Some(obs) = self.primary_mapping_observer.get().and_then(Weak::upgrade) {
            obs(va, size, mapped);
        }
        if !self.has_extra_mapping_observers.load(Ordering::Acquire) {
            return;
        }
        self.notify_extra_mapping_observers(va, size, mapped);
    }

    fn notify_extra_mapping_observers(&self, va: u64, size: u64, mapped: bool) {
        let live: Vec<Arc<MappingObserver>> = {
            let mut observers = self
                .mapping_observers
                .lock()
                .expect("mapping_observers poisoned");
            let mut upgraded = Vec::with_capacity(observers.len());
            observers.retain(|w| {
                w.upgrade().is_some_and(|obs| {
                    upgraded.push(obs);
                    true
                })
            });
            if observers.is_empty() {
                self.has_extra_mapping_observers
                    .store(false, Ordering::Release);
            }
            drop(observers);
            upgraded
        };
        for obs in live {
            obs(va, size, mapped);
        }
    }
    /// Monotonic generation incremented after every `backing_table` map/unmap
    /// mutation (`>= 1`).
    #[inline]
    fn cpu_remap_generation(&self) -> u64 {
        self.cpu_remap_gen.load(Ordering::Acquire)
    }

    /// JIT `NativeContext` memory base: guest VA `va` is reached at `base + va`.
    fn native_memory_base(&self) -> u64 {
        self.base as u64
    }

    const fn contains(&self, va: u64) -> bool {
        (va as usize) < self.size
    }

    /// Host pointer for guest address `va` (caller ensures it is mapped).
    const fn host_ptr(&self, va: u64) -> *mut u8 {
        // SAFETY: `va` is within the reservation.
        unsafe { self.base.add(va as usize) }
    }

    /// Recovers the kernel physical page runs backing `[va, va + pages_count * page)`.
    fn get_physical_regions(&self, va: u64, pages_count: u64) -> KPageList {
        let mut list = KPageList::new();
        let base_page = (va / PAGE_SIZE) as usize;
        for i in 0..pages_count as usize {
            let pa = self.kpa_table.get_page(base_page + i);
            if pa != UNMAPPED_PA {
                list.add_range(pa, 1);
            }
        }
        list
    }

    /// `true` if `va`'s page is currently mapped.
    #[inline]
    fn is_mapped(&self, va: u64) -> bool {
        self.contains(va) && self.backing_table.get_page((va / PAGE_SIZE) as usize) != UNMAPPED_PA
    }
}

#[cfg(windows)]
impl HostReservation {
    /// Sparse-hole check is only needed for Linux `memfd` (`MAP_SHARED`).
    #[allow(clippy::unused_self)]
    const fn backing_range_has_hole(&self, _pa: u64, _len: usize) -> bool {
        false
    }

    /// Sparse-data check is only needed for Linux `memfd` (`MAP_SHARED`).
    #[allow(clippy::unused_self)]
    const fn backing_range_has_data(&self, _pa: u64, _len: usize) -> bool {
        true
    }
}

/// Fast 8-byte-word zero check over a host byte slice (exits immediately on
/// the first non-zero word so non-zero multi-page writes pay negligible cost).
#[cfg(target_os = "linux")]
#[inline]
fn slice_is_all_zero(src: &[u8]) -> bool {
    let mut chunks = src.chunks_exact(8);
    for chunk in chunks.by_ref() {
        if u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]) != 0
        {
            return false;
        }
    }
    chunks.remainder().iter().all(|&b| b == 0)
}

/// Lock-free atomic zero-scan over `[ptr, ptr + len)` in the unprotected
/// linear DRAM backing view.
///
/// # Safety
/// `[ptr, ptr + len)` must lie within a live mapped backing range.
#[inline]
unsafe fn raw_slice_is_zero_atomic(mut ptr: *const u8, mut len: usize) -> bool {
    use std::sync::atomic::{AtomicU8, AtomicU64};
    // Align `ptr` to 8 bytes via relaxed `AtomicU8` loads.
    while len > 0 && ((ptr as usize) & 7) != 0 {
        // SAFETY: `ptr` lies within a committed backing run.
        let b = unsafe { (*ptr.cast::<AtomicU8>()).load(Ordering::Relaxed) };
        if b != 0 {
            return false;
        }
        // SAFETY: advancing within `[ptr, ptr + len)`.
        ptr = unsafe { ptr.add(1) };
        len -= 1;
    }
    // 64-byte unrolled relaxed `AtomicU64` scan (8 words / cache line).
    while len >= 64 {
        // SAFETY: `ptr` is 8-byte aligned with at least 64 committed bytes.
        #[allow(clippy::cast_ptr_alignment)]
        let p = ptr.cast::<AtomicU64>();
        let w = unsafe {
            (*p).load(Ordering::Relaxed)
                | (*p.add(1)).load(Ordering::Relaxed)
                | (*p.add(2)).load(Ordering::Relaxed)
                | (*p.add(3)).load(Ordering::Relaxed)
                | (*p.add(4)).load(Ordering::Relaxed)
                | (*p.add(5)).load(Ordering::Relaxed)
                | (*p.add(6)).load(Ordering::Relaxed)
                | (*p.add(7)).load(Ordering::Relaxed)
        };
        if w != 0 {
            return false;
        }
        // SAFETY: advancing within `[ptr, ptr + len)`.
        ptr = unsafe { ptr.add(64) };
        len -= 64;
    }
    while len >= 8 {
        // SAFETY: `ptr` is 8-byte aligned with at least 8 committed bytes.
        #[allow(clippy::cast_ptr_alignment)]
        let w = unsafe { (*ptr.cast::<AtomicU64>()).load(Ordering::Relaxed) };
        if w != 0 {
            return false;
        }
        // SAFETY: advancing within `[ptr, ptr + len)`.
        ptr = unsafe { ptr.add(8) };
        len -= 8;
    }
    while len > 0 {
        // SAFETY: `ptr` lies within a committed backing run.
        let b = unsafe { (*ptr.cast::<AtomicU8>()).load(Ordering::Relaxed) };
        if b != 0 {
            return false;
        }
        // SAFETY: advancing within `[ptr, ptr + len)`.
        ptr = unsafe { ptr.add(1) };
        len -= 1;
    }
    true
}

impl HostReservation {
    /// Checks whether all pages covering `[va, va + len)` are mapped, returning
    /// `Ok(())` on the zero-allocation fast path or `Err(runs)` with contiguous
    /// `(byte_offset, byte_len)` mapped sub-ranges. Lock-free via `backing_table`.
    fn snapshot_mapped_runs(&self, va: u64, len: usize) -> Result<(), Vec<(usize, usize)>> {
        if len == 0 {
            return Ok(());
        }
        let mut all_mapped = true;
        let mut off = 0usize;
        while off < len {
            let cur = va.wrapping_add(off as u64);
            let page_off = (cur & (PAGE_SIZE - 1)) as usize;
            let chunk = (PAGE - page_off).min(len - off);
            if !self.is_mapped(cur) {
                all_mapped = false;
                break;
            }
            off += chunk;
        }
        if all_mapped {
            return Ok(());
        }

        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut off = 0usize;
        while off < len {
            let cur = va.wrapping_add(off as u64);
            let page_off = (cur & (PAGE_SIZE - 1)) as usize;
            let chunk = (PAGE - page_off).min(len - off);
            if self.is_mapped(cur) {
                if let Some(last) = runs.last_mut() {
                    if last.0 + last.1 == off {
                        last.1 += chunk;
                    } else {
                        runs.push((off, chunk));
                    }
                } else {
                    runs.push((off, chunk));
                }
            }
            off += chunk;
        }
        Err(runs)
    }

    /// Reads `buf.len()` bytes at guest `va` through the unprotected backing
    /// RW view (`self.backing_base`), never triggering OS page-protection
    /// faults even on `PAGE_NOACCESS` pages; unmapped pages read as zeros.
    /// Completely lock-free and zero-allocation via `backing_table`.
    #[inline]
    #[cfg_attr(not(target_os = "linux"), allow(clippy::missing_const_for_fn))]
    fn copy_backing_run(&self, run_pa: u64, dst: &mut [u8]) {
        #[cfg(target_os = "linux")]
        {
            self.pread_backing_exact(run_pa, dst);
        }
        #[cfg(not(target_os = "linux"))]
        // SAFETY: `[run_pa, run_pa + dst.len())` is committed in `backing_base`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.backing_base.add(run_pa as usize),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
    }

    #[inline]
    fn check_backing_run_zero(&self, run_pa: u64, run_len: usize) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.is_backing_run_zero(run_pa, run_len)
        }
        #[cfg(not(target_os = "linux"))]
        // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
        unsafe {
            raw_slice_is_zero_atomic(self.backing_base.add(run_pa as usize), run_len)
        }
    }

    #[inline]
    fn read_bytes_backing(&self, va: u64, buf: &mut [u8]) {
        let len = buf.len();
        if len == 0 {
            return;
        }
        let page_off = (va & (PAGE_SIZE - 1)) as usize;
        if page_off + len <= PAGE {
            if self.contains(va) {
                let pa = self.backing_table.get_page((va >> 12) as usize);
                if pa != UNMAPPED_PA {
                    #[cfg(target_os = "linux")]
                    if len == PAGE {
                        self.pread_backing_exact(pa + page_off as u64, buf);
                        return;
                    }
                    // SAFETY: `[pa, pa + PAGE)` is committed in `backing_base`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.backing_base.add((pa as usize) + page_off),
                            buf.as_mut_ptr(),
                            len,
                        );
                    }
                    return;
                }
            }
            buf.fill(0);
            return;
        }

        let mut off = 0usize;
        let mut run_off = 0usize;
        let mut run_pa = UNMAPPED_PA;
        let mut run_len = 0usize;
        while off < len {
            let cur = va.wrapping_add(off as u64);
            let cur_page_off = (cur & (PAGE_SIZE - 1)) as usize;
            let chunk = (PAGE - cur_page_off).min(len - off);
            let pa_page = if self.contains(cur) {
                self.backing_table.get_page((cur >> 12) as usize)
            } else {
                UNMAPPED_PA
            };
            if pa_page == UNMAPPED_PA {
                if run_len != 0 {
                    self.copy_backing_run(run_pa, &mut buf[run_off..run_off + run_len]);
                    run_len = 0;
                    run_pa = UNMAPPED_PA;
                }
                buf[off..off + chunk].fill(0);
            } else {
                let pa = pa_page + cur_page_off as u64;
                if run_pa != UNMAPPED_PA
                    && run_off + run_len == off
                    && run_pa + run_len as u64 == pa
                {
                    run_len += chunk;
                } else {
                    if run_len != 0 {
                        self.copy_backing_run(run_pa, &mut buf[run_off..run_off + run_len]);
                    }
                    run_off = off;
                    run_pa = pa;
                    run_len = chunk;
                }
            }
            off += chunk;
        }
        if run_len != 0 {
            self.copy_backing_run(run_pa, &mut buf[run_off..run_off + run_len]);
        }
    }

    /// Lock-free, zero-copy check of whether every mapped byte in `[va, va + len)`
    /// is zero, scanning the unprotected linear DRAM backing view directly with
    /// relaxed atomic loads (safe under concurrent guest writes; unmapped pages
    /// count as zero, matching [`Self::read_bytes_backing`]).
    #[inline]
    fn is_range_zero_backing(&self, va: u64, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let page_off = (va & (PAGE_SIZE - 1)) as usize;
        if page_off + len <= PAGE {
            if self.contains(va) {
                let pa = self.backing_table.get_page((va >> 12) as usize);
                if pa != UNMAPPED_PA {
                    return self.check_backing_run_zero(pa + page_off as u64, len);
                }
            }
            return true;
        }

        let mut off = 0usize;
        let mut run_pa = UNMAPPED_PA;
        let mut run_len = 0usize;
        while off < len {
            let cur = va.wrapping_add(off as u64);
            let cur_page_off = (cur & (PAGE_SIZE - 1)) as usize;
            let chunk = (PAGE - cur_page_off).min(len - off);
            let pa_page = if self.contains(cur) {
                self.backing_table.get_page((cur >> 12) as usize)
            } else {
                UNMAPPED_PA
            };
            if pa_page == UNMAPPED_PA {
                if run_len != 0 {
                    if !self.check_backing_run_zero(run_pa, run_len) {
                        return false;
                    }
                    run_len = 0;
                    run_pa = UNMAPPED_PA;
                }
            } else {
                let pa = pa_page + cur_page_off as u64;
                if run_pa != UNMAPPED_PA && run_pa + run_len as u64 == pa {
                    run_len += chunk;
                } else {
                    if run_len != 0 && !self.check_backing_run_zero(run_pa, run_len) {
                        return false;
                    }
                    run_pa = pa;
                    run_len = chunk;
                }
            }
            off += chunk;
        }
        run_len == 0 || self.check_backing_run_zero(run_pa, run_len)
    }

    /// Writes a contiguous backing run `src` into `[run_pa, run_pa + src.len())`
    /// in `self.backing_base`.
    ///
    /// On Linux `memfd`, multi-page (`>= 16 KiB`) all-zero writes over untouched
    /// sparse holes are skipped so GPU zero-writebacks and buffer clears do not
    /// fault untouched holes into `Shmem`.
    #[inline]
    #[cfg_attr(not(target_os = "linux"), allow(clippy::missing_const_for_fn))]
    fn write_backing_run(&self, run_pa: u64, src: &[u8]) {
        #[cfg(target_os = "linux")]
        if src.len() >= 16 * 1024
            && slice_is_all_zero(src)
            && !self.backing_range_has_data(run_pa, src.len())
        {
            return;
        }
        // SAFETY: `[run_pa, run_pa + src.len())` is committed in `backing_base`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.backing_base.add(run_pa as usize),
                src.len(),
            );
        }
    }

    /// Writes `data` at guest `va` through the unprotected backing RW view
    /// (`self.backing_base`), never triggering OS page-protection faults even
    /// when called from inside a `PAGE_NOACCESS` tracking pre-action flush.
    /// Completely lock-free and zero-allocation via `backing_table`.
    #[inline]
    fn write_bytes_backing(&self, va: u64, data: &[u8]) {
        let len = data.len();
        if len == 0 {
            return;
        }
        let page_off = (va & (PAGE_SIZE - 1)) as usize;
        if page_off + len <= PAGE {
            if self.contains(va) {
                let pa = self.backing_table.get_page((va >> 12) as usize);
                if pa != UNMAPPED_PA {
                    // SAFETY: `[pa, pa + PAGE)` is committed in `backing_base`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            self.backing_base.add((pa as usize) + page_off),
                            len,
                        );
                    }
                }
            }
            return;
        }

        let mut off = 0usize;
        let mut run_off = 0usize;
        let mut run_pa = UNMAPPED_PA;
        let mut run_len = 0usize;
        while off < len {
            let cur = va.wrapping_add(off as u64);
            let cur_page_off = (cur & (PAGE_SIZE - 1)) as usize;
            let chunk = (PAGE - cur_page_off).min(len - off);
            let pa_page = if self.contains(cur) {
                self.backing_table.get_page((cur >> 12) as usize)
            } else {
                UNMAPPED_PA
            };
            if pa_page != UNMAPPED_PA {
                let pa = pa_page + cur_page_off as u64;
                if run_pa != UNMAPPED_PA
                    && run_off + run_len == off
                    && run_pa + run_len as u64 == pa
                {
                    run_len += chunk;
                } else {
                    if run_len != 0 {
                        self.write_backing_run(run_pa, &data[run_off..run_off + run_len]);
                    }
                    run_off = off;
                    run_pa = pa;
                    run_len = chunk;
                }
            } else if run_len != 0 {
                self.write_backing_run(run_pa, &data[run_off..run_off + run_len]);
                run_len = 0;
                run_pa = UNMAPPED_PA;
            }
            off += chunk;
        }
        if run_len != 0 {
            self.write_backing_run(run_pa, &data[run_off..run_off + run_len]);
        }
    }

    /// Copies `buf.len()` bytes at guest `va` into `buf`; unmapped pages read
    /// as zeros. `self.mappings` is released before copying so a fault on a
    /// read-tracked (`PROT_NONE` / `PAGE_NOACCESS`) page can safely enter
    /// `MemoryTracking::virtual_memory_event` without deadlocking.
    fn read_bytes(&self, va: u64, buf: &mut [u8]) {
        match self.snapshot_mapped_runs(va, buf.len()) {
            Ok(()) => {
                if !buf.is_empty() {
                    // SAFETY: every page in `[va, va + buf.len())` is mapped
                    // within the reservation and `buf` is disjoint.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.host_ptr(va),
                            buf.as_mut_ptr(),
                            buf.len(),
                        );
                    }
                }
            }
            Err(runs) => {
                buf.fill(0);
                for (off, run_len) in runs {
                    let cur = va.wrapping_add(off as u64);
                    // SAFETY: every page in `[cur, cur + run_len)` is mapped
                    // within the reservation and `buf[off..off + run_len]` is valid.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.host_ptr(cur),
                            buf.as_mut_ptr().add(off),
                            run_len,
                        );
                    }
                }
            }
        }
    }

    /// Writes `data` at guest `va`; unmapped pages are skipped. `self.mappings`
    /// is released before copying so a fault on a write-protected tracked page
    /// can safely enter `MemoryTracking::virtual_memory_event` without
    /// deadlocking.
    #[inline]
    fn write_bytes(&self, va: u64, data: &[u8]) {
        let len = data.len();
        if len == 0 {
            return;
        }
        let page_off = (va & (PAGE_SIZE - 1)) as usize;
        if len <= PAGE - page_off {
            if self.is_mapped(va) {
                // SAFETY: `va`'s page is mapped within the reservation and
                // `[va, va + len)` lies entirely within that single page.
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), self.host_ptr(va), len);
                }
            }
            return;
        }
        match self.snapshot_mapped_runs(va, len) {
            Ok(()) => {
                // SAFETY: every page in `[va, va + len)` is mapped
                // within the reservation and `data` is disjoint.
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), self.host_ptr(va), len);
                }
            }
            Err(runs) => {
                for (off, run_len) in runs {
                    let cur = va.wrapping_add(off as u64);
                    // SAFETY: every page in `[cur, cur + run_len)` is mapped
                    // within the reservation and `data[off..off + run_len]` is valid.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr().add(off),
                            self.host_ptr(cur),
                            run_len,
                        );
                    }
                }
            }
        }
    }

    /// Invokes `writer` with a direct mutable slice over `[va, va + len)` ONLY
    /// when every intersecting page is mapped in `backing_table` AND currently
    /// carries host `READ | WRITE` protection in `prot_table` (neither
    /// unmapped, nor write-tracked `RO`/`NONE`, nor mid-reprotect).
    fn with_write_slice<R>(
        &self,
        va: u64,
        len: usize,
        writer: impl FnOnce(&mut [u8]) -> R,
    ) -> Option<R> {
        if len == 0 {
            return Some(writer(&mut []));
        }
        let end = va.checked_add(u64::try_from(len).ok()?)?;
        if end > self.size as u64 {
            return None;
        }
        let page_start = va & !(PAGE_SIZE - 1);
        let page_end = end.checked_add(PAGE_SIZE - 1)? & !(PAGE_SIZE - 1);
        if page_end > self.size as u64 {
            return None;
        }
        if !self
            .prot_table
            .is_range_prot(page_start, page_end, HOST_PROT_RW)
        {
            return None;
        }
        let start_page = (page_start / PAGE_SIZE) as usize;
        let page_count = ((page_end - page_start) / PAGE_SIZE) as usize;
        if !self
            .backing_table
            .are_all_pages_mapped(start_page, page_count)
        {
            return None;
        }
        // SAFETY: `[va, va + len)` lies entirely within the reservation and
        // every intersecting page is mapped and currently host-RW.
        let slice = unsafe { std::slice::from_raw_parts_mut(self.host_ptr(va), len) };
        Some(writer(slice))
    }
}

impl core::fmt::Debug for HostReservation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HostReservation")
            .field("base", &self.base)
            .field("size", &self.size)
            .field("backing_size", &self.backing_size)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Guest memory view
// ---------------------------------------------------------------------------

/// A long-lived, thread-safe window onto the guest memory of a
/// [`HostMappedAddressSpace`].
///
/// For host subsystems that outlive any single service request -- the GPU
/// executor reading pushbuffers and writing engine semaphores while guest
/// threads keep running.
///
/// Access goes through the same shared host reservation the JIT executes
/// against (guest VA `va` lives at host `base + va`), so a write is immediately
/// visible to guest code polling those bytes -- the visibility C# gets from
/// sharing one `IVirtualMemoryManager` reference between the CPU and
/// `Ryujinx.Graphics.Gpu`. Unmapped pages read as zeros and are skipped on
/// write, matching the `ryujinx-horizon` `GuestMemory` contract (the C#
/// analogue throws `InvalidMemoryRegionException`; services there swallow it
/// per-request, which a detached host thread cannot).
#[derive(Clone, Debug)]
pub struct GuestMemoryView {
    reservation: Arc<HostReservation>,
}

impl GuestMemoryView {
    /// `true` if guest `va`'s page is currently mapped.
    #[must_use]
    pub fn is_mapped(&self, va: u64) -> bool {
        self.reservation.contains(va) && self.reservation.is_mapped(va)
    }

    /// Host base of the reservation: guest VA `va` lives at host `base + va`
    /// (the JIT `NativeContext` memory base).
    #[must_use]
    pub fn native_memory_base(&self) -> u64 {
        self.reservation.native_memory_base()
    }

    /// Host pointer and byte length of the unprotected linear DRAM backing view
    /// (`backing_base + pa` aliases guest physical DRAM without `MemoryTracking`
    /// page protection, safe for zero-copy `VK_EXT_external_memory_host` import).
    #[must_use]
    pub fn backing_host_info(&self) -> (usize, usize) {
        (
            self.reservation.backing_base as usize,
            self.reservation.backing_size,
        )
    }

    /// Lock-free translation of a mapped guest CPU VA to its physical offset in
    /// the linear DRAM backing view (`None` if unmapped).
    #[must_use]
    pub fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
        if !self.reservation.contains(va) {
            return None;
        }
        let pa = self
            .reservation
            .backing_table
            .get_page((va / PAGE_SIZE) as usize);
        if pa == UNMAPPED_PA {
            None
        } else {
            Some(pa.wrapping_add(va & (PAGE_SIZE - 1)))
        }
    }

    /// Total OS page-protection syscalls (`mprotect` / `VirtualProtect`)
    /// executed by [`Self::reprotect`] across the process (lock-free diagnostic
    /// counter).
    #[inline]
    #[must_use]
    pub fn reprotect_syscall_count() -> u64 {
        REPROTECT_SYSCALLS.load(Ordering::Relaxed)
    }

    /// Monotonic generation incremented on every guest CPU VA -> DRAM mapping
    /// mutation (`map`/`unmap`/`alias`). Always non-zero (`>= 1`).
    #[inline]
    #[must_use]
    pub fn cpu_remap_generation(&self) -> u64 {
        self.reservation.cpu_remap_generation()
    }

    /// Ensures `[backing_offset, backing_offset + len)` inside the linear DRAM
    /// backing view is OS-committed (idempotent `VirtualAlloc(MEM_COMMIT)` on
    /// Windows `SEC_RESERVE` section views, no-op on Unix) and keeps its memory
    /// in place so it can be pinned by external GPU memory imports.
    ///
    /// Every successful call counts as one import, to be taken back with
    /// [`Self::release_backing_range`] once the GPU no longer uses it. Until then
    /// the memory of the 4 MiB slabs it overlaps is not returned to the OS.
    #[must_use]
    pub fn commit_backing_range(&self, backing_offset: usize, len: usize) -> bool {
        let Some(end) = backing_offset.checked_add(len) else {
            return false;
        };
        if len == 0 || end > self.reservation.backing_size {
            return false;
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
            // SAFETY: `[backing_base + backing_offset .. + len)` is within the
            // mapped `SEC_RESERVE` view owned by `self.reservation`.
            let ptr = unsafe { self.reservation.backing_base.add(backing_offset) };
            let committed = unsafe { VirtualAlloc(ptr.cast(), len, MEM_COMMIT, PAGE_READWRITE) };
            if committed.is_null() {
                report_refusal(
                    "VirtualAlloc(MEM_COMMIT) (GPU import)",
                    backing_offset as u64,
                    len as u64,
                );
                return false;
            }
        }
        self.reservation
            .pin_slabs(backing_offset as u64, end as u64);
        true
    }

    /// Takes back one successful [`Self::commit_backing_range`] of the same range
    /// after its GPU import is gone. Once no import of a slab is left, freed guest
    /// memory in it returns to the OS again.
    ///
    /// Returns `false` without doing anything if there was no such import.
    #[must_use]
    pub fn release_backing_range(&self, backing_offset: usize, len: usize) -> bool {
        backing_offset.checked_add(len).is_some_and(|end| {
            self.reservation
                .unpin_slabs(backing_offset as u64, end as u64)
        })
    }

    /// Bytes of freed guest memory handed back to the OS so far (lock-free
    /// diagnostic counter).
    #[inline]
    #[must_use]
    pub fn decommitted_bytes(&self) -> u64 {
        self.reservation.decommitted_bytes.load(Ordering::Relaxed)
    }

    /// Bytes of freed guest memory zeroed for their reuse so far, because the OS
    /// does not do it or the GPU had imported them (lock-free diagnostic counter).
    #[inline]
    #[must_use]
    pub fn scrubbed_bytes(&self) -> u64 {
        self.reservation.scrubbed_bytes.load(Ordering::Relaxed)
    }

    /// Read `buf.len()` bytes at guest `va`; unmapped pages read as zeros.
    pub fn read(&self, va: u64, buf: &mut [u8]) {
        self.reservation.read_bytes(va, buf);
    }

    /// Read `size` bytes at guest `va` into a new buffer; unmapped pages read
    /// as zeros.
    #[must_use]
    pub fn read_vec(&self, va: u64, size: usize) -> Vec<u8> {
        let mut buf = vec![0u8; size];
        self.reservation.read_bytes(va, &mut buf);
        buf
    }

    /// Write `data` at guest `va`; unmapped pages are skipped.
    pub fn write(&self, va: u64, data: &[u8]) {
        self.reservation.write_bytes(va, data);
    }

    /// Invokes `writer` with a direct mutable slice over guest memory
    /// `[va, va + len)` ONLY when every intersecting page is mapped in the
    /// reservation and currently carries host `READ | WRITE` protection
    /// (neither unmapped nor write-tracked `RO`/`NONE`).
    ///
    /// Returns `None` if `[va, va + len)` is out of bounds, partially unmapped,
    /// or write-tracked so the caller falls back to a scratch buffer +
    /// [`Self::write`] and triggers normal write-tracking faults.
    #[must_use]
    pub fn with_write_slice<R>(
        &self,
        va: u64,
        len: usize,
        writer: impl FnOnce(&mut [u8]) -> R,
    ) -> Option<R> {
        self.reservation.with_write_slice(va, len, writer)
    }

    /// Lock-free atomic 32-bit acquire load at mapped 4-byte-aligned guest `va`.
    #[must_use]
    pub fn atomic_load_u32(&self, va: u64) -> Option<u32> {
        if (va & 3) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return None;
        }
        // SAFETY: `self.reservation.base` is page-aligned and `va` is 4-byte aligned and mapped.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*self.reservation.host_ptr(va).cast::<AtomicU32>() };
        Some(u32::from_le(atom.load(Ordering::Acquire)))
    }

    /// Lock-free atomic 32-bit release store at mapped 4-byte-aligned guest `va`.
    #[must_use]
    pub fn atomic_store_u32(&self, va: u64, value: u32) -> bool {
        if (va & 3) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return false;
        }
        // SAFETY: `self.reservation.base` is page-aligned and `va` is 4-byte aligned and mapped.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*self.reservation.host_ptr(va).cast::<AtomicU32>() };
        atom.store(value.to_le(), Ordering::Release);
        true
    }

    /// Lock-free atomic 32-bit CAS at mapped 4-byte-aligned guest `va`.
    #[must_use]
    pub fn atomic_compare_exchange_u32(
        &self,
        va: u64,
        current: u32,
        new: u32,
    ) -> Option<Result<u32, u32>> {
        if (va & 3) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return None;
        }
        // SAFETY: `self.reservation.base` is page-aligned and `va` is 4-byte aligned and mapped.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*self.reservation.host_ptr(va).cast::<AtomicU32>() };
        Some(
            atom.compare_exchange(
                current.to_le(),
                new.to_le(),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(u32::from_le)
            .map_err(u32::from_le),
        )
    }

    /// Lock-free atomic 64-bit acquire load at mapped 8-byte-aligned guest `va`.
    #[must_use]
    pub fn atomic_load_u64(&self, va: u64) -> Option<u64> {
        if (va & 7) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return None;
        }
        // SAFETY: `self.reservation.base` is page-aligned and `va` is 8-byte aligned and mapped.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe {
            &*self
                .reservation
                .host_ptr(va)
                .cast::<std::sync::atomic::AtomicU64>()
        };
        Some(u64::from_le(atom.load(Ordering::Acquire)))
    }

    /// Read `buf.len()` bytes at guest `va` through the unprotected physical
    /// backing alias, bypassing guest page protections (`PAGE_NOACCESS`).
    pub fn read_backing(&self, va: u64, buf: &mut [u8]) {
        self.reservation.read_bytes_backing(va, buf);
    }

    /// Lock-free, zero-copy check of whether every mapped byte in `[va, va + len)`
    /// is zero, scanning the unprotected linear DRAM backing alias directly.
    #[must_use]
    pub fn is_range_zero_backing(&self, va: u64, len: usize) -> bool {
        self.reservation.is_range_zero_backing(va, len)
    }

    /// Returns `true` when `[backing_pa, backing_pa + len)` contains at least
    /// one sparse hole in the Linux `memfd` backing (always `false` elsewhere).
    #[must_use]
    pub fn backing_range_has_hole(&self, backing_pa: u64, len: usize) -> bool {
        self.reservation.backing_range_has_hole(backing_pa, len)
    }

    /// Returns `true` when `[backing_pa, backing_pa + len)` contains at least
    /// one allocated data byte in the Linux `memfd` backing (`false` when the
    /// entire range is untouched sparse holes; always `true` elsewhere).
    #[must_use]
    pub fn backing_range_has_data(&self, backing_pa: u64, len: usize) -> bool {
        self.reservation.backing_range_has_data(backing_pa, len)
    }

    /// Read `size` bytes at guest `va` through the unprotected physical backing
    /// alias, bypassing guest page protections (`PAGE_NOACCESS`).
    #[must_use]
    pub fn read_vec_backing(&self, va: u64, size: usize) -> Vec<u8> {
        let mut buf = vec![0u8; size];
        self.reservation.read_bytes_backing(va, &mut buf);
        buf
    }

    /// Write `data` at guest `va` through the unprotected physical backing
    /// alias, bypassing guest page protections (`PAGE_READONLY`/`PAGE_NOACCESS`).
    pub fn write_backing(&self, va: u64, data: &[u8]) {
        self.reservation.write_bytes_backing(va, data);
    }

    /// Total byte span of the guest reservation (for fault-window registration).
    #[must_use]
    pub fn reservation_size(&self) -> u64 {
        self.reservation.size as u64
    }

    /// Registers a mapping-change observer notified on every kernel
    /// map/unmap/reprotect of this address space (used by GPU `MemoryTracking`
    /// so remapped pages never inherit stale `VirtualRegion` protection caches).
    ///
    /// The reservation holds only a `Weak` reference, so dropping the returned
    /// `Arc` automatically unregisters the observer.
    pub fn register_mapping_observer(&self, observer: &Arc<MappingObserver>) {
        self.reservation.register_mapping_observer(observer);
    }

    /// Changes the host protection of the pages covering `[va, va + size)`.
    ///
    /// The memory-tracking write-interception primitive: tracked-but-clean
    /// regions drop `WRITE` (or all access) so the next guest store faults into
    /// the tracking handler, exactly like C# `MemoryTracking` calling
    /// `MemoryBlock.Reprotect`. `EXECUTE` is never granted -- JIT-compiled code
    /// does not live in the guest reservation.
    ///
    /// Returns whether any protection was changed. Unmapped pages and pages that
    /// already carry `permission` are skipped.
    ///
    /// A fault handler that gets `false` may still retry the access, as another
    /// thread may have resolved the fault first. If one thread asks for access to
    /// the same page 16 times in a row without any effect, `permission` is applied
    /// again unconditionally; if it still keeps asking after that,
    /// [`Self::fault_retries_exhausted`] reports it.
    #[allow(clippy::must_use_candidate)]
    pub fn reprotect(
        &self,
        va: u64,
        size: u64,
        permission: ryujinx_memory::MemoryPermission,
    ) -> bool {
        #[cfg(unix)]
        {
            use ryujinx_memory::MemoryPermission;
            let mut prot = 0;
            if permission.contains(MemoryPermission::READ) {
                prot |= libc::PROT_READ;
            }
            if permission.contains(MemoryPermission::WRITE) {
                prot |= libc::PROT_WRITE;
            }
            if prot == 0 {
                prot = libc::PROT_NONE;
            }
            self.reservation.reprotect_guarded(
                va,
                usize::try_from(size).unwrap_or(usize::MAX),
                prot,
            )
        }
        #[cfg(windows)]
        {
            let prot = win_prot_of_mem_perm(permission);
            self.reservation.reprotect_guarded(
                va,
                usize::try_from(size).unwrap_or(usize::MAX),
                prot,
            )
        }
    }

    /// Whether the last calls of [`Self::reprotect`] on this thread all asked for
    /// access to the page at `va` and none of them had any effect, so retrying the
    /// faulting access once more would not help.
    ///
    /// Any change of the mappings or of the protections near `va` since then
    /// clears it.
    #[must_use]
    pub fn fault_retries_exhausted(&self, va: u64) -> bool {
        FAULT_RETRIES
            .get()
            .exhausted(self.reservation.fault_site(va))
    }
}

impl Drop for HostReservation {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: base/size and backing_base/backing_size came from mmap;
        // backing_fd from memfd.
        unsafe {
            libc::munmap(self.base.cast(), self.size);
            libc::munmap(self.backing_base.cast(), self.backing_size);
            libc::close(self.backing_fd);
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Memory::{
                MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEMORY_MAPPED_VIEW_ADDRESS,
                UnmapViewOfFile2, VirtualFree,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;

            let segs = &self.win_segments.get_mut().segments;
            let had_multiple = segs.len() > 1;
            for (&s, seg) in segs {
                if seg.backing_pa.is_some() {
                    // SAFETY: `base + s` is a live mapped view within the reservation.
                    unsafe {
                        UnmapViewOfFile2(
                            GetCurrentProcess(),
                            MEMORY_MAPPED_VIEW_ADDRESS {
                                Value: self.base.add(s as usize).cast(),
                            },
                            MEM_PRESERVE_PLACEHOLDER,
                        );
                    }
                }
            }
            // SAFETY: coalesce any split placeholders back to a single region
            // before releasing the reservation and closing the backing section.
            unsafe {
                if had_multiple {
                    VirtualFree(
                        self.base.cast(),
                        self.size,
                        MEM_RELEASE | WIN_MEM_COALESCE_PLACEHOLDERS,
                    );
                }
                VirtualFree(self.base.cast(), 0, MEM_RELEASE);
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: self.backing_base.cast(),
                    },
                    0,
                );
                CloseHandle(self.backing_handle);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Page-table backend
// ---------------------------------------------------------------------------

/// A [`PageTableBackend`] over a shared [`HostReservation`]: it performs the real
/// host mapping/unmapping and recovers physical regions for aliasing.
#[derive(Debug)]
struct HostPageTableBackend {
    reservation: Arc<HostReservation>,
}

impl PageTableBackend for HostPageTableBackend {
    fn map_pages(
        &mut self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.reservation.map(va, page_list, permission)
    }

    fn map_fresh_pages(
        &mut self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.reservation.map_fresh(va, page_list, permission)
    }

    fn unmap(&mut self, va: u64, pages_count: u64) -> Result<(), ryujinx_horizon_common::Result> {
        self.reservation.unmap(va, pages_count).map(|_| ())
    }

    fn reprotect(
        &mut self,
        va: u64,
        pages_count: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.reservation.reprotect(va, pages_count, permission)
    }

    fn get_physical_regions(&self, va: u64, pages_count: u64) -> KPageList {
        self.reservation.get_physical_regions(va, pages_count)
    }
}

// ---------------------------------------------------------------------------
// Public address space
// ---------------------------------------------------------------------------

/// Builds the default 39-bit user address-space layout used by the standalone
/// address space.
fn default_layout() -> ryujinx_kernel::memory::AddressSpaceLayout {
    create_user_address_space(&AddressSpaceConfig {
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
    .expect("default address-space layout is always valid")
}

/// An independent host read-write `MAP_SHARED` view over a range of the guest
/// `memfd` backing object.
///
/// Allows host HLE services (HID, time, etc.) to update shared-memory pages
/// directly in place while the guest mapping retains its requested protection
/// (e.g. `PROT_READ`) with zero `mprotect` toggling or concurrent guest races.
pub struct HostSharedMemoryView {
    #[cfg(windows)]
    view_base: *mut u8,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `ptr` points to an owned `MAP_SHARED` host mapping valid for `len`
// bytes until `Drop`; exclusive access to `&mut [u8]` is enforced by `&mut self`
// (or an enclosing `Mutex`).
unsafe impl Send for HostSharedMemoryView {}
// SAFETY: `&self` does not expose unsynchronized mutation.
unsafe impl Sync for HostSharedMemoryView {}

impl HostSharedMemoryView {
    /// Mutable byte slice over the host-mapped shared-memory alias.
    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` was mapped with `PROT_READ | PROT_WRITE` for
        // `self.len` bytes and remains valid until `Drop`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for HostSharedMemoryView {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: `self.ptr` and `self.len` come from a successful `libc::mmap`
        // in `HostMappedAddressSpace::map_host_rw_alias`.
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{
                MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            // SAFETY: `self.view_base` came from `MapViewOfFile3` in `map_host_rw_alias`.
            unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: self.view_base.cast(),
                    },
                    0,
                );
            }
        }
    }
}

/// A host-mapped guest address space: a shared backing store governed by a
/// [`KPageTable`]. Guest physical memory can be aliased at multiple virtual
/// addresses (`svcMapMemory`).
pub struct HostMappedAddressSpace {
    reservation: Arc<HostReservation>,
    page_table: KPageTable,
}

impl HostMappedAddressSpace {
    /// Reserve a host-mapped space whose heap holds at least `pages` pages, based
    /// at the layout's heap-region start.
    ///
    /// # Panics
    ///
    /// Panics if `pages` is zero or the reservation/layout cannot be created.
    #[must_use]
    pub fn new(pages: usize) -> Self {
        assert!(pages > 0, "address space needs at least one page");
        Self::with_layout(default_layout())
    }

    /// Reserve a host-mapped space governed by the supplied address-space
    /// `layout` -- the image-derived layout a loaded program needs (its code
    /// region sized to the image). The kernel process servicing the program's
    /// syscalls must bind to the *same* layout (see
    /// [`shared_backend`](Self::shared_backend)) so both page tables over the
    /// shared backing store agree on region boundaries.
    ///
    /// # Panics
    ///
    /// Panics if the reservation cannot be created.
    #[must_use]
    pub fn with_layout(layout: AddressSpaceLayout) -> Self {
        // The reservation spans the whole guest virtual address space, while
        // the backing object must be at least large enough for:
        // - the virtual reservation (identity-backed code/stack/TLS regions),
        // - the kernel's maximum 12 GiB-arrangement physical application pool
        //   (`APPLICATION_POOL_BASE + 10240 MiB` = `0x8400_0000 + 0x2_8000_0000`
        //   = `0x3_0400_0000`), and
        // - the dedicated 512 MiB shared-memory physical pool
        //   (`0x3_0400_0000 .. 0x3_2400_0000`), which keeps `svcMapSharedMemory`
        //   disjoint from live application heap pages on 32-bit and 64-bit titles.
        // Both the reservation and backing store are sparse, so unused space
        // costs no physical memory.
        const MIN_BACKING_SIZE: usize = 0x3_2400_0000;
        let reservation_size = usize::try_from(layout.addr_space_end)
            .expect("guest address-space size fits the host address space");
        let backing_size = reservation_size.max(MIN_BACKING_SIZE);
        let reservation = Arc::new(HostReservation::new(reservation_size, backing_size));
        let backend = HostPageTableBackend {
            reservation: Arc::clone(&reservation),
        };
        Self {
            reservation,
            page_table: KPageTable::new(layout, Box::new(backend)),
        }
    }

    /// Lowest guest virtual address of the heap region.
    #[must_use]
    pub const fn guest_base(&self) -> u64 {
        self.page_table.layout().heap_region_start
    }

    /// JIT `NativeContext` memory base (`host_base`, since the reservation spans
    /// guest VA from zero).
    #[must_use]
    pub fn native_memory_base(&self) -> u64 {
        self.reservation.native_memory_base()
    }

    /// The byte span of the host reservation backing this space. Guest VA `0`
    /// maps to [`native_memory_base`](Self::native_memory_base), so a host fault
    /// in `[base, base + address_space_size())` is a guest memory access and one
    /// outside it is a genuine host bug -- the guest-fault handler
    /// ([`ryujinx_cpu::guest_fault`](crate::guest_fault)) uses this window to
    /// tell the two apart.
    #[must_use]
    pub const fn address_space_size(&self) -> u64 {
        self.page_table.layout().addr_space_end
    }

    /// The governing page table.
    #[must_use]
    pub const fn page_table(&self) -> &KPageTable {
        &self.page_table
    }

    /// Mutable access to the governing page table (for syscall handlers).
    pub const fn page_table_mut(&mut self) -> &mut KPageTable {
        &mut self.page_table
    }

    /// A page-table backend sharing this space's backing store, so a kernel
    /// process's own [`KPageTable`] can map/alias the very same guest memory the
    /// JIT accesses here.
    #[must_use]
    pub fn shared_backend(&self) -> Box<dyn PageTableBackend> {
        Box::new(HostPageTableBackend {
            reservation: Arc::clone(&self.reservation),
        })
    }

    /// Returns a weak-referenced callback that releases freed physical guest
    /// pages back to the OS (`fallocate(FALLOC_FL_PUNCH_HOLE)` on Linux `memfd`,
    /// `VirtualAlloc(MEM_RESET)` on Windows, `madvise(MADV_FREE)` elsewhere)
    /// without extending the lifetime of the backing reservation. The pages read
    /// as zero once they are mapped again.
    #[must_use]
    pub fn decommit_physical_callback(&self) -> Arc<dyn Fn(u64, u64) + Send + Sync> {
        let weak = Arc::downgrade(&self.reservation);
        Arc::new(move |pa, pages_count| {
            if let Some(res) = weak.upgrade() {
                res.decommit_physical(pa, pages_count);
            }
        })
    }

    /// A long-lived [`GuestMemoryView`] over this space's guest memory, for
    /// host subsystems (the GPU executor) that read and write guest memory
    /// outside any request scope and concurrently with guest execution.
    #[must_use]
    pub fn memory_view(&self) -> GuestMemoryView {
        GuestMemoryView {
            reservation: Arc::clone(&self.reservation),
        }
    }

    /// Monotonic generation incremented on every guest CPU VA -> DRAM mapping
    /// mutation (`map`/`unmap`/`alias`). Always non-zero (`>= 1`).
    #[inline]
    #[must_use]
    pub fn cpu_remap_generation(&self) -> u64 {
        self.reservation.cpu_remap_generation()
    }

    /// Create an independent host `PROT_READ | PROT_WRITE` `MAP_SHARED` alias
    /// over the contiguous physical backing pages currently mapped at
    /// `[guest_va, guest_va + size)`. Returns `None` if the range is not
    /// contiguously mapped, the size/offset is invalid, or mapping fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal guest-mapping table mutex is poisoned.
    #[must_use]
    pub fn map_host_rw_alias(&self, guest_va: u64, size: u64) -> Option<HostSharedMemoryView> {
        let len = usize::try_from(size).ok()?;
        if len == 0 || len % PAGE != 0 || guest_va % PAGE_SIZE != 0 {
            return None;
        }
        let pages = size / PAGE_SIZE;
        let base_page = (guest_va / PAGE_SIZE) as usize;
        let backing_pa = {
            let first_pa = self.reservation.backing_table.get_page(base_page);
            if first_pa == UNMAPPED_PA {
                return None;
            }
            for i in 1..pages as usize {
                if self.reservation.backing_table.get_page(base_page + i)
                    != first_pa + (i as u64) * PAGE_SIZE
                {
                    return None;
                }
            }
            first_pa
        };
        if (backing_pa as usize).saturating_add(len) > self.reservation.backing_size {
            return None;
        }
        #[cfg(unix)]
        {
            let offset = libc::off_t::try_from(backing_pa).ok()?;
            // SAFETY: `self.reservation.backing_fd` is a valid `memfd` sized to
            // `backing_size`; mapping `[offset, offset + len)` with `MAP_SHARED`
            // yields an independent host RW alias sharing the exact same physical
            // pages as the guest mapping.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    self.reservation.backing_fd,
                    offset,
                )
            };
            if ptr == libc::MAP_FAILED {
                None
            } else {
                Some(HostSharedMemoryView {
                    ptr: ptr.cast::<u8>(),
                    len,
                })
            }
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MapViewOfFile3, PAGE_READWRITE, UnmapViewOfFile2, VirtualAlloc,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;

            // Without `MEM_REPLACE_PLACEHOLDER`, `MapViewOfFile3` requires
            // 64 KiB section-offset alignment. Round down and slice from `lead`.
            const GRANULARITY: u64 = 0x1_0000;
            let aligned_off = backing_pa & !(GRANULARITY - 1);
            let lead = usize::try_from(backing_pa - aligned_off).ok()?;
            let map_len = len.checked_add(lead)?;
            // SAFETY: maps an independent RW view over `backing_handle`.
            let view = unsafe {
                MapViewOfFile3(
                    self.reservation.backing_handle,
                    GetCurrentProcess(),
                    std::ptr::null(),
                    aligned_off,
                    map_len,
                    0,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if view.Value.is_null() {
                return None;
            }
            let view_base = view.Value.cast::<u8>();
            // SAFETY: `lead + len == map_len` lies within the mapped view.
            let ptr = unsafe { view_base.add(lead) };
            // Commit the alias pages in case the guest hasn't committed them yet.
            let committed = unsafe { VirtualAlloc(ptr.cast(), len, MEM_COMMIT, PAGE_READWRITE) };
            if committed.is_null() {
                unsafe {
                    UnmapViewOfFile2(GetCurrentProcess(), view, 0);
                }
                return None;
            }
            Some(HostSharedMemoryView {
                view_base,
                ptr,
                len,
            })
        }
    }

    /// Map `pages` heap pages at `va` (identity-backed: physical address = `va`).
    ///
    /// # Errors
    ///
    /// Returns the kernel error if the range is invalid or already mapped.
    pub fn map_heap(
        &mut self,
        va: u64,
        pages: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.map_region(va, pages, MemoryState::HEAP, permission)
    }

    /// Map `pages` pages at `va` with the given memory `state` and `permission`
    /// (identity-backed: physical address = `va`). Used to lay a loaded program
    /// into its address space -- the image into the code region, the stack into
    /// the stack region, and the thread-local page into the TLS region -- each
    /// with the state the kernel expects for that region.
    ///
    /// # Errors
    ///
    /// Returns the kernel error if the range is invalid for `state` or already
    /// mapped.
    pub fn map_region(
        &mut self,
        va: u64,
        pages: u64,
        state: MemoryState,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let mut list = KPageList::new();
        list.add_range(va, pages);
        self.page_table.map_pages(va, &list, state, permission)
    }

    /// `svcMapMemory`: alias the `size` bytes at `src` into the unmapped `dst`
    /// (in the stack region). The same physical pages back both addresses.
    ///
    /// # Errors
    ///
    /// Returns the kernel error if the ranges are not in the required states.
    pub fn map_memory(
        &mut self,
        dst: u64,
        src: u64,
        size: u64,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.page_table.map_memory(dst, src, size)
    }

    /// `svcUnmapMemory`: the inverse of [`map_memory`](Self::map_memory).
    ///
    /// # Errors
    ///
    /// Returns the kernel error if the ranges are not aliases in the required
    /// states.
    pub fn unmap_memory(
        &mut self,
        dst: u64,
        src: u64,
        size: u64,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.page_table.unmap_memory(dst, src, size)
    }
}

impl MemoryManager for HostMappedAddressSpace {
    fn address_space_bits(&self) -> i32 {
        let top = self.reservation.size as u64;
        i32::try_from(64 - top.leading_zeros()).unwrap_or(64)
    }

    fn page_table_pointer(&self) -> *const u8 {
        self.reservation.base
    }

    fn manager_type(&self) -> MemoryManagerType {
        MemoryManagerType::HostMapped
    }

    fn read_u8(&self, va: u64) -> u8 {
        // SAFETY: a mapped page is plain shared memory; the OS demand-pages the
        // backing object on first touch.
        unsafe { self.reservation.host_ptr(va).read() }
    }
    fn read_u16(&self, va: u64) -> u16 {
        u16::from_le_bytes([self.read_u8(va), self.read_u8(va + 1)])
    }
    fn read_u32(&self, va: u64) -> u32 {
        // SAFETY: a mapped page is plain shared memory; unaligned little-endian
        // load matches guest ARMv8 memory semantics without byte-tearing.
        u32::from_le(unsafe { self.reservation.host_ptr(va).cast::<u32>().read_unaligned() })
    }
    fn read_u64(&self, va: u64) -> u64 {
        // SAFETY: as `read_u32`.
        u64::from_le(unsafe { self.reservation.host_ptr(va).cast::<u64>().read_unaligned() })
    }
    fn read_v128(&self, va: u64) -> V128 {
        V128::from_u64(self.read_u64(va), self.read_u64(va + 8))
    }

    fn write_u8(&mut self, va: u64, value: u8) {
        // SAFETY: as `read_u8`; the page is mapped shared memory.
        unsafe { self.reservation.host_ptr(va).write(value) }
    }
    fn write_u16(&mut self, va: u64, value: u16) {
        // SAFETY: as `read_u32`.
        unsafe {
            self.reservation
                .host_ptr(va)
                .cast::<u16>()
                .write_unaligned(value.to_le());
        }
    }
    fn write_u32(&mut self, va: u64, value: u32) {
        // SAFETY: as `read_u32`; avoids byte-tearing visible to concurrent JIT threads.
        unsafe {
            self.reservation
                .host_ptr(va)
                .cast::<u32>()
                .write_unaligned(value.to_le());
        }
    }
    fn write_u64(&mut self, va: u64, value: u64) {
        // SAFETY: as `read_u32`.
        unsafe {
            self.reservation
                .host_ptr(va)
                .cast::<u64>()
                .write_unaligned(value.to_le());
        }
    }
    fn write_v128(&mut self, va: u64, value: V128) {
        self.write_u64(va, value.get_u64_e0());
        self.write_u64(va + 8, value.get_u64_e1());
    }

    fn read_bytes(&self, va: u64, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        let Ok(start) = usize::try_from(va) else {
            return;
        };
        if start.saturating_add(dst.len()) <= self.reservation.size {
            // SAFETY: `[va, va + dst.len())` lies within the contiguous host
            // reservation; mapped pages are plain shared memory.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.reservation.host_ptr(va),
                    dst.as_mut_ptr(),
                    dst.len(),
                );
            }
        }
    }

    fn write_bytes(&mut self, va: u64, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        let Ok(start) = usize::try_from(va) else {
            return;
        };
        if start.saturating_add(src.len()) <= self.reservation.size {
            // SAFETY: `[va, va + src.len())` lies within the contiguous host
            // reservation; mapped pages are plain shared memory.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    self.reservation.host_ptr(va),
                    src.len(),
                );
            }
        }
    }

    fn is_mapped(&self, va: u64) -> bool {
        self.reservation.contains(va) && self.reservation.is_mapped(va)
    }

    fn signal_memory_tracking(&self, _va: u64, _size: u64, _write: bool) {}

    fn atomic_load_u32(&self, va: u64) -> Option<u32> {
        if (va & 3) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return None;
        }
        // SAFETY: `self.reservation.base` is page-aligned (`mmap`) and `va` is
        // 4-byte aligned and mapped, so `host_ptr(va)` is aligned and valid for
        // an atomic 32-bit load concurrent with JIT `LOCK CMPXCHG`.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*self.reservation.host_ptr(va).cast::<AtomicU32>() };
        Some(u32::from_le(atom.load(Ordering::Acquire)))
    }

    fn atomic_store_u32(&mut self, va: u64, value: u32) -> bool {
        if (va & 3) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return false;
        }
        // SAFETY: as `atomic_load_u32`; `Release` orders prior state writes
        // before releasing a guest userspace lock word.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*self.reservation.host_ptr(va).cast::<AtomicU32>() };
        atom.store(value.to_le(), Ordering::Release);
        true
    }

    fn atomic_compare_exchange_u32(
        &mut self,
        va: u64,
        current: u32,
        new: u32,
    ) -> Option<Result<u32, u32>> {
        if (va & 3) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return None;
        }
        // SAFETY: as `atomic_load_u32`; hardware CAS against concurrent JIT
        // `LDAXR`/`STLXR` threads, matching C# `Interlocked.CompareExchange`.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*self.reservation.host_ptr(va).cast::<AtomicU32>() };
        Some(
            atom.compare_exchange(
                current.to_le(),
                new.to_le(),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(u32::from_le)
            .map_err(u32::from_le),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::HostMappedAddressSpace;
    use armeilleure::memory::MemoryManager;
    use ryujinx_kernel::memory::{KMemoryPermission, PAGE_SIZE};

    /// Host protections known to `AtomicProtTable`, and one it cannot represent.
    #[cfg(unix)]
    mod prot {
        use super::super::HostProt;

        pub const RW: HostProt = libc::PROT_READ | libc::PROT_WRITE;
        pub const RO: HostProt = libc::PROT_READ;
        pub const NONE: HostProt = libc::PROT_NONE;
        pub const OTHER: HostProt = libc::PROT_READ | libc::PROT_EXEC;
    }
    #[cfg(windows)]
    mod prot {
        pub use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READ as OTHER, PAGE_NOACCESS as NONE, PAGE_READONLY as RO,
            PAGE_READWRITE as RW,
        };
    }

    #[test]
    fn maps_and_round_trips_shared_memory() {
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 2, KMemoryPermission::READ_AND_WRITE)
            .expect("map two pages");

        space.write_u64(base, 0xFEED_FACE_1234_5678);
        assert_eq!(space.read_u64(base), 0xFEED_FACE_1234_5678);
        space.write_u32(base + PAGE_SIZE, 0xABCD_1234);
        assert_eq!(space.read_u32(base + PAGE_SIZE), 0xABCD_1234);
    }

    #[test]
    fn memory_view_shares_the_reservation_and_survives_the_space() {
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 2, KMemoryPermission::READ_AND_WRITE)
            .expect("map two pages");
        let view = space.memory_view();

        // A view write is visible to the space (same backing bytes), spanning
        // a page boundary.
        let payload: Vec<u8> = (0..64u8).collect();
        view.write(base + PAGE_SIZE - 32, &payload);
        assert_eq!(space.read_u8(base + PAGE_SIZE - 32), 0);
        assert_eq!(space.read_u8(base + PAGE_SIZE - 31), 1);
        assert_eq!(space.read_u8(base + PAGE_SIZE + 31), 63);

        // A space write is visible to the view.
        space.write_u32(base, 0xDEAD_BEEF);
        assert_eq!(view.read_vec(base, 4), 0xDEAD_BEEFu32.to_le_bytes());

        // Unmapped guest memory reads as zeros and swallows writes.
        let unmapped = base + 64 * PAGE_SIZE;
        assert!(!view.is_mapped(unmapped));
        view.write(unmapped, &[1, 2, 3, 4]);
        assert_eq!(view.read_vec(unmapped, 4), vec![0, 0, 0, 0]);

        // A read straddling a mapped->unmapped boundary zero-fills the
        // unmapped tail.
        let straddle = base + 2 * PAGE_SIZE - 2;
        space.write_u8(straddle, 0xAA);
        space.write_u8(straddle + 1, 0xBB);
        assert_eq!(view.read_vec(straddle, 4), vec![0xAA, 0xBB, 0, 0]);

        // The view keeps the reservation alive after the space is dropped.
        drop(space);
        assert_eq!(view.read_vec(base, 4), 0xDEAD_BEEFu32.to_le_bytes());
    }

    #[test]
    fn jit_guest_access_reaches_mapped_memory() {
        use armeilleure::state::NativeContext;
        use armeilleure::translation::Translator;

        // Guest at 0x9000_0000:  STR X1,[X0] ; LDR X2,[X0] ; RET
        const CODE: [u32; 3] = [0xF900_0001, 0xF940_0002, 0xD65F_03C0];

        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map one page");

        let ctx = NativeContext::new();
        ctx.set_memory_base(space.native_memory_base());
        ctx.set_x(0, base);
        ctx.set_x(1, 0x0102_0304_0506_0708);
        ctx.set_x(30, 0);

        let translator = Translator::new();
        let func = translator
            .translate(0x9000_0000, true, |a: u64| {
                usize::try_from(a.checked_sub(0x9000_0000)? / 4)
                    .ok()
                    .and_then(|i| CODE.get(i).copied())
            })
            .expect("translate");
        // SAFETY: matching guest ABI; the store/load hit the mapped page.
        unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(
            ctx.get_x(2),
            0x0102_0304_0506_0708,
            "LDR reads the stored value"
        );
        assert_eq!(space.read_u64(base), 0x0102_0304_0506_0708);
    }

    #[test]
    fn is_mapped_follows_the_page_table() {
        let mut space = HostMappedAddressSpace::new(4);
        let base = space.guest_base();
        assert!(!space.is_mapped(base));
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map one page");
        assert!(space.is_mapped(base));
        assert!(!space.is_mapped(base + PAGE_SIZE));
    }

    #[test]
    fn map_memory_aliases_physical_pages_across_two_virtual_addresses() {
        let mut space = HostMappedAddressSpace::new(8);
        let heap_base = space.guest_base();
        let stack_base = space.page_table().layout().stack_region_start;

        // Map one heap page and write a sentinel.
        space
            .map_heap(heap_base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap page");
        space.write_u64(heap_base, 0xDEAD_BEEF_CAFE_BABE);

        // Alias it into the stack region. The source is now borrowed (its access
        // is revoked), but the destination sees the very same physical bytes.
        space
            .map_memory(stack_base, heap_base, PAGE_SIZE)
            .expect("svcMapMemory");
        assert_eq!(
            space.read_u64(stack_base),
            0xDEAD_BEEF_CAFE_BABE,
            "the alias reads the source's bytes (real physical aliasing)"
        );

        // Write through the alias while the source is borrowed.
        space.write_u64(stack_base + 0x10, 0x0BAD_F00D_0000_1111);

        // Unmap the alias; the source is restored to read-write and -- because
        // the two were true aliases of one physical page -- the write made
        // through the alias is visible at the source.
        space
            .unmap_memory(stack_base, heap_base, PAGE_SIZE)
            .expect("svcUnmapMemory");
        assert!(!space.is_mapped(stack_base));
        assert_eq!(
            space.read_u64(heap_base + 0x10),
            0x0BAD_F00D_0000_1111,
            "the source sees the alias's write (true physical sharing)"
        );
        assert_eq!(space.read_u64(heap_base), 0xDEAD_BEEF_CAFE_BABE);
    }

    /// A minimal guest context exposing only registers (the memory-mapping SVCs
    /// touch registers, not guest memory).
    struct RegGuest {
        regs: [u64; 32],
    }

    impl ryujinx_kernel::kernel::GuestContext for RegGuest {
        fn read_register(&self, index: usize) -> u64 {
            self.regs[index]
        }
        fn write_register(&mut self, index: usize, value: u64) {
            self.regs[index] = value;
        }
        fn read_memory(&self, _address: u64, len: usize) -> Vec<u8> {
            vec![0; len]
        }
        fn write_memory(&mut self, _address: u64, _data: &[u8]) {}
    }

    #[test]
    fn svc_map_memory_aliases_real_guest_memory_through_the_kernel() {
        use ryujinx_kernel::kernel::{GuestContext as _, KernelContext, svc};
        use ryujinx_kernel::process::KProcessCapabilities;

        // A host-mapped space, and a kernel process whose page table is bound to
        // that same backing store -- so the kernel's memory SVCs operate on the
        // real guest pages the space exposes.
        let mut space = HostMappedAddressSpace::new(64);
        let heap_base = space.guest_base();
        let stack_base = space.page_table().layout().stack_region_start;

        let mut kernel = KernelContext::new(1);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xff);
        let pid = kernel
            .create_process_with_backend(0x0100_0000_0000_8000, "App", caps, space.shared_backend())
            .expect("process");
        let tid = kernel.create_thread(pid, "main", 0, 0, 0, 44, 0);
        kernel.start_thread(tid);

        let mut guest = RegGuest { regs: [0; 32] };

        // svcSetHeapSize: grow the heap by one page (allocated from the pool and
        // mapped into the shared backing).
        guest.write_register(1, 0x1000);
        kernel
            .handle_svc(svc::SET_HEAP_SIZE, &mut guest, tid)
            .expect("set heap size");
        assert_eq!(guest.read_register(1), heap_base);

        // Write a sentinel into the real heap page.
        space.write_u64(heap_base, 0xA5A5_5A5A_DEAD_BEEF);

        // svcMapMemory: alias the heap page into the stack region.
        guest.write_register(0, stack_base);
        guest.write_register(1, heap_base);
        guest.write_register(2, 0x1000);
        kernel
            .handle_svc(svc::MAP_MEMORY, &mut guest, tid)
            .expect("svcMapMemory");

        // The alias -- set up entirely through the kernel SVC path -- reads the
        // same physical bytes: end-to-end real memory aliasing.
        assert_eq!(space.read_u64(stack_base), 0xA5A5_5A5A_DEAD_BEEF);
        assert!(space.is_mapped(stack_base));

        // svcUnmapMemory reverses it.
        guest.write_register(0, stack_base);
        guest.write_register(1, heap_base);
        guest.write_register(2, 0x1000);
        kernel
            .handle_svc(svc::UNMAP_MEMORY, &mut guest, tid)
            .expect("svcUnmapMemory");
        assert!(!space.is_mapped(stack_base));
    }

    #[test]
    fn addr32_without_alias_supports_large_pool_heap_past_4gib_pa() {
        use ryujinx_kernel::kernel::{GuestContext as _, KernelContext, svc};
        use ryujinx_kernel::memory::{
            AddressSpaceConfig, AddressSpaceType, create_user_address_space,
        };
        use ryujinx_kernel::process::KProcessCapabilities;

        // Mirrors Pikmin 3 Deluxe (32-bit, Addr32BitWithoutAlias): 4 GiB VA
        // space whose heap grows to ~2 GiB from APPLICATION_POOL_BASE
        // (0x8400_0000 + 0x7ce0_0000 = 0x1_00e0_0000 > 4 GiB).
        let layout = create_user_address_space(&AddressSpaceConfig {
            as_type: AddressSpaceType::Addr32BitWithoutAlias,
            addr_space_start: 0,
            addr_space_end: 0x1_0000_0000,
            code_address: 0x20_0000,
            code_size: 0x10_0000,
            memory_12gib: false,
            reserved_address_space_size: u64::MAX,
            enable_alias_region_extra_size: false,
            aslr_offsets: [0; 4],
        })
        .expect("32-bit layout");
        let space = HostMappedAddressSpace::with_layout(layout);
        let mut kernel = KernelContext::new(1);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xff);
        let pid = kernel
            .create_process_with_backend_and_layout(
                0x0100_f4c0_0932_2000,
                "Pikmin3Test",
                caps,
                space.shared_backend(),
                layout,
            )
            .expect("process");
        let tid = kernel.create_thread(pid, "main", 0, 0, 0, 44, 0);
        kernel.start_thread(tid);

        let mut guest = RegGuest { regs: [0; 32] };
        guest.write_register(1, 0x7ce0_0000);
        kernel
            .handle_svc(svc::SET_HEAP_SIZE, &mut guest, tid)
            .expect("32-bit 0x7ce0_0000 heap must map past 4 GiB PA");
        let heap_base = guest.read_register(1);
        assert_eq!(heap_base, layout.heap_region_start);
        // Probe the very last page of the heap (PA >= 0x1_0000_0000).
        let last_page = heap_base + 0x7ce0_0000 - PAGE_SIZE;
        assert!(space.is_mapped(last_page));
        let view = space.memory_view();
        view.write(last_page, &0xCAFE_BABEu32.to_le_bytes());
        assert_eq!(view.read_vec(last_page, 4), 0xCAFE_BABEu32.to_le_bytes());
    }

    #[test]
    fn maps_at_non_64k_page_aligned_va_and_pa() {
        let mut space = HostMappedAddressSpace::new(32);
        let base = space.guest_base();
        // Map a single 4 KiB page at a 4 KiB-aligned (non-64 KiB-aligned) VA
        // and PA, then alias it to another non-64 KiB-aligned VA.
        let va1 = base + PAGE_SIZE;
        space
            .map_heap(va1, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map at +0x1000");
        space.write_u64(va1, 0x1122_3344_5566_7788);
        assert_eq!(space.read_u64(va1), 0x1122_3344_5566_7788);

        let stack_va = space.page_table().layout().stack_region_start + 3 * PAGE_SIZE;
        space
            .map_memory(stack_va, va1, PAGE_SIZE)
            .expect("alias at +0x3000");
        assert_eq!(space.read_u64(stack_va), 0x1122_3344_5566_7788);
        space
            .unmap_memory(stack_va, va1, PAGE_SIZE)
            .expect("unmap alias at +0x3000");
        assert_eq!(space.read_u64(va1), 0x1122_3344_5566_7788);
    }

    #[test]
    fn jit_v128_soft_fallback_sha1_and_tbl_abi_round_trip() {
        use armeilleure::state::{NativeContext, V128};
        use armeilleure::translation::Translator;

        // Regression test for Win64 x86_64 `V128` ABI (`sret` + stack-slot by-pointer)
        // vs System V register-pair ABI across SHA-1 and TBL soft-fallbacks.
        // Guest code:
        //   0x00: SHA1C   Q0, S1, V2.4S            (0x5E02_0020)
        //   0x04: SHA1SU0 V3.4S, V4.4S, V5.4S      (0x5E05_3083)
        //   0x08: SHA1SU1 V3.4S, V6.4S             (0x5E28_18C3)
        //   0x0c: TBL     V7.16B, {V8.16B}, V9.16B (0x4E09_0107)
        //   0x10: RET                              (0xD65F_03C0)
        const CODE: [u32; 5] = [
            0x5E02_0020,
            0x5E05_3083,
            0x5E28_18C3,
            0x4E09_0107,
            0xD65F_03C0,
        ];

        let space = HostMappedAddressSpace::new(4);
        let ctx = NativeContext::new();
        ctx.set_memory_base(space.native_memory_base());
        ctx.set_x(30, 0);

        let v0 = V128::from_u32(0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476);
        let v1 = V128::from_u32(0xC3D2_E1F0, 0, 0, 0);
        let v2 = V128::from_u32(0x5A82_7999, 0x1122_3344, 0x5566_7788, 0x99AA_BBCC);
        let v3 = V128::from_u64(0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210);
        let v4 = V128::from_u64(0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
        let v5 = V128::from_u64(0xAAAA_BBBB_CCCC_DDDD, 0xEEEE_FFFF_0000_1111);
        let v6 = V128::from_u64(0x1357_9BDF_2468_ACE0, 0x0ECA_8642_FDB9_7531);
        // Table bytes: [0, 1, 2, ..., 15]; indices: reverse [15, 14, ..., 0]
        let v8 = V128::from_u64(0x0706_0504_0302_0100, 0x0F0E_0D0C_0B0A_0908);
        let v9 = V128::from_u64(0x0809_0A0B_0C0D_0E0F, 0x0001_0203_0405_0607);

        ctx.set_v(0, v0);
        ctx.set_v(1, v1);
        ctx.set_v(2, v2);
        ctx.set_v(3, v3);
        ctx.set_v(4, v4);
        ctx.set_v(5, v5);
        ctx.set_v(6, v6);
        ctx.set_v(8, v8);
        ctx.set_v(9, v9);

        let translator = Translator::new();
        let func = translator
            .translate(0x9000_0000, true, |a: u64| {
                usize::try_from(a.checked_sub(0x9000_0000)? / 4)
                    .ok()
                    .and_then(|i| CODE.get(i).copied())
            })
            .expect("translate");
        // SAFETY: matching guest ABI; no guest memory accesses occur.
        unsafe { func.execute(ctx.base_ptr()) };

        // Independent ARMv8 SHA1C reference calculation.
        let mut abcd = [
            v0.extract_u32(0),
            v0.extract_u32(1),
            v0.extract_u32(2),
            v0.extract_u32(3),
        ];
        let mut e = v1.extract_u32(0);
        for lane in 0..4 {
            let choose = ((abcd[2] ^ abcd[3]) & abcd[1]) ^ abcd[3];
            e = e
                .wrapping_add(abcd[0].rotate_left(5))
                .wrapping_add(choose)
                .wrapping_add(v2.extract_u32(lane));
            abcd[1] = abcd[1].rotate_left(30);
            let old_d = abcd[3];
            abcd = [e, abcd[0], abcd[1], abcd[2]];
            e = old_d;
        }
        let expected_sha1c = V128::from_u32(abcd[0], abcd[1], abcd[2], abcd[3]);

        // Independent ARMv8 SHA1SU0 + SHA1SU1 reference calculation.
        let su0 = V128::from_u64(v3.extract_u64(1), v4.extract_u64(0)) ^ (v3 ^ v5);
        let t = su0 ^ (v6 >> 32);
        let te = [
            t.extract_u32(0),
            t.extract_u32(1),
            t.extract_u32(2),
            t.extract_u32(3),
        ];
        let expected_su1 = V128::from_u32(
            te[0].rotate_left(1),
            te[1].rotate_left(1),
            te[2].rotate_left(1),
            te[3].rotate_left(1) ^ te[0].rotate_left(2),
        );

        assert_eq!(ctx.get_v(0), expected_sha1c, "SHA1C V128 ABI mismatch");
        assert_eq!(
            ctx.get_v(3),
            expected_su1,
            "SHA1SU0+SHA1SU1 V128 ABI mismatch"
        );
        // TBL with identity table [0..15] and index vector v9 must return v9 verbatim.
        assert_eq!(ctx.get_v(7), v9, "TBL1 V128 ABI mismatch");
    }

    /// Regression test for 2-register FP across-vector reductions (`FMINNMV`,
    /// `FMAXNMV`, `FMINV`, `FMAXV`) whose `OpCodeSimd` has no `Rm` field.
    #[test]
    fn jit_fminnmv_fmaxnmv_across_vector_does_not_panic_and_computes_extrema() {
        use armeilleure::state::{NativeContext, V128};
        use armeilleure::translation::Translator;

        // FMINNMV S0, V1.4S (0x6EB0_C820)
        // FMAXNMV S2, V1.4S (0x6E30_C822)
        // FMINV   S3, V1.4S (0x6EB0_F823)
        // FMAXV   S4, V1.4S (0x6E30_F824)
        // RET               (0xD65F_03C0)
        const CODE: [u32; 5] = [
            0x6EB0_C820,
            0x6E30_C822,
            0x6EB0_F823,
            0x6E30_F824,
            0xD65F_03C0,
        ];

        let space = HostMappedAddressSpace::new(4);
        let ctx = NativeContext::new();
        ctx.set_memory_base(space.native_memory_base());
        ctx.set_x(30, 0);
        ctx.set_v(
            1,
            V128::from_u32(
                3.5_f32.to_bits(),
                (-2.25_f32).to_bits(),
                7.0_f32.to_bits(),
                0.5_f32.to_bits(),
            ),
        );

        let translator = Translator::new();
        let func = translator
            .translate(0x9000_0000, true, |a: u64| {
                usize::try_from(a.checked_sub(0x9000_0000)? / 4)
                    .ok()
                    .and_then(|i| CODE.get(i).copied())
            })
            .expect("translate FMINNMV/FMAXNMV/FMINV/FMAXV");
        // SAFETY: matching guest ABI; no guest memory accesses occur.
        unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(f32::from_bits(ctx.get_v(0).extract_u32(0)), -2.25);
        assert_eq!(f32::from_bits(ctx.get_v(2).extract_u32(0)), 7.0);
        assert_eq!(f32::from_bits(ctx.get_v(3).extract_u32(0)), -2.25);
        assert_eq!(f32::from_bits(ctx.get_v(4).extract_u32(0)), 7.0);
    }

    /// Regression test for Windows x64 stack-guard probing + `V128` call-slot
    /// reuse: hundreds of sequential `V128` helper calls (`TBL`) in a single
    /// JIT block must reuse scratch stack slots and never skip Windows' 4 KiB
    /// stack guard page (`0xC0000005`).
    #[test]
    fn jit_many_sequential_v128_helper_calls_do_not_overflow_windows_guard_page() {
        use armeilleure::state::{NativeContext, V128};
        use armeilleure::translation::Translator;

        // 320x `TBL V7.16B, {V8.16B}, V9.16B` (0x4E09_0107) + `RET` (0xD65F_03C0).
        // Without call-slot reuse, 320 * 3 * 16 = 15,360 bytes of dead stack
        // slots would skip past Windows' 4 KiB stack guard page.
        let mut code = vec![0x4E09_0107u32; 320];
        code.push(0xD65F_03C0);

        let space = HostMappedAddressSpace::new(4);
        let ctx = NativeContext::new();
        ctx.set_memory_base(space.native_memory_base());
        ctx.set_x(30, 0);
        ctx.set_v(
            8,
            V128::from_u64(0x0706_0504_0302_0100, 0x0F0E_0D0C_0B0A_0908),
        );
        let idx = V128::from_u64(0x0F0E_0D0C_0B0A_0908, 0x0706_0504_0302_0100);
        ctx.set_v(9, idx);

        let translator = Translator::new();
        let func = translator
            .translate(0xA000_0000, true, |a: u64| {
                usize::try_from(a.checked_sub(0xA000_0000)? / 4)
                    .ok()
                    .and_then(|i| code.get(i).copied())
            })
            .expect("translate 320x TBL block");
        // SAFETY: matching guest ABI; no guest memory accesses occur.
        unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(ctx.get_v(7), idx);
    }

    #[cfg(windows)]
    #[test]
    fn protection_table_lists_more_runs_than_fit_inline() {
        use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};

        let mut list = super::SpanList::<(u64, u64), 4>::new();
        for i in 0..9u64 {
            list.push((i, i + 1));
        }
        assert!(list.iter().eq((0..9u64).map(|i| (i, i + 1))));

        let table = super::AtomicProtTable::new(0x1000_0000);
        let runs = |start, end| {
            let mut runs = Vec::new();
            table.for_each_known_run(start, end, |s, e, prot| runs.push((s, e, prot)));
            runs
        };
        assert_eq!(runs(0, 0x1000_0000).len(), 0);

        // Ten isolated read-only pages, then one change covering all but the
        // outer two.
        for i in 0..10u64 {
            table.set_range_locked(i * 0x2000, i * 0x2000 + 0x1000, PAGE_READONLY);
        }
        assert_eq!(runs(0, 0x2_0000).len(), 10);
        table.set_range_locked(0x2000, 0x1_2000, PAGE_NOACCESS);
        assert_eq!(
            runs(0, 0x2_0000),
            vec![
                (0, 0x1000, PAGE_READONLY),
                (0x2000, 0x1_2000, PAGE_NOACCESS),
                (0x1_2000, 0x1_3000, PAGE_READONLY),
            ]
        );
        assert_eq!(
            runs(0x3000, 0x5000),
            vec![(0x3000, 0x5000, PAGE_NOACCESS)],
            "runs are clipped to the queried span"
        );
        table.invalidate_range_locked(0, 0x2_0000);
        assert_eq!(runs(0, 0x2_0000).len(), 0);

        // One run across several words and the 128 MiB leaf boundary.
        table.set_range_locked(0x7FB_F000, 0x804_1000, PAGE_READWRITE);
        assert_eq!(
            runs(0x700_0000, 0x900_0000),
            vec![(0x7FB_F000, 0x804_1000, PAGE_READWRITE)]
        );
    }

    #[test]
    fn protection_table_answers_range_queries() {
        let table = super::AtomicProtTable::new(0x100_0000);
        // Unmapped pages match nothing, not even a protection the table cannot
        // represent. Neither do pages past the end of the reservation.
        for prot in [prot::RW, prot::RO, prot::NONE, prot::OTHER] {
            assert!(!table.is_range_prot(0x0, 0x1000, prot));
            assert!(!table.is_range_prot(0x4000_0000, 0x4000_1000, prot));
        }

        table.set_range_locked(0x0, 0x10_0000, prot::RW);
        assert!(table.is_range_prot(0x0, 0x10_0000, prot::RW));
        assert!(!table.is_range_prot(0x0, 0x10_1000, prot::RW));
        assert!(!table.is_range_prot(0x0, 0x1000, prot::RO));

        table.set_range_locked(0x2000, 0x6000, prot::RO);
        // Inside, exact, and past either edge of the read-only interval.
        assert!(table.is_range_prot(0x3000, 0x4000, prot::RO));
        assert!(table.is_range_prot(0x2000, 0x6000, prot::RO));
        assert!(!table.is_range_prot(0x1000, 0x3000, prot::RO));
        assert!(!table.is_range_prot(0x5000, 0x7000, prot::RO));
        assert!(!table.is_range_prot(0x3000, 0x4000, prot::NONE));

        assert!(table.is_range_prot(0x0, 0x2000, prot::RW));
        assert!(table.is_range_prot(0x6000, 0x8000, prot::RW));
        assert!(!table.is_range_prot(0x0, 0x3000, prot::RW));
        assert!(!table.is_range_prot(0x5000, 0x8000, prot::RW));
        assert!(!table.is_range_prot(0x0, 0x10_0000, prot::RW));
    }

    #[test]
    fn protection_table_lists_runs_that_differ() {
        // Two leaves of 128 MiB each.
        let table = super::AtomicProtTable::new(0x1000_0000);
        let runs = |start, end, prot| {
            let mut runs = Vec::new();
            table.for_each_differing_run(start, end, prot, |s, e| runs.push((s, e)));
            runs
        };

        // Unmapped pages differ from everything, as one run across words and
        // leaves. An empty span has no runs, whatever its alignment.
        for prot in [prot::RW, prot::RO, prot::NONE, prot::OTHER] {
            assert_eq!(runs(0x1000, 0x900_1000, prot), [(0x1000, 0x900_1000)]);
            assert_eq!(runs(0x3000, 0x3000, prot), []);
            assert_eq!(runs(0x2_0000, 0x2_0000, prot), []);
        }

        // Matching pages have none, and all of them differ from another
        // protection, including one the table cannot represent.
        table.set_range_locked(0x0, 0x10_0000, prot::RW);
        assert_eq!(runs(0x0, 0x10_0000, prot::RW), []);
        assert_eq!(runs(0x1_F000, 0x2_1000, prot::RW), []);
        for prot in [prot::RO, prot::NONE, prot::OTHER] {
            assert_eq!(runs(0x1_F000, 0x4_1000, prot), [(0x1_F000, 0x4_1000)]);
        }

        // Neighbors carrying different protections form one run if none of them
        // is the requested one: read-only, no access, then mixed.
        table.set_range_locked(0x2000, 0x4000, prot::RO);
        table.set_range_locked(0x4000, 0x5000, prot::NONE);
        table.invalidate_range_locked(0x5000, 0x7000);
        assert_eq!(runs(0x0, 0x10_0000, prot::RW), [(0x2000, 0x7000)]);
        assert_eq!(
            runs(0x0, 0x8000, prot::RO),
            [(0x0, 0x2000), (0x4000, 0x8000)]
        );
        assert_eq!(
            runs(0x0, 0x8000, prot::NONE),
            [(0x0, 0x4000), (0x5000, 0x8000)]
        );
        // Clipped at both ends, down to single pages.
        assert_eq!(runs(0x3000, 0x6000, prot::RW), [(0x3000, 0x6000)]);
        assert_eq!(runs(0x3000, 0x6000, prot::RO), [(0x4000, 0x6000)]);
        assert_eq!(runs(0x1000, 0x3000, prot::RW), [(0x2000, 0x3000)]);
        assert_eq!(runs(0x6000, 0x7000, prot::RW), [(0x6000, 0x7000)]);
        assert_eq!(runs(0x7000, 0x8000, prot::RW), []);

        // Runs that touch, cross and fill 128 KiB words.
        table.set_range_locked(0x0, 0x10_0000, prot::RW);
        table.set_range_locked(0x1_F000, 0x2_0000, prot::RO);
        table.set_range_locked(0x3_F000, 0x4_1000, prot::RO);
        table.set_range_locked(0x6_0000, 0x8_0000, prot::RO);
        assert_eq!(
            runs(0x0, 0x10_0000, prot::RW),
            [
                (0x1_F000, 0x2_0000),
                (0x3_F000, 0x4_1000),
                (0x6_0000, 0x8_0000)
            ]
        );
        assert_eq!(
            runs(0x0, 0x10_0000, prot::RO),
            [
                (0x0, 0x1_F000),
                (0x2_0000, 0x3_F000),
                (0x4_1000, 0x6_0000),
                (0x8_0000, 0x10_0000)
            ]
        );

        // The 128 MiB leaf boundary, and pages past the end of the table.
        table.set_range_locked(0x7F0_0000, 0x810_0000, prot::RW);
        table.set_range_locked(0x7FF_F000, 0x800_1000, prot::RO);
        assert_eq!(
            runs(0x7F0_0000, 0x810_0000, prot::RW),
            [(0x7FF_F000, 0x800_1000)]
        );
        assert_eq!(
            runs(0x4000_0000, 0x4000_2000, prot::RW),
            [(0x4000_0000, 0x4000_2000)]
        );
    }

    #[test]
    fn protection_table_bridged_runs_merge_small_gaps_and_split_large_ones() {
        let table = super::AtomicProtTable::new(0x100_0000);
        let bridged = |start, end, prot, max_gap| {
            let mut runs = Vec::new();
            table.for_each_differing_run_bridged(start, end, prot, max_gap, |s, e| {
                runs.push((s, e));
            });
            runs
        };

        // Start with 4 MiB already carrying `prot::NONE`.
        table.set_range_locked(0x0, 0x40_0000, prot::NONE);
        assert_eq!(bridged(0x0, 0x40_0000, prot::NONE, 256), []);

        // Differing pages at page 4 (`0x4000`), page 10 (`0xA000`, gap = 5 pages),
        // and page 18 (`0x1_2000`, gap = 7 pages), with leading matching pages
        // `[0..4)` and trailing matching pages `[19..64)`.
        table.set_range_locked(0x4000, 0x5000, prot::RO);
        table.set_range_locked(0xA000, 0xB000, prot::RW);
        table.set_range_locked(0x1_2000, 0x1_3000, prot::RO);

        // `max_gap == 0` reproduces exact unbridged runs and trims both ends.
        assert_eq!(
            bridged(0x0, 0x4_0000, prot::NONE, 0),
            [(0x4000, 0x5000), (0xA000, 0xB000), (0x1_2000, 0x1_3000)]
        );

        // `max_gap == 5` bridges the 5-page gap `[5..10)` into one run, splits
        // on the 7-page gap `[11..18)`, and trims leading/trailing matching pages.
        assert_eq!(
            bridged(0x0, 0x4_0000, prot::NONE, 5),
            [(0x4000, 0xB000), (0x1_2000, 0x1_3000)]
        );

        // `max_gap == 7` bridges both gaps into a single `[0x4000, 0x1_3000)` run.
        assert_eq!(bridged(0x0, 0x4_0000, prot::NONE, 7), [(0x4000, 0x1_3000)]);

        // Multi-word boundary test: two differing pages separated by exactly 256
        // matching pages (`0x10_0000` bytes = 8 full 128 KiB words) merge into
        // one run, while 257 matching pages split cleanly into two runs.
        table.set_range_locked(0x0, 0x40_0000, prot::NONE);
        table.set_range_locked(0x1_0000, 0x1_1000, prot::RW);
        table.set_range_locked(0x11_1000, 0x11_2000, prot::RW); // gap = 256 pages
        assert_eq!(
            bridged(0x0, 0x40_0000, prot::NONE, 256),
            [(0x1_0000, 0x11_2000)]
        );

        table.set_range_locked(0x11_1000, 0x11_2000, prot::NONE);
        table.set_range_locked(0x11_2000, 0x11_3000, prot::RW); // gap = 257 pages
        assert_eq!(
            bridged(0x0, 0x40_0000, prot::NONE, 256),
            [(0x1_0000, 0x1_1000), (0x11_2000, 0x11_3000)]
        );
    }

    /// Compares against a page-by-page model, applying every reported run while
    /// it is being reported, as `reprotect_span` does.
    #[test]
    fn protection_table_differing_runs_match_a_page_model() {
        const PAGES: u64 = 0x100;

        let table = super::AtomicProtTable::new((PAGES * PAGE_SIZE) as usize);
        let mut model = [None; PAGES as usize];
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut random = |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        for _ in 0..4000 {
            let first = random(PAGES);
            let end = first + 1 + random((PAGES - first).min(70));
            let (start_va, end_va) = (first * PAGE_SIZE, end * PAGE_SIZE);
            if random(4) == 0 {
                table.invalidate_range_locked(start_va, end_va);
                model[first as usize..end as usize].fill(None);
                continue;
            }

            let prot = [prot::RW, prot::RO, prot::NONE][random(3) as usize];
            let mut expected: Vec<(u64, u64)> = Vec::new();
            for page in (first..end).filter(|&page| model[page as usize] != Some(prot)) {
                let va = page * PAGE_SIZE;
                match expected.last_mut() {
                    Some(last) if last.1 == va => last.1 += PAGE_SIZE,
                    _ => expected.push((va, va + PAGE_SIZE)),
                }
            }
            assert_eq!(
                table.is_range_prot(start_va, end_va, prot),
                expected.is_empty()
            );

            let mut runs = Vec::new();
            table.for_each_differing_run(start_va, end_va, prot, |s, e| {
                table.invalidate_range_locked(s, e);
                table.set_range_locked(s, e, prot);
                runs.push((s, e));
            });
            assert_eq!(runs, expected);
            assert!(table.is_range_prot(start_va, end_va, prot));
            model[first as usize..end as usize].fill(Some(prot));
        }
    }

    #[test]
    fn protection_stripes_cover_each_touched_slot_once() {
        use super::prot_stripe_mask;

        assert_eq!(prot_stripe_mask(0x0, 0x1000), 1);
        assert_eq!(prot_stripe_mask(0xF_F000, 0x10_0000), 1);
        assert_eq!(prot_stripe_mask(0xF_F000, 0x10_1000), 0b11);
        // Slot 64 shares its stripe with slot 0.
        assert_eq!(prot_stripe_mask(63 << 20, 65 << 20), 1 << 63 | 1);
        assert_eq!(prot_stripe_mask(5 << 20, 68 << 20), !(1 << 4));
        assert_eq!(prot_stripe_mask(5 << 20, 69 << 20), u64::MAX);
        assert_eq!(prot_stripe_mask(0x1000, 1 << 40), u64::MAX);
    }

    /// Host protection of the page at guest address `va`.
    #[cfg(target_os = "macos")]
    fn os_protection(space: &HostMappedAddressSpace, va: u64) -> super::HostProt {
        #[repr(C)]
        #[derive(Default)]
        struct VmRegionBasicInfo64 {
            protection: i32,
            max_protection: i32,
            inheritance: u32,
            shared: u32,
            reserved: u32,
            offset: u64,
            behavior: i32,
            user_wired_count: u16,
        }
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_region(
                target_task: u32,
                address: *mut u64,
                size: *mut u64,
                flavor: i32,
                info: *mut VmRegionBasicInfo64,
                info_cnt: *mut u32,
                object_name: *mut u32,
            ) -> i32;
        }
        const VM_REGION_BASIC_INFO_64: i32 = 9;
        const VM_REGION_BASIC_INFO_COUNT_64: u32 = 9;
        const VM_PROT_READ: i32 = 1;
        const VM_PROT_WRITE: i32 = 2;

        let target = space.native_memory_base() + va;
        let mut address = target;
        let mut size: u64 = 0;
        let mut info = VmRegionBasicInfo64::default();
        let mut count = VM_REGION_BASIC_INFO_COUNT_64;
        let mut object_name: u32 = 0;
        // SAFETY: queries the Mach VM map of the current task for `target`.
        let kr = unsafe {
            mach_vm_region(
                mach_task_self_,
                &raw mut address,
                &raw mut size,
                VM_REGION_BASIC_INFO_64,
                &raw mut info,
                &raw mut count,
                &raw mut object_name,
            )
        };
        assert_eq!(kr, 0, "mach_vm_region failed for {va:#x} (kr={kr})");
        assert!(
            (address..address.saturating_add(size)).contains(&target),
            "{va:#x} is not in the macOS VM map"
        );
        match (
            info.protection & VM_PROT_READ != 0,
            info.protection & VM_PROT_WRITE != 0,
        ) {
            (true, true) => prot::RW,
            (true, false) => prot::RO,
            (false, false) => prot::NONE,
            _ => panic!(
                "unexpected macOS protection {:#x} at {va:#x}",
                info.protection
            ),
        }
    }

    /// Host protection of the page at guest address `va`.
    #[cfg(all(unix, not(target_os = "macos")))]
    fn os_protection(space: &HostMappedAddressSpace, va: u64) -> super::HostProt {
        let address = space.native_memory_base() + va;
        let maps = std::fs::read_to_string("/proc/self/maps").expect("read memory map");
        for line in maps.lines() {
            // "7f0000000000-7f0000001000 rw-s 00000000 00:01 1024 /memfd:..."
            let (range, rest) = line.split_once(' ').expect("address range");
            let (start, end) = range.split_once('-').expect("range bounds");
            let bound = |hex| u64::from_str_radix(hex, 16).expect("hexadecimal address");
            if (bound(start)..bound(end)).contains(&address) {
                return match &rest[..3] {
                    "rw-" => prot::RW,
                    "r--" => prot::RO,
                    "---" => prot::NONE,
                    other => panic!("unexpected protection {other} at {va:#x}"),
                };
            }
        }
        panic!("{va:#x} is not in the memory map");
    }

    /// Host protection of the page at guest address `va`.
    #[cfg(windows)]
    fn os_protection(space: &HostMappedAddressSpace, va: u64) -> super::HostProt {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};

        let mut info = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::zeroed();
        let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
        // SAFETY: `VirtualQuery` only inspects the address, and `info` has room
        // for the `size` bytes it writes. All-zero is a valid value of it.
        unsafe {
            let address = space.reservation.base.add(va as usize);
            assert_ne!(VirtualQuery(address.cast(), info.as_mut_ptr(), size), 0);
            info.assume_init().Protect
        }
    }

    /// Host protection recorded for the page at guest address `va`, if any.
    fn table_protection(space: &HostMappedAddressSpace, va: u64) -> Option<super::HostProt> {
        let table = &space.reservation.prot_table;
        [prot::RW, prot::RO, prot::NONE]
            .into_iter()
            .find(|&prot| table.is_range_prot(va, va + PAGE_SIZE, prot))
    }

    /// The lock that keeps the views of `reservation` in place.
    #[cfg(unix)]
    const fn mapping_lock(
        reservation: &super::HostReservation,
    ) -> &parking_lot::RwLock<super::UnixMappingState> {
        &reservation.unix_mappings
    }

    /// The lock that keeps the views of `reservation` in place.
    #[cfg(windows)]
    const fn mapping_lock(
        reservation: &super::HostReservation,
    ) -> &parking_lot::RwLock<super::WinMappingState> {
        &reservation.win_segments
    }

    /// Maps `len` bytes of fresh physical memory at `va`, backed by `pa`.
    fn map_fresh_range(space: &mut HostMappedAddressSpace, va: u64, pa: u64, len: u64) {
        let mut pages = super::KPageList::new();
        pages.add_range(pa, len / PAGE_SIZE);
        space
            .page_table_mut()
            .map_physical_memory(va, len, &pages)
            .expect("map physical memory");
    }

    #[test]
    fn reprotect_span_fast_skips_already_protected_pages_lock_free() {
        use ryujinx_memory::MemoryPermission;
        use std::sync::mpsc::{RecvTimeoutError, channel};
        use std::time::Duration;

        let mut space = HostMappedAddressSpace::new(4);
        // One view (a chunk on Windows), with two read-only and two read-write
        // pages.
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, 4 * PAGE_SIZE);
        let view = space.memory_view();
        assert!(view.reprotect(va, 2 * PAGE_SIZE, MemoryPermission::READ));

        // Hold every lock a protection change could wait for.
        let mappings = mapping_lock(&space.reservation).write();
        let stripes: Vec<_> = space
            .reservation
            .prot_stripes
            .iter()
            .map(parking_lot::Mutex::lock)
            .collect();

        let (results, received) = channel();
        std::thread::spawn(move || {
            for (offset, permission) in [
                (0, MemoryPermission::READ),
                (2 * PAGE_SIZE, MemoryPermission::READ_WRITE),
                // This one changes something, so it has to wait.
                (0, MemoryPermission::READ_WRITE),
            ] {
                let changed = view.reprotect(va + offset, 2 * PAGE_SIZE, permission);
                results.send(changed).expect("send result");
            }
        });
        for _ in 0..2 {
            assert_eq!(received.recv_timeout(Duration::from_secs(30)), Ok(false));
        }
        assert_eq!(
            received.recv_timeout(Duration::from_millis(100)),
            Err(RecvTimeoutError::Timeout)
        );

        drop(stripes);
        drop(mappings);
        assert_eq!(received.recv_timeout(Duration::from_secs(30)), Ok(true));
    }

    #[test]
    fn reprotect_span_updates_atomic_prot_table_across_multi_stripe_boundary() {
        use ryujinx_memory::MemoryPermission;

        const LEN: u64 = 0x10_0000;

        let mut space = HostMappedAddressSpace::new(4);
        let base = space.page_table().layout().alias_region_start;
        // Centered on a 64 MiB boundary, where stripe 63 is followed by stripe 0,
        // once as a standalone view and once as chunk views, which only Windows
        // tells apart.
        let standalone = (base + 0x400_0000).next_multiple_of(0x400_0000) - LEN / 2;
        let chunks = standalone + 0x400_0000;
        map_fresh_range(&mut space, standalone, 0x8400_0000, LEN);
        map_fresh_range(&mut space, chunks, 0x8500_1000, LEN);
        #[cfg(windows)]
        assert_eq!(space.reservation.win_segments.read().chunks.len(), 2);

        for va in [standalone, chunks] {
            let boundary = va + LEN / 2;
            assert_eq!((boundary >> 20) & 63, 0);
            let view = space.memory_view();

            let (start, end) = (boundary - 3 * PAGE_SIZE, boundary + 2 * PAGE_SIZE);
            assert!(view.reprotect(start, end - start, MemoryPermission::READ));
            assert!(!view.reprotect(start, end - start, MemoryPermission::READ));
            for page in (start - PAGE_SIZE..=end).step_by(PAGE_SIZE as usize) {
                let expected = if (start..end).contains(&page) {
                    prot::RO
                } else {
                    prot::RW
                };
                assert_eq!(table_protection(&space, page), Some(expected));
                assert_eq!(os_protection(&space, page), expected);
            }

            // Overlapping changes from several threads neither deadlock nor leave
            // the table and the OS disagreeing.
            std::thread::scope(|scope| {
                for thread in 0..4u64 {
                    let view = space.memory_view();
                    scope.spawn(move || {
                        for i in 0..200 {
                            let first = (thread * 37 + i * 13) % 200;
                            let permission = if (thread + i) % 2 == 0 {
                                MemoryPermission::READ
                            } else {
                                MemoryPermission::READ_WRITE
                            };
                            view.reprotect(
                                va + first * PAGE_SIZE,
                                (1 + i % 56) * PAGE_SIZE,
                                permission,
                            );
                        }
                    });
                }
            });
            for page in (va..va + LEN).step_by(PAGE_SIZE as usize) {
                assert_eq!(
                    table_protection(&space, page),
                    Some(os_protection(&space, page))
                );
            }
        }
    }

    #[test]
    fn map_and_unmap_invalidate_atomic_prot_table() {
        use ryujinx_memory::MemoryPermission;

        let mut space = HostMappedAddressSpace::new(4);
        let standalone = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let chunk = standalone + 0x20_0000;
        let check = |space: &HostMappedAddressSpace, va: u64, prot: super::HostProt| {
            assert_eq!(table_protection(space, va), Some(prot), "table at {va:#x}");
            assert_eq!(os_protection(space, va), prot, "OS at {va:#x}");
        };

        for (va, pa, len) in [
            (standalone, 0x8400_0000, 0x10_0000),
            (chunk, 0x8500_0000, 0x1_0000),
        ] {
            assert_eq!(table_protection(&space, va), None);
            map_fresh_range(&mut space, va, pa, len);
            check(&space, va, prot::RW);
            check(&space, va + len - PAGE_SIZE, prot::RW);
            assert_eq!(table_protection(&space, va + len), None);

            let view = space.memory_view();
            assert!(view.reprotect(va, 8 * PAGE_SIZE, MemoryPermission::READ));

            // Unmapping pages in the middle keeps the protection of the others,
            // even though Windows has to map a standalone view anew for them.
            space
                .page_table_mut()
                .unmap_physical_memory(va + 3 * PAGE_SIZE, 2 * PAGE_SIZE)
                .expect("unmap two pages");
            for page in 0..9 {
                let page_va = va + page * PAGE_SIZE;
                match page {
                    3 | 4 => assert_eq!(table_protection(&space, page_va), None),
                    8 => check(&space, page_va, prot::RW),
                    _ => check(&space, page_va, prot::RO),
                }
            }
            assert!(!view.reprotect(va, 8 * PAGE_SIZE, MemoryPermission::READ));

            // Pages mapped in their place start out writable, so protecting them
            // must not be skipped over what was there before.
            map_fresh_range(
                &mut space,
                va + 3 * PAGE_SIZE,
                pa + 0x20_3000,
                2 * PAGE_SIZE,
            );
            check(&space, va + 3 * PAGE_SIZE, prot::RW);
            check(&space, va + 4 * PAGE_SIZE, prot::RW);
            assert!(view.reprotect(va, 8 * PAGE_SIZE, MemoryPermission::READ));
            check(&space, va + 3 * PAGE_SIZE, prot::RO);
        }

        // Mapping over part of a view replaces just that part. On Windows it
        // splits a chunk into standalone views.
        let mut page = super::KPageList::new();
        page.add_range(0x8600_6000, 1);
        space
            .reservation
            .map(
                chunk + 6 * PAGE_SIZE,
                &page,
                KMemoryPermission::READ_AND_WRITE,
            )
            .expect("map over a chunk page");
        #[cfg(windows)]
        assert!(space.reservation.win_segments.read().chunks.is_empty());
        check(&space, chunk + 5 * PAGE_SIZE, prot::RO);
        check(&space, chunk + 6 * PAGE_SIZE, prot::RW);
        check(&space, chunk + 7 * PAGE_SIZE, prot::RO);
        check(&space, chunk + 8 * PAGE_SIZE, prot::RW);

        for (va, pages) in [(standalone, 0x100), (chunk, 0x10)] {
            space.reservation.unmap(va, pages).expect("unmap");
            for page in 0..pages {
                assert_eq!(table_protection(&space, va + page * PAGE_SIZE), None);
            }
        }
    }

    /// Unmapping part of a view on Windows briefly maps the rest of it read-write
    /// before restoring its protection. A change made meanwhile must still take
    /// effect there, and on Unix must survive updates to neighboring table entries.
    #[test]
    fn reprotect_is_not_lost_to_concurrent_unmap_of_the_same_view() {
        use ryujinx_memory::MemoryPermission;
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, 0x10_0000);
        let view = space.memory_view();
        let reservation = &*space.reservation;

        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for page in (1..0x100).rev() {
                    reservation.unmap(va + page * PAGE_SIZE, 1).expect("unmap");
                }
                done.store(true, Ordering::Release);
            });
            while !done.load(Ordering::Acquire) {
                for (permission, prot) in [
                    (MemoryPermission::READ, prot::RO),
                    (MemoryPermission::READ_WRITE, prot::RW),
                ] {
                    view.reprotect(va, PAGE_SIZE, permission);
                    // Keeps the view in place while looking at it.
                    let _mappings = mapping_lock(reservation).read();
                    assert_eq!(os_protection(&space, va), prot);
                }
            }
        });
    }

    #[test]
    fn reprotect_skips_identical_protection_and_applies_changes() {
        use super::KPageList;
        use ryujinx_memory::MemoryPermission;

        let mut space = HostMappedAddressSpace::new(4);

        // Pages in a standalone view, and pages sharing a chunk view on Windows.
        let heap_va = space.page_table().layout().heap_region_start;
        space
            .map_heap(heap_va, 4, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap pages");
        let chunk_va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let mut pl = KPageList::new();
        pl.add_range(0x8400_0000, 4);
        space
            .page_table_mut()
            .map_physical_memory(chunk_va, 4 * PAGE_SIZE, &pl)
            .expect("map chunk pages");

        for va in [heap_va, chunk_va] {
            let view = space.memory_view();
            let all = 4 * PAGE_SIZE;

            assert!(!view.reprotect(va, all, MemoryPermission::READ_WRITE));
            assert!(view.reprotect(va, all, MemoryPermission::READ));
            assert!(!view.reprotect(va, all, MemoryPermission::READ));
            assert!(!view.reprotect(va + PAGE_SIZE, PAGE_SIZE, MemoryPermission::READ));
            assert_eq!(os_protection(&space, va + PAGE_SIZE), prot::RO);

            // One differing page is enough to apply the whole span.
            assert!(view.reprotect(va + PAGE_SIZE, PAGE_SIZE, MemoryPermission::READ_WRITE));
            assert_eq!(os_protection(&space, va), prot::RO);
            assert_eq!(os_protection(&space, va + PAGE_SIZE), prot::RW);
            assert!(view.reprotect(va, all, MemoryPermission::READ));
            assert_eq!(os_protection(&space, va + PAGE_SIZE), prot::RO);

            assert!(view.reprotect(va, all, MemoryPermission::READ_WRITE));
            assert!(!view.reprotect(va, all, MemoryPermission::READ_WRITE));
            assert_eq!(os_protection(&space, va + 3 * PAGE_SIZE), prot::RW);
        }
    }

    /// `mprotect` succeeds on the reserved hole left by an unmap, so changing a
    /// span across one must not hand out access to it.
    #[test]
    fn reprotect_leaves_unmapped_holes_inaccessible() {
        use ryujinx_memory::MemoryPermission;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, 8 * PAGE_SIZE);
        space
            .page_table_mut()
            .unmap_physical_memory(va + 2 * PAGE_SIZE, 3 * PAGE_SIZE)
            .expect("unmap three pages");
        let view = space.memory_view();

        for (permission, expected) in [
            (MemoryPermission::READ, prot::RO),
            (MemoryPermission::NONE, prot::NONE),
            (MemoryPermission::READ_WRITE, prot::RW),
        ] {
            assert!(view.reprotect(va, 8 * PAGE_SIZE, permission));
            for page in 0..8 {
                let page_va = va + page * PAGE_SIZE;
                let (table, os) = if (2..5).contains(&page) {
                    (None, prot::NONE)
                } else {
                    (Some(expected), expected)
                };
                assert_eq!(table_protection(&space, page_va), table, "page {page}");
                assert_eq!(os_protection(&space, page_va), os, "page {page}");
            }
            // With nothing left to change but the hole, nothing is reported.
            assert!(!view.reprotect(va, 8 * PAGE_SIZE, permission));
            assert!(!view.reprotect(va + 2 * PAGE_SIZE, 3 * PAGE_SIZE, permission));
        }

        // Spans reaching past the reservation are clipped to it.
        let size = view.reservation_size();
        assert!(!view.reprotect(size, PAGE_SIZE, MemoryPermission::READ));
        assert!(!view.reprotect(u64::MAX, u64::MAX, MemoryPermission::READ));
        assert!(!view.reprotect(va, 0, MemoryPermission::READ));
    }

    /// Changes the OS protection of `len` bytes at `va` without recording it.
    fn set_os_protection(space: &HostMappedAddressSpace, va: u64, len: u64, prot: super::HostProt) {
        // SAFETY: the range is mapped, and the test does not access it while it
        // is protected.
        unsafe {
            let address = space.reservation.base.add(va as usize).cast();
            #[cfg(unix)]
            assert_eq!(libc::mprotect(address, len as usize, prot), 0);
            #[cfg(windows)]
            {
                use windows_sys::Win32::System::Memory::VirtualProtect;
                let mut old = 0;
                assert_ne!(VirtualProtect(address, len as usize, prot, &raw mut old), 0);
            }
        }
    }

    #[test]
    fn fault_retries_count_per_site() {
        use super::{FaultRetries, FaultSite, FaultVerdict, MAX_FAULT_RETRIES};

        let site = FaultSite {
            base: 0x1000,
            page: 7,
            mappings: 3,
            protections: 5,
        };
        let mut retries = FaultRetries::default();
        assert!(!retries.exhausted(site));
        for _ in 1..MAX_FAULT_RETRIES {
            assert_eq!(retries.record(site), FaultVerdict::Retry);
        }
        assert_eq!(retries.record(site), FaultVerdict::Force);
        assert!(!retries.exhausted(site));
        for _ in 0..3 {
            assert_eq!(retries.record(site), FaultVerdict::GiveUp);
            assert!(retries.exhausted(site));
        }

        // Another reservation or page, a mapping change and a protection change
        // each start over.
        for other in [
            FaultSite { base: 0, ..site },
            FaultSite { page: 8, ..site },
            FaultSite {
                mappings: 4,
                ..site
            },
            FaultSite {
                protections: 6,
                ..site
            },
        ] {
            assert!(!retries.exhausted(other));
            let mut retries = retries;
            assert_eq!(retries.record(other), FaultVerdict::Retry);
            assert!(!retries.exhausted(site));
        }
    }

    #[test]
    fn repeated_fault_reapplies_protection_and_then_gives_up() {
        use super::MAX_FAULT_RETRIES;
        use ryujinx_memory::MemoryPermission;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, 0x1_0000);
        let view = space.memory_view();
        let fault = || view.reprotect(va, 0x1_0000, MemoryPermission::READ_WRITE);

        // The OS disagrees with the recorded protection, so the faults go on until
        // it is applied again.
        set_os_protection(&space, va, 0x1_0000, prot::NONE);
        for attempt in 1..MAX_FAULT_RETRIES {
            assert!(!fault(), "attempt {attempt}");
            assert_eq!(os_protection(&space, va), prot::NONE);
        }
        assert!(fault());
        assert_eq!(os_protection(&space, va), prot::RW);
        assert!(!view.fault_retries_exhausted(va));

        // If even that does not help, nothing will.
        for _ in 0..3 {
            assert!(!fault());
            assert!(view.fault_retries_exhausted(va));
        }
        assert!(!view.fault_retries_exhausted(va + PAGE_SIZE));
        std::thread::scope(|scope| {
            scope.spawn(|| assert!(!view.fault_retries_exhausted(va)));
        });

        // A protection that does change starts over, as does a new mapping.
        assert!(view.reprotect(va, PAGE_SIZE, MemoryPermission::READ));
        assert!(!view.fault_retries_exhausted(va));
        assert!(fault());
        for _ in 0..=MAX_FAULT_RETRIES {
            fault();
        }
        assert!(view.fault_retries_exhausted(va));
        map_fresh_range(&mut space, va + 0x20_0000, 0x8480_0000, 0x1_0000);
        assert!(!view.fault_retries_exhausted(va));

        // Nothing resolves a fault on an unmapped page.
        let unmapped = va + 0x40_0000;
        for _ in 0..=MAX_FAULT_RETRIES {
            assert!(!view.fault_retries_exhausted(unmapped));
            assert!(!view.reprotect(unmapped, PAGE_SIZE, MemoryPermission::READ_WRITE));
        }
        assert!(view.fault_retries_exhausted(unmapped));
        #[cfg(unix)]
        assert_eq!(os_protection(&space, unmapped), prot::NONE);
    }

    #[test]
    fn faults_on_alternating_pages_are_never_given_up() {
        use super::MAX_FAULT_RETRIES;
        use ryujinx_memory::MemoryPermission;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, 0x1_0000);
        let view = space.memory_view();

        for attempt in 0..u64::from(MAX_FAULT_RETRIES) * 8 {
            let page_va = va + attempt % 2 * PAGE_SIZE;
            assert!(!view.reprotect(page_va, PAGE_SIZE, MemoryPermission::READ_WRITE));
            assert!(!view.fault_retries_exhausted(page_va));
        }
        // Protecting pages again and again is no fault.
        assert!(view.reprotect(va, PAGE_SIZE, MemoryPermission::NONE));
        for _ in 0..MAX_FAULT_RETRIES * 2 {
            assert!(!view.reprotect(va, PAGE_SIZE, MemoryPermission::NONE));
            assert!(!view.fault_retries_exhausted(va));
        }
    }

    /// Every round, all threads fault on the same page and one of them resolves it.
    /// The others find nothing left to do, far more often in total than a single
    /// fault may be retried.
    #[test]
    fn concurrent_faults_on_one_page_are_never_given_up() {
        use super::MAX_FAULT_RETRIES;
        use ryujinx_memory::MemoryPermission;
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicU32, Ordering};

        const THREADS: usize = 6;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, 0x1_0000);
        let view = space.memory_view();
        let barrier = Barrier::new(THREADS);
        let resolved = AtomicU32::new(0);
        let rounds = MAX_FAULT_RETRIES * 8;

        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(|| {
                    for round in 1..=rounds {
                        if barrier.wait().is_leader() {
                            assert!(view.reprotect(va, PAGE_SIZE, MemoryPermission::READ));
                        }
                        barrier.wait();
                        if view.reprotect(va, PAGE_SIZE, MemoryPermission::READ_WRITE) {
                            resolved.fetch_add(1, Ordering::Relaxed);
                        }
                        assert!(!view.fault_retries_exhausted(va));
                        barrier.wait();
                        assert_eq!(resolved.load(Ordering::Relaxed), round);
                    }
                });
            }
        });
        assert_eq!(os_protection(&space, va), prot::RW);
    }

    /// Puts something at `va` whose protection cannot become read-write, behind
    /// the back of the reservation.
    #[cfg(unix)]
    fn sabotage_view(space: &HostMappedAddressSpace, va: u64, len: u64) {
        use std::os::fd::AsRawFd;

        let program = std::env::current_exe().expect("path of the test program");
        let read_only = std::fs::File::open(program).expect("open the test program");
        // SAFETY: replaces a mapped part of the reservation, which the test does
        // not access anymore.
        let mapped = unsafe {
            libc::mmap(
                space.reservation.base.add(va as usize).cast(),
                len as usize,
                libc::PROT_READ,
                libc::MAP_SHARED | libc::MAP_FIXED,
                read_only.as_raw_fd(),
                0,
            )
        };
        assert_ne!(mapped, libc::MAP_FAILED);
    }

    /// Unmaps the view at `va` behind the back of the reservation.
    #[cfg(windows)]
    fn sabotage_view(space: &HostMappedAddressSpace, va: u64, _len: u64) {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // SAFETY: `va` is the start of a view, which the test does not access
        // anymore. Its placeholder keeps other allocations out.
        let unmapped = unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: space.reservation.base.add(va as usize).cast(),
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        };
        assert_ne!(unmapped, 0);
    }

    #[test]
    fn refused_operations_are_reported_to_the_caller() {
        use super::{MAX_FAULT_RETRIES, ReprotectOutcome};
        use ryujinx_horizon_common::kernel_result::OUT_OF_RESOURCE;
        use ryujinx_memory::MemoryPermission;

        // At least 1 MiB, which gets a view of its own everywhere.
        const LEN: u64 = 0x10_0000;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, LEN);
        let view = space.memory_view();
        assert!(view.reprotect(va, LEN, MemoryPermission::READ));
        sabotage_view(&space, va, LEN);

        let reservation = &space.reservation;
        assert_eq!(
            reservation.reprotect(va, LEN / PAGE_SIZE, KMemoryPermission::READ_AND_WRITE),
            Err(OUT_OF_RESOURCE)
        );
        assert_eq!(
            reservation.reprotect_span(va, LEN as usize, prot::RW),
            ReprotectOutcome {
                changed: false,
                refused: true
            }
        );
        // The refused protection is not recorded, and the fault it was meant to
        // resolve does not go on forever.
        assert_eq!(table_protection(&space, va), None);
        for _ in 0..=MAX_FAULT_RETRIES {
            assert!(!view.fault_retries_exhausted(va));
            assert!(!view.reprotect(va, LEN, MemoryPermission::READ_WRITE));
        }
        assert!(view.fault_retries_exhausted(va));

        // A view that cannot be unmapped keeps its pages.
        #[cfg(windows)]
        {
            assert_eq!(
                reservation.unmap(va, LEN / PAGE_SIZE).err(),
                Some(OUT_OF_RESOURCE)
            );
            assert!(view.is_mapped(va));
            assert_eq!(view.decommitted_bytes(), 0);
        }
    }

    #[test]
    fn refusal_hints_name_the_exhausted_resource() {
        use super::refusal_hint;

        #[cfg(target_os = "linux")]
        assert!(refusal_hint(Some(libc::ENOMEM)).contains("vm.max_map_count"));
        #[cfg(all(unix, not(target_os = "linux")))]
        assert!(refusal_hint(Some(libc::ENOMEM)).contains("out of memory"));
        #[cfg(windows)]
        for code in [8, 1450, 1455] {
            assert!(refusal_hint(Some(code)).contains("commit charge"));
        }
        for code in [None, Some(0), Some(5)] {
            assert_eq!(refusal_hint(code), "unexpected error");
        }
    }

    /// `MemoryTracking` holds its own lock while calling `reprotect` and takes the
    /// same lock when notified, so a notification under a reservation lock would
    /// deadlock.
    #[test]
    fn mapping_observers_run_without_reservation_locks() {
        use std::sync::{Arc, Mutex};

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observer: Arc<super::MappingObserver> = {
            let reservation = Arc::clone(&space.reservation);
            let calls = Arc::clone(&calls);
            Arc::new(move |va, size, mapped| {
                assert!(mapping_lock(&reservation).try_write().is_some());
                assert!(reservation.map_write_lock.try_lock().is_ok());
                let page_mapped = reservation.is_mapped(va);
                calls
                    .lock()
                    .expect("calls")
                    .push((va, size, mapped, page_mapped));
            })
        };
        space.memory_view().register_mapping_observer(&observer);

        map_fresh_range(&mut space, va, 0x8400_0000, 4 * PAGE_SIZE);
        space
            .reservation
            .reprotect(va, 2, KMemoryPermission::READ_AND_WRITE)
            .expect("reprotect");
        space.reservation.unmap(va, 4).expect("unmap");
        assert_eq!(
            *calls.lock().expect("calls"),
            [
                (va, 4 * PAGE_SIZE, true, true),
                (va, 2 * PAGE_SIZE, true, true),
                (va, 4 * PAGE_SIZE, false, false),
            ]
        );
    }

    #[test]
    fn guest_permission_updates_are_recorded() {
        use ryujinx_memory::MemoryPermission;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, 4 * PAGE_SIZE);
        let view = space.memory_view();

        for (permission, expected) in [
            (KMemoryPermission::READ, prot::RO),
            (KMemoryPermission::NONE, prot::NONE),
            (KMemoryPermission::READ_AND_WRITE, prot::RW),
            (KMemoryPermission::READ, prot::RO),
        ] {
            space
                .reservation
                .reprotect(va + PAGE_SIZE, 2, permission)
                .expect("reprotect");
            for (page, prot) in [prot::RW, expected, expected, prot::RW]
                .into_iter()
                .enumerate()
            {
                let page_va = va + page as u64 * PAGE_SIZE;
                assert_eq!(table_protection(&space, page_va), Some(prot));
                assert_eq!(os_protection(&space, page_va), prot);
            }
        }
        // Tracking skips what the kernel already applied.
        assert!(!view.reprotect(va + PAGE_SIZE, 2 * PAGE_SIZE, MemoryPermission::READ));
        assert!(view.reprotect(va, 4 * PAGE_SIZE, MemoryPermission::READ));
    }

    #[cfg(unix)]
    #[test]
    fn failed_map_records_no_protection() {
        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, PAGE_SIZE);

        // The second run lies beyond any file offset, so only the first is mapped.
        let mut pages = super::KPageList::new();
        pages.add_range(0x8500_0000, 2);
        pages.add_range(1 << 63, 2);
        space
            .reservation
            .map(va + PAGE_SIZE, &pages, KMemoryPermission::READ_AND_WRITE)
            .expect_err("offset out of range");

        assert_eq!(table_protection(&space, va), Some(prot::RW));
        for page in 1..5 {
            assert_eq!(table_protection(&space, va + page * PAGE_SIZE), None);
            assert!(!space.reservation.is_mapped(va + page * PAGE_SIZE));
        }
    }

    #[test]
    fn backing_alias_bypasses_noaccess_reprotect_and_stays_coherent() {
        let mut space = HostMappedAddressSpace::new(4);
        let va = space.page_table().layout().heap_region_start + PAGE_SIZE;
        space
            .map_heap(va, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap page");
        space.write_bytes(va, &[0x11, 0x22, 0x33, 0x44]);

        let view = space.memory_view();
        // Protect the guest view as NOACCESS (just like GPU read-tracking).
        view.reprotect(va, PAGE_SIZE, ryujinx_memory::MemoryPermission::NONE);

        // Backing-alias reads and writes must not fault and must stay coherent
        // with the physical section backing `va`.
        assert_eq!(view.read_vec_backing(va, 4), vec![0x11, 0x22, 0x33, 0x44]);
        view.write_backing(va, &[0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(view.read_vec_backing(va, 4), vec![0xAA, 0xBB, 0xCC, 0xDD]);

        // Restore RW on the guest view and confirm guest reads see the write.
        view.reprotect(va, PAGE_SIZE, ryujinx_memory::MemoryPermission::READ_WRITE);
        let mut guest_buf = [0u8; 4];
        space.read_bytes(va, &mut guest_buf);
        assert_eq!(guest_buf, [0xAA, 0xBB, 0xCC, 0xDD]);
    }

    #[test]
    fn host_rw_alias_uses_mapped_physical_backing_without_aliasing_heap() {
        use super::{
            AddressSpaceConfig, AddressSpaceType, KPageList, MemoryState, create_user_address_space,
        };
        let layout = create_user_address_space(&AddressSpaceConfig {
            as_type: AddressSpaceType::Addr32BitWithoutAlias,
            addr_space_start: 0x20_0000,
            addr_space_end: 0x1_0000_0000,
            code_address: 0x20_0000,
            code_size: 0x200_0000,
            memory_12gib: false,
            reserved_address_space_size: 0x1_0000_0000,
            enable_alias_region_extra_size: false,
            aslr_offsets: [0; 4],
        })
        .expect("32-bit layout");
        let mut space = HostMappedAddressSpace::with_layout(layout);

        // Simulate MK8D: heap page at VA 0x7D60_4000 backed by PA 0xC160_4000
        // (inside APPLICATION_POOL_BASE 0x8400_0000..0xFC00_0000).
        let heap_va = 0x7D60_4000u64;
        let colliding_pa = 0xC160_4000u64;
        let mut heap_pages = KPageList::new();
        heap_pages.add_range(colliding_pa, 1);
        space
            .page_table_mut()
            .map_pages(
                heap_va,
                &heap_pages,
                MemoryState::HEAP,
                KMemoryPermission::READ_AND_WRITE,
            )
            .expect("map heap page");
        space.write_bytes(heap_va, &[0xDE, 0xAD, 0xBE, 0xEF]);

        // Map shared memory at VA == colliding_pa (0xC160_4000), backed by a
        // dedicated non-overlapping physical address in the shared-memory pool.
        let shmem_va = colliding_pa;
        let dedicated_pa = 0x3_0400_0000u64;
        let mut shmem_pages = KPageList::new();
        shmem_pages.add_range(dedicated_pa, 2);
        space
            .page_table_mut()
            .map_pages(
                shmem_va,
                &shmem_pages,
                MemoryState::SHARED_MEMORY,
                KMemoryPermission::READ_AND_WRITE,
            )
            .expect("map shared memory");

        let mut alias = space
            .map_host_rw_alias(shmem_va, 2 * PAGE_SIZE)
            .expect("host RW alias over dedicated physical backing");
        alias.as_mut_slice()[..4].copy_from_slice(&[0x17, 0x07, 0x36, 0x35]);

        // Guest sees the shared-memory write at `shmem_va`, and the live heap
        // page whose PA equals `shmem_va` is completely untouched.
        let mut shmem_out = [0u8; 4];
        space.read_bytes(shmem_va, &mut shmem_out);
        assert_eq!(shmem_out, [0x17, 0x07, 0x36, 0x35]);

        let mut heap_out = [0u8; 4];
        space.read_bytes(heap_va, &mut heap_out);
        assert_eq!(heap_out, [0xDE, 0xAD, 0xBE, 0xEF]);
    }

    #[test]
    fn map_fresh_chunks_coalesce_vads_preserve_aliasing_reprotect_and_zeroing() {
        use super::KPageList;

        let mut space = HostMappedAddressSpace::new(4);
        let alias_base = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let stack_va = (space.page_table().layout().stack_region_start + 0x10_0000) & !0xF_FFFF;

        // Scatter 64 individual 4 KiB fresh commits across one 1 MiB chunk
        // (simulating UE5 FMallocBinned2 alias-space slab commits).
        for i in 0..64u64 {
            let va = alias_base + i * 2 * PAGE_SIZE;
            let kpa = 0x8400_0000u64 + i * PAGE_SIZE;
            let mut pl = KPageList::new();
            pl.add_range(kpa, 1);
            space
                .page_table_mut()
                .map_physical_memory(va, PAGE_SIZE, &pl)
                .expect("map_physical_memory fresh 4 KiB page");
            let tag = (0xA500_0000u32 + i as u32).to_le_bytes();
            space.write_bytes(va, &tag);
        }

        // On Windows, all 64 scattered 4 KiB pages share ONE 1 MiB chunk view!
        #[cfg(windows)]
        {
            let state = space.reservation.win_segments.read();
            assert_eq!(state.chunks.len(), 1);
            assert_eq!(state.chunks[&alias_base].live_count, 64);
        }

        // Verify unmapped odd pages inside the chunk are not mapped and read as 0.
        assert!(!space.memory_view().is_mapped(alias_base + PAGE_SIZE));

        // Verify `get_physical_regions` returns exact kernel PAs, and `svcMapMemory`
        // aliasing of a chunk-backed page shares the exact same host physical memory.
        let src_va = alias_base + 4 * PAGE_SIZE;
        let regions = space.reservation.get_physical_regions(src_va, 1);
        assert_eq!(regions.nodes().len(), 1);
        assert_eq!(regions.nodes()[0].address, 0x8400_2000);

        space
            .page_table_mut()
            .map_memory(stack_va, src_va, PAGE_SIZE)
            .expect("alias chunk page to stack");
        let mut aliased = [0u8; 4];
        space.read_bytes(stack_va, &mut aliased);
        assert_eq!(aliased, (0xA500_0002u32).to_le_bytes());

        // Writing through the alias is immediately visible through the chunk backing view.
        space.write_bytes(stack_va, &[0xFE, 0xED, 0xFA, 0xCE]);
        assert_eq!(
            space.memory_view().read_vec_backing(src_va, 4),
            vec![0xFE, 0xED, 0xFA, 0xCE]
        );

        // Reprotecting across the whole 1 MiB chunk must keep unmapped holes
        // unmapped (`PAGE_NOACCESS`) while updating live pages cleanly.
        space.memory_view().reprotect(
            alias_base,
            0x10_0000,
            ryujinx_memory::MemoryPermission::READ,
        );
        assert!(!space.memory_view().is_mapped(alias_base + PAGE_SIZE));
        space.memory_view().reprotect(
            alias_base,
            0x10_0000,
            ryujinx_memory::MemoryPermission::READ_WRITE,
        );

        // Unmap the alias first, then unmap all 64 scattered chunk pages and
        // verify the chunk tears down cleanly and recycles zeroed host memory.
        space
            .page_table_mut()
            .unmap_memory(stack_va, src_va, PAGE_SIZE)
            .expect("unmap stack alias");
        for i in 0..64u64 {
            let va = alias_base + i * 2 * PAGE_SIZE;
            space
                .page_table_mut()
                .unmap_physical_memory(va, PAGE_SIZE)
                .expect("unmap chunk page");
        }
        #[cfg(windows)]
        {
            let state = space.reservation.win_segments.read();
            assert!(state.chunks.is_empty());
            assert!(state.kpa_to_host.is_empty());
            assert!(state.chunk_host_allocs.is_empty());
            assert_eq!(state.free_chunk_spans.len(), 1);
        }

        // Re-mapping a fresh page into the recycled chunk must observe all zeros.
        let mut pl = KPageList::new();
        pl.add_range(0x8410_0000, 1);
        space
            .page_table_mut()
            .map_physical_memory(alias_base, PAGE_SIZE, &pl)
            .expect("remap recycled chunk");
        let mut zero_check = [0xFFu8; 4];
        space.read_bytes(alias_base, &mut zero_check);
        assert_eq!(zero_check, [0, 0, 0, 0]);
    }

    #[test]
    fn map_fresh_handles_non_64k_lengths_bordering_64k_standalone_views() {
        use super::KPageList;

        let mut space = HostMappedAddressSpace::new(4);
        let alias_base = (space.page_table().layout().alias_region_start + 0x40_0000) & !0xF_FFFF;

        // 1) Map a 1.875 MiB (`0x1e_0000`) standalone range ending at a 64 KiB
        //    (non-1 MiB) boundary `alias_base + 0x1e_0000` (exact pattern hit by
        //    Nintendo Switch Sports Resort's NinVirtualAddressHeap).
        let mut large = KPageList::new();
        large.add_range(0x8400_0000, 0x1e_0000 / PAGE_SIZE);
        space
            .page_table_mut()
            .map_physical_memory(alias_base, 0x1e_0000, &large)
            .expect("map 1.875 MiB standalone range");

        // 2) Immediately after it, map a non-64 KiB `0x2f000` range straddling
        //    the `1 MiB` boundary (`alias_base + 0x1e_0000 .. + 0x20_f000`) with
        //    non-64 KiB-aligned fragmented physical pages.
        let adj_va = alias_base + 0x1e_0000;
        let mut frag = KPageList::new();
        frag.add_range(0x8420_1000, 17);
        frag.add_range(0x8424_3000, 30);
        space
            .page_table_mut()
            .map_physical_memory(adj_va, 0x2_f000, &frag)
            .expect("map 0x2f000 range straddling 1 MiB boundary next to standalone view");
        space.write_bytes(adj_va, &[0x12, 0x34, 0x56, 0x78]);
        space.write_bytes(adj_va + 0x2_e000, &[0xAB, 0xCD, 0xEF, 0x01]);
        let mut head = [0u8; 4];
        let mut tail = [0u8; 4];
        space.read_bytes(adj_va, &mut head);
        space.read_bytes(adj_va + 0x2_e000, &mut tail);
        assert_eq!(head, [0x12, 0x34, 0x56, 0x78]);
        assert_eq!(tail, [0xAB, 0xCD, 0xEF, 0x01]);

        // 3) Unmap `0x2f000` and map a `0x1b000` range at the exact same address.
        space
            .page_table_mut()
            .unmap_physical_memory(adj_va, 0x2_f000)
            .expect("unmap 0x2f000");
        let mut small = KPageList::new();
        small.add_range(0x8428_5000, 0x1_b000 / PAGE_SIZE);
        space
            .page_table_mut()
            .map_physical_memory(adj_va, 0x1_b000, &small)
            .expect("map 0x1b000 range inside 128 KiB tail chunk");
        space.write_bytes(adj_va + 0x1_a000, &[0xDE, 0xAD, 0xC0, 0xDE]);
        let mut check = [0u8; 4];
        space.read_bytes(adj_va + 0x1_a000, &mut check);
        assert_eq!(check, [0xDE, 0xAD, 0xC0, 0xDE]);

        // 4) Map a `> 1 MiB` non-64 KiB length (`0x10_5000`) with fragmented pages.
        let over_va = alias_base + 0x30_0000;
        let mut over = KPageList::new();
        over.add_range(0x8430_1000, 0x10_5000 / PAGE_SIZE);
        space
            .page_table_mut()
            .map_physical_memory(over_va, 0x10_5000, &over)
            .expect("map > 1 MiB non-64 KiB length via chunks");
        space.write_bytes(over_va + 0x10_4000, &[0xCA, 0xFE, 0xBA, 0xBE]);
        let mut over_out = [0u8; 4];
        space.read_bytes(over_va + 0x10_4000, &mut over_out);
        assert_eq!(over_out, [0xCA, 0xFE, 0xBA, 0xBE]);

        // 5) Unmap everything cleanly and confirm full chunk-pool coalescing.
        space
            .page_table_mut()
            .unmap_physical_memory(over_va, 0x10_5000)
            .expect("unmap 0x10_5000");
        space
            .page_table_mut()
            .unmap_physical_memory(adj_va, 0x1_b000)
            .expect("unmap 0x1b000");
        space
            .page_table_mut()
            .unmap_physical_memory(alias_base, 0x1e_0000)
            .expect("unmap 1.875 MiB");
        #[cfg(windows)]
        {
            let state = space.reservation.win_segments.read();
            assert!(state.chunks.is_empty());
            assert!(state.kpa_to_host.is_empty());
            assert!(state.chunk_host_allocs.is_empty());
            assert_eq!(state.free_chunk_spans.len(), 1);
        }
    }

    /// The `len` bytes at guest address `va`, as JIT code accesses them.
    fn guest_bytes(space: &mut HostMappedAddressSpace, va: u64, len: u64) -> &mut [u8] {
        assert!(space.is_mapped(va) && space.is_mapped(va + len - PAGE_SIZE));
        // SAFETY: the range is mapped read-write, and stays that way for the
        // lifetime of the exclusive borrow.
        unsafe { std::slice::from_raw_parts_mut(space.reservation.host_ptr(va), len as usize) }
    }

    fn is_zero(bytes: &[u8]) -> bool {
        bytes.iter().all(|&byte| byte == 0)
    }

    /// Number of pages in `len` bytes of the backing object at `start` that take
    /// up memory.
    #[cfg(target_os = "linux")]
    fn resident_pages(space: &HostMappedAddressSpace, start: u64, len: u64) -> usize {
        let mut pages = vec![0u8; (len / PAGE_SIZE) as usize];
        // SAFETY: the range lies within the linear view, and `pages` has a byte for
        // each of its pages.
        let rc = unsafe {
            libc::mincore(
                space.reservation.backing_base.add(start as usize).cast(),
                len as usize,
                pages.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        pages.iter().filter(|&&page| page & 1 != 0).count()
    }

    /// Number of pages in `len` bytes of the backing object at `start` that are in
    /// the working set through the linear view.
    #[cfg(windows)]
    fn resident_pages(space: &HostMappedAddressSpace, start: u64, len: u64) -> usize {
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        /// `PSAPI_WORKING_SET_EX_INFORMATION`.
        #[repr(C)]
        struct PageInfo {
            address: *const u8,
            /// Bit 0 is set for a page in the working set.
            attributes: usize,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32QueryWorkingSetEx(process: HANDLE, pages: *mut PageInfo, size: u32) -> i32;
        }

        let mut pages: Vec<PageInfo> = (start..start + len)
            .step_by(PAGE_SIZE as usize)
            .map(|pa| PageInfo {
                address: space.reservation.backing_base.wrapping_add(pa as usize),
                attributes: 0,
            })
            .collect();
        // SAFETY: `pages` is valid for reads and writes of its whole size.
        let ok = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                pages.as_mut_ptr(),
                std::mem::size_of_val(pages.as_slice()) as u32,
            )
        };
        assert_ne!(ok, 0);
        pages.iter().filter(|page| page.attributes & 1 != 0).count()
    }

    #[test]
    fn freed_memory_is_decommitted_and_reads_zero_when_remapped() {
        const CYCLES: u64 = 5;
        // Small ranges share a chunk, except on macOS; large ones are mapped at
        // their own physical address.
        const SMALL: u64 = 0x4_0000;
        const LARGE: u64 = 0x50_0000;

        let mut space = HostMappedAddressSpace::new(4);
        let small_va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let large_va = small_va + 0x20_0000;
        let ranges = [
            (small_va, 0x8400_0000, SMALL),
            (large_va, 0x8450_0000, LARGE),
        ];
        let view = space.memory_view();
        let free = space.decommit_physical_callback();

        for cycle in 1..=CYCLES {
            for (va, pa, len) in ranges {
                map_fresh_range(&mut space, va, pa, len);
                let bytes = guest_bytes(&mut space, va, len);
                assert!(is_zero(bytes), "cycle {cycle}, {len:#x} bytes");
                bytes.fill(0xA5);
            }
            // Mapping zeroes what was in use before, and nothing else.
            let reused = if super::DISCARD_ZEROES { 0 } else { cycle - 1 };
            assert_eq!(view.scrubbed_bytes(), reused * (SMALL + LARGE));

            for (va, pa, len) in ranges {
                space
                    .page_table_mut()
                    .unmap_physical_memory(va, len)
                    .expect("unmap physical memory");
                free(pa, len / PAGE_SIZE);
                // A second time has no effect.
                free(pa, len / PAGE_SIZE);
            }
            assert_eq!(view.decommitted_bytes(), cycle * (SMALL + LARGE));
        }
    }

    /// Freed memory used to stay resident in the linear view, so the footprint grew
    /// with every physical page the guest ever used.
    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn freed_memory_leaves_no_footprint_across_cycles() {
        const SMALL: u64 = 0x4_0000;
        const LARGE: u64 = 0x80_0000;

        let mut space = HostMappedAddressSpace::new(4);
        let small_va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let large_va = small_va + 0x20_0000;
        let view = space.memory_view();
        let free = space.decommit_physical_callback();
        let mut small_backing = None;

        for cycle in 0..6 {
            let large_phys = 0x8400_0000 + cycle * LARGE;
            let small_phys = 0x9000_0000 + cycle * SMALL;
            map_fresh_range(&mut space, large_va, large_phys, LARGE);
            map_fresh_range(&mut space, small_va, small_phys, SMALL);
            // Every cycle takes the same pages of the chunk pool, so those cannot
            // pile up either.
            let backing = view.translate_to_backing_pa(small_va).expect("mapped");
            assert_ne!(backing, small_phys);
            assert_eq!(*small_backing.get_or_insert(backing), backing);

            for (va, pa, len) in [(large_va, large_phys, LARGE), (small_va, backing, SMALL)] {
                view.write_backing(va, &vec![0xA5; len as usize]);
                assert!(resident_pages(&space, pa, len) > 0);
                space
                    .page_table_mut()
                    .unmap_physical_memory(va, len)
                    .expect("unmap physical memory");
            }
            free(large_phys, LARGE / PAGE_SIZE);
            free(small_phys, SMALL / PAGE_SIZE);
            assert_eq!(
                resident_pages(&space, 0x8400_0000, (cycle + 1) * LARGE),
                0,
                "cycle {cycle}"
            );
            assert_eq!(resident_pages(&space, backing, SMALL), 0, "cycle {cycle}");
        }
    }

    /// Pages of a chunk are freed together, in one piece per contiguous run, with
    /// nothing left over for when the chunk itself goes away.
    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn unmapping_a_chunk_frees_contiguous_runs_once() {
        use super::{Deferred, KPageList};

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        // Pages 0..32 and 64..96 of one chunk.
        map_fresh_range(&mut space, va, 0x8400_0000, 32 * PAGE_SIZE);
        map_fresh_range(&mut space, va + 64 * PAGE_SIZE, 0x8410_0000, 32 * PAGE_SIZE);
        let view = space.memory_view();
        let backing = view.translate_to_backing_pa(va).expect("mapped");
        for page in (0..32).chain(64..96) {
            view.write(va + page * PAGE_SIZE, &[0xA5; 16]);
        }

        let reservation = &space.reservation;
        let unmap = |first: u64, last: u64| {
            let mut unmapped = KPageList::new();
            let mut deferred = Deferred::default();
            let end = va + last * PAGE_SIZE;
            let ok = reservation.unmap_range_locked(
                &mut mapping_lock(reservation).write(),
                va + first * PAGE_SIZE,
                end,
                &mut unmapped,
                &mut deferred,
            );
            assert!(ok);
            let freed = deferred.freed.clone();
            reservation.finish(deferred);
            let unmapped: Vec<_> = unmapped
                .nodes()
                .iter()
                .map(|node| (node.address, node.pages_count))
                .collect();
            (unmapped, freed)
        };
        let run = |first: u64, last: u64| (backing + first * PAGE_SIZE, backing + last * PAGE_SIZE);

        // A part of a run, leaving its neighbours alone.
        assert_eq!(unmap(8, 16), (vec![(0x8400_8000, 8)], vec![run(8, 16)]));
        assert_eq!(view.decommitted_bytes(), 8 * PAGE_SIZE);
        for page in [0, 7, 16, 31, 64, 95] {
            assert_eq!(view.read_vec(va + page * PAGE_SIZE, 16), [0xA5; 16]);
        }
        assert!(!view.is_mapped(va + 8 * PAGE_SIZE));
        // The hole that is left, and everything around it.
        assert_eq!(unmap(8, 16), (vec![], vec![]));
        assert_eq!(
            unmap(0, 256),
            (
                vec![(0x8400_0000, 8), (0x8401_0000, 16), (0x8410_0000, 32)],
                vec![run(0, 8), run(16, 32), run(64, 96)]
            )
        );
        assert_eq!(view.decommitted_bytes(), 64 * PAGE_SIZE);

        let state = mapping_lock(reservation).read();
        assert!(state.chunks.is_empty());
        assert!(state.kpa_to_host.is_empty());
        assert_eq!(state.free_chunk_spans.len(), 1);
        drop(state);
    }

    #[test]
    fn partial_unmap_of_a_view_keeps_the_rest_and_zeroes_reused_pages() {
        // 1 MiB in the middle of 4 MiB.
        const LEN: u64 = 0x40_0000;
        const HOLE: u64 = 0x10_0000;
        const HOLE_LEN: u64 = 0x10_0000;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let pa = 0x8410_0000;
        map_fresh_range(&mut space, va, pa, LEN);
        guest_bytes(&mut space, va, LEN).fill(0xA5);

        let unmapped = space
            .reservation
            .unmap(va + HOLE, HOLE_LEN / PAGE_SIZE)
            .expect("unmap the middle");
        assert_eq!(unmapped.nodes().len(), 1);
        assert_eq!(unmapped.nodes()[0].address, pa + HOLE);
        assert_eq!(unmapped.pages_count(), HOLE_LEN / PAGE_SIZE);
        // These pages keep their contents until the kernel frees them.
        let view = space.memory_view();
        assert_eq!(view.decommitted_bytes(), 0);
        space.decommit_physical_callback()(pa + HOLE, HOLE_LEN / PAGE_SIZE);
        assert_eq!(view.decommitted_bytes(), HOLE_LEN);
        assert!(!view.is_mapped(va + HOLE));
        assert!(!view.is_mapped(va + HOLE + HOLE_LEN - PAGE_SIZE));

        space
            .reservation
            .map(va + HOLE, &unmapped, KMemoryPermission::READ_AND_WRITE)
            .expect("map the middle again");
        let bytes = guest_bytes(&mut space, va, LEN);
        let (before, rest) = bytes.split_at(HOLE as usize);
        let (hole, after) = rest.split_at(HOLE_LEN as usize);
        assert!(is_zero(hole));
        assert!(before.iter().chain(after).all(|&byte| byte == 0xA5));
    }

    /// Mapping pages that are still in use somewhere else must not zero them.
    #[test]
    fn aliased_pages_are_freed_with_their_last_mapping() {
        const LEN: u64 = 0x1_0000;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let alias_va = (space.page_table().layout().stack_region_start + 0x10_0000) & !0xF_FFFF;
        map_fresh_range(&mut space, va, 0x8400_0000, LEN);
        guest_bytes(&mut space, va, LEN).fill(0xA5);

        let view = space.memory_view();
        let reservation = &space.reservation;
        let pages = reservation.get_physical_regions(va, LEN / PAGE_SIZE);
        let permission = KMemoryPermission::READ_AND_WRITE;
        reservation
            .map(alias_va, &pages, permission)
            .expect("map the alias");
        reservation
            .unmap(va, LEN / PAGE_SIZE)
            .expect("unmap the original");
        assert_eq!(view.decommitted_bytes(), 0);
        assert_eq!(
            view.read_vec(alias_va, LEN as usize),
            vec![0xA5; LEN as usize]
        );

        // Mapping the pages over themselves keeps their contents as well.
        reservation
            .map(alias_va, &pages, permission)
            .expect("map the alias over itself");
        assert_eq!(
            view.read_vec(alias_va, LEN as usize),
            vec![0xA5; LEN as usize]
        );
        assert_eq!((view.decommitted_bytes(), view.scrubbed_bytes()), (0, 0));

        reservation
            .unmap(alias_va, LEN / PAGE_SIZE)
            .expect("unmap the alias");
        reservation.decommit_physical(0x8400_0000, LEN / PAGE_SIZE);
        assert_eq!(view.decommitted_bytes(), LEN);
    }

    #[test]
    fn released_gpu_import_enables_decommit_again() {
        const LEN: u64 = 0x10_0000;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let pa = 0x8400_0000u64;
        let (offset, len) = (pa as usize, LEN as usize);
        let view = space.memory_view();
        let free = space.decommit_physical_callback();
        let unmap_and_free = |space: &mut HostMappedAddressSpace| {
            space
                .page_table_mut()
                .unmap_physical_memory(va, LEN)
                .expect("unmap physical memory");
            free(pa, LEN / PAGE_SIZE);
        };

        map_fresh_range(&mut space, va, pa, LEN);
        guest_bytes(&mut space, va, LEN).fill(0xA5);
        assert!(!view.release_backing_range(offset, len));
        assert!(view.commit_backing_range(offset, len));
        assert!(view.commit_backing_range(offset, len));

        // The GPU may still use the memory, so it stays and is zeroed in place.
        unmap_and_free(&mut space);
        assert_eq!((view.decommitted_bytes(), view.scrubbed_bytes()), (0, LEN));
        // SAFETY: the range lies within the linear view and is committed, and
        // nothing writes to it.
        let backing =
            unsafe { std::slice::from_raw_parts(space.reservation.backing_base.add(offset), len) };
        assert!(is_zero(backing));

        // One of two imports goes away, then the other one.
        assert!(view.release_backing_range(offset, len));
        assert_eq!(view.decommitted_bytes(), 0);
        assert!(view.release_backing_range(offset, len));
        assert_eq!(view.decommitted_bytes(), LEN);
        assert!(!view.release_backing_range(offset, len));

        map_fresh_range(&mut space, va, pa, LEN);
        let bytes = guest_bytes(&mut space, va, LEN);
        assert!(is_zero(bytes));
        bytes.fill(0x5A);
        unmap_and_free(&mut space);
        assert_eq!(view.decommitted_bytes(), 2 * LEN);
    }

    #[test]
    fn releasing_a_range_that_was_not_imported_changes_nothing() {
        use super::DRAM_SLAB_SIZE;

        let space = HostMappedAddressSpace::new(4);
        let view = space.memory_view();
        let slab = DRAM_SLAB_SIZE as usize;
        let two_pages = 2 * PAGE_SIZE as usize;
        let pins = || {
            [0, 1, 2].map(|index| {
                space.reservation.dram_slabs[index]
                    .lock()
                    .as_ref()
                    .map_or(0, |slab| slab.pins)
            })
        };

        // The last page of slab 0 and the first one of slab 1.
        let border = slab - two_pages / 2;
        assert!(view.commit_backing_range(border, two_pages));
        assert_eq!(pins(), [1, 1, 0]);

        let (_, backing_size) = view.backing_host_info();
        for (offset, len) in [
            (0, 3 * slab),
            (2 * slab, slab),
            (slab, 0),
            (backing_size - slab, 2 * slab),
            (usize::MAX, 2),
        ] {
            assert!(!view.release_backing_range(offset, len));
            assert_eq!(pins(), [1, 1, 0]);
        }
        assert!(!view.commit_backing_range(0, 0));
        assert!(!view.commit_backing_range(backing_size, 1));
        assert!(!view.commit_backing_range(usize::MAX, 2));
        assert!(view.release_backing_range(border, two_pages));
        assert_eq!(pins(), [0, 0, 0]);
    }

    /// Threads that share a slab map, dirty and free their pages while the GPU
    /// imports the slab and lets go of it again.
    #[test]
    fn concurrent_reuse_of_a_slab_never_exposes_old_data() {
        use super::KPageList;
        use std::sync::atomic::{AtomicBool, Ordering};

        const LEN: u64 = 0x1_0000;
        const WORKERS: u64 = 4;
        const ROUNDS: u32 = 200;

        let space = HostMappedAddressSpace::new(4);
        let reservation = &space.reservation;
        let view = space.memory_view();
        let base_va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let base_phys = 0x8400_0000u64;
        let running = AtomicBool::new(true);

        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..WORKERS)
                .map(|worker| {
                    scope.spawn(move || {
                        let va = base_va + worker * 0x10_0000;
                        let pa = base_phys + worker * LEN;
                        let permission = KMemoryPermission::READ_AND_WRITE;
                        let mut pages = KPageList::new();
                        pages.add_range(pa, LEN / PAGE_SIZE);
                        for round in 0..ROUNDS {
                            // At their own address and in a chunk by turns.
                            if round % 2 == 0 {
                                reservation.map(va, &pages, permission)
                            } else {
                                reservation.map_fresh(va, &pages, permission)
                            }
                            .expect("map");
                            // SAFETY: the range is mapped read-write until the
                            // unmap below, and only this thread uses it.
                            let bytes = unsafe {
                                std::slice::from_raw_parts_mut(
                                    reservation.host_ptr(va),
                                    LEN as usize,
                                )
                            };
                            assert!(is_zero(bytes), "worker {worker}, round {round}");
                            bytes.fill(0xA5);
                            reservation.unmap(va, LEN / PAGE_SIZE).expect("unmap");
                            reservation.decommit_physical(pa, LEN / PAGE_SIZE);
                        }
                    })
                })
                .collect();
            scope.spawn(|| {
                let (offset, len) = (base_phys as usize, (WORKERS * LEN) as usize);
                while running.load(Ordering::Relaxed) {
                    assert!(view.commit_backing_range(offset, len));
                    std::thread::yield_now();
                    assert!(view.release_backing_range(offset, len));
                }
            });
            // A worker that failed must not leave the importing thread running.
            let mut joined = Ok(());
            for worker in workers {
                let result = worker.join();
                joined = joined.and(result);
            }
            running.store(false, Ordering::Relaxed);
            joined.expect("worker");
        });
        assert!(view.decommitted_bytes() > 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn decommit_physical_punches_memfd_hole_and_zeroes_reaccess() {
        use super::KPageList;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let pa = 0x8000_0000u64;
        let pages = 256u64; // 1 MiB
        let byte_len = (pages * PAGE_SIZE) as usize;

        let mut list = KPageList::new();
        list.add_range(pa, pages);
        space
            .page_table_mut()
            .map_physical_memory(va, pages * PAGE_SIZE, &list)
            .expect("map 1 MiB");

        // Dirty every page so Linux allocates tmpfs/shmem blocks in `backing_fd`.
        let payload = vec![0xA5u8; byte_len];
        space.write_bytes(va, &payload);

        let blocks_of = |fd: libc::c_int| -> i64 {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            let rc = unsafe { libc::fstat(fd, &raw mut st) };
            assert_eq!(rc, 0);
            st.st_blocks
        };
        let before = blocks_of(space.reservation.backing_fd);
        let expected_blocks = i64::try_from(byte_len / 512).unwrap_or(i64::MAX);
        assert!(
            before >= expected_blocks,
            "expected >= {expected_blocks} 512B blocks committed before punch, got {before}",
        );

        let cb = space.decommit_physical_callback();
        cb(pa, pages);

        let after = blocks_of(space.reservation.backing_fd);
        assert!(
            after < before,
            "expected memfd blocks to drop after decommit_physical (before={before}, after={after})"
        );

        let mut check = vec![0xFFu8; 4096];
        space.read_bytes(va, &mut check);
        assert!(
            check.iter().all(|&b| b == 0),
            "punched memfd page must zero-fill on next access"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn decommit_physical_zeroes_gpu_pinned_slab_without_punching_hole() {
        use super::KPageList;

        let mut space = HostMappedAddressSpace::new(4);
        let base_va = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let pinned_pa = 0x8000_0000u64;
        let unpinned_pa = 0x8100_0000u64; // Distinct 4 MiB slab, never GPU-pinned.
        let pages = 256u64; // 1 MiB
        let byte_len = usize::try_from(pages * PAGE_SIZE).unwrap();

        let mut list1 = KPageList::new();
        list1.add_range(pinned_pa, pages);
        space
            .page_table_mut()
            .map_physical_memory(base_va, pages * PAGE_SIZE, &list1)
            .expect("map pinned 1 MiB");

        let second_guest_va = base_va + 0x0040_0000;
        let mut list2 = KPageList::new();
        list2.add_range(unpinned_pa, pages);
        space
            .page_table_mut()
            .map_physical_memory(second_guest_va, pages * PAGE_SIZE, &list2)
            .expect("map unpinned 1 MiB");

        let payload = vec![0xA5u8; byte_len];
        space.write_bytes(base_va, &payload);
        space.write_bytes(second_guest_va, &payload);

        // Pin only the first 4 MiB slab (simulating Vulkan external host-memory import).
        let view = space.memory_view();
        assert!(view.commit_backing_range(usize::try_from(pinned_pa).unwrap(), byte_len));

        let blocks_of = |fd: libc::c_int| -> i64 {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            let rc = unsafe { libc::fstat(fd, &raw mut st) };
            assert_eq!(rc, 0);
            st.st_blocks
        };
        let before = blocks_of(space.reservation.backing_fd);

        let cb = space.decommit_physical_callback();
        cb(pinned_pa, pages);
        let after_pinned = blocks_of(space.reservation.backing_fd);
        assert_eq!(
            after_pinned, before,
            "GPU-pinned slab must zero in-place without punching a memfd hole (before={before}, after={after_pinned})"
        );
        let mut check = vec![0xFFu8; 4096];
        space.read_bytes(base_va, &mut check);
        assert!(
            check.iter().all(|&b| b == 0),
            "GPU-pinned slab pages must be zeroed in-place"
        );

        // Unpinned slab must still punch holes to release Shmem RAM.
        cb(unpinned_pa, pages);
        let after_unpinned = blocks_of(space.reservation.backing_fd);
        assert!(
            after_unpinned < after_pinned,
            "unpinned slab must still punch memfd holes (before={after_pinned}, after={after_unpinned})"
        );
    }

    #[test]
    fn is_range_zero_backing_detects_zero_nonzero_and_unmapped_spans() {
        use super::{GuestMemoryView, KPageList};
        use std::sync::Arc;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x20_0000) & !0xF_FFFF;
        let len = 3 * PAGE_SIZE;
        let mut list = KPageList::new();
        list.add_range(0x8400_0000, 3);
        space
            .page_table_mut()
            .map_physical_memory(va, len, &list)
            .expect("map 3 pages");
        let view = GuestMemoryView {
            reservation: Arc::clone(&space.reservation),
        };

        // Freshly mapped pages + unmapped tail must report all-zero.
        assert!(view.is_range_zero_backing(va, (4 * PAGE_SIZE) as usize));
        // Unaligned sub-page span must also work.
        assert!(view.is_range_zero_backing(va + 3, 97));

        // Write a single non-zero byte near the end of page 2.
        view.write_backing(va + 2 * PAGE_SIZE + 4093, &[1]);
        assert!(!view.is_range_zero_backing(va, (3 * PAGE_SIZE) as usize));
        // Earlier zero pages remain all-zero.
        assert!(view.is_range_zero_backing(va, (2 * PAGE_SIZE) as usize));

        // Clear the byte back to zero and verify all-zero again.
        view.write_backing(va + 2 * PAGE_SIZE + 4093, &[0]);
        assert!(view.is_range_zero_backing(va, (3 * PAGE_SIZE) as usize));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_backing_reads_and_zero_scans_do_not_allocate_memfd_holes() {
        use super::{GuestMemoryView, KPageList};
        use std::sync::Arc;

        let mut space = HostMappedAddressSpace::new(4);
        let va = (space.page_table().layout().alias_region_start + 0x40_0000) & !0xF_FFFF;
        let pa = 0x8800_0000u64;
        let pages = 4096u64; // 16 MiB
        let byte_len = (pages * PAGE_SIZE) as usize;
        let mut list = KPageList::new();
        list.add_range(pa, pages);
        space
            .page_table_mut()
            .map_physical_memory(va, pages * PAGE_SIZE, &list)
            .expect("map 16 MiB");

        let view = GuestMemoryView {
            reservation: Arc::clone(&space.reservation),
        };
        let blocks_of = |fd: libc::c_int| -> i64 {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            assert_eq!(unsafe { libc::fstat(fd, &raw mut st) }, 0);
            st.st_blocks
        };
        let before = blocks_of(space.reservation.backing_fd);

        // Reading, zero-scanning, zero-writing, and write-protecting
        // (`mprotect(PROT_READ)`) 16 MiB of untouched sparse pages must
        // allocate zero additional Shmem blocks on Linux.
        assert!(view.backing_range_has_hole(pa, byte_len));
        assert!(!view.backing_range_has_data(pa, byte_len));
        assert!(view.is_range_zero_backing(va, byte_len));
        let mut dst = vec![0xFFu8; byte_len];
        view.read_backing(va, &mut dst);
        assert!(dst.iter().all(|&b| b == 0));
        view.write_backing(va, &vec![0u8; 65536]);
        assert!(!view.backing_range_has_data(pa, byte_len));
        let _ = view.reprotect(va, byte_len as u64, ryujinx_memory::MemoryPermission::READ);
        let after_reprotect = blocks_of(space.reservation.backing_fd);
        assert_eq!(
            after_reprotect, before,
            "mprotect(PROT_READ) on untouched memfd holes must allocate 0 Shmem blocks (before={before}, after={after_reprotect})"
        );
        let _ = view.reprotect(
            va,
            byte_len as u64,
            ryujinx_memory::MemoryPermission::READ_WRITE,
        );
        let after_sparse = blocks_of(space.reservation.backing_fd);
        assert_eq!(
            after_sparse, before,
            "sparse backing reads/zero-scans/zero-writes must not fault memfd holes into Shmem (before={before}, after={after_sparse})"
        );

        // Writing 1 page at +8 MiB must be detected accurately while leaving
        // the rest of the 16 MiB range unallocated.
        let mid_off = 8 * 1024 * 1024;
        view.write_backing(va + mid_off as u64 + 17, &[0x7E]);
        assert!(view.backing_range_has_data(pa, byte_len));
        assert!(!view.backing_range_has_data(pa, mid_off));
        assert!(!view.backing_range_has_data(
            pa + mid_off as u64 + PAGE_SIZE,
            mid_off - PAGE_SIZE as usize
        ));
        assert!(!view.is_range_zero_backing(va, byte_len));
        assert!(view.is_range_zero_backing(va, mid_off));
        assert!(view.is_range_zero_backing(
            va + mid_off as u64 + PAGE_SIZE,
            mid_off - PAGE_SIZE as usize
        ));
        view.read_backing(va, &mut dst);
        assert_eq!(dst[mid_off + 17], 0x7E);
        assert!(dst[..mid_off].iter().all(|&b| b == 0));
        let after_one_page = blocks_of(space.reservation.backing_fd);
        assert!(
            after_one_page - before <= 64,
            "expected <= 64 512B blocks after 1 written page, got {}",
            after_one_page - before
        );
    }

    #[test]
    fn cpu_remap_generation_increments_on_map_alias_and_unmap() {
        let mut space = HostMappedAddressSpace::new(4);
        let view = space.memory_view();
        let g0 = space.cpu_remap_generation();
        assert!(g0 >= 1);
        assert_eq!(view.cpu_remap_generation(), g0);

        let heap_va = space.guest_base();
        space
            .map_heap(heap_va, 2, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");
        let g1 = space.cpu_remap_generation();
        assert!(g1 > g0);
        assert_eq!(view.cpu_remap_generation(), g1);

        let stack_base = space.page_table().layout().stack_region_start;
        space
            .map_memory(stack_base, heap_va, PAGE_SIZE)
            .expect("alias map_memory");
        let g2 = space.cpu_remap_generation();
        assert!(g2 > g1);
        assert_eq!(view.cpu_remap_generation(), g2);

        space
            .unmap_memory(stack_base, heap_va, PAGE_SIZE)
            .expect("unmap_memory");
        let g3 = space.cpu_remap_generation();
        assert!(g3 > g2);
        assert_eq!(view.cpu_remap_generation(), g3);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn flat_kpa_table_contiguous_run_insert_and_collision_rollback_parity() {
        use super::FlatKpaTable;

        // Reference helper mirroring the old two-pass `contains_key` + `insert`.
        let ref_try_insert_run =
            |tbl: &mut FlatKpaTable, kpa_start: u64, host_start: u64, count: u64| -> bool {
                for i in 0..count {
                    if tbl.contains_key(kpa_start + i * PAGE_SIZE) {
                        return false;
                    }
                }
                for i in 0..count {
                    tbl.insert(kpa_start + i * PAGE_SIZE, (host_start + i * PAGE_SIZE, 1));
                }
                true
            };

        let mut fast = FlatKpaTable::new();
        let mut reference = FlatKpaTable::new();
        assert!(fast.is_empty());

        // 1) Multi-leaf contiguous run crossing a 4 MiB L0 leaf boundary (0x40_0000).
        let leaf_boundary = (FlatKpaTable::L1_LEN as u64) * PAGE_SIZE;
        let run1_kpa = leaf_boundary - 3 * PAGE_SIZE;
        let run1_host_addr = 0x1000_0000u64;
        assert!(fast.try_insert_if_vacant_run(run1_kpa, run1_host_addr, 8));
        assert!(ref_try_insert_run(
            &mut reference,
            run1_kpa,
            run1_host_addr,
            8
        ));
        assert_eq!(fast.len(), reference.len());
        assert_eq!(fast.len(), 8);
        for i in 0..8u64 {
            let kpa = run1_kpa + i * PAGE_SIZE;
            assert_eq!(fast.get_mut(&kpa), reference.get_mut(&kpa));
            assert_eq!(
                fast.get_mut(&kpa),
                Some(&mut (run1_host_addr + i * PAGE_SIZE, 1))
            );
        }

        // 2) Collision in the second leaf of a cross-leaf run: must roll back the
        //    entire first-leaf prefix and partial second-leaf prefix, leaving the
        //    pre-existing colliding entry and `len` completely intact.
        let collide_kpa = leaf_boundary - 6 * PAGE_SIZE; // 0..3 vacant, 3..8 collide!
        assert!(!fast.try_insert_if_vacant_run(collide_kpa, 0x2000_0000, 10));
        assert!(!ref_try_insert_run(
            &mut reference,
            collide_kpa,
            0x2000_0000,
            10
        ));
        assert_eq!(fast.len(), 8);
        for i in 0..3u64 {
            let kpa = collide_kpa + i * PAGE_SIZE;
            assert!(!fast.contains_key(kpa), "rolled-back prefix must be vacant");
            assert_eq!(fast.contains_key(kpa), reference.contains_key(kpa));
        }
        for i in 0..8u64 {
            let kpa = run1_kpa + i * PAGE_SIZE;
            assert_eq!(
                fast.get_mut(&kpa),
                Some(&mut (run1_host_addr + i * PAGE_SIZE, 1))
            );
        }

        // 3) Cross-leaf rollback when collision happens AFTER crossing into leaf 1:
        //    occupy `leaf_boundary + 10 * PAGE_SIZE`, then try inserting across
        //    `leaf_boundary - 10 * PAGE_SIZE` for 25 pages (first leaf has 0..7 vacant,
        //    actually place colliding entry at `2 * leaf_boundary + 2 * PAGE_SIZE` and
        //    insert starting at `2 * leaf_boundary - 4 * PAGE_SIZE` for 8 pages).
        let second_leaf_edge = 2 * leaf_boundary;
        let sentinel_kpa = second_leaf_edge + 2 * PAGE_SIZE;
        let sentinel_host_addr = 0x5555_0000u64;
        assert!(fast.try_insert_if_vacant_run(sentinel_kpa, sentinel_host_addr, 1));
        assert!(ref_try_insert_run(
            &mut reference,
            sentinel_kpa,
            sentinel_host_addr,
            1
        ));
        assert_eq!(fast.len(), 9);

        let cross_kpa = second_leaf_edge - 4 * PAGE_SIZE;
        assert!(!fast.try_insert_if_vacant_run(cross_kpa, 0x3000_0000, 8));
        assert!(!ref_try_insert_run(
            &mut reference,
            cross_kpa,
            0x3000_0000,
            8
        ));
        assert_eq!(fast.len(), 9);
        for i in 0..8u64 {
            let kpa = cross_kpa + i * PAGE_SIZE;
            assert_eq!(fast.get_mut(&kpa), reference.get_mut(&kpa));
        }
        assert_eq!(
            fast.get_mut(&sentinel_kpa),
            Some(&mut (sentinel_host_addr, 1))
        );

        // 4) Run crossing the 16 GiB flat-table limit into `overflow`, plus
        //    collision rollback inside `overflow`.
        let flat_limit = (FlatKpaTable::L0_LEN as u64) * leaf_boundary;
        let ovf_sentinel = flat_limit + 2 * PAGE_SIZE;
        assert!(fast.try_insert_if_vacant_run(ovf_sentinel, 0x7777_0000, 1));
        assert!(ref_try_insert_run(
            &mut reference,
            ovf_sentinel,
            0x7777_0000,
            1
        ));
        assert_eq!(fast.len(), 10);

        let ovf_run_kpa = flat_limit - 2 * PAGE_SIZE;
        assert!(!fast.try_insert_if_vacant_run(ovf_run_kpa, 0x4000_0000, 5));
        assert!(!ref_try_insert_run(
            &mut reference,
            ovf_run_kpa,
            0x4000_0000,
            5
        ));
        assert_eq!(fast.len(), 10);
        for i in 0..5u64 {
            let kpa = ovf_run_kpa + i * PAGE_SIZE;
            assert_eq!(fast.get_mut(&kpa), reference.get_mut(&kpa));
        }

        // Now remove the sentinel and verify the 16 GiB boundary-crossing run succeeds.
        fast.remove_run(ovf_sentinel, 1);
        reference.remove_run(ovf_sentinel, 1);
        assert!(fast.try_insert_if_vacant_run(ovf_run_kpa, 0x4000_0000, 5));
        assert!(ref_try_insert_run(
            &mut reference,
            ovf_run_kpa,
            0x4000_0000,
            5
        ));
        assert_eq!(fast.len(), reference.len());
        for i in 0..5u64 {
            let kpa = ovf_run_kpa + i * PAGE_SIZE;
            assert_eq!(fast.get_mut(&kpa), reference.get_mut(&kpa));
        }

        // 5) Clean removal brings both tables back to empty.
        fast.remove_run(run1_kpa, 8);
        fast.remove_run(sentinel_kpa, 1);
        fast.remove_run(ovf_run_kpa, 5);
        assert!(fast.is_empty());
        assert_eq!(fast.len(), 0);
    }

    #[test]
    fn page_bits_match_a_page_model() {
        use super::PageBits;

        const PAGES: usize = 256;

        let mut bits = PageBits::<{ PAGES / 64 }>::default();
        let mut model = [false; PAGES];
        let mut seed = 0x9E37_79B9u32;
        let mut random = |limit: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize % limit
        };
        for step in 0..2000 {
            let lo = random(PAGES + 1);
            let hi = lo + random(PAGES + 1 - lo);
            let present = step % 3 != 0;
            let changed = model[lo..hi].iter().filter(|&&bit| bit != present).count();
            model[lo..hi].fill(present);
            let counted = if present {
                bits.insert(lo, hi)
            } else {
                bits.remove(lo, hi)
            };
            assert_eq!(counted as usize, changed, "step {step}: {lo}..{hi}");

            let lo = random(PAGES + 1);
            let hi = lo + random(PAGES + 1 - lo);
            assert_eq!(bits.any(lo, hi), model[lo..hi].contains(&true));
            let mut covered = [false; PAGES];
            let mut last_end = None;
            bits.for_each_run(lo, hi, |start, end| {
                assert!(lo <= start && start < end && end <= hi);
                assert!(last_end.is_none_or(|last_end| last_end < start));
                last_end = Some(end);
                covered[start..end].fill(true);
            });
            assert_eq!(covered[lo..hi], model[lo..hi], "step {step}: {lo}..{hi}");
        }
    }

    #[test]
    fn flat_kpa_table_reports_contiguous_runs() {
        use super::FlatKpaTable;

        let mut table = FlatKpaTable::new();
        let acquire = |table: &mut FlatKpaTable, kpa: u64, count: u64| {
            let mut runs = Vec::new();
            table.acquire_runs(kpa, count, |host_pa, pages| runs.push((host_pa, pages)));
            runs
        };
        let release = |table: &mut FlatKpaTable, kpa: u64, count: u64| {
            let mut runs = Vec::new();
            table.release_run(kpa, count, |start, end| runs.push((start, end)));
            runs
        };

        // Two host runs next to each other across a leaf boundary, a gap, and a
        // third one.
        let boundary = FlatKpaTable::L1_LEN as u64 * PAGE_SIZE;
        let kpa = boundary - 4 * PAGE_SIZE;
        assert!(table.try_insert_if_vacant_run(kpa, 0x1000_0000, 6));
        assert!(table.try_insert_if_vacant_run(kpa + 6 * PAGE_SIZE, 0x2000_0000, 2));
        assert!(table.try_insert_if_vacant_run(kpa + 10 * PAGE_SIZE, 0x3000_0000, 2));
        assert_eq!(
            acquire(&mut table, kpa, 14),
            [
                (Some(0x1000_0000), 6),
                (Some(0x2000_0000), 2),
                (None, 2),
                (Some(0x3000_0000), 2),
                (None, 2)
            ]
        );

        // Only the last reference frees a page.
        assert_eq!(release(&mut table, kpa + 4 * PAGE_SIZE, 10), []);
        assert_eq!(
            release(&mut table, kpa, 14),
            [
                (0x1000_4000, 0x1000_6000),
                (0x2000_0000, 0x2000_2000),
                (0x3000_0000, 0x3000_2000)
            ]
        );
        assert_eq!(table.len(), 4);
        assert_eq!(release(&mut table, kpa, 14), [(0x1000_0000, 0x1000_4000)]);
        assert!(table.is_empty());
        assert_eq!(release(&mut table, kpa, 14), []);

        // The same across the end of the flat part.
        let kpa = FlatKpaTable::L0_LEN as u64 * boundary - 2 * PAGE_SIZE;
        assert!(table.try_insert_if_vacant_run(kpa, 0x1000_0000, 4));
        assert_eq!(
            acquire(&mut table, kpa, 5),
            [(Some(0x1000_0000), 4), (None, 1)]
        );
        assert_eq!(release(&mut table, kpa, 5), []);
        assert_eq!(release(&mut table, kpa, 5), [(0x1000_0000, 0x1000_4000)]);
        assert!(table.is_empty() && table.overflow.is_empty());
    }

    #[test]
    fn guest_memory_view_with_write_slice_respects_mapping_and_write_tracking() {
        use ryujinx_memory::MemoryPermission;

        let mut space = HostMappedAddressSpace::new(16);
        let base = space.guest_base();
        space
            .map_heap(base, 4, KMemoryPermission::READ_AND_WRITE)
            .expect("map 4 RW pages");
        let view = space.memory_view();

        // 1. Mapped RW range (spanning multiple pages at unaligned offset) succeeds.
        let pattern: Vec<u8> = (0..0x2400usize).map(|i| (i * 13 + 5) as u8).collect();
        let res = view.with_write_slice(base + 0x200, pattern.len(), |dst| {
            dst.copy_from_slice(&pattern);
            true
        });
        assert_eq!(res, Some(true));
        let mut readback = vec![0u8; pattern.len()];
        view.read(base + 0x200, &mut readback);
        assert_eq!(readback, pattern);

        // 2. Write-tracking (`READ`) on any intersecting page must reject direct slice.
        assert!(view.reprotect(base + PAGE_SIZE, PAGE_SIZE, MemoryPermission::READ));
        let mut called = false;
        assert_eq!(
            view.with_write_slice(base + 0x200, pattern.len(), |_| {
                called = true;
                true
            }),
            None
        );
        assert!(!called);

        // 3. `NONE`-tracked interior page must also reject direct slice.
        assert!(view.reprotect(base + PAGE_SIZE, PAGE_SIZE, MemoryPermission::NONE));
        assert_eq!(
            view.with_write_slice(base + 0x200, pattern.len(), |_| true),
            None
        );

        // 4. Restoring `READ_WRITE` re-enables direct in-place slice writes.
        assert!(view.reprotect(base + PAGE_SIZE, PAGE_SIZE, MemoryPermission::READ_WRITE));
        assert_eq!(
            view.with_write_slice(base + 0x200, pattern.len(), |dst| {
                dst.fill(0x5A);
                true
            }),
            Some(true)
        );
        view.read(base + 0x200, &mut readback);
        assert!(readback.iter().all(|&b| b == 0x5A));

        // 5. Partially unmapped range must reject direct slice.
        assert_eq!(
            view.with_write_slice(
                base + 3 * PAGE_SIZE,
                usize::try_from(2 * PAGE_SIZE).unwrap(),
                |_| true
            ),
            None
        );

        // 6. Zero-length slice always succeeds cleanly.
        assert_eq!(
            view.with_write_slice(base, 0, |dst| dst.is_empty()),
            Some(true)
        );
    }

    #[test]
    fn partial_unmap_failure_rolls_back_prefix_and_preserves_data() {
        let mut space = HostMappedAddressSpace::new(16);
        let base = (space.page_table().layout().alias_region_start + 0x10_0000) & !0xF_FFFF;
        let chunk_pages = 1024 * 1024 / PAGE_SIZE; // 1 MiB (256 pages)

        // Two adjacent 1 MiB chunks (`map_fresh_range` < 1 MiB each) plus a
        // standalone 1 MiB mapping so unmapping across them executes multiple
        // OS unmap steps on both Unix and Windows.
        map_fresh_range(&mut space, base, 0x8400_0000, 4 * PAGE_SIZE);
        let second_va = base + chunk_pages * PAGE_SIZE;
        map_fresh_range(&mut space, second_va, 0x8410_0000, 4 * PAGE_SIZE);
        let third_va = second_va + chunk_pages * PAGE_SIZE;
        map_fresh_range(&mut space, third_va, 0x8420_0000, chunk_pages * PAGE_SIZE);

        let view = space.memory_view();
        view.write(base, &[0xAB; 16]);
        view.write(second_va, &[0xCD; 16]);
        view.write(third_va, &[0xEF; 16]);

        let expected_first = space.reservation.get_physical_regions(base, 4);
        let expected_second = space.reservation.get_physical_regions(second_va, 4);
        let expected_third = space
            .reservation
            .get_physical_regions(third_va, chunk_pages);
        assert_eq!(expected_first.pages_count(), 4);
        assert_eq!(expected_second.pages_count(), 4);
        assert_eq!(expected_third.pages_count(), chunk_pages);

        // Fail the second unmap step after the first chunk has been unmapped.
        super::FAIL_UNMAP_STEP.with(|cell| cell.set(2));
        let res = space.reservation.unmap(base, chunk_pages * 3);
        super::FAIL_UNMAP_STEP.with(|cell| cell.set(0));
        assert!(
            res.is_err(),
            "refusal on second part must return an unmap error"
        );

        // All three regions must remain mapped with intact physical pages and
        // untouched guest bytes.
        assert_eq!(
            space
                .reservation
                .get_physical_regions(base, 4)
                .pages_count(),
            expected_first.pages_count()
        );
        assert_eq!(
            space
                .reservation
                .get_physical_regions(second_va, 4)
                .pages_count(),
            expected_second.pages_count()
        );
        assert_eq!(
            space
                .reservation
                .get_physical_regions(third_va, chunk_pages)
                .pages_count(),
            expected_third.pages_count()
        );
        let mut buf1 = [0u8; 16];
        let mut buf2 = [0u8; 16];
        let mut buf3 = [0u8; 16];
        view.read(base, &mut buf1);
        view.read(second_va, &mut buf2);
        view.read(third_va, &mut buf3);
        assert_eq!(buf1, [0xAB; 16]);
        assert_eq!(buf2, [0xCD; 16]);
        assert_eq!(buf3, [0xEF; 16]);

        // Subsequent normal unmap succeeds and returns all pages cleanly.
        let unmapped = space
            .reservation
            .unmap(base, chunk_pages * 3)
            .expect("subsequent unmap succeeds");
        assert_eq!(unmapped.pages_count(), 8 + chunk_pages);
    }
}
