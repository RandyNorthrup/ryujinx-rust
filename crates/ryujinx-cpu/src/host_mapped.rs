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

#[cfg(windows)]
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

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

    /// Record `va_page_idx -> pa` (caller MUST hold `HostReservation::map_write_lock`).
    #[inline]
    fn set_page_locked(&self, va_page_idx: usize, pa: u64) {
        let l1_idx = va_page_idx >> BACKING_L2_BITS;
        let Some(slot) = self.l1.get(l1_idx) else {
            return;
        };
        let mut l2 = slot.load(Ordering::Relaxed);
        if l2.is_null() {
            let leaf = Box::new([const { AtomicU64::new(UNMAPPED_PA) }; BACKING_L2_LEN]);
            l2 = Box::into_raw(leaf);
            slot.store(l2, Ordering::Release);
        }
        // SAFETY: `l2` is a live boxed L2 leaf and writers are serialized.
        unsafe {
            (*l2)[va_page_idx & BACKING_L2_MASK].store(pa, Ordering::Release);
        }
    }

    /// Clear `va_page_idx`, returning the previous `pa` if it was mapped
    /// (caller MUST hold `HostReservation::map_write_lock`).
    #[inline]
    fn take_page_locked(&self, va_page_idx: usize) -> Option<u64> {
        let l1_idx = va_page_idx >> BACKING_L2_BITS;
        let slot = self.l1.get(l1_idx)?;
        let l2 = slot.load(Ordering::Relaxed);
        if l2.is_null() {
            return None;
        }
        // SAFETY: `l2` is a live boxed L2 leaf and writers are serialized.
        let prev =
            unsafe { (*l2)[va_page_idx & BACKING_L2_MASK].swap(UNMAPPED_PA, Ordering::AcqRel) };
        (prev != UNMAPPED_PA).then_some(prev)
    }
}

impl Drop for AtomicBackingTable {
    fn drop(&mut self) {
        for slot in &mut self.l1 {
            let l2 = *slot.get_mut();
            if !l2.is_null() {
                // SAFETY: allocated with `Box::into_raw` in `set_page_locked`.
                unsafe {
                    drop(Box::from_raw(l2));
                }
            }
        }
    }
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

/// Maximum / preferred granularity of coarsened Windows `MapViewOfFile3`
/// chunks (`1 MiB` = 256 pages).
///
/// Virtual-memory-heavy engines (such as UE5 `FMallocBinned2` and Nintendo's
/// `NinVirtualAddressHeap` on Switch 2) issue tens of thousands of 4 KiB-aligned
/// `svcMapPhysicalMemory` calls (including non-64 KiB lengths like `0x2f000` or
/// `0x1b000`, and calls bordering standalone mappings on 64 KiB boundaries).
/// Backing fresh alias commits inside `64 KiB..=1 MiB` pre-mapped
/// `PAGE_NOACCESS` chunk views turns 99.6% of commits into a single
/// `VirtualProtect(PAGE_NOACCESS -> PAGE_READWRITE)` call (~10 µs, zero VAD
/// splits, zero TLB shootdowns) and guarantees 4 KiB-sized commits always
/// succeed regardless of Windows' 64 KiB `MapViewOfFile3` granularity.
#[cfg(windows)]
const WIN_CHUNK_SHIFT: u32 = 20;
#[cfg(windows)]
const WIN_CHUNK_SIZE: u64 = 1u64 << WIN_CHUNK_SHIFT;
/// Sparse `SEC_RESERVE` section tail reserved for chunk views (`8 GiB`
/// virtual span, zero host RAM until individual chunks are committed).
#[cfg(windows)]
const WIN_CHUNK_POOL_SIZE: usize = 0x2_0000_0000;

/// One contiguous sub-region of a Windows placeholder reservation.
///
/// The map of `start -> WinSegment` partitions `[0, reservation.size)`:
/// - `backing_pa: None` represents a `MEM_RESERVE_PLACEHOLDER` range (adjacent
///   unmapped placeholders are always coalesced both in the map and in the OS).
/// - `backing_pa: Some(pa)` represents a live `MapViewOfFile3` view at section
///   offset `pa` (either a standalone mapping or a `64 KiB..=1 MiB` [`WinChunk`]
///   view when `is_chunk` is `true`).
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
struct WinSegment {
    end: u64,
    backing_pa: Option<u64>,
    is_chunk: bool,
}

/// Live-page ledger for one `64 KiB..=1 MiB` (`16..=256`-page) pre-mapped
/// `MapViewOfFile3` chunk view at a `64 KiB`-aligned guest virtual address.
///
/// Unmapped pages inside the chunk stay `PAGE_NOACCESS` so stray guest reads
/// or writes still raise a genuine access violation; mapped pages are flipped
/// with a single `VirtualProtect` without modifying Windows VADs.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
struct WinChunk {
    host_pa_base: u64,
    size: u64,
    live_mask: [u64; 4],
    live_count: u16,
}

#[cfg(windows)]
impl WinChunk {
    const fn new(host_pa_base: u64, size: u64) -> Self {
        Self {
            host_pa_base,
            size,
            live_mask: [0; 4],
            live_count: 0,
        }
    }

    #[inline]
    const fn pages(&self) -> usize {
        (self.size / PAGE_SIZE) as usize
    }

    #[inline]
    const fn is_live(&self, idx: usize) -> bool {
        (self.live_mask[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    const fn set_live(&mut self, idx: usize) -> bool {
        let word = &mut self.live_mask[idx >> 6];
        let bit = 1u64 << (idx & 63);
        if (*word & bit) == 0 {
            *word |= bit;
            self.live_count += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    const fn clear_live(&mut self, idx: usize) -> bool {
        let word = &mut self.live_mask[idx >> 6];
        let bit = 1u64 << (idx & 63);
        if (*word & bit) != 0 {
            *word &= !bit;
            self.live_count -= 1;
            true
        } else {
            false
        }
    }

    /// Invokes `f(run_start, run_end)` for every maximal contiguous run of live
    /// page indices inside `[lo, hi)` (`0 <= lo <= hi <= self.pages()`).
    fn for_each_live_run(&self, lo: usize, hi: usize, mut f: impl FnMut(usize, usize)) {
        let mut i = lo;
        while i < hi {
            if !self.is_live(i) {
                i += 1;
                continue;
            }
            let run_start = i;
            i += 1;
            while i < hi && self.is_live(i) {
                i += 1;
            }
            f(run_start, i);
        }
    }
}

/// A growable list whose first `N` items live on the stack.
///
/// Page-protection changes run inside the fault handler for every tracked guest
/// store and nearly always touch a single span, so they must not reach for the
/// heap.
#[cfg(windows)]
struct SpanList<T, const N: usize> {
    inline: [T; N],
    inline_len: usize,
    spilled: Vec<T>,
}

#[cfg(windows)]
impl<T: Copy + Default, const N: usize> SpanList<T, N> {
    fn new() -> Self {
        Self {
            inline: [T::default(); N],
            inline_len: 0,
            spilled: Vec::new(),
        }
    }

    fn push(&mut self, item: T) {
        if self.inline_len < N {
            self.inline[self.inline_len] = item;
            self.inline_len += 1;
        } else {
            self.spilled.push(item);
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

/// Windows placeholder/view partition, `64 KiB..=1 MiB` chunk pool, and
/// non-default page-protection ledger.
///
/// `protections` records every non-`PAGE_READWRITE` sub-range `[start, end)`
/// (from GPU memory tracking or kernel `reprotect`) so that when Windows
/// partial-unmap splits and remaps a surviving view via `UnmapViewOfFile2` +
/// `MapViewOfFile3`, all per-page `VirtualProtect` flags on the surviving
/// prefix/suffix are restored atomically (mirroring C# `PlaceholderManager`).
#[cfg(windows)]
struct WinMappingState {
    segments: BTreeMap<u64, WinSegment>,
    protections: BTreeMap<u64, (u64, u32)>,
    chunks: BTreeMap<u64, WinChunk>,
    chunk_pool_base: u64,
    /// Coalesced free `64 KiB`-aligned spans (`host_pa_start -> byte_len`)
    /// inside `[chunk_pool_base, chunk_pool_end)`.
    free_chunk_spans: BTreeMap<u64, u64>,
    /// Active chunk backing spans (`host_pa_base -> (size, ext_refs, retired)`).
    chunk_host_allocs: BTreeMap<u64, (u64, u32, bool)>,
    /// Maps a kernel physical page (`kpa`) allocated into the chunk pool to
    /// `(host_section_offset, refcount)` so `svcMapMemory` aliasing maps the
    /// exact same host section page.
    kpa_to_host: HashMap<u64, (u64, u32)>,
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
            protections: BTreeMap::new(),
            chunks: BTreeMap::new(),
            chunk_pool_base,
            free_chunk_spans,
            chunk_host_allocs: BTreeMap::new(),
            kpa_to_host: HashMap::new(),
        }
    }

    fn find_chunk(&self, va: u64) -> Option<(u64, &WinChunk)> {
        let (&cva, chunk) = self.chunks.range(..=va).next_back()?;
        (va < cva + chunk.size).then_some((cva, chunk))
    }

    fn find_chunk_mut(&mut self, va: u64) -> Option<(u64, &mut WinChunk)> {
        let (&cva, chunk) = self.chunks.range_mut(..=va).next_back()?;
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

    fn inc_chunk_ext_ref(&mut self, host_pa: u64) {
        if host_pa >= self.chunk_pool_base {
            if let Some((&base, &mut (size, ref mut refs, _))) =
                self.chunk_host_allocs.range_mut(..=host_pa).next_back()
            {
                if host_pa < base + size {
                    *refs += 1;
                }
            }
        }
    }

    fn dec_chunk_ext_ref(&mut self, host_pa: u64) {
        if host_pa >= self.chunk_pool_base {
            let release = self
                .chunk_host_allocs
                .range_mut(..=host_pa)
                .next_back()
                .and_then(|(&base, (size, refs, retired))| {
                    if host_pa < base + *size {
                        *refs = refs.saturating_sub(1);
                        if *refs == 0 && *retired {
                            return Some((base, *size));
                        }
                    }
                    None
                });
            if let Some((base, size)) = release {
                self.chunk_host_allocs.remove(&base);
                self.release_chunk_span(base, size);
            }
        }
    }

    /// Record Win32 protection `prot` for `[start, end)`, coalescing adjacent
    /// identical intervals and omitting default `PAGE_READWRITE` ranges.
    fn set_protection(&mut self, start: u64, end: u64, prot: u32) {
        use windows_sys::Win32::System::Memory::PAGE_READWRITE;
        if start >= end {
            return;
        }
        let first_key = self
            .protections
            .range(..=start)
            .next_back()
            .map_or(start, |(&k, _)| k);
        let mut overlapping = SpanList::<(u64, u64, u32), 4>::new();
        for (&s, &(e, p)) in self.protections.range(first_key..end) {
            if e > start {
                overlapping.push((s, e, p));
            }
        }

        let mut ins_start = start;
        let mut ins_end = end;
        for (s, e, p) in overlapping.iter() {
            self.protections.remove(&s);
            if s < start {
                if p == prot && prot != PAGE_READWRITE {
                    ins_start = ins_start.min(s);
                } else {
                    self.protections.insert(s, (start, p));
                }
            }
            if e > end {
                if p == prot && prot != PAGE_READWRITE {
                    ins_end = ins_end.max(e);
                } else {
                    self.protections.insert(end, (e, p));
                }
            }
        }

        if prot != PAGE_READWRITE {
            // Coalesce with immediately adjacent left/right intervals of same `prot`.
            if let Some((&prev_s, &(prev_e, prev_p))) =
                self.protections.range(..ins_start).next_back()
            {
                if prev_e == ins_start && prev_p == prot {
                    self.protections.remove(&prev_s);
                    ins_start = prev_s;
                }
            }
            if let Some((&next_s, &(next_e, next_p))) = self.protections.range(ins_end..).next() {
                if next_s == ins_end && next_p == prot {
                    self.protections.remove(&next_s);
                    ins_end = next_e;
                }
            }
            self.protections.insert(ins_start, (ins_end, prot));
        }
    }
}

// ---------------------------------------------------------------------------
// Host reservation + shared backing store
// ---------------------------------------------------------------------------

/// Callback invoked when guest virtual memory mappings change.
///
/// Receives `(guest_va, byte_size, mapped)` where `mapped == false` fires
/// before an unmap completes and `mapped == true` fires after a map or guest
/// permission update completes. Mirrors C# `MemoryManagerHostMapped.Map`/
/// `Unmap` notifying `MemoryTracking`.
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
    /// Placeholder / view partition table and protection ledger covering `[0, size)`.
    #[cfg(windows)]
    win_segments: Mutex<WinMappingState>,
    /// Backing object size in bytes.
    backing_size: usize,
    /// Lock-free 2-level `va_page -> host_pa` table (authority for `is_mapped`
    /// and zero-lock `backing_base` reads/writes).
    backing_table: AtomicBackingTable,
    /// Lock-free 2-level `va_page -> kernel_pa` table on Windows so
    /// `get_physical_regions` recovers exact kernel physical addresses even
    /// when fresh commits live inside coarsened `1 MiB` chunk views.
    #[cfg(windows)]
    kpa_table: AtomicBackingTable,
    /// Writer lock serializing `map`/`unmap` mutations to `backing_table`.
    map_write_lock: Mutex<()>,
    /// Registered mapping-change observers (`MemoryTracking::map`/`unmap`).
    /// Stored as `Weak` so dropping a GPU memory backend unregisters cleanly.
    mapping_observers: Mutex<Vec<Weak<MappingObserver>>>,
}

// SAFETY: the reservation is a raw region addressed by offset; concurrent guest
// access is synchronized by the owner, and the mapping table is mutex-guarded.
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
        let backing_fd = unsafe {
            let name = c"ryujinx-guest-dram";
            libc::memfd_create(name.as_ptr(), 0)
        };
        assert!(backing_fd >= 0, "memfd_create failed");
        // SAFETY: size the backing object; sparse until pages are written.
        let backing_off = libc::off_t::try_from(backing_size).expect("backing size fits off_t");
        let truncated = unsafe { libc::ftruncate(backing_fd, backing_off) };
        assert_eq!(truncated, 0, "ftruncate of backing object failed");

        // SAFETY: persistent unprotected host RW alias of the shared backing
        // object (pages are lazily allocated on first touch, matching `memfd`).
        let backing_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                backing_size,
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
            backing_size,
            backing_table: AtomicBackingTable::new(size),
            map_write_lock: Mutex::new(()),
            mapping_observers: Mutex::new(Vec::new()),
        }
    }

    /// Maps the physical pages of `page_list` at virtual address `va`, with the
    /// given protection. The same physical pages may be mapped at more than one
    /// `va` (aliasing). Records each `va_page -> pa`.
    #[allow(clippy::significant_drop_tightening)]
    fn map(
        &self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let prot = prot_of(permission);
        let mut current_va = va;
        let mut to_insert: Vec<(u64, u64)> = Vec::new();
        for node in page_list.nodes() {
            let len = node.pages_count as usize * PAGE;
            let offset = libc::off_t::try_from(node.address)
                .map_err(|_| ryujinx_horizon_common::kernel_result::INVALID_MEM_RANGE)?;
            // SAFETY: maps the shared backing at physical offset `node.address`
            // over the reserved hole at `base + current_va`. MAP_FIXED
            // atomically replaces it.
            let mapped = unsafe {
                libc::mmap(
                    self.base.add(current_va as usize).cast(),
                    len,
                    prot,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    self.backing_fd,
                    offset,
                )
            };
            if mapped == libc::MAP_FAILED {
                return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
            }
            for i in 0..node.pages_count {
                to_insert.push((current_va + i * PAGE_SIZE, node.address + i * PAGE_SIZE));
            }
            current_va += node.pages_count * PAGE_SIZE;
        }
        // Record the mappings only after all host views are installed.
        {
            let _guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
            for (v, p) in to_insert {
                self.backing_table
                    .set_page_locked((v / PAGE_SIZE) as usize, p);
            }
        }
        let mapped_len = current_va.saturating_sub(va);
        if mapped_len > 0 {
            self.notify_mapping(va, mapped_len, true);
        }
        Ok(())
    }

    /// Maps freshly-allocated pages (same path as `map` on Unix where `mmap`
    /// has no Win32 VAD/placeholder split overhead).
    #[allow(clippy::too_many_lines, clippy::significant_drop_tightening)]
    fn map_fresh(
        &self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.map(va, page_list, permission)
    }

    /// Unmaps `pages_count` pages at `va`, restoring the `PROT_NONE` reserved hole
    /// and returning the physical page runs that backed the range.
    fn unmap(&self, va: u64, pages_count: u64) -> KPageList {
        let byte_len = pages_count.saturating_mul(PAGE_SIZE);
        let mut freed = KPageList::new();
        {
            let _guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
            let base_page = (va / PAGE_SIZE) as usize;
            for i in 0..pages_count as usize {
                if let Some(pa) = self.backing_table.take_page_locked(base_page + i) {
                    freed.add_range(pa, 1);
                }
            }
        }
        if byte_len > 0 {
            self.notify_mapping(va, byte_len, false);
        }
        let len = pages_count as usize * PAGE;
        // SAFETY: restores an anonymous PROT_NONE reserved hole over the range,
        // dropping the shared view so a future map starts from a clean state.
        unsafe {
            libc::mmap(
                self.base.add(va as usize).cast(),
                len,
                libc::PROT_NONE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_FIXED | libc::MAP_NORESERVE,
                -1,
                0,
            );
        }
        freed
    }

    /// Changes the protection of `pages_count` pages at `va`.
    fn reprotect(&self, va: u64, pages_count: u64, permission: KMemoryPermission) {
        let len = pages_count as usize * PAGE;
        // SAFETY: `[va, va + len)` lies within the reservation and is mapped.
        unsafe {
            libc::mprotect(self.base.add(va as usize).cast(), len, prot_of(permission));
        }
        let byte_len = pages_count.saturating_mul(PAGE_SIZE);
        if byte_len > 0 {
            self.notify_mapping(va, byte_len, true);
        }
    }

    /// Changes the host protection of the page-aligned span covering
    /// `[va, va + len)` to a raw `mprotect` mask. The memory-tracking
    /// write-protection primitive (C# `MemoryBlock.Reprotect` as used by
    /// `MemoryTracking`); never grants `PROT_EXEC` -- the JIT does not execute
    /// from the guest reservation.
    fn reprotect_span(&self, va: u64, len: usize, prot: libc::c_int) {
        let start = (va as usize) & !(PAGE - 1);
        let end = (va as usize + len + PAGE - 1) & !(PAGE - 1);
        // SAFETY: the span lies within the fixed reservation; `mprotect` on
        // unmapped holes inside it fails harmlessly (checked by callers via
        // `is_mapped` where it matters), and is async-signal-safe.
        unsafe {
            libc::mprotect(self.base.add(start).cast(), end - start, prot);
        }
    }

    /// Releases physical backing pages in `[pa, pa + pages_count * PAGE_SIZE)`
    /// back to the OS on Linux via `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)`.
    ///
    /// Called only when the kernel physical page allocator's reference count for
    /// those pages has dropped to zero, reclaiming `shmem-rss` immediately and
    /// guaranteeing zero-filled pages on future allocation.
    fn decommit_physical(&self, pa: u64, pages_count: u64) {
        #[cfg(target_os = "linux")]
        {
            let Some(byte_len) = pages_count.checked_mul(PAGE_SIZE) else {
                return;
            };
            let Some(end) = pa.checked_add(byte_len) else {
                return;
            };
            if byte_len == 0 || end > self.backing_size as u64 {
                return;
            }
            if let (Ok(off), Ok(len)) = (libc::off_t::try_from(pa), libc::off_t::try_from(byte_len))
            {
                // SAFETY: `self.backing_fd` is a valid anonymous `memfd` sized to
                // `self.backing_size` and `[off, off + len)` is within bounds and
                // unreferenced by any guest mapping.
                unsafe {
                    libc::fallocate(
                        self.backing_fd,
                        libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                        off,
                        len,
                    );
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (pa, pages_count);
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
            win_segments: Mutex::new(WinMappingState::new(
                size as u64,
                chunk_pool_base,
                total_backing_u64,
            )),
            backing_size: total_backing,
            backing_table: AtomicBackingTable::new(size),
            kpa_table: AtomicBackingTable::new(size),
            map_write_lock: Mutex::new(()),
            mapping_observers: Mutex::new(Vec::new()),
        }
    }

    /// Maps `[start, end)` into an already-unmapped placeholder segment at
    /// physical section offset `pa` with protection `prot`.
    fn map_into_placeholder_locked(
        &self,
        segs: &mut BTreeMap<u64, WinSegment>,
        start: u64,
        end: u64,
        pa: u64,
        prot: u32,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
            MapViewOfFile3, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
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
        segs.remove(&ph_start);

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
                // Restore map invariant on failure.
                segs.insert(ph_start, ph_seg);
                return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
            }
            if ph_start < start {
                segs.insert(
                    ph_start,
                    WinSegment {
                        end: start,
                        backing_pa: None,
                        is_chunk: false,
                    },
                );
            }
            if ph_end > end {
                segs.insert(
                    end,
                    WinSegment {
                        end: ph_end,
                        backing_pa: None,
                        is_chunk: false,
                    },
                );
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
            segs.insert(
                start,
                WinSegment {
                    end,
                    backing_pa: None,
                    is_chunk: false,
                },
            );
            self.coalesce_around_locked(segs, start, end);
            return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
        }

        // Commit the mapped pages in the `SEC_RESERVE` section, then apply the
        // requested protection if narrower than RW.
        // SAFETY: `[base + start, base + end)` is a live RW view of the section.
        let committed = unsafe {
            VirtualAlloc(
                self.base.add(start as usize).cast(),
                len,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if committed.is_null() {
            use windows_sys::Win32::System::Memory::UnmapViewOfFile2;
            unsafe {
                UnmapViewOfFile2(GetCurrentProcess(), mapped, MEM_PRESERVE_PLACEHOLDER);
            }
            segs.insert(
                start,
                WinSegment {
                    end,
                    backing_pa: None,
                    is_chunk: false,
                },
            );
            self.coalesce_around_locked(segs, start, end);
            return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
        }
        // Mirror the commit on the unprotected backing RW view (shares the
        // exact same section pages with zero extra physical memory cost).
        // SAFETY: `[backing_base + pa, backing_base + pa + len)` lies within
        // the `backing_size`-byte view of `backing_handle`.
        let backing_committed = unsafe {
            VirtualAlloc(
                self.backing_base.add(pa as usize).cast(),
                len,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if backing_committed.is_null() {
            use windows_sys::Win32::System::Memory::UnmapViewOfFile2;
            unsafe {
                UnmapViewOfFile2(GetCurrentProcess(), mapped, MEM_PRESERVE_PLACEHOLDER);
            }
            segs.insert(
                start,
                WinSegment {
                    end,
                    backing_pa: None,
                    is_chunk: false,
                },
            );
            self.coalesce_around_locked(segs, start, end);
            return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
        }

        if prot != PAGE_READWRITE {
            let mut old: u32 = 0;
            // SAFETY: `[base + start, base + end)` is a single committed view.
            unsafe {
                VirtualProtect(
                    self.base.add(start as usize).cast(),
                    len,
                    prot,
                    &raw mut old,
                );
            }
        }

        segs.insert(
            start,
            WinSegment {
                end,
                backing_pa: Some(pa),
                is_chunk: false,
            },
        );
        Ok(())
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
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
            MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE, UnmapViewOfFile2, VirtualAlloc,
            VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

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
        let (&ph_start, &ph_seg) = state.segments.range(..=chunk_va).next_back()?;
        if ph_seg.backing_pa.is_some() || ph_seg.end < chunk_end {
            return None;
        }
        let host_pa_base = state.alloc_chunk_pa(chunk_size)?;
        let ph_end = ph_seg.end;
        let len = chunk_size as usize;

        state.segments.remove(&ph_start);
        if ph_start < chunk_va || ph_end > chunk_end {
            // SAFETY: `[chunk_va, chunk_end)` lies strictly inside placeholder `[ph_start, ph_end)`.
            let ok = unsafe {
                VirtualFree(
                    self.base.add(chunk_va as usize).cast(),
                    len,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                )
            };
            if ok == 0 {
                state.segments.insert(ph_start, ph_seg);
                state.retire_or_free_chunk_pa(host_pa_base);
                return None;
            }
            if ph_start < chunk_va {
                state.segments.insert(
                    ph_start,
                    WinSegment {
                        end: chunk_va,
                        backing_pa: None,
                        is_chunk: false,
                    },
                );
            }
            if ph_end > chunk_end {
                state.segments.insert(
                    chunk_end,
                    WinSegment {
                        end: ph_end,
                        backing_pa: None,
                        is_chunk: false,
                    },
                );
            }
        }

        // SAFETY: replaces exact placeholder `[chunk_va, chunk_end)` with a
        // `chunk_size`-byte shared view at `host_pa_base`.
        let mapped = unsafe {
            MapViewOfFile3(
                self.backing_handle,
                GetCurrentProcess(),
                self.base.add(chunk_va as usize).cast(),
                host_pa_base,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        if mapped.Value.is_null() {
            state.segments.insert(
                chunk_va,
                WinSegment {
                    end: chunk_end,
                    backing_pa: None,
                    is_chunk: false,
                },
            );
            self.coalesce_around_locked(&mut state.segments, chunk_va, chunk_end);
            state.retire_or_free_chunk_pa(host_pa_base);
            return None;
        }

        // Commit guest view as `PAGE_NOACCESS` (so unmapped pages fault) and
        // backing RW alias as `PAGE_READWRITE`.
        // SAFETY: `[base + chunk_va, +len)` and `[backing_base + host_pa_base, +len)`
        // are valid live views of `backing_handle`.
        let committed = unsafe {
            VirtualAlloc(
                self.base.add(chunk_va as usize).cast(),
                len,
                MEM_COMMIT,
                PAGE_NOACCESS,
            )
        };
        let backing_committed = if committed.is_null() {
            std::ptr::null_mut()
        } else {
            unsafe {
                VirtualAlloc(
                    self.backing_base.add(host_pa_base as usize).cast(),
                    len,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
        };
        if committed.is_null() || backing_committed.is_null() {
            unsafe {
                UnmapViewOfFile2(GetCurrentProcess(), mapped, MEM_PRESERVE_PLACEHOLDER);
            }
            state.segments.insert(
                chunk_va,
                WinSegment {
                    end: chunk_end,
                    backing_pa: None,
                    is_chunk: false,
                },
            );
            self.coalesce_around_locked(&mut state.segments, chunk_va, chunk_end);
            state.retire_or_free_chunk_pa(host_pa_base);
            return None;
        }

        state.segments.insert(
            chunk_va,
            WinSegment {
                end: chunk_end,
                backing_pa: Some(host_pa_base),
                is_chunk: true,
            },
        );
        state
            .chunks
            .insert(chunk_va, WinChunk::new(host_pa_base, chunk_size));
        Some(host_pa_base)
    }

    /// Demotes any `WinChunk` overlapping `[req_start, req_end)` into normal
    /// standalone `WinSegment` views for its live runs so a non-chunk `map()`
    /// can replace arbitrary sub-ranges without colliding with the chunk view.
    fn demote_chunks_in_range_locked(
        &self,
        state: &mut WinMappingState,
        req_start: u64,
        req_end: u64,
    ) {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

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
        for chunk_va in chunk_vas {
            let Some(chunk) = state.chunks.remove(&chunk_va) else {
                continue;
            };
            let chunk_end = chunk_va + chunk.size;
            state.segments.remove(&chunk_va);
            // SAFETY: `base + chunk_va` is the exact base of the chunk view.
            unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: self.base.add(chunk_va as usize).cast(),
                    },
                    MEM_PRESERVE_PLACEHOLDER,
                );
            }
            state.segments.insert(
                chunk_va,
                WinSegment {
                    end: chunk_end,
                    backing_pa: None,
                    is_chunk: false,
                },
            );
            self.coalesce_around_locked(&mut state.segments, chunk_va, chunk_end);

            let mut live_runs: Vec<(usize, usize)> = Vec::new();
            chunk.for_each_live_run(0, chunk.pages(), |r_lo, r_hi| {
                live_runs.push((r_lo, r_hi));
            });
            for (r_lo, r_hi) in live_runs {
                let run_va = chunk_va + (r_lo as u64) * PAGE_SIZE;
                let run_end = chunk_va + (r_hi as u64) * PAGE_SIZE;
                let host_pa = chunk.host_pa_base + (r_lo as u64) * PAGE_SIZE;
                if self
                    .map_into_placeholder_locked(
                        &mut state.segments,
                        run_va,
                        run_end,
                        host_pa,
                        PAGE_READWRITE,
                    )
                    .is_ok()
                {
                    self.restore_range_protection_locked(&state.protections, run_va, run_end);
                }
                for idx in r_lo..r_hi {
                    state.inc_chunk_ext_ref(chunk.host_pa_base + (idx as u64) * PAGE_SIZE);
                }
            }
            state.retire_or_free_chunk_pa(chunk.host_pa_base);
        }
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
            for k in keys {
                segs.remove(&k);
            }
            // SAFETY: `[r_start, r_end)` consists strictly of contiguous
            // adjacent unmapped placeholders within the reservation.
            unsafe {
                VirtualFree(
                    self.base.add(r_start as usize).cast(),
                    (r_end - r_start) as usize,
                    MEM_RELEASE | WIN_MEM_COALESCE_PLACEHOLDERS,
                );
            }
            segs.insert(
                r_start,
                WinSegment {
                    end: r_end,
                    backing_pa: None,
                    is_chunk: false,
                },
            );
        }
    }

    /// Restores recorded non-default (`!= PAGE_READWRITE`) Win32 protections
    /// across `[start, end)` after a surviving view is remapped.
    fn restore_range_protection_locked(
        &self,
        protections: &BTreeMap<u64, (u64, u32)>,
        start: u64,
        end: u64,
    ) {
        use windows_sys::Win32::System::Memory::VirtualProtect;
        if start >= end {
            return;
        }
        let first_key = protections
            .range(..=start)
            .next_back()
            .map_or(start, |(&k, _)| k);
        for (&p_start, &(p_end, prot)) in protections.range(first_key..end) {
            if p_end <= start {
                continue;
            }
            let sub_s = p_start.max(start);
            let sub_e = p_end.min(end);
            if sub_s < sub_e {
                let mut old: u32 = 0;
                // SAFETY: `[sub_s, sub_e)` lies inside a freshly remapped live view.
                unsafe {
                    VirtualProtect(
                        self.base.add(sub_s as usize).cast(),
                        (sub_e - sub_s) as usize,
                        prot,
                        &raw mut old,
                    );
                }
            }
        }
    }

    /// Unmaps all views overlapping `[req_start, req_end)`, preserving any
    /// surviving prefix/suffix of partially overlapped views along with all
    /// per-page Win32 protections recorded in `state.protections`.
    fn unmap_range_locked(
        &self,
        state: &mut WinMappingState,
        req_start: u64,
        req_end: u64,
        clear_protections: bool,
    ) {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_NOACCESS, PAGE_READWRITE,
            UnmapViewOfFile2, VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let first_key = state
            .segments
            .range(..=req_start)
            .next_back()
            .map_or(req_start, |(&k, _)| k);
        let overlapping: Vec<(u64, WinSegment)> = state
            .segments
            .range(first_key..req_end)
            .filter(|&(_, seg)| seg.end > req_start)
            .map(|(&s, &seg)| (s, seg))
            .collect();

        let mut survivors: Vec<(u64, u64, u64)> = Vec::new();
        let mut min_touched = req_start;
        let mut max_touched = req_end;
        let mut unmapped_any = false;

        for (s, seg) in overlapping {
            let Some(pa) = seg.backing_pa else {
                continue;
            };
            if seg.is_chunk {
                let sub_s = s.max(req_start);
                let sub_e = seg.end.min(req_end);
                if sub_s < sub_e {
                    let lo = ((sub_s - s) / PAGE_SIZE) as usize;
                    let hi = ((sub_e - s) / PAGE_SIZE) as usize;
                    let mut old: u32 = 0;
                    // SAFETY: `[base + sub_s, base + sub_e)` lies inside the live 1 MiB chunk view.
                    unsafe {
                        VirtualProtect(
                            self.base.add(sub_s as usize).cast(),
                            (sub_e - sub_s) as usize,
                            PAGE_NOACCESS,
                            &raw mut old,
                        );
                    }
                    let mut chunk_empty = false;
                    let chunk_host_pa_base = if let Some(chunk) = state.chunks.get_mut(&s) {
                        for idx in lo..hi {
                            chunk.clear_live(idx);
                        }
                        chunk_empty = chunk.live_count == 0;
                        chunk.host_pa_base
                    } else {
                        pa
                    };
                    if chunk_empty {
                        state.chunks.remove(&s);
                        state.segments.remove(&s);
                        unmapped_any = true;
                        min_touched = min_touched.min(s);
                        max_touched = max_touched.max(seg.end);
                        // SAFETY: `base + s` is the exact base of the 1 MiB chunk view.
                        unsafe {
                            UnmapViewOfFile2(
                                GetCurrentProcess(),
                                MEMORY_MAPPED_VIEW_ADDRESS {
                                    Value: self.base.add(s as usize).cast(),
                                },
                                MEM_PRESERVE_PLACEHOLDER,
                            );
                        }
                        state.segments.insert(
                            s,
                            WinSegment {
                                end: seg.end,
                                backing_pa: None,
                                is_chunk: false,
                            },
                        );
                        state.retire_or_free_chunk_pa(chunk_host_pa_base);
                    }
                }
                continue;
            }

            unmapped_any = true;
            min_touched = min_touched.min(s);
            max_touched = max_touched.max(seg.end);
            state.segments.remove(&s);

            // SAFETY: `base + s` is the exact base of a mapped view;
            // `MEM_PRESERVE_PLACEHOLDER` converts it back into a placeholder.
            unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: self.base.add(s as usize).cast(),
                    },
                    MEM_PRESERVE_PLACEHOLDER,
                );
            }
            state.segments.insert(
                s,
                WinSegment {
                    end: seg.end,
                    backing_pa: None,
                    is_chunk: false,
                },
            );

            if s < req_start {
                survivors.push((s, req_start, pa));
            }
            if seg.end > req_end {
                survivors.push((req_end, seg.end, pa + (req_end - s)));
            }
        }

        if unmapped_any {
            self.coalesce_around_locked(&mut state.segments, min_touched, max_touched);
            for (s, e, pa) in survivors {
                if self
                    .map_into_placeholder_locked(&mut state.segments, s, e, pa, PAGE_READWRITE)
                    .is_ok()
                {
                    self.restore_range_protection_locked(&state.protections, s, e);
                }
            }
        }

        if clear_protections {
            state.set_protection(req_start, req_end, PAGE_READWRITE);
        }
    }

    /// Decrements `kpa_to_host` refcounts for unmapped pages, zeroing any
    /// chunk-backed host page whose last reference dropped.
    fn release_kpa_refs_locked(
        &self,
        state: &mut WinMappingState,
        removed: &[(u64, Option<u64>, bool)],
    ) {
        for &(host_pa, kpa_opt, _) in removed {
            if let Some(kpa) = kpa_opt {
                let zero_and_remove = if let Some((_, refcnt)) = state.kpa_to_host.get_mut(&kpa) {
                    *refcnt = refcnt.saturating_sub(1);
                    *refcnt == 0
                } else {
                    false
                };
                if zero_and_remove {
                    state.kpa_to_host.remove(&kpa);
                    // SAFETY: `[backing_base + host_pa, +PAGE)` is a committed RW
                    // page in the chunk pool, now with zero remaining references.
                    unsafe {
                        std::ptr::write_bytes(self.backing_base.add(host_pa as usize), 0, PAGE);
                    }
                }
            }
        }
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
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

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
            let mut state = self.win_segments.lock().expect("win_segments poisoned");

            // Plan all existing chunks and new `64 KiB..=1 MiB` chunks needed to
            // cover `[va, va_end)`, clamping preferred `1 MiB` slots to
            // surrounding `64 KiB`-aligned placeholder boundaries.
            let mut chunks_to_create: Vec<(u64, u64)> = Vec::new();
            let mut covered_chunks: Vec<(u64, u64)> = Vec::new();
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
                    if (lo..hi).any(|idx| chunk.is_live(idx)) {
                        drop(state);
                        return self.map(va, page_list, permission);
                    }
                    covered_chunks.push((cva, c_end));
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
                    chunks_to_create.push((c_start, c_end - c_start));
                    covered_chunks.push((c_start, c_end));
                    cursor = va_end.min(c_end);
                }
            }

            // Ensure no incoming `kpa` is already tracked in `kpa_to_host`.
            for node in page_list.nodes() {
                for i in 0..node.pages_count {
                    let kpa = node.address + i * PAGE_SIZE;
                    if state.kpa_to_host.contains_key(&kpa) {
                        drop(state);
                        return self.map(va, page_list, permission);
                    }
                }
            }

            // Materialize any missing chunk(s).
            let mut newly_created: Vec<u64> = Vec::with_capacity(chunks_to_create.len());
            for &(c_start, c_size) in &chunks_to_create {
                if self
                    .map_chunk_placeholder_locked(&mut state, c_start, c_size)
                    .is_none()
                {
                    // Roll back any newly-created empty chunks before falling back.
                    for cva in newly_created {
                        if let Some(c) = state.chunks.remove(&cva) {
                            state.segments.remove(&cva);
                            // SAFETY: `base + cva` is the newly created chunk view.
                            unsafe {
                                UnmapViewOfFile2(
                                    GetCurrentProcess(),
                                    MEMORY_MAPPED_VIEW_ADDRESS {
                                        Value: self.base.add(cva as usize).cast(),
                                    },
                                    MEM_PRESERVE_PLACEHOLDER,
                                );
                            }
                            let c_end = cva + c.size;
                            state.segments.insert(
                                cva,
                                WinSegment {
                                    end: c_end,
                                    backing_pa: None,
                                    is_chunk: false,
                                },
                            );
                            self.coalesce_around_locked(&mut state.segments, cva, c_end);
                            state.retire_or_free_chunk_pa(c.host_pa_base);
                        }
                    }
                    drop(state);
                    return self.map(va, page_list, permission);
                }
                newly_created.push(c_start);
            }

            // Flip protections on the live sub-range(s) inside the chunk(s).
            for &(c_start, c_end) in &covered_chunks {
                let sub_s = va.max(c_start);
                let sub_e = va_end.min(c_end);
                if prot != PAGE_NOACCESS {
                    let mut old: u32 = 0;
                    // SAFETY: `[base + sub_s, base + sub_e)` lies inside the committed chunk.
                    unsafe {
                        VirtualProtect(
                            self.base.add(sub_s as usize).cast(),
                            (sub_e - sub_s) as usize,
                            prot,
                            &raw mut old,
                        );
                    }
                }
                state.set_protection(sub_s, sub_e, prot);
            }

            // Record live bits, `kpa_to_host`, and lock-free page tables.
            let _table_guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
            let mut cur_va = va;
            for node in page_list.nodes() {
                for i in 0..node.pages_count {
                    let kpa = node.address + i * PAGE_SIZE;
                    let host_pa = {
                        let (cva, chunk) = state
                            .find_chunk_mut(cur_va)
                            .expect("chunk materialized for cur_va");
                        let idx = ((cur_va - cva) / PAGE_SIZE) as usize;
                        chunk.set_live(idx);
                        chunk.host_pa_base + (idx as u64) * PAGE_SIZE
                    };
                    state.kpa_to_host.insert(kpa, (host_pa, 1));
                    let va_page = (cur_va / PAGE_SIZE) as usize;
                    self.backing_table.set_page_locked(va_page, host_pa);
                    self.kpa_table.set_page_locked(va_page, kpa);
                    cur_va += PAGE_SIZE;
                }
            }
        }

        self.notify_mapping(va, total_len, true);
        Ok(())
    }

    /// Maps the physical pages of `page_list` at virtual address `va`, with the
    /// given protection.
    #[allow(clippy::significant_drop_tightening)]
    fn map(
        &self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let total_pages: u64 = page_list.nodes().iter().map(|n| n.pages_count).sum();
        if total_pages == 0 {
            return Ok(());
        }
        let total_len = total_pages.saturating_mul(PAGE_SIZE);
        let prot = win_prot_of(permission);

        {
            let mut state = self.win_segments.lock().expect("win_segments poisoned");

            // Demote any chunk overlapping `[va, va + total_len)` into standalone
            // views before replacing pages.
            self.demote_chunks_in_range_locked(&mut state, va, va + total_len);

            // Release any pre-existing mappings being overwritten in `[va, va + total_len)`.
            let mut overwritten: Vec<(u64, Option<u64>, bool)> = Vec::new();
            {
                let _table_guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
                let base_page = (va / PAGE_SIZE) as usize;
                for i in 0..total_pages as usize {
                    let old_host = self.backing_table.take_page_locked(base_page + i);
                    let old_kpa = self.kpa_table.take_page_locked(base_page + i);
                    if let Some(host_pa) = old_host {
                        overwritten.push((host_pa, old_kpa, false));
                    }
                }
            }
            if !overwritten.is_empty() {
                self.release_kpa_refs_locked(&mut state, &overwritten);
                self.unmap_range_locked(&mut state, va, va + total_len, true);
                for &(host_pa, _, _) in &overwritten {
                    state.dec_chunk_ext_ref(host_pa);
                }
            }

            // Translate each kernel PA through `kpa_to_host` (so `svcMapMemory`
            // aliases of chunk-backed pages share the exact same host section
            // page) and coalesce contiguous `(va, host_pa)` runs.
            let mut entries: Vec<(u64, u64, u64)> = Vec::with_capacity(total_pages as usize);
            let mut runs: Vec<(u64, u64, u64)> = Vec::new();
            let mut bumped_kpas: Vec<(u64, u64)> = Vec::new();
            let mut cur_va = va;
            for node in page_list.nodes() {
                for i in 0..node.pages_count {
                    let kpa = node.address + i * PAGE_SIZE;
                    let host_pa = if let Some((hpa, refcnt)) = state.kpa_to_host.get_mut(&kpa) {
                        *refcnt += 1;
                        let hpa = *hpa;
                        state.inc_chunk_ext_ref(hpa);
                        bumped_kpas.push((kpa, hpa));
                        hpa
                    } else {
                        kpa
                    };
                    entries.push((cur_va, host_pa, kpa));
                    if let Some(last) = runs.last_mut() {
                        if last.1 == cur_va && last.2 + (last.1 - last.0) == host_pa {
                            last.1 = cur_va + PAGE_SIZE;
                        } else {
                            runs.push((cur_va, cur_va + PAGE_SIZE, host_pa));
                        }
                    } else {
                        runs.push((cur_va, cur_va + PAGE_SIZE, host_pa));
                    }
                    cur_va += PAGE_SIZE;
                }
            }

            for (mapped_runs, &(run_va, run_end, run_host_pa)) in runs.iter().enumerate() {
                self.unmap_range_locked(&mut state, run_va, run_end, false);
                if let Err(err) = self.map_into_placeholder_locked(
                    &mut state.segments,
                    run_va,
                    run_end,
                    run_host_pa,
                    prot,
                ) {
                    // Roll back partially installed views and refcount bumps.
                    for &(prev_va, prev_end, _) in &runs[..mapped_runs] {
                        self.unmap_range_locked(&mut state, prev_va, prev_end, true);
                    }
                    for (kpa, hpa) in bumped_kpas {
                        if let Some((_, refcnt)) = state.kpa_to_host.get_mut(&kpa) {
                            *refcnt = refcnt.saturating_sub(1);
                        }
                        state.dec_chunk_ext_ref(hpa);
                    }
                    return Err(err);
                }
                state.set_protection(run_va, run_end, prot);
            }

            let _table_guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
            for (v, host_pa, kpa) in entries {
                let va_page = (v / PAGE_SIZE) as usize;
                self.backing_table.set_page_locked(va_page, host_pa);
                self.kpa_table.set_page_locked(va_page, kpa);
            }
        }

        self.notify_mapping(va, total_len, true);
        Ok(())
    }

    /// Unmaps `pages_count` pages at `va`, restoring placeholder holes (or
    /// `PAGE_NOACCESS` holes inside a `1 MiB` `WinChunk`) and returning the
    /// kernel physical page runs that backed the range.
    fn unmap(&self, va: u64, pages_count: u64) -> KPageList {
        if pages_count == 0 {
            return KPageList::new();
        }
        let byte_len = pages_count.saturating_mul(PAGE_SIZE);
        let end = va + byte_len;
        let mut freed = KPageList::new();
        {
            let mut state = self.win_segments.lock().expect("win_segments poisoned");
            let mut removed: Vec<(u64, Option<u64>, bool)> = Vec::new();
            {
                let _table_guard = self.map_write_lock.lock().expect("map_write_lock poisoned");
                let base_page = (va / PAGE_SIZE) as usize;
                for i in 0..pages_count as usize {
                    let old_host = self.backing_table.take_page_locked(base_page + i);
                    let old_kpa = self.kpa_table.take_page_locked(base_page + i);
                    if let Some(kpa) = old_kpa {
                        freed.add_range(kpa, 1);
                    }
                    if let Some(host_pa) = old_host {
                        let cur_va = va + (i as u64) * PAGE_SIZE;
                        let in_chunk = state.find_chunk(cur_va).is_some_and(|(cva, c)| {
                            c.is_live(((cur_va - cva) / PAGE_SIZE) as usize)
                        });
                        removed.push((host_pa, old_kpa, in_chunk));
                    }
                }
            }
            self.release_kpa_refs_locked(&mut state, &removed);
            self.unmap_range_locked(&mut state, va, end, true);
            for &(host_pa, _, in_chunk) in &removed {
                if !in_chunk {
                    state.dec_chunk_ext_ref(host_pa);
                }
            }
        }
        self.notify_mapping(va, byte_len, false);
        freed
    }

    /// Changes the protection of `pages_count` pages at `va`.
    fn reprotect(&self, va: u64, pages_count: u64, permission: KMemoryPermission) {
        self.reprotect_span(va, pages_count as usize * PAGE, win_prot_of(permission));
        let byte_len = pages_count.saturating_mul(PAGE_SIZE);
        if byte_len > 0 && permission.contains(KMemoryPermission::WRITE) {
            self.notify_mapping(va, byte_len, true);
        }
    }

    /// Changes the Win32 protection of all mapped views intersecting the
    /// page-aligned span covering `[va, va + len)`. Unmapped holes inside
    /// `1 MiB` `WinChunk` views always remain `PAGE_NOACCESS`.
    fn reprotect_span(&self, va: u64, len: usize, prot: u32) {
        use windows_sys::Win32::System::Memory::VirtualProtect;

        if len == 0 {
            return;
        }
        let req_start = va & !(PAGE_SIZE - 1);
        let req_end = va
            .saturating_add(len as u64)
            .saturating_add(PAGE_SIZE - 1)
            .min(self.size as u64)
            & !(PAGE_SIZE - 1);
        if req_start >= req_end {
            return;
        }

        let mut state = self.win_segments.lock().expect("win_segments poisoned");
        let first_key = state
            .segments
            .range(..=req_start)
            .next_back()
            .map_or(req_start, |(&k, _)| k);
        let mut applied = SpanList::<(u64, u64), 4>::new();
        for (&s, seg) in state.segments.range(first_key..req_end) {
            if seg.backing_pa.is_none() || seg.end <= req_start {
                continue;
            }
            let sub_s = s.max(req_start);
            let sub_e = seg.end.min(req_end);
            if sub_s >= sub_e {
                continue;
            }
            if seg.is_chunk {
                if let Some(chunk) = state.chunks.get(&s) {
                    let lo = ((sub_s - s) / PAGE_SIZE) as usize;
                    let hi = ((sub_e - s) / PAGE_SIZE) as usize;
                    chunk.for_each_live_run(lo, hi, |r_lo, r_hi| {
                        let run_s = s + (r_lo as u64) * PAGE_SIZE;
                        let run_e = s + (r_hi as u64) * PAGE_SIZE;
                        let mut old: u32 = 0;
                        // SAFETY: `[base + run_s, base + run_e)` is a live sub-run in the chunk view.
                        unsafe {
                            VirtualProtect(
                                self.base.add(run_s as usize).cast(),
                                (run_e - run_s) as usize,
                                prot,
                                &raw mut old,
                            );
                        }
                        applied.push((run_s, run_e));
                    });
                }
            } else {
                let mut old: u32 = 0;
                // SAFETY: `[sub_s, sub_e)` lies inside a single live view.
                unsafe {
                    VirtualProtect(
                        self.base.add(sub_s as usize).cast(),
                        (sub_e - sub_s) as usize,
                        prot,
                        &raw mut old,
                    );
                }
                applied.push((sub_s, sub_e));
            }
        }
        for (sub_s, sub_e) in applied.iter() {
            state.set_protection(sub_s, sub_e, prot);
        }
    }
}

impl HostReservation {
    /// Register an observer notified whenever guest virtual memory is mapped,
    /// unmapped, or reprotected by the kernel page table.
    fn register_mapping_observer(&self, observer: &Arc<MappingObserver>) {
        let mut observers = self
            .mapping_observers
            .lock()
            .expect("mapping_observers poisoned");
        observers.retain(|w| w.strong_count() > 0);
        observers.push(Arc::downgrade(observer));
    }

    /// Notify registered observers of a mapping or permission change without
    /// holding any reservation lock (avoiding AB-BA inversions with
    /// `MemoryTracking`).
    fn notify_mapping(&self, va: u64, size: u64, mapped: bool) {
        let live: Vec<Arc<MappingObserver>> = {
            let observers = self
                .mapping_observers
                .lock()
                .expect("mapping_observers poisoned");
            if observers.is_empty() {
                return;
            }
            observers.iter().filter_map(Weak::upgrade).collect()
        };
        for obs in live {
            obs(va, size, mapped);
        }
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
        #[cfg(windows)]
        let table = &self.kpa_table;
        #[cfg(not(windows))]
        let table = &self.backing_table;
        for i in 0..pages_count as usize {
            let pa = table.get_page(base_page + i);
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
                    // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.backing_base.add(run_pa as usize),
                            buf.as_mut_ptr().add(run_off),
                            run_len,
                        );
                    }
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
                        // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                self.backing_base.add(run_pa as usize),
                                buf.as_mut_ptr().add(run_off),
                                run_len,
                            );
                        }
                    }
                    run_off = off;
                    run_pa = pa;
                    run_len = chunk;
                }
            }
            off += chunk;
        }
        if run_len != 0 {
            // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.backing_base.add(run_pa as usize),
                    buf.as_mut_ptr().add(run_off),
                    run_len,
                );
            }
        }
    }

    /// Lock-free, zero-copy check of whether every mapped byte in `[va, va + len)`
    /// is zero, scanning the unprotected linear DRAM backing view directly with
    /// relaxed atomic loads (safe under concurrent guest writes; unmapped pages
    /// count as zero, matching [`Self::read_bytes_backing`]).
    #[inline]
    fn is_range_zero_backing(&self, va: u64, len: usize) -> bool {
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

        if len == 0 {
            return true;
        }
        let page_off = (va & (PAGE_SIZE - 1)) as usize;
        if page_off + len <= PAGE {
            if self.contains(va) {
                let pa = self.backing_table.get_page((va >> 12) as usize);
                if pa != UNMAPPED_PA {
                    // SAFETY: `[pa, pa + PAGE)` is committed in `backing_base`.
                    return unsafe {
                        raw_slice_is_zero_atomic(
                            self.backing_base.add((pa as usize) + page_off),
                            len,
                        )
                    };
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
                    // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
                    if !unsafe {
                        raw_slice_is_zero_atomic(self.backing_base.add(run_pa as usize), run_len)
                    } {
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
                    if run_len != 0 {
                        // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
                        if !unsafe {
                            raw_slice_is_zero_atomic(
                                self.backing_base.add(run_pa as usize),
                                run_len,
                            )
                        } {
                            return false;
                        }
                    }
                    run_pa = pa;
                    run_len = chunk;
                }
            }
            off += chunk;
        }
        if run_len != 0 {
            // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
            if !unsafe { raw_slice_is_zero_atomic(self.backing_base.add(run_pa as usize), run_len) }
            {
                return false;
            }
        }
        true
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
                        // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                data.as_ptr().add(run_off),
                                self.backing_base.add(run_pa as usize),
                                run_len,
                            );
                        }
                    }
                    run_off = off;
                    run_pa = pa;
                    run_len = chunk;
                }
            } else if run_len != 0 {
                // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(run_off),
                        self.backing_base.add(run_pa as usize),
                        run_len,
                    );
                }
                run_len = 0;
                run_pa = UNMAPPED_PA;
            }
            off += chunk;
        }
        if run_len != 0 {
            // SAFETY: `[run_pa, run_pa + run_len)` is committed in `backing_base`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().add(run_off),
                    self.backing_base.add(run_pa as usize),
                    run_len,
                );
            }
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
    fn write_bytes(&self, va: u64, data: &[u8]) {
        match self.snapshot_mapped_runs(va, data.len()) {
            Ok(()) => {
                if !data.is_empty() {
                    // SAFETY: every page in `[va, va + data.len())` is mapped
                    // within the reservation and `data` is disjoint.
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), self.host_ptr(va), data.len());
                    }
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

    /// Ensures `[backing_offset, backing_offset + len)` inside the linear DRAM
    /// backing view is OS-committed so it can be pinned by external GPU memory
    /// imports (no-op on Unix `memfd`; idempotent `VirtualAlloc(MEM_COMMIT)` on
    /// Windows `SEC_RESERVE` section views).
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
            !committed.is_null()
        }
        #[cfg(not(windows))]
        {
            true
        }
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
    pub fn reprotect(&self, va: u64, size: u64, permission: ryujinx_memory::MemoryPermission) {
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
            self.reservation
                .reprotect_span(va, usize::try_from(size).unwrap_or(usize::MAX), prot);
        }
        #[cfg(windows)]
        {
            let prot = win_prot_of_mem_perm(permission);
            self.reservation
                .reprotect_span(va, usize::try_from(size).unwrap_or(usize::MAX), prot);
        }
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

            let segs = &self
                .win_segments
                .get_mut()
                .expect("win_segments poisoned")
                .segments;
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
        self.reservation.unmap(va, pages_count);
        Ok(())
    }

    fn reprotect(
        &mut self,
        va: u64,
        pages_count: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.reservation.reprotect(va, pages_count, permission);
        Ok(())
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
    /// pages back to the OS (`fallocate(FALLOC_FL_PUNCH_HOLE)` on Linux `memfd`)
    /// without extending the lifetime of the backing reservation.
    #[must_use]
    pub fn decommit_physical_callback(&self) -> Arc<dyn Fn(u64, u64) + Send + Sync> {
        let weak = Arc::downgrade(&self.reservation);
        Arc::new(move |pa, pages_count| {
            #[cfg(unix)]
            if let Some(res) = weak.upgrade() {
                res.decommit_physical(pa, pages_count);
            }
            #[cfg(not(unix))]
            {
                let _ = (&weak, pa, pages_count);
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

    /// A protection change across more spans than fit inline must still apply to,
    /// and be recorded for, every one of them.
    #[cfg(windows)]
    #[test]
    fn protection_ledger_handles_more_spans_than_fit_inline() {
        use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};

        let mut list = super::SpanList::<(u64, u64), 4>::new();
        for i in 0..9u64 {
            list.push((i, i + 1));
        }
        assert!(list.iter().eq((0..9u64).map(|i| (i, i + 1))));

        let mut state = super::WinMappingState::new(0x100_0000, 0, 0);
        // Ten isolated read-only pages, then one change covering all but the
        // outer two.
        for i in 0..10u64 {
            state.set_protection(i * 0x2000, i * 0x2000 + 0x1000, PAGE_READONLY);
        }
        assert_eq!(state.protections.len(), 10);
        state.set_protection(0x2000, 0x1_2000, PAGE_NOACCESS);
        let ledger: Vec<_> = state.protections.iter().map(|(&s, &v)| (s, v)).collect();
        assert_eq!(
            ledger,
            vec![
                (0, (0x1000, PAGE_READONLY)),
                (0x2000, (0x1_2000, PAGE_NOACCESS)),
                (0x1_2000, (0x1_3000, PAGE_READONLY)),
            ]
        );
        state.set_protection(0, 0x2_0000, PAGE_READWRITE);
        assert!(state.protections.is_empty());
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
            let state = space.reservation.win_segments.lock().unwrap();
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
            let state = space.reservation.win_segments.lock().unwrap();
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
            let state = space.reservation.win_segments.lock().unwrap();
            assert!(state.chunks.is_empty());
            assert!(state.kpa_to_host.is_empty());
            assert!(state.chunk_host_allocs.is_empty());
            assert_eq!(state.free_chunk_spans.len(), 1);
        }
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
}
