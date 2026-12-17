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

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};

use armeilleure::memory::{MemoryManager, MemoryManagerType};
use armeilleure::state::V128;
use ryujinx_kernel::memory::{
    AddressSpaceConfig, AddressSpaceLayout, AddressSpaceType, KMemoryPermission, KPageList,
    KPageTable, MemoryState, PAGE_SIZE, PageTableBackend, create_user_address_space,
};

const PAGE: usize = PAGE_SIZE as usize;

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

/// One contiguous sub-region of a Windows placeholder reservation.
///
/// The map of `start -> WinSegment` partitions `[0, reservation.size)`:
/// - `backing_pa: None` represents a `MEM_RESERVE_PLACEHOLDER` range (adjacent
///   unmapped placeholders are always coalesced both in the map and in the OS).
/// - `backing_pa: Some(pa)` represents a live `MapViewOfFile3` view at section
///   offset `pa`.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
struct WinSegment {
    end: u64,
    backing_pa: Option<u64>,
}

/// Windows placeholder/view partition and non-default page-protection ledger.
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
}

#[cfg(windows)]
impl WinMappingState {
    fn new(size: u64) -> Self {
        let mut segments = BTreeMap::new();
        segments.insert(
            0,
            WinSegment {
                end: size,
                backing_pa: None,
            },
        );
        Self {
            segments,
            protections: BTreeMap::new(),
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
        let overlapping: Vec<(u64, u64, u32)> = self
            .protections
            .range(first_key..end)
            .filter(|&(_, &(p_end, _))| p_end > start)
            .map(|(&s, &(e, p))| (s, e, p))
            .collect();

        let mut ins_start = start;
        let mut ins_end = end;
        for (s, e, p) in overlapping {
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
    /// Live `va_page -> pa` mappings (the authority for `is_mapped` and physical
    /// region recovery). Guarded by a mutex; map/unmap run under the kernel lock,
    /// queries are infrequent (not on the JIT access path).
    mappings: Mutex<BTreeMap<u64, u64>>,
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
            mappings: Mutex::new(BTreeMap::new()),
            mapping_observers: Mutex::new(Vec::new()),
        }
    }

    /// Maps the physical pages of `page_list` at virtual address `va`, with the
    /// given protection. The same physical pages may be mapped at more than one
    /// `va` (aliasing). Records each `va_page -> pa`.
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
        self.mappings
            .lock()
            .expect("mappings poisoned")
            .extend(to_insert);
        let mapped_len = current_va.saturating_sub(va);
        if mapped_len > 0 {
            self.notify_mapping(va, mapped_len, true);
        }
        Ok(())
    }

    /// Unmaps `pages_count` pages at `va`, restoring the `PROT_NONE` reserved hole
    /// and returning the physical page runs that backed the range.
    fn unmap(&self, va: u64, pages_count: u64) -> KPageList {
        let byte_len = pages_count.saturating_mul(PAGE_SIZE);
        if byte_len > 0 {
            self.notify_mapping(va, byte_len, false);
        }
        let mut freed = KPageList::new();
        {
            let mut mappings = self.mappings.lock().expect("mappings poisoned");
            for i in 0..pages_count {
                if let Some(pa) = mappings.remove(&(va + i * PAGE_SIZE)) {
                    freed.add_range(pa, 1);
                }
            }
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

        let backing_u64 = backing_size as u64;
        // SAFETY: anonymous sparse pagefile-backed section (SEC_RESERVE); pages
        // are committed lazily when mapped into guest views.
        let backing_handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                (backing_u64 >> 32) as u32,
                backing_u64 as u32,
                std::ptr::null(),
            )
        };
        assert!(
            !backing_handle.is_null(),
            "CreateFileMappingW(SEC_RESERVE) failed: {}",
            std::io::Error::last_os_error()
        );

        // SAFETY: persistent unprotected host RW alias of the SEC_RESERVE
        // section (no pages committed until `map_into_placeholder_locked`).
        let backing_view = unsafe {
            MapViewOfFile3(
                backing_handle,
                GetCurrentProcess(),
                std::ptr::null_mut(),
                0,
                backing_size,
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
            win_segments: Mutex::new(WinMappingState::new(size as u64)),
            backing_size,
            mappings: Mutex::new(BTreeMap::new()),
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
        debug_assert!(ph_seg.backing_pa.is_none() && ph_seg.end >= end);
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
                    },
                );
            }
            if ph_end > end {
                segs.insert(
                    end,
                    WinSegment {
                        end: ph_end,
                        backing_pa: None,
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
            },
        );
        Ok(())
    }

    /// Coalesces all contiguous unmapped (`backing_pa == None`) placeholders
    /// intersecting or immediately bordering `[span_start, span_end)`.
    fn coalesce_around_locked(
        &self,
        segs: &mut BTreeMap<u64, WinSegment>,
        span_start: u64,
        span_end: u64,
    ) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

        let mut coal_start = span_start;
        let mut coal_end = span_end;

        // Extend left through an adjacent unmapped placeholder, if any.
        if let Some((&prev_s, &prev_seg)) = segs.range(..span_start).next_back() {
            if prev_seg.backing_pa.is_none() && prev_seg.end == coal_start {
                coal_start = prev_s;
            }
        }
        // Extend right through an adjacent unmapped placeholder, if any.
        if let Some((&next_s, &next_seg)) = segs.range(span_end..).next() {
            if next_seg.backing_pa.is_none() && next_s == coal_end {
                coal_end = next_seg.end;
            }
        }

        let to_merge: Vec<u64> = segs
            .range(coal_start..coal_end)
            .filter_map(|(&s, seg)| seg.backing_pa.is_none().then_some(s))
            .collect();
        if to_merge.len() <= 1 {
            return;
        }
        for s in to_merge {
            segs.remove(&s);
        }
        // SAFETY: `[coal_start, coal_end)` consists solely of adjacent
        // placeholders within the reservation.
        unsafe {
            VirtualFree(
                self.base.add(coal_start as usize).cast(),
                (coal_end - coal_start) as usize,
                MEM_RELEASE | WIN_MEM_COALESCE_PLACEHOLDERS,
            );
        }
        segs.insert(
            coal_start,
            WinSegment {
                end: coal_end,
                backing_pa: None,
            },
        );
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
            MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let segs = &mut state.segments;
        let first_key = segs
            .range(..=req_start)
            .next_back()
            .map_or(req_start, |(&k, _)| k);
        let overlapping: Vec<(u64, WinSegment)> = segs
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
            unmapped_any = true;
            min_touched = min_touched.min(s);
            max_touched = max_touched.max(seg.end);
            segs.remove(&s);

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
            segs.insert(
                s,
                WinSegment {
                    end: seg.end,
                    backing_pa: None,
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

    /// Maps the physical pages of `page_list` at virtual address `va`, with the
    /// given protection.
    fn map(
        &self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let prot = win_prot_of(permission);
        {
            let mut current_va = va;
            let mut state = self.win_segments.lock().expect("win_segments poisoned");
            for node in page_list.nodes() {
                let node_len = node.pages_count * PAGE_SIZE;
                let node_end = current_va + node_len;
                self.unmap_range_locked(&mut state, current_va, node_end, false);
                self.map_into_placeholder_locked(
                    &mut state.segments,
                    current_va,
                    node_end,
                    node.address,
                    prot,
                )?;
                state.set_protection(current_va, node_end, prot);
                current_va = node_end;
            }
            drop(state);
        }
        let mut current_va = va;
        let mut to_insert: Vec<(u64, u64)> = Vec::new();
        for node in page_list.nodes() {
            let node_len = node.pages_count * PAGE_SIZE;
            for i in 0..node.pages_count {
                to_insert.push((current_va + i * PAGE_SIZE, node.address + i * PAGE_SIZE));
            }
            current_va += node_len;
        }
        self.mappings
            .lock()
            .expect("mappings poisoned")
            .extend(to_insert);
        let mapped_len = current_va.saturating_sub(va);
        if mapped_len > 0 {
            self.notify_mapping(va, mapped_len, true);
        }
        Ok(())
    }

    /// Unmaps `pages_count` pages at `va`, restoring placeholder holes and
    /// returning the physical page runs that backed the range.
    fn unmap(&self, va: u64, pages_count: u64) -> KPageList {
        let byte_len = pages_count.saturating_mul(PAGE_SIZE);
        if byte_len > 0 {
            self.notify_mapping(va, byte_len, false);
        }
        let mut freed = KPageList::new();
        {
            let mut mappings = self.mappings.lock().expect("mappings poisoned");
            for i in 0..pages_count {
                if let Some(pa) = mappings.remove(&(va + i * PAGE_SIZE)) {
                    freed.add_range(pa, 1);
                }
            }
        }
        let end = va + pages_count * PAGE_SIZE;
        let mut state = self.win_segments.lock().expect("win_segments poisoned");
        self.unmap_range_locked(&mut state, va, end, true);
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
    /// page-aligned span covering `[va, va + len)`.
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
        let mut applied: Vec<(u64, u64)> = Vec::new();
        for (&s, seg) in state.segments.range(first_key..req_end) {
            if seg.backing_pa.is_none() || seg.end <= req_start {
                continue;
            }
            let sub_s = s.max(req_start);
            let sub_e = seg.end.min(req_end);
            if sub_s < sub_e {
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
        for (sub_s, sub_e) in applied {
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

    /// Recovers the physical page runs backing `[va, va + pages_count * page)`.
    fn get_physical_regions(&self, va: u64, pages_count: u64) -> KPageList {
        let mappings = self.mappings.lock().expect("mappings poisoned");
        let mut list = KPageList::new();
        for i in 0..pages_count {
            if let Some(&pa) = mappings.get(&(va + i * PAGE_SIZE)) {
                list.add_range(pa, 1);
            }
        }
        list
    }

    /// `true` if `va`'s page is currently mapped.
    fn is_mapped(&self, va: u64) -> bool {
        self.mappings
            .lock()
            .expect("mappings poisoned")
            .contains_key(&(va - va % PAGE_SIZE))
    }
}

impl HostReservation {
    /// Snapshots mapped spans covering `[va, va + len)` under `self.mappings`,
    /// releasing the lock before returning so subsequent memory copies never
    /// hold `self.mappings` across a `MemoryTracking` page-fault handler
    /// (which re-enters `is_mapped` via `MemoryTracking::virtual_memory_event`
    /// and would otherwise self-deadlock or AB-BA deadlock).
    ///
    /// Returns `Ok(())` when every page in the range is mapped (zero-allocation
    /// fast path) or `Err(runs)` with contiguous `(byte_offset, byte_len)`
    /// mapped sub-ranges.
    fn snapshot_mapped_runs(&self, va: u64, len: usize) -> Result<(), Vec<(usize, usize)>> {
        if len == 0 {
            return Ok(());
        }
        let mappings = self.mappings.lock().expect("mappings poisoned");
        let mut all_mapped = true;
        let mut off = 0usize;
        while off < len {
            let cur = va.wrapping_add(off as u64);
            let page_off = (cur % PAGE_SIZE) as usize;
            let chunk = (PAGE - page_off).min(len - off);
            if !(self.contains(cur) && mappings.contains_key(&(cur - cur % PAGE_SIZE))) {
                all_mapped = false;
                break;
            }
            off += chunk;
        }
        if all_mapped {
            drop(mappings);
            return Ok(());
        }

        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut off = 0usize;
        while off < len {
            let cur = va.wrapping_add(off as u64);
            let page_off = (cur % PAGE_SIZE) as usize;
            let chunk = (PAGE - page_off).min(len - off);
            if self.contains(cur) && mappings.contains_key(&(cur - cur % PAGE_SIZE)) {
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
        drop(mappings);
        Err(runs)
    }

    /// Snapshots mapped `(buf_offset, backing_pa, byte_len)` runs covering
    /// `[va, va + len)` under `self.mappings` so host reads/writes can touch
    /// `self.backing_base` directly without ever faulting on guest page
    /// protections (`PAGE_READONLY` / `PAGE_NOACCESS`).
    fn snapshot_backing_runs(&self, va: u64, len: usize) -> Vec<(usize, u64, usize)> {
        if len == 0 {
            return Vec::new();
        }
        let mappings = self.mappings.lock().expect("mappings poisoned");
        let mut runs: Vec<(usize, u64, usize)> = Vec::new();
        let mut off = 0usize;
        while off < len {
            let cur = va.wrapping_add(off as u64);
            let page_off = (cur % PAGE_SIZE) as usize;
            let chunk = (PAGE - page_off).min(len - off);
            if self.contains(cur) {
                if let Some(&pa_page) = mappings.get(&(cur - cur % PAGE_SIZE)) {
                    let pa = pa_page + page_off as u64;
                    if let Some(last) = runs.last_mut() {
                        if last.0 + last.2 == off && last.1 + last.2 as u64 == pa {
                            last.2 += chunk;
                            off += chunk;
                            continue;
                        }
                    }
                    runs.push((off, pa, chunk));
                }
            }
            off += chunk;
        }
        runs
    }

    /// Reads `buf.len()` bytes at guest `va` through the unprotected backing
    /// RW view (`self.backing_base`), never triggering OS page-protection
    /// faults even on `PAGE_NOACCESS` pages; unmapped pages read as zeros.
    fn read_bytes_backing(&self, va: u64, buf: &mut [u8]) {
        if buf.is_empty() {
            return;
        }
        let runs = self.snapshot_backing_runs(va, buf.len());
        if runs.len() == 1 && runs[0].0 == 0 && runs[0].2 == buf.len() {
            let (_, pa, len) = runs[0];
            // SAFETY: `[pa, pa + len)` was mapped and committed in `backing_base`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.backing_base.add(pa as usize),
                    buf.as_mut_ptr(),
                    len,
                );
            }
            return;
        }
        buf.fill(0);
        for (off, pa, run_len) in runs {
            // SAFETY: `[pa, pa + run_len)` was mapped and committed in `backing_base`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.backing_base.add(pa as usize),
                    buf.as_mut_ptr().add(off),
                    run_len,
                );
            }
        }
    }

    /// Writes `data` at guest `va` through the unprotected backing RW view
    /// (`self.backing_base`), never triggering OS page-protection faults even
    /// when called from inside a `PAGE_NOACCESS` tracking pre-action flush.
    fn write_bytes_backing(&self, va: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let runs = self.snapshot_backing_runs(va, data.len());
        for (off, pa, run_len) in runs {
            // SAFETY: `[pa, pa + run_len)` was mapped and committed in `backing_base`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().add(off),
                    self.backing_base.add(pa as usize),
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

    /// Read `buf.len()` bytes at guest `va` through the unprotected physical
    /// backing alias, bypassing guest page protections (`PAGE_NOACCESS`).
    pub fn read_backing(&self, va: u64, buf: &mut [u8]) {
        self.reservation.read_bytes_backing(va, buf);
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
        let backing_pa = {
            let mappings = self.reservation.mappings.lock().expect("mappings poisoned");
            let first_pa = *mappings.get(&guest_va)?;
            for i in 1..pages {
                if mappings.get(&(guest_va + i * PAGE_SIZE)).copied()
                    != Some(first_pa + i * PAGE_SIZE)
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
}
