// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU-resident 2-level Guest-VA -> Host-`VkDeviceAddress` page table for
//! `PhysicalStorageBuffer64` raw global memory accesses.
//!
//! Mirrors [`MemoryManager`]'s 40-bit `14 + 14 + 12` page-table geometry:
//! - Level 1 directory (`16,384 * u64` = 128 KiB): `l1[guest_va >> 26]` holds the
//!   64-bit host `VkDeviceAddress` of that 64 MiB region's Level 2 table (`0` if unmapped).
//! - Level 2 table (`16,384 * u64` = 128 KiB per active 64 MiB VA region):
//!   `l2[(guest_va >> 12) & 0x3FFF]` holds the 64-bit host `VkDeviceAddress` of
//!   that 4 KiB page inside its backing host `VkBuffer` (`0` if unmapped).
//!
//! Updates are strictly incremental per 64 MiB L0 slot using
//! [`MemoryManager::l0_generation`]: remapping a buffer only touches the 1–2
//! affected L0 slots, and [`BufferCache`] creations/merges overlay directly onto
//! cached per-L0 base slab tables without rescanning GPU page tables.
//!
//! With zero-copy host slabs, shaders read what the guest CPU wrote right from guest
//! DRAM, so buffers are only overlaid once they hold anything else, or right before a
//! shader that may write to them. See [`Buffer::needs_bda_overlay`]. Buffers that are not
//! overlaid in any L0 slot anymore, because they were unmapped or replaced, are withdrawn
//! from the search for guest writes.
//!
//! Level 2 tables only exist for L0 slots that have anything mapped, and buffers that
//! [`BufferCache`] evicted are created again where shaders have no other way to get at the
//! guest memory behind them.
//!
//! Host slabs keep all of the guest memory behind them resident, on top of the buffers. So
//! those that are not used anymore because buffers were overlaid are deleted once there are
//! many. Buffers that hold nothing but guest memory are not overlaid to get rid of more: all
//! that are would have to be searched for guest writes from then on, for as long as they are
//! mapped.
//!
//! Guest memory that is imported is pinned, so that it is not returned to the OS. The pin of
//! a deleted slab is only released once the GPU has dropped the import, see `PendingUnpins`.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

use ryujinx_graphics_gal::enums::BufferAccess;
use ryujinx_graphics_gal::{BufferHandle, Renderer};

use super::buffer::{BdaOverlayQueue, Buffer};
use super::buffer_cache::BufferCache;
use super::memory_manager::{MemoryManager, PAGE_SIZE, PhysicalMemoryOps};
use super::{BufferStage, PteKind};

/// Number of per-address-space buckets tracking when a read-only
/// [`BdaPageTable::sync`] left clean buffers unoverlaid.
const BDA_UNOVERLAID_MM_BUCKETS: usize = 16;

/// Per-address-space monotonic counters bumped whenever a [`BdaPageTable::sync`]
/// leaves at least one newly unoverlaid clean buffer (`any_new_unoverlaid &&
/// has_unoverlaid_buffers`), allowing write-capable BDA compute channels to
/// safely cache `last_bda_writes_raw` across dispatches without cross-channel
/// invalidation from unrelated read-only syncs.
static BDA_UNOVERLAID_GEN_BY_MM: [std::sync::atomic::AtomicU64; BDA_UNOVERLAID_MM_BUCKETS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; BDA_UNOVERLAID_MM_BUCKETS];

#[inline]
const fn bda_unoverlaid_bucket(mm_id: u64) -> usize {
    (mm_id & (BDA_UNOVERLAID_MM_BUCKETS as u64 - 1)) as usize
}

/// Returns the per-address-space generation bumped whenever the [`BdaPageTable`]
/// for `mm_id` leaves clean buffers unoverlaid.
#[inline]
#[must_use]
pub(crate) fn bda_unoverlaid_gen_for_mm(mm_id: u64) -> u64 {
    BDA_UNOVERLAID_GEN_BY_MM[bda_unoverlaid_bucket(mm_id)]
        .load(std::sync::atomic::Ordering::Acquire)
}

/// Cached `RYUJINX_DIAG_STATS` check used to split `synchronize_bda_buffers`
/// time out of page-table sync diagnostics without paying `Instant::now()` in
/// normal runs.
static BDA_DIAG_STATS_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

#[inline]
fn bda_diag_stats_enabled() -> bool {
    *BDA_DIAG_STATS_ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

thread_local! {
    /// Nanoseconds spent in `BufferCache::synchronize_bda_buffers` during the
    /// most recent [`BdaPageTable::sync`] call on this thread when
    /// `RYUJINX_DIAG_STATS` is enabled.
    static LAST_SYNC_BUF_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Consumes and returns the nanoseconds spent inside
/// `BufferCache::synchronize_bda_buffers` during the most recent
/// [`BdaPageTable::sync`] call on the current thread.
#[inline]
#[must_use]
pub(crate) fn take_last_sync_buf_ns() -> u64 {
    LAST_SYNC_BUF_NS.with(std::cell::Cell::take)
}

/// Minimum missing host DRAM slabs before [`ensure_host_slabs_parallel_in`] fans
/// out `commit_backing_range` and `create_buffer_from_host_memory` across workers.
const PARALLEL_SLAB_IMPORT_MIN: usize = 2;
/// Upper bound on concurrent slab-import workers on Windows `<= 6 GiB` GPUs
/// (including `<= 4.5 GiB` GPUs) to avoid overwhelming WDDM / NVIDIA kernel
/// page-pinning locks (`MmProbeAndLockPages` / `vkAllocateMemory`).
#[cfg(windows)]
const PARALLEL_SLAB_IMPORT_MAX_WORKERS: usize = 2;
/// Higher slab-import worker cap on Windows hosts with `> 6 GiB` VRAM.
#[cfg(windows)]
const PARALLEL_SLAB_IMPORT_MAX_WORKERS_HIGH_VRAM: usize = 4;
/// Device-local VRAM threshold (`6 GiB`) above which Windows hosts allow 4
/// concurrent slab-import workers.
#[cfg(windows)]
const PARALLEL_SLAB_IMPORT_HIGH_VRAM_BYTES: u64 = 6 * 1024 * 1024 * 1024;
/// Upper bound on concurrent slab-import workers on Linux to bound concurrent
/// NVIDIA `pin_user_pages(FOLL_WRITE)` bursts during cold init.
#[cfg(target_os = "linux")]
const PARALLEL_SLAB_IMPORT_MAX_WORKERS: usize = 4;
/// Upper bound on concurrent slab-import workers on other non-Windows hosts
/// where host-pointer imports avoid WDDM page-pinning serialization.
#[cfg(all(not(windows), not(target_os = "linux")))]
const PARALLEL_SLAB_IMPORT_MAX_WORKERS: usize = 6;

/// Entries in the Level-1 directory (top 14 bits of 40-bit GPU VA, 64 MiB per slot).
const L0_ENTRIES: usize = 1 << 14;
/// Entries in each Level-2 table (middle 14 bits of 40-bit GPU VA, 4 KiB per slot).
const L1_ENTRIES: usize = 1 << 14;
/// Byte size of one L1 or L2 table buffer (`16,384 * 8 = 128 KiB`).
const TABLE_BYTES: i32 = (L1_ENTRIES * 8) as i32;
/// Maximum clean entry gap (`64` entries = `512 B`) coalesced across one L2
/// table `set_buffer_data` upload; larger clean gaps are split into separate
/// uploads so disjoint deltas do not re-upload up to `128 KiB`.
const L2_UPLOAD_MAX_GAP_ENTRIES: usize = 64;
/// Granularity of zero-copy `VK_EXT_external_memory_host` DRAM slabs:
/// - 4 MiB on Windows so WDDM `MmProbeAndLockPages` does not pin huge
///   untouched surrounding regions for sparse Switch 2 allocations;
/// - 4 MiB on Linux because NVIDIA `VK_EXT_external_memory_host` calls
///   `pin_user_pages(FOLL_WRITE)`, which faults and pins every page of each
///   imported slab into non-swappable `Shmem`;
/// - 16 MiB on other non-Windows hosts.
#[cfg(any(windows, target_os = "linux"))]
const HOST_SLAB_BYTES: usize = 4 * 1024 * 1024;
/// Granularity of zero-copy `VK_EXT_external_memory_host` DRAM slabs on other non-Windows hosts (16 MiB).
#[cfg(all(not(windows), not(target_os = "linux")))]
const HOST_SLAB_BYTES: usize = 16 * 1024 * 1024;
/// Linux `MemAvailable` safety floor (2.5 GiB) below which even 100%-all-hole
/// `Pitch` slabs are skipped instead of pinned into `Shmem`.
#[cfg(target_os = "linux")]
const LINUX_HOLE_SKIP_PITCH_MEM_FLOOR_BYTES: u64 = 2560 * 1024 * 1024;
/// Linux `MemAvailable` hard safety floor (1.5 GiB) below which any slab
/// containing sparse holes is refused before `create_buffer_from_host_memory`.
#[cfg(target_os = "linux")]
const LINUX_SPARSE_SLAB_HARD_MEM_FLOOR_BYTES: u64 = 1536 * 1024 * 1024;
/// Maximum Linux guest DRAM slabs tracked in the lock-free skipped-hole
/// wake bitmap (`4096 * 4 MiB = 16 GiB`).
#[cfg(target_os = "linux")]
const LINUX_SKIPPED_HOLE_MAX_SLABS: usize = 4096;

/// Fast-path flag indicating whether any Linux BDA page table has skipped
/// all-hole `0x06` slabs so untracked writes (`write_untracked`) only touch
/// the slab bitmap when needed.
#[cfg(target_os = "linux")]
static LINUX_SKIPPED_HOLE_SLAB_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Lock-free bitmap of 4 MiB backing slabs currently skipped as all-hole by
/// any Linux BDA page table.
#[cfg(target_os = "linux")]
static LINUX_SKIPPED_HOLE_SLAB_BITS: [std::sync::atomic::AtomicU64;
    LINUX_SKIPPED_HOLE_MAX_SLABS / 64] =
    [const { std::sync::atomic::AtomicU64::new(0) }; LINUX_SKIPPED_HOLE_MAX_SLABS / 64];

/// Monotonic generation bumped whenever an untracked write (`write_untracked`,
/// DMA, 2D copy, buffer readback) lands on a skipped Linux all-hole slab.
#[cfg(target_os = "linux")]
static LINUX_UNTRACKED_HOLE_WAKE_GEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Monotonic process-wide generation bumped whenever ANY skipped Linux
/// all-hole slab wakes (via CPU write-watch OR untracked write), captured in
/// `ComputeClass::BdaSyncKey` and `StateUpdater::BdaSyncKey` so cached BDA
/// fast paths never miss newly populated slabs.
#[cfg(target_os = "linux")]
static LINUX_HOLE_SLAB_DIRTY_GEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Current Linux skipped-hole slab wake generation (always `0` on non-Linux), plus
/// [`bl_range_removed_gen`]: both are about pages that page tables have no address for and
/// that need one now, so that `ComputeClass::BdaSyncKey` covers the latter as well.
#[inline]
#[must_use]
pub fn linux_hole_slab_dirty_gen() -> u64 {
    #[cfg(target_os = "linux")]
    let woken_slabs = LINUX_HOLE_SLAB_DIRTY_GEN.load(std::sync::atomic::Ordering::Acquire);
    #[cfg(not(target_os = "linux"))]
    let woken_slabs = 0;
    bl_range_removed_gen().wrapping_add(woken_slabs)
}

/// Process-wide generation that [`ExcludedBlRanges::check`] bumps.
static BL_RANGE_REMOVED_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Changes whenever a range that any BDA page table left out for a large block-linear
/// texture is free of those again, see `BufferCache::check_excluded_bl_ranges`.
#[inline]
#[must_use]
pub fn bl_range_removed_gen() -> u64 {
    BL_RANGE_REMOVED_GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// The physical ranges that the page tables using a [`BufferCache`] have no addresses for,
/// because of large block-linear textures.
///
/// Only a texture leaving one of these matters to the page tables right away, unlike most
/// of what changes [`TextureCache::large_block_linear_generation`].
///
/// [`TextureCache::large_block_linear_generation`]: crate::image::texture_cache::TextureCache::large_block_linear_generation
#[derive(Default)]
pub(crate) struct ExcludedBlRanges {
    /// Sorted, disjoint `[start_pa, end_pa)` ranges.
    ranges: Vec<(u64, u64)>,
    /// Generation of the textures that `ranges` was last checked against.
    checked_tex_gen: u64,
}

impl ExcludedBlRanges {
    /// Adds `ranges`, which large block-linear textures are in now.
    fn add(&mut self, ranges: &[(u64, u64)]) {
        let count = self.ranges.len();
        for &range in ranges {
            if !is_covered_by(&self.ranges[..count], range) {
                self.ranges.push(range);
            }
        }
        if self.ranges.len() != count {
            merge_ranges(&mut self.ranges);
        }
    }

    /// Bumps [`bl_range_removed_gen`] if any of the ranges is not entirely within large
    /// block-linear textures anymore. `collect_large_bl` returns the sorted, merged ranges
    /// of those. A single compare as long as `tex_gen`, their generation, is the same.
    #[inline]
    pub(crate) fn check(
        &mut self,
        tex_gen: u64,
        collect_large_bl: impl FnOnce() -> Vec<(u64, u64)>,
    ) {
        if self.checked_tex_gen == tex_gen {
            return;
        }
        if self.ranges.is_empty() {
            self.checked_tex_gen = tex_gen;
            return;
        }
        self.check_against(tex_gen, &collect_large_bl());
    }

    /// [`Self::check`] for when the ranges of the textures are known already.
    fn check_against(&mut self, tex_gen: u64, large_bl_ranges: &[(u64, u64)]) {
        if self.checked_tex_gen == tex_gen {
            return;
        }
        self.checked_tex_gen = tex_gen;
        let count = self.ranges.len();
        // The page tables add what is still excluded of those once more when they sync.
        self.ranges
            .retain(|&range| is_covered_by(large_bl_ranges, range));
        if self.ranges.len() != count {
            BL_RANGE_REMOVED_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Fast lock-free check for whether any Linux BDA page table currently has
/// skipped all-hole slabs that untracked writes must wake.
#[inline]
#[must_use]
pub fn has_linux_skipped_hole_slabs() -> bool {
    #[cfg(target_os = "linux")]
    {
        LINUX_SKIPPED_HOLE_SLAB_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Notifies Linux BDA page tables that an untracked write (bypassing
/// `mprotect(PROT_READ)` write-watches) wrote `[backing_pa, backing_pa + len)`.
#[inline]
pub fn notify_linux_untracked_backing_write(backing_pa: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        if len == 0 || !LINUX_SKIPPED_HOLE_SLAB_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let end = backing_pa.saturating_add(len as u64);
        if end <= backing_pa {
            return;
        }
        let first_slab = (backing_pa as usize) / HOST_SLAB_BYTES;
        let last_slab = ((end - 1) as usize) / HOST_SLAB_BYTES;
        let mut woke = false;
        for slab in first_slab..=last_slab.min(LINUX_SKIPPED_HOLE_MAX_SLABS - 1) {
            let word = slab / 64;
            let bit = 1u64 << (slab % 64);
            let slot = &LINUX_SKIPPED_HOLE_SLAB_BITS[word];
            if (slot.load(std::sync::atomic::Ordering::Acquire) & bit) != 0
                && (slot.fetch_and(!bit, std::sync::atomic::Ordering::AcqRel) & bit) != 0
            {
                woke = true;
            }
        }
        if woke {
            LINUX_UNTRACKED_HOLE_WAKE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            LINUX_HOLE_SLAB_DIRTY_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (backing_pa, len);
    }
}

/// Maximum size of one fallback auto-created backing chunk when host import is unavailable.
const AUTO_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
/// Safety ceiling on fallback auto-created backing bytes when host import is unavailable (1 GiB).
const AUTO_TOTAL_CAP_BYTES: u64 = 1024 * 1024 * 1024;
/// Ampere / Switch 2 unified generic memory kind (`NV_MMU_PTE_KIND_GENERIC_MEMORY`).
const AMPERE_GENERIC_KIND: u8 = 0x06;
/// Switch 2 `gsv-kuser` sparse heap mapping kind.
const SWITCH2_GSV_SPARSE_KIND: u8 = 0x01;
/// Host-slab threshold above which periodic `TextureCache` block-linear eviction runs, and
/// slabs that are not needed anymore are looked for (768 MiB pinned-slab budget).
const TEX_EVICT_SLAB_THRESHOLD: usize = (768 * 1024 * 1024) / HOST_SLAB_BYTES;
/// Same for looking for slabs that are not needed anymore when buffers are overlaid for a
/// shader that writes to them, which most tables are looked at for in any case.
const PROMOTE_PRUNE_SLAB_THRESHOLD: usize = TEX_EVICT_SLAB_THRESHOLD / 2;
/// Fewest frames in between two searches for unused host slabs when
/// `host_slabs.len() >= TEX_EVICT_SLAB_THRESHOLD`.
const TEX_EVICT_SLAB_PRUNE_MIN_FRAMES: u64 = 15;
/// Fewest frames in between two searches for unused host slabs when buffers are overlaid
/// for a shader that writes to them, as each has most tables built again, unless there
/// are [`TEX_EVICT_SLAB_THRESHOLD`] slabs.
const PROMOTE_PRUNE_COOLDOWN_FRAMES: u64 = 60;
/// Most frames in between two searches for slabs that are not needed anymore, once those
/// do not find any.
const SLAB_PRUNE_MAX_FRAMES: u64 = 240;
/// Address spaces that a [`BdaPageTables`] has page tables for at once.
const MAX_ADDRESS_SPACES: usize = 8;
/// Initial `tex_gen` delta between periodic block-linear slab eviction sweeps
/// (backs off exponentially up to 4096 when a sweep frees 0 slabs).
const TEX_EVICT_GEN_INTERVAL: u64 = 64;
/// Maximum backed-off `tex_gen` delta between eviction sweeps when none free slabs.
const TEX_EVICT_GEN_MAX_INTERVAL: u64 = 4096;
/// Minimum frames between periodic `tex_evict` sweeps when `frame_number > 0`
/// (prevents multiple full `TextureCache` + L2 sweeps within a short window).
const TEX_EVICT_MIN_FRAMES: u64 = 120;
/// Slab count above which `tex_evict` bypasses frame cooldown (2 GiB).
const TEX_EVICT_EMERGENCY_SLABS: usize = (2048 * 1024 * 1024) / HOST_SLAB_BYTES;
/// Max skipped clean buffer ranges tracked per L2 table before falling back to a full rebuild
/// when `writes_raw` promotes unoverlaid buffers.
const MAX_UNOVERLAID_RANGES: usize = 1024;
/// Hysteresis frames after a raw-writing BDA dispatch.
///
/// During this window, read-only BDA syncs keep overlaying newly created clean
/// buffers so alternating read-only and write-capable channels do not churn
/// `unoverlaid_l0s` and `BDA_UNOVERLAID_GEN_BY_MM` every frame.
const WRITES_RAW_HYSTERESIS_FRAMES: u64 = 2;

/// Records a physical range `[start, end)` skipped as clean while `!writes_raw`,
/// coalescing overlapping or directly adjacent ranges in O(1) on the sorted fast
/// path and compacting before giving up into `overflow`.
#[inline]
fn record_unoverlaid_range(
    ranges: &mut Vec<(u64, u64)>,
    overflow: &mut bool,
    start: u64,
    end: u64,
) {
    if *overflow || start >= end {
        return;
    }
    if let Some(last) = ranges.last_mut() {
        if start <= last.1 && end >= last.0 {
            last.0 = last.0.min(start);
            last.1 = last.1.max(end);
            return;
        }
    }
    if ranges.len() >= MAX_UNOVERLAID_RANGES {
        merge_ranges(ranges);
        if let Some(last) = ranges.last_mut() {
            if start <= last.1 && end >= last.0 {
                last.0 = last.0.min(start);
                last.1 = last.1.max(end);
                return;
            }
        }
        if ranges.len() >= MAX_UNOVERLAID_RANGES {
            ranges.clear();
            *overflow = true;
            return;
        }
    }
    ranges.push((start, end));
}

/// Computes a 64-bit physical-address bloom mask (1 bit per 64 MiB physical
/// bucket modulo 64) covering `[start_pa, end_pa)` with zero false negatives.
#[inline]
fn pa_range_bloom(start_pa: u64, end_pa: u64) -> u64 {
    if end_pa <= start_pa {
        return 0;
    }
    let first = start_pa >> 26;
    let last = (end_pa - 1) >> 26;
    if last - first >= 63 {
        return u64::MAX;
    }
    let mut mask = 0u64;
    for b in first..=last {
        mask |= 1u64 << (b & 63);
    }
    mask
}

/// Computes the union [`pa_range_bloom`] across a slice of `[start, end)` ranges.
#[inline]
fn pa_ranges_bloom(ranges: &[(u64, u64)]) -> u64 {
    let mut mask = 0u64;
    for &(s, e) in ranges {
        mask |= pa_range_bloom(s, e);
        if mask == u64::MAX {
            break;
        }
    }
    mask
}

/// Builds `(pa_bloom, pa_runs)` for an [`L2Table`]'s `runs`, where `pa_runs`
/// holds `(cpu_pa_start, prefix_max_end_pa, run_idx)` sorted by `cpu_pa_start`.
fn rebuild_table_pa_index(
    runs: &[(u64, u64, u64, u8)],
    pa_runs: &mut Vec<(u64, u64, usize)>,
) -> u64 {
    pa_runs.clear();
    let mut bloom = 0u64;
    for (run_idx, &(_, cpu_va, size, _)) in runs.iter().enumerate() {
        if size == 0 || cpu_va == 0 {
            continue;
        }
        let end_pa = cpu_va.saturating_add(size);
        bloom |= pa_range_bloom(cpu_va, end_pa);
        pa_runs.push((cpu_va, end_pa, run_idx));
    }
    pa_runs.sort_unstable_by_key(|&(start_pa, _, run_idx)| (start_pa, run_idx));
    let mut running_max = 0u64;
    for entry in pa_runs.iter_mut() {
        running_max = running_max.max(entry.1);
        entry.1 = running_max;
    }
    bloom
}

/// Returns `true` if any sorted [`Overlay`] in `overlaid` overlaps `[start_pa, end_pa)`.
#[inline]
fn overlaid_overlaps_range(overlaid: &[Overlay], start_pa: u64, end_pa: u64) -> bool {
    if overlaid.is_empty() || start_pa >= end_pa {
        return false;
    }
    let hi = overlaid.partition_point(|ov| ov.start_pa < end_pa);
    for ov in overlaid[..hi].iter().rev() {
        if ov.prefix_max_end_pa <= start_pa {
            break;
        }
        if ov.end_pa > start_pa {
            return true;
        }
    }
    false
}

/// Returns `true` if any sorted [`Overlay`] in `overlaid` overlaps at least one
/// sorted, disjoint interval in `deltas`.
#[inline]
fn overlaid_overlaps_deltas(overlaid: &[Overlay], deltas: &[(u64, u64)]) -> bool {
    if overlaid.is_empty() || deltas.is_empty() {
        return false;
    }
    if deltas.len() <= 8 || deltas.len() <= overlaid.len() {
        for &(ds, de) in deltas {
            if overlaid_overlaps_range(overlaid, ds, de) {
                return true;
            }
        }
        return false;
    }
    let deltas_min = deltas[0].0;
    let deltas_max = deltas[deltas.len() - 1].1;
    let hi = overlaid.partition_point(|ov| ov.start_pa < deltas_max);
    let lo = overlaid[..hi].partition_point(|ov| ov.prefix_max_end_pa <= deltas_min);
    for ov in &overlaid[lo..hi] {
        if ov.end_pa <= deltas_min {
            continue;
        }
        let next = deltas.partition_point(|&(_, end)| end <= ov.start_pa);
        if deltas
            .get(next)
            .is_some_and(|&(start, _)| start < ov.end_pa)
        {
            return true;
        }
    }
    false
}

struct L2Table {
    handle: BufferHandle,
    bda: u64,
    /// Cached contiguous `(gpu_va, cpu_va, size, kind)` runs inside this L0 slot.
    runs: Vec<(u64, u64, u64, u8)>,
    /// 64-bit bloom filter (1 bit per 64 MiB physical bucket) over `runs`.
    pa_bloom: u64,
    /// Sorted `(cpu_pa_start, prefix_max_end_pa, run_idx)` index over `runs`.
    pa_runs: Vec<(u64, u64, usize)>,
    /// Bounding CPU PA interval `[min_pa, max_pa)` across `runs` for O(1) buffer-overlap rejection.
    min_pa: u64,
    max_pa: u64,
    /// Base zero-copy host-slab BDAs (without `BufferCache` overlays).
    host_entries: Box<[u64; L1_ENTRIES]>,
    /// Count of mapped pages in `runs` (`cpu_va != 0`) whose `host_entries[i] == 0`,
    /// allowing `refresh_overlay_deltas` to skip `O(pages)` `.contains(&0)` scans in O(1).
    zero_host_entry_count: u32,
    /// Currently uploaded GPU entries (`host_entries` + `BufferCache` overlays).
    entries: Box<[u64; L1_ENTRIES]>,
    /// Unique 16 MiB `host_slabs` indices referenced by `host_entries`.
    used_slabs: Vec<usize>,
    /// Sorted, disjoint physical ranges `[start_pa, end_pa)` that `host_entries` has no
    /// addresses for because of large block-linear textures. May include pages that are
    /// not mapped here anymore.
    excluded_bl_ranges: Vec<(u64, u64)>,
    /// The `BufferCache` overlays that `entries` currently contains, one per buffer.
    overlaid: Vec<Overlay>,
    /// Whether any buffer was left out of `entries` in favor of the host slabs, where
    /// shaders must not write.
    has_unoverlaid: bool,
    /// Physical ranges `[start_pa, end_pa)` of buffers skipped as clean while `!writes_raw`,
    /// so `writes_raw` can promote them incrementally via `refresh_overlay_deltas`.
    unoverlaid_ranges: Vec<(u64, u64)>,
    /// True if more than `MAX_UNOVERLAID_RANGES` were skipped (forces full table rebuild).
    unoverlaid_overflow: bool,
    /// Whether buffers were overlaid over any of `host_entries` since those were built, so
    /// that some of `used_slabs` may not be needed anymore.
    hides_slabs: bool,
    /// Write-watch tracking handles over skipped 100%-all-hole Linux slabs in
    /// this L0 slot so guest CPU writes lazily wake up and import the slab.
    #[cfg(target_os = "linux")]
    hole_watch_handles: Vec<ryujinx_memory::tracking::RegionHandle>,
}

impl L2Table {
    /// Whether there are too many skipped all-hole slabs to update just a part of the table.
    fn has_hole_conflict(&self) -> bool {
        #[cfg(target_os = "linux")]
        let hole_conflict = self.hole_watch_handles.len() >= 256;
        #[cfg(not(target_os = "linux"))]
        let hole_conflict = false;
        hole_conflict
    }
}

/// A buffer whose address is in an [`L2Table`].
struct Overlay {
    /// Key of the buffer in [`OverlayRefs::counts`].
    key: usize,
    start_pa: u64,
    end_pa: u64,
    /// Running prefix maximum of `end_pa` across `L2Table::overlaid` (sorted
    /// ascending by `start_pa`) for `O(log M)` `partition_point` queries.
    prefix_max_end_pa: u64,
}

/// Counts the [`L2Table`]s that each buffer is overlaid in, so that the ones shaders can no
/// longer reach are withdrawn from BDA.
#[derive(Default)]
struct OverlayRefs {
    /// Keyed by the address of the [`Buffer`] itself, which is not reused for another one
    /// as long as there is a weak reference to it.
    counts: HashMap<usize, (Weak<Buffer>, u32)>,
    /// Keys whose count dropped to zero. It may have been raised again since then.
    unused: Vec<usize>,
}

impl OverlayRefs {
    /// Replaces those `overlaid` buffers of a table for which `is_refreshed` holds with the
    /// ones in `stamped`, which is left empty and may contain duplicates.
    fn update(
        &mut self,
        overlaid: &mut Vec<Overlay>,
        stamped: &mut Vec<Arc<Buffer>>,
        is_refreshed: impl Fn(&Overlay) -> bool,
    ) {
        overlaid.retain(|overlay| {
            if !is_refreshed(overlay) {
                return true;
            }
            if let Some((_, count)) = self.counts.get_mut(&overlay.key) {
                *count -= 1;
                if *count == 0 {
                    self.unused.push(overlay.key);
                }
            }
            false
        });

        stamped.sort_unstable_by_key(Arc::as_ptr);
        stamped.dedup_by(|a, b| Arc::ptr_eq(a, b));
        for buffer in stamped.drain(..) {
            let key = Arc::as_ptr(&buffer) as usize;
            let (_, count) = self.counts.entry(key).or_insert_with(|| {
                buffer.retain_bda_overlay();
                (Arc::downgrade(&buffer), 0)
            });
            *count += 1;
            let end_pa = buffer.end_address();
            overlaid.push(Overlay {
                key,
                start_pa: buffer.address(),
                end_pa,
                prefix_max_end_pa: end_pa,
            });
        }
        if !overlaid.is_sorted_by_key(|ov| ov.start_pa) {
            overlaid.sort_unstable_by_key(|ov| (ov.start_pa, ov.end_pa, ov.key));
        }
        let mut running_max = 0u64;
        for ov in overlaid.iter_mut() {
            running_max = running_max.max(ov.end_pa);
            ov.prefix_max_end_pa = running_max;
        }
    }

    /// Releases the buffers that are not overlaid in any table anymore.
    ///
    /// Only to be called once all tables are up to date, as buffers that move from one to
    /// another would have to be searched all over otherwise.
    fn release_unused(&mut self) {
        for key in self.unused.drain(..) {
            if self.counts.get(&key).is_some_and(|&(_, count)| count == 0) {
                if let Some((buffer, _)) = self.counts.remove(&key) {
                    release_overlay(&buffer);
                }
            }
        }
    }

    /// Releases all buffers, given that there are no tables anymore.
    fn release_all(&mut self) {
        self.unused.clear();
        for (_, (buffer, _)) in self.counts.drain() {
            release_overlay(&buffer);
        }
    }
}

fn release_overlay(buffer: &Weak<Buffer>) {
    if let Some(buffer) = buffer.upgrade() {
        buffer.release_bda_overlay();
    }
}

/// Entry in [`BdaPageTable::l2_pa_index`], sorted ascending by `min_pa`, with
/// `prefix_max_pa = max_{j <= i} entries[j].max_pa` so overlapping or nested
/// physical bounding boxes can be queried in `O(log N + K)` with exact early
/// termination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct L2PaIndexEntry {
    min_pa: u64,
    max_pa: u64,
    prefix_max_pa: u64,
    pa_bloom: u64,
    l0: usize,
}

/// Appends to `out` every L0 slot in `index` whose bounding PA interval
/// `[min_pa, max_pa)` and 64-bit `pa_bloom` overlap at least one sorted,
/// disjoint interval in `ranges`. Produces each matching `l0` at most once.
fn collect_overlapping_l0s(index: &[L2PaIndexEntry], ranges: &[(u64, u64)], out: &mut Vec<usize>) {
    let (Some(&(r_min, _)), Some(&(_, r_max))) = (ranges.first(), ranges.last()) else {
        return;
    };
    if index.is_empty() || r_min >= r_max {
        return;
    }
    let ranges_bloom = pa_ranges_bloom(ranges);
    let end_idx = index.partition_point(|e| e.min_pa < r_max);
    let start_idx = index[..end_idx].partition_point(|e| e.prefix_max_pa <= r_min);
    if ranges.len() == 1 {
        for entry in &index[start_idx..end_idx] {
            if entry.max_pa > r_min && (entry.pa_bloom & ranges_bloom) != 0 {
                out.push(entry.l0);
            }
        }
        return;
    }
    for entry in &index[start_idx..end_idx] {
        if entry.max_pa <= r_min || (entry.pa_bloom & ranges_bloom) == 0 {
            continue;
        }
        let r_idx = ranges.partition_point(|&(_, end)| end <= entry.min_pa);
        if r_idx < ranges.len() && ranges[r_idx].0 < entry.max_pa {
            out.push(entry.l0);
        }
    }
}

/// Returns `true` if any L0 slot in `index` has a bounding PA interval
/// `[min_pa, max_pa)` and 64-bit `pa_bloom` overlapping at least one sorted,
/// disjoint interval in `ranges` (whose union bloom is `ranges_bloom`).
fn any_overlapping_l0(index: &[L2PaIndexEntry], ranges: &[(u64, u64)], ranges_bloom: u64) -> bool {
    let (Some(&(r_min, _)), Some(&(_, r_max))) = (ranges.first(), ranges.last()) else {
        return false;
    };
    if index.is_empty() || r_min >= r_max {
        return false;
    }
    let end_idx = index.partition_point(|e| e.min_pa < r_max);
    let start_idx = index[..end_idx].partition_point(|e| e.prefix_max_pa <= r_min);
    if ranges.len() == 1 {
        return index[start_idx..end_idx]
            .iter()
            .any(|entry| entry.max_pa > r_min && (entry.pa_bloom & ranges_bloom) != 0);
    }
    for entry in &index[start_idx..end_idx] {
        if entry.max_pa <= r_min || (entry.pa_bloom & ranges_bloom) == 0 {
            continue;
        }
        let r_idx = ranges.partition_point(|&(_, end)| end <= entry.min_pa);
        if r_idx < ranges.len() && ranges[r_idx].0 < entry.max_pa {
            return true;
        }
    }
    false
}

/// Monotonic per-[`BdaPageTable`] instance ID for sole-consumer O(dirty L0s)
/// bitset ownership on [`MemoryManager`].
static NEXT_BDA_TABLE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Manages the GPU-resident 2-level Host-BDA page table for a channel.
pub struct BdaPageTable {
    table_id: u64,
    l1_handle: BufferHandle,
    l1_bda: u64,
    l1_entries: Box<[u64; L0_ENTRIES]>,
    l0_synced_gen: Box<[u64; L0_ENTRIES]>,
    l2_tables: HashMap<usize, L2Table>,
    /// Sorted PA bounding-box index over `l2_tables` (entries with
    /// `min_pa < max_pa`), rebuilt only when L2 tables are added, removed, or
    /// change their `[min_pa, max_pa)` bounds.
    l2_pa_index: Vec<L2PaIndexEntry>,
    /// Whether `l2_pa_index` needs rebuilding before the next PA lookup.
    l2_pa_index_dirty: bool,
    /// Cached global minimum physical address across all `l2_tables` (`u64::MAX` when empty).
    global_l2_min_pa: u64,
    /// Cached global maximum physical address across all `l2_tables` (`0` when empty).
    global_l2_max_pa: u64,
    /// Bitwise OR of `table.pa_bloom` across all `l2_tables` for O(1) disjoint-delta rejection.
    global_l2_pa_bloom: u64,
    /// L0 slots whose [`L2Table::has_unoverlaid`] is currently `true`,
    /// deduplicated so `promote_for_write` visits only tables with unoverlaid
    /// clean buffers instead of scanning all L2 tables.
    unoverlaid_l0s: Vec<usize>,
    /// Scratch list of candidate L0 slots for delta, promotion, and eviction passes.
    scratch_candidate_l0s: Vec<usize>,
    /// Mapped L0 slots that contain ONLY non-BDA-eligible runs (`!is_bda_eligible_kind`
    /// or `pa == 0`, e.g. sparse virtual textures / block-linear textures) and had
    /// zero overlapping `BufferCache` buffers, mapped to their `(min_pa, max_pa, pa_bloom)`
    /// summary so a later `BufferCache` allocation overlapping them immediately
    /// promotes the slot into `l2_tables` while disjoint deltas stay in `delta_fast_handled`.
    non_bda_l0s: HashMap<usize, (u64, u64, u64)>,
    /// Sorted PA bounding-box index over `non_bda_l0s` (matching [`Self::l2_pa_index`]).
    non_bda_pa_index: Vec<L2PaIndexEntry>,
    /// Bitwise OR of per-entry `pa_bloom` across `non_bda_l0s` for O(1) disjoint-delta rejection.
    non_bda_pa_bloom: u64,
    /// Bounding PA interval `[non_bda_min_pa, non_bda_max_pa)` across `non_bda_l0s`.
    non_bda_min_pa: u64,
    non_bda_max_pa: u64,
    /// Whether `non_bda_pa_index` and bounding fields need recomputing from `non_bda_l0s`.
    non_bda_bounds_dirty: bool,
    /// `(buffer_cache.id(), tex_gen)` key for [`Self::cached_large_bl_ranges`]
    /// (populated only when `tex_gen != 0`).
    cached_large_bl_key: Option<(u64, u64)>,
    /// Cached sorted, merged PA intervals of large (`>= 1 MiB`) block-linear
    /// textures avoiding redundant `TextureCache` walks across remaps at unchanged `tex_gen`.
    cached_large_bl_ranges: Vec<(u64, u64)>,
    /// `(buffer_cache.id(), tex_gen)` that [`L2Table::excluded_bl_ranges`] were last
    /// checked against.
    checked_large_bl_key: Option<(u64, u64)>,
    /// Imported 16 MiB zero-copy host DRAM slabs by their index,
    /// used when syncing a standalone [`BdaPageTable`] directly. When owned by
    /// [`BdaPageTables`], slabs are shared across all address spaces in
    /// [`SharedHostSlabs`] keyed by `(backing_base, slab_idx)`.
    host_slabs: HashMap<usize, HostSlab>,
    /// Pins of deleted [`Self::host_slabs`].
    pending_unpins: PendingUnpins,
    /// Host backing base address recorded during the most recent sync so
    /// [`BdaPageTables`] can safely prune shared slabs across live tables.
    backing_base: usize,
    host_import_checked: bool,
    host_import_supported: bool,
    last_remap_gen: u64,
    last_buf_gen: u64,
    /// [`BufferCache::id`] that `last_buf_gen` and the three fields below refer to.
    last_cache_id: u64,
    /// In-place backing replacement generation at the last overlay refresh.
    last_backing_gen: u64,
    /// [`BufferCache::physical_delta_cursor`] at the last overlay refresh.
    last_delta_cursor: u64,
    /// [`BufferCache::eviction_generation`] at the last search for evicted overlays.
    last_eviction_gen: u64,
    /// Frame in which the overlaid buffers were last marked as used, see
    /// [`Self::touch_overlaid_buffers`].
    last_touched_frame: u64,
    last_tex_gen: u64,
    tex_evict_interval: u64,
    /// Frame number of the last `tex_evict` sweep.
    last_tex_evict_frame: u64,
    auto_backed_bytes: u64,
    initialized: bool,
    /// Scratch buffer reused across rebuilds to avoid per-sync heap churn.
    scratch_l2: Box<[u64; L1_ENTRIES]>,
    /// Scratch boolean mask for O(1) per-L0 `BufferCache` coverage checks.
    scratch_buf_mask: Box<[u8; L1_ENTRIES]>,
    /// Scratch list for `BufferCache` overlap lookups.
    scratch_buffers: Vec<Arc<Buffer>>,
    /// Scratch list of the buffers that were overlaid in a table.
    scratch_stamped: Vec<Arc<Buffer>>,
    /// Scratch list of physical ranges whose buffers changed.
    scratch_deltas: Vec<(u64, u64)>,
    /// Scratch list combining overlapping deltas and `unoverlaid_ranges` when
    /// `writes_raw` promotes clean buffers incrementally.
    scratch_combined: Vec<(u64, u64)>,
    /// Scratch list of physical ranges that were overlaid and have no buffer anymore.
    scratch_holes: Vec<(u64, u64)>,
    /// Scratch list of inclusive dirty L2 entry spans reused by `refresh_overlay_deltas`.
    scratch_dirty_spans: Vec<(usize, usize)>,
    /// The buffers that are overlaid in any of `l2_tables`.
    overlay_refs: OverlayRefs,
    /// Receives the buffers that were not overlaid once they have to be.
    overlay_queue: Arc<BdaOverlayQueue>,
    /// Whether any of `l2_tables` has [`L2Table::has_unoverlaid`] set.
    has_unoverlaid_buffers: bool,
    /// Same for [`L2Table::hides_slabs`].
    has_hidden_slabs: bool,
    /// Frame number of the last search for slabs that are not needed anymore.
    last_slab_prune_frame: u64,
    /// Minimum frame delta before the next search for unused slabs. Backs off for as long as
    /// nothing is found, up to [`SLAB_PRUNE_MAX_FRAMES`].
    slab_prune_frame_interval: u64,
    /// Whether buffers were overlaid for a shader that writes to them without that search,
    /// which is made up for after [`PROMOTE_PRUNE_COOLDOWN_FRAMES`].
    is_promote_prune_owed: bool,
    /// Frame number of the most recent `writes_raw == true` sync (`cur_frame != 0`).
    last_writes_raw_frame: u64,
    /// Whether a `writes_raw == true` sync has occurred on a non-zero frame since
    /// creation or [`Self::dispose`].
    has_seen_writes_raw: bool,
    /// Monotonic generation bumped when any skipped all-hole Linux slab
    /// observes a CPU write.
    #[cfg(target_os = "linux")]
    hole_slab_dirty_gen: Arc<std::sync::atomic::AtomicU64>,
    /// Last processed [`Self::hole_slab_dirty_gen`] value.
    #[cfg(target_os = "linux")]
    last_hole_slab_dirty_gen: u64,
    /// L0 slots woken by write-watch callbacks on skipped all-hole Linux slabs.
    #[cfg(target_os = "linux")]
    dirty_hole_l0s: Arc<parking_lot::Mutex<Vec<usize>>>,
    /// Whether any live L2 table currently has skipped all-hole Linux slabs
    /// that must be materialized before a raw GPU write (`writes_raw == true`).
    #[cfg(target_os = "linux")]
    has_skipped_hole_slabs: bool,
    /// Last processed [`LINUX_UNTRACKED_HOLE_WAKE_GEN`] value.
    #[cfg(target_os = "linux")]
    last_untracked_hole_wake_gen: u64,
    /// Cached `/proc/meminfo` `MemAvailable` reading (refreshed at most once
    /// every 16 frames on remap/evict/prune unless slab count hits emergency).
    #[cfg(target_os = "linux")]
    cached_avail_mem_bytes: u64,
    /// Frame number at which [`Self::cached_avail_mem_bytes`] was sampled (`u64::MAX` = unset).
    #[cfg(target_os = "linux")]
    cached_avail_mem_frame: u64,
    /// Records whether the most recent `sync` bumped `BDA_UNOVERLAID_GEN_BY_MM`.
    #[cfg(test)]
    last_sync_bumped_unoverlaid_gen: bool,
    /// Records whether the most recent `sync` completed inside the `delta_fast_handled` path.
    #[cfg(test)]
    last_sync_delta_fast_handled: bool,
    /// How many L2 tables the most recent `sync` built from scratch.
    #[cfg(test)]
    last_sync_rebuilt_l0s: usize,
}

impl BdaPageTable {
    /// Creates an unallocated BDA page table (allocates zero GPU memory until
    /// a shader that uses `PhysicalStorageBuffer64` actually executes).
    #[must_use]
    pub fn new() -> Self {
        Self {
            table_id: NEXT_BDA_TABLE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            l1_handle: BufferHandle::NULL,
            l1_bda: 0,
            l1_entries: vec![0u64; L0_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .expect("L0_ENTRIES"),
            l0_synced_gen: vec![0u64; L0_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .expect("L0_ENTRIES"),
            l2_tables: HashMap::new(),
            l2_pa_index: Vec::new(),
            l2_pa_index_dirty: false,
            global_l2_min_pa: u64::MAX,
            global_l2_max_pa: 0,
            global_l2_pa_bloom: 0,
            unoverlaid_l0s: Vec::new(),
            scratch_candidate_l0s: Vec::new(),
            non_bda_l0s: HashMap::new(),
            non_bda_pa_index: Vec::new(),
            non_bda_pa_bloom: 0,
            non_bda_min_pa: u64::MAX,
            non_bda_max_pa: 0,
            non_bda_bounds_dirty: false,
            cached_large_bl_key: None,
            cached_large_bl_ranges: Vec::new(),
            checked_large_bl_key: None,
            host_slabs: HashMap::new(),
            pending_unpins: PendingUnpins::default(),
            backing_base: 0,
            host_import_checked: false,
            host_import_supported: false,
            last_remap_gen: u64::MAX,
            last_buf_gen: u64::MAX,
            last_cache_id: 0,
            last_backing_gen: 0,
            last_delta_cursor: 0,
            last_eviction_gen: 0,
            last_touched_frame: u64::MAX,
            last_tex_gen: 0,
            tex_evict_interval: TEX_EVICT_GEN_INTERVAL,
            last_tex_evict_frame: 0,
            auto_backed_bytes: 0,
            initialized: false,
            scratch_l2: vec![0u64; L1_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .expect("L1_ENTRIES"),
            scratch_buf_mask: vec![0u8; L1_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .expect("L1_ENTRIES"),
            scratch_buffers: Vec::new(),
            scratch_stamped: Vec::new(),
            scratch_deltas: Vec::new(),
            scratch_combined: Vec::new(),
            scratch_holes: Vec::new(),
            scratch_dirty_spans: Vec::new(),
            overlay_refs: OverlayRefs::default(),
            overlay_queue: Arc::new(BdaOverlayQueue::default()),
            has_unoverlaid_buffers: false,
            has_hidden_slabs: false,
            last_slab_prune_frame: 0,
            slab_prune_frame_interval: TEX_EVICT_SLAB_PRUNE_MIN_FRAMES,
            is_promote_prune_owed: false,
            last_writes_raw_frame: 0,
            has_seen_writes_raw: false,
            #[cfg(target_os = "linux")]
            hole_slab_dirty_gen: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            #[cfg(target_os = "linux")]
            last_hole_slab_dirty_gen: 0,
            #[cfg(target_os = "linux")]
            dirty_hole_l0s: Arc::new(parking_lot::Mutex::new(Vec::new())),
            #[cfg(target_os = "linux")]
            has_skipped_hole_slabs: false,
            #[cfg(target_os = "linux")]
            last_untracked_hole_wake_gen: 0,
            #[cfg(target_os = "linux")]
            cached_avail_mem_bytes: 0,
            #[cfg(target_os = "linux")]
            cached_avail_mem_frame: u64::MAX,
            #[cfg(test)]
            last_sync_bumped_unoverlaid_gen: false,
            #[cfg(test)]
            last_sync_delta_fast_handled: false,
            #[cfg(test)]
            last_sync_rebuilt_l0s: 0,
        }
    }

    /// Rebuilds the sorted PA bounding-box index [`Self::l2_pa_index`] from
    /// [`Self::l2_tables`].
    fn rebuild_l2_pa_index(&mut self) {
        self.l2_pa_index.clear();
        self.l2_pa_index.reserve(self.l2_tables.len());
        let mut global_min = u64::MAX;
        let mut global_max = 0u64;
        let mut global_bloom = 0u64;
        for (&l0, table) in &self.l2_tables {
            if table.min_pa < table.max_pa {
                global_min = global_min.min(table.min_pa);
                global_max = global_max.max(table.max_pa);
                global_bloom |= table.pa_bloom;
                self.l2_pa_index.push(L2PaIndexEntry {
                    min_pa: table.min_pa,
                    max_pa: table.max_pa,
                    prefix_max_pa: table.max_pa,
                    pa_bloom: table.pa_bloom,
                    l0,
                });
            }
        }
        self.l2_pa_index
            .sort_unstable_by_key(|e| (e.min_pa, e.max_pa, e.l0));
        let mut running_max = 0u64;
        for entry in &mut self.l2_pa_index {
            running_max = running_max.max(entry.max_pa);
            entry.prefix_max_pa = running_max;
        }
        self.global_l2_min_pa = global_min;
        self.global_l2_max_pa = global_max;
        self.global_l2_pa_bloom = global_bloom;
        self.l2_pa_index_dirty = false;
    }

    #[inline]
    fn insert_non_bda_l0(&mut self, l0: usize, min_pa: u64, max_pa: u64, pa_bloom: u64) {
        self.non_bda_l0s.insert(l0, (min_pa, max_pa, pa_bloom));
        self.non_bda_bounds_dirty = true;
    }

    #[inline]
    fn remove_non_bda_l0(&mut self, l0: usize) {
        if self.non_bda_l0s.remove(&l0).is_some() {
            if self.non_bda_l0s.is_empty() {
                self.non_bda_pa_index.clear();
                self.non_bda_pa_bloom = 0;
                self.non_bda_min_pa = u64::MAX;
                self.non_bda_max_pa = 0;
                self.non_bda_bounds_dirty = false;
            } else {
                self.non_bda_bounds_dirty = true;
            }
        }
    }

    #[inline]
    fn ensure_non_bda_index(&mut self) {
        if !self.non_bda_bounds_dirty {
            return;
        }
        self.non_bda_pa_index.clear();
        self.non_bda_pa_index.reserve(self.non_bda_l0s.len());
        let mut min_pa = u64::MAX;
        let mut max_pa = 0u64;
        let mut bloom = 0u64;
        for (&l0, &(s, e, entry_bloom)) in &self.non_bda_l0s {
            if s < e {
                min_pa = min_pa.min(s);
                max_pa = max_pa.max(e);
                bloom |= entry_bloom;
                self.non_bda_pa_index.push(L2PaIndexEntry {
                    min_pa: s,
                    max_pa: e,
                    prefix_max_pa: e,
                    pa_bloom: entry_bloom,
                    l0,
                });
            }
        }
        self.non_bda_pa_index
            .sort_unstable_by_key(|e| (e.min_pa, e.max_pa, e.l0));
        let mut running_max = 0u64;
        for entry in &mut self.non_bda_pa_index {
            running_max = running_max.max(entry.max_pa);
            entry.prefix_max_pa = running_max;
        }
        self.non_bda_pa_bloom = bloom;
        self.non_bda_min_pa = min_pa;
        self.non_bda_max_pa = max_pa;
        self.non_bda_bounds_dirty = false;
    }

    /// Maintains the invariant that `l0` is present in [`Self::unoverlaid_l0s`]
    /// iff `self.l2_tables.get(&l0).is_some_and(|t| t.has_unoverlaid)`.
    #[inline]
    fn set_l0_unoverlaid(&mut self, l0: usize, has_unoverlaid: bool) {
        if has_unoverlaid {
            if !self.unoverlaid_l0s.contains(&l0) {
                self.unoverlaid_l0s.push(l0);
            }
        } else if let Some(pos) = self.unoverlaid_l0s.iter().position(|&x| x == l0) {
            self.unoverlaid_l0s.swap_remove(pos);
        }
    }

    /// Whether this sync should search for slabs that are only used by pages which buffers
    /// were overlaid over, or are about to if `promote_for_write`.
    fn is_slab_prune_due(
        &mut self,
        cur_frame: u64,
        promote_for_write: bool,
        slab_count: usize,
    ) -> bool {
        if !self.initialized || !self.host_import_supported {
            return false;
        }
        let frames_since = cur_frame.saturating_sub(self.last_slab_prune_frame);
        let is_owed = self.is_promote_prune_owed && self.has_hidden_slabs;
        if (promote_for_write || is_owed) && slab_count >= PROMOTE_PRUNE_SLAB_THRESHOLD {
            self.is_promote_prune_owed = true;
            return frames_since
                >= self
                    .slab_prune_frame_interval
                    .max(PROMOTE_PRUNE_COOLDOWN_FRAMES);
        }
        if !self.has_hidden_slabs || slab_count < TEX_EVICT_SLAB_THRESHOLD {
            return false;
        }
        frames_since >= self.slab_prune_frame_interval
    }

    /// Ensures the page table reflects the current `MemoryManager` mappings and
    /// `BufferCache` physical buffers, synchronizes dirty CPU pages into host
    /// buffers once per sequence number, and returns the 64-bit host
    /// `VkDeviceAddress` of the L1 directory (`0` if unsupported).
    ///
    /// With `writes_raw`, that is for a shader which may write to any address. All buffers
    /// are overlaid for it, as nothing else on the GPU sees what is written behind them.
    #[allow(clippy::too_many_arguments)]
    pub fn sync<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        cur_seq: i32,
        tex_gen: u64,
        writes_raw: bool,
        collect_large_bl: impl FnOnce() -> Vec<(u64, u64)>,
    ) -> u64 {
        let (l1_bda, _) = self.sync_with_shared_slabs(
            renderer,
            buffer_cache,
            memory_manager,
            cur_seq,
            tex_gen,
            writes_raw,
            collect_large_bl,
            None,
        );
        self.pending_unpins
            .release_unused(renderer, buffer_cache.sync_number());
        l1_bda
    }

    /// Inner implementation of [`Self::sync`] that optionally shares zero-copy
    /// host DRAM slabs across multiple address spaces via `shared_slabs`.
    /// Returns `(l1_bda, request_shared_slab_prune)`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn sync_with_shared_slabs<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        cur_seq: i32,
        tex_gen: u64,
        writes_raw: bool,
        collect_large_bl: impl FnOnce() -> Vec<(u64, u64)>,
        mut shared_slabs: Option<&mut SharedHostSlabs>,
    ) -> (u64, bool) {
        LAST_SYNC_BUF_NS.with(|cell| cell.set(0));
        let mut request_shared_slab_prune = false;
        if let Some(shared) = shared_slabs.as_deref().filter(|s| s.import_checked) {
            self.host_import_checked = true;
            self.host_import_supported = shared.import_supported;
        }
        if self.l1_handle == BufferHandle::NULL {
            let handle = renderer.create_buffer(TABLE_BYTES, BufferAccess::DEFAULT);
            let bda = renderer.get_buffer_device_address(handle);
            if bda == 0 {
                renderer.delete_buffer(handle);
                return (0, false);
            }
            let zeros = as_u8_slice(&*self.l1_entries);
            renderer.set_buffer_data(handle, 0, zeros);
            self.l1_handle = handle;
            self.l1_bda = bda;
        }

        // Trim stale exposed buffers (idle >= 300 frames with retired sync)
        // BEFORE capturing `buf_gen` / `delta_cursor` / `eviction_generation`
        // when zero-copy host slabs are active, so any evicted overlay is
        // replaced by its host slab BDA in this sync before shaders run.
        if self.initialized && self.host_import_supported {
            let _ = buffer_cache.trim_stale_exposed_bda_buffers();
        }

        let is_cold_init = !self.initialized;
        if is_cold_init && memory_manager.claim_bda_dirty_owner(self.table_id) {
            memory_manager.clear_bda_dirty_bits();
        }
        let remap_gen = memory_manager.bda_remap_generation();
        let buf_gen = buffer_cache.generation();
        let remap_changed = is_cold_init || self.last_remap_gen != remap_gen;
        let buf_changed = !self.initialized
            || self.last_buf_gen != buf_gen
            || self.last_cache_id != buffer_cache.id()
            || self.last_delta_cursor != buffer_cache.physical_delta_cursor();
        let cur_frame = buffer_cache.frame_number();
        if writes_raw && cur_frame != 0 {
            self.has_seen_writes_raw = true;
            self.last_writes_raw_frame = cur_frame;
        }
        let effective_writes_raw = writes_raw
            || (cur_frame != 0
                && self.has_seen_writes_raw
                && cur_frame.saturating_sub(self.last_writes_raw_frame)
                    <= WRITES_RAW_HYSTERESIS_FRAMES);
        let overlay_policy = WritesRawOverlayPolicy {
            writes_raw,
            hysteresis_active: effective_writes_raw,
        };
        let slab_count = shared_slabs
            .as_deref()
            .map_or_else(|| self.host_slabs.len(), |s| s.slabs.len());
        let tex_evict_frame_ok = cur_frame == 0
            || slab_count >= TEX_EVICT_EMERGENCY_SLABS
            || cur_frame.saturating_sub(self.last_tex_evict_frame) >= TEX_EVICT_MIN_FRAMES;
        let tex_evict = self.initialized
            && self.host_import_supported
            && slab_count >= TEX_EVICT_SLAB_THRESHOLD
            && tex_evict_frame_ok
            && tex_gen.wrapping_sub(self.last_tex_gen) >= self.tex_evict_interval;
        // Only an actual `writes_raw` dispatch promotes unoverlaid pure-UBO
        // buffers; during `!writes_raw` hysteresis frames, non-pure-UBO buffers
        // are still overlaid immediately via `overlay_policy.needs_overlay(buf)`.
        let promote_for_write = writes_raw && self.has_unoverlaid_buffers;
        let prune_slabs = self.is_slab_prune_due(cur_frame, promote_for_write, slab_count);
        #[cfg(target_os = "linux")]
        let (
            cur_hole_dirty_gen,
            hole_slabs_dirty,
            cur_untracked_wake_gen,
            untracked_holes_woke,
            promote_holes_for_write,
        ) = {
            let g = self
                .hole_slab_dirty_gen
                .load(std::sync::atomic::Ordering::Acquire);
            let ug = LINUX_UNTRACKED_HOLE_WAKE_GEN.load(std::sync::atomic::Ordering::Acquire);
            (
                g,
                g != self.last_hole_slab_dirty_gen,
                ug,
                self.has_skipped_hole_slabs && ug != self.last_untracked_hole_wake_gen,
                writes_raw && self.has_skipped_hole_slabs,
            )
        };
        #[cfg(not(target_os = "linux"))]
        let (hole_slabs_dirty, untracked_holes_woke, promote_holes_for_write) =
            (false, false, false);
        #[cfg(test)]
        {
            self.last_sync_bumped_unoverlaid_gen = false;
            self.last_sync_delta_fast_handled = false;
            self.last_sync_rebuilt_l0s = 0;
        }

        let mut collect_large_bl = Some(collect_large_bl);
        let cache_id_for_bl = buffer_cache.id();
        let mut large_bl_loaded =
            tex_gen != 0 && self.cached_large_bl_key == Some((cache_id_for_bl, tex_gen));
        // L1 windows of pages that were left out for a large block-linear texture that is gone,
        // by L0 slot. The guest may use those for anything now, so they get the addresses of the
        // host slabs, no matter how few textures changed. Just those: render targets come and go
        // all the time.
        let mut bl_freed_windows: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        if self.checked_large_bl_key != Some((cache_id_for_bl, tex_gen)) {
            self.checked_large_bl_key = Some((cache_id_for_bl, tex_gen));
            if self
                .l2_tables
                .values()
                .any(|table| !table.excluded_bl_ranges.is_empty())
            {
                if !large_bl_loaded {
                    self.cached_large_bl_ranges =
                        collect_large_bl.take().map_or_else(Vec::new, |f| f());
                    self.cached_large_bl_key = (tex_gen != 0).then_some((cache_id_for_bl, tex_gen));
                    large_bl_loaded = true;
                }
                let large_bl_ranges = &self.cached_large_bl_ranges;
                let all_excluded = buffer_cache.excluded_bl_ranges_mut();
                all_excluded.check_against(tex_gen, large_bl_ranges);
                for (&l0, table) in &mut self.l2_tables {
                    if table.excluded_bl_ranges.is_empty() {
                        continue;
                    }
                    let freed = take_freed_ranges(&mut table.excluded_bl_ranges, large_bl_ranges);
                    all_excluded.add(&table.excluded_bl_ranges);
                    let windows = l1_windows_of(&table.runs, &table.pa_runs, &freed);
                    if !windows.is_empty() {
                        bl_freed_windows.insert(l0, windows);
                    }
                }
            }
        }

        // Delta-only O(1) / overlay-only fast path: when only `BufferCache`
        // physical deltas arrived (no remap, eviction, backing replacement,
        // tex-evict, slab prune, write-promote, hole wake, or divergence), skip
        // `/proc/meminfo`, `non_bda_l0s` scans (when disjoint), and Step 1a-1c.
        let mut delta_fast_handled = false;
        let mut non_bda_deltas_fetched = false;
        if self.initialized
            && buf_changed
            && !remap_changed
            && !tex_evict
            && !prune_slabs
            && !promote_for_write
            && !hole_slabs_dirty
            && !untracked_holes_woke
            && !promote_holes_for_write
            && bl_freed_windows.is_empty()
            && !self.overlay_queue.has_pending()
            && self.last_cache_id == buffer_cache.id()
            && self.last_backing_gen == buffer_cache.backing_generation()
            && self.last_eviction_gen == buffer_cache.eviction_generation()
            && buffer_cache.physical_deltas_since(self.last_delta_cursor, &mut self.scratch_deltas)
        {
            non_bda_deltas_fetched = true;
            if self.scratch_deltas.is_empty() {
                self.last_buf_gen = buffer_cache.generation();
                self.last_delta_cursor = buffer_cache.physical_delta_cursor();
                delta_fast_handled = true;
            } else {
                let d_min = self.scratch_deltas[0].0;
                let d_max = self.scratch_deltas[self.scratch_deltas.len() - 1].1;
                let d_bloom = pa_ranges_bloom(&self.scratch_deltas);
                self.ensure_non_bda_index();
                let overlaps_non_bda = !self.non_bda_pa_index.is_empty()
                    && self.non_bda_min_pa < self.non_bda_max_pa
                    && d_max > self.non_bda_min_pa
                    && d_min < self.non_bda_max_pa
                    && (self.non_bda_pa_bloom & d_bloom) != 0
                    && any_overlapping_l0(&self.non_bda_pa_index, &self.scratch_deltas, d_bloom);
                if !overlaps_non_bda {
                    if self.l2_pa_index_dirty {
                        self.rebuild_l2_pa_index();
                    }
                    let overlaps_any_l2 = self.global_l2_min_pa < self.global_l2_max_pa
                        && d_max > self.global_l2_min_pa
                        && d_min < self.global_l2_max_pa
                        && (self.global_l2_pa_bloom & d_bloom) != 0;
                    if overlaps_any_l2 {
                        self.scratch_candidate_l0s.clear();
                        collect_overlapping_l0s(
                            &self.l2_pa_index,
                            &self.scratch_deltas,
                            &mut self.scratch_candidate_l0s,
                        );
                        let mut any_new_unoverlaid = false;
                        for cand_idx in 0..self.scratch_candidate_l0s.len() {
                            let l0 = self.scratch_candidate_l0s[cand_idx];
                            let Some(table) = self.l2_tables.get_mut(&l0) else {
                                continue;
                            };
                            let res = refresh_overlay_deltas(
                                renderer,
                                buffer_cache,
                                table,
                                &self.scratch_deltas,
                                &mut self.scratch_l2,
                                &mut self.scratch_buffers,
                                &mut self.scratch_stamped,
                                &mut self.scratch_dirty_spans,
                                &mut self.overlay_refs,
                                &self.overlay_queue,
                                overlay_policy,
                            );
                            if !res.1 && table.has_unoverlaid && !table.unoverlaid_overflow {
                                table.unoverlaid_ranges.retain(|&(u_start, u_end)| {
                                    let idx = self
                                        .scratch_deltas
                                        .partition_point(|&(_, d_end)| d_end <= u_start);
                                    !self.scratch_deltas.get(idx).is_some_and(
                                        |&(d_start, d_end)| d_start <= u_start && d_end >= u_end,
                                    )
                                });
                                if table.unoverlaid_ranges.is_empty() {
                                    table.has_unoverlaid = false;
                                }
                            }
                            self.has_hidden_slabs |= table.hides_slabs;
                            let now_unoverlaid = table.has_unoverlaid;
                            self.set_l0_unoverlaid(l0, now_unoverlaid);
                            if res.1 {
                                any_new_unoverlaid = true;
                            }
                        }
                        if !self.overlay_refs.unused.is_empty() {
                            self.overlay_refs.release_unused();
                        }
                        self.has_unoverlaid_buffers = !self.unoverlaid_l0s.is_empty();
                        if any_new_unoverlaid && self.has_unoverlaid_buffers {
                            BDA_UNOVERLAID_GEN_BY_MM[bda_unoverlaid_bucket(memory_manager.id())]
                                .fetch_add(1, std::sync::atomic::Ordering::Release);
                            #[cfg(test)]
                            {
                                self.last_sync_bumped_unoverlaid_gen = true;
                            }
                        }
                    }
                    self.last_buf_gen = buffer_cache.generation();
                    self.last_delta_cursor = buffer_cache.physical_delta_cursor();
                    delta_fast_handled = true;
                }
            }
        }

        #[cfg(test)]
        {
            self.last_sync_delta_fast_handled = delta_fast_handled;
        }

        if !delta_fast_handled
            && (remap_changed
                || buf_changed
                || tex_evict
                || prune_slabs
                || self.overlay_queue.has_pending()
                || promote_for_write
                || hole_slabs_dirty
                || untracked_holes_woke
                || promote_holes_for_write
                || !bl_freed_windows.is_empty())
        {
            let t0 = std::time::Instant::now();
            #[cfg(target_os = "linux")]
            let was_initialized = self.initialized;
            #[cfg(target_os = "linux")]
            let avail_mem_bytes = {
                let need_mem_check = !was_initialized || remap_changed || tex_evict || prune_slabs;
                if need_mem_check
                    && (self.cached_avail_mem_frame == u64::MAX
                        || slab_count >= TEX_EVICT_EMERGENCY_SLABS
                        || cur_frame == 0
                        || cur_frame.saturating_sub(self.cached_avail_mem_frame) >= 16)
                {
                    self.cached_avail_mem_bytes =
                        ryujinx_common::system_interop::available_physical_memory_bytes();
                    self.cached_avail_mem_frame = cur_frame;
                }
                self.cached_avail_mem_bytes
            };
            #[cfg(target_os = "linux")]
            let mut cold_candidate_slabs: HashSet<usize> = HashSet::new();
            #[cfg(target_os = "linux")]
            let mut cold_skipped_slabs: HashSet<usize> = HashSet::new();
            #[cfg(target_os = "linux")]
            let mut any_new_skipped_holes = false;
            // Before looking at any buffer: those that diverge from now on may have been
            // left out already, and are up to the next sync.
            let diverged = self.overlay_queue.take();
            let phys = memory_manager.physical();
            let host_backing = phys
                .backing_host_info()
                .filter(|&(base, size)| base != 0 && size >= HOST_SLAB_BYTES);

            // Collect L0 slots whose BDA-relevant GPU page-table mappings
            // actually changed in O(dirty L0s) via the 256-word bitset drain
            // (falling back to 256-word populated/eligible bitsets on cold
            // init/reset or multi-consumer sharing).
            let mut dirty_l0: Vec<usize> = Vec::new();
            let mut forced_rebuild_l0s: HashSet<usize> = HashSet::new();
            if remap_changed {
                if is_cold_init {
                    memory_manager.for_each_populated_l0(|l0| {
                        if memory_manager.l0_generation(l0) != self.l0_synced_gen[l0] {
                            dirty_l0.push(l0);
                        }
                    });
                } else if memory_manager.drain_dirty_bda_l0s(self.table_id, &mut dirty_l0) {
                    dirty_l0
                        .retain(|&l0| memory_manager.l0_generation(l0) != self.l0_synced_gen[l0]);
                } else {
                    memory_manager.for_each_bda_eligible_l0(|l0| {
                        if memory_manager.l0_generation(l0) != self.l0_synced_gen[l0] {
                            dirty_l0.push(l0);
                        }
                    });
                }
            }
            // If `BufferCache` added/merged buffers overlapping any previously
            // skipped non-BDA-eligible (sparse-VT/block-linear) L0 slot, promote
            // that slot into `dirty_l0` so its buffer overlays are stamped.
            // Filter candidates against `scratch_deltas` via `non_bda_pa_index`
            // first so disjoint non-BDA L0 slots avoid `has_physical_buffer_overlap`.
            if buf_changed && !self.non_bda_l0s.is_empty() {
                if !non_bda_deltas_fetched
                    && self.initialized
                    && self.last_cache_id == buffer_cache.id()
                    && self.last_backing_gen == buffer_cache.backing_generation()
                {
                    non_bda_deltas_fetched = buffer_cache
                        .physical_deltas_since(self.last_delta_cursor, &mut self.scratch_deltas);
                }
                let mut promoted: Vec<usize> = Vec::new();
                if non_bda_deltas_fetched {
                    if !self.scratch_deltas.is_empty() {
                        self.ensure_non_bda_index();
                        let d_min = self.scratch_deltas[0].0;
                        let d_max = self.scratch_deltas[self.scratch_deltas.len() - 1].1;
                        let d_bloom = pa_ranges_bloom(&self.scratch_deltas);
                        if !self.non_bda_pa_index.is_empty()
                            && self.non_bda_min_pa < self.non_bda_max_pa
                            && d_max > self.non_bda_min_pa
                            && d_min < self.non_bda_max_pa
                            && (self.non_bda_pa_bloom & d_bloom) != 0
                        {
                            self.scratch_candidate_l0s.clear();
                            collect_overlapping_l0s(
                                &self.non_bda_pa_index,
                                &self.scratch_deltas,
                                &mut self.scratch_candidate_l0s,
                            );
                            for &l0 in &self.scratch_candidate_l0s {
                                if let Some(&(min_pa, max_pa, _)) = self.non_bda_l0s.get(&l0) {
                                    if min_pa < max_pa
                                        && buffer_cache
                                            .has_physical_buffer_overlap(min_pa, max_pa - min_pa)
                                    {
                                        promoted.push(l0);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (&l0, &(min_pa, max_pa, _)) in &self.non_bda_l0s {
                        if min_pa < max_pa
                            && buffer_cache.has_physical_buffer_overlap(min_pa, max_pa - min_pa)
                        {
                            promoted.push(l0);
                        }
                    }
                }
                if !promoted.is_empty() {
                    for l0 in promoted {
                        self.remove_non_bda_l0(l0);
                        memory_manager.mark_l0_bda_eligible(l0);
                        forced_rebuild_l0s.insert(l0);
                        if !dirty_l0.contains(&l0) {
                            dirty_l0.push(l0);
                        }
                    }
                    dirty_l0.sort_unstable();
                }
            }
            #[cfg(target_os = "linux")]
            {
                let mut hole_dirty_added = false;
                if hole_slabs_dirty {
                    self.last_hole_slab_dirty_gen = cur_hole_dirty_gen;
                    let mut woken = self.dirty_hole_l0s.lock();
                    for l0 in woken.drain(..) {
                        if self.l2_tables.contains_key(&l0) {
                            forced_rebuild_l0s.insert(l0);
                            if !dirty_l0.contains(&l0) {
                                dirty_l0.push(l0);
                                hole_dirty_added = true;
                            }
                        }
                    }
                }
                if untracked_holes_woke {
                    self.last_untracked_hole_wake_gen = cur_untracked_wake_gen;
                }
                if promote_holes_for_write || untracked_holes_woke {
                    for (&l0, table) in &self.l2_tables {
                        if !table.hole_watch_handles.is_empty() {
                            forced_rebuild_l0s.insert(l0);
                            if !dirty_l0.contains(&l0) {
                                dirty_l0.push(l0);
                                hole_dirty_added = true;
                            }
                        }
                    }
                }
                if hole_dirty_added {
                    dirty_l0.sort_unstable();
                }
            }

            // Probe zero-copy `VK_EXT_external_memory_host` once on the first
            // eligible non-skipped mapped page.
            #[cfg(target_os = "linux")]
            let mut probe_skipped_all_hole = false;
            if let Some((backing_base, backing_size)) = host_backing {
                self.backing_base = backing_base;
                if !self.host_import_checked {
                    'probe: for &l0 in &dirty_l0 {
                        let mut probe_slab: Option<usize> = None;
                        memory_manager.for_each_mapped_run_in_l0(
                            l0,
                            |_, cpu_va, size, kind_raw| {
                                if probe_slab.is_some()
                                    || cpu_va == 0
                                    || size == 0
                                    || !is_bda_eligible_kind(kind_raw)
                                {
                                    return;
                                }
                                let mut off = 0u64;
                                while off < size {
                                    let cva = cpu_va.wrapping_add(off);
                                    if let Some(dram_pa) = phys.translate_to_backing_pa(cva) {
                                        let slab_idx = (dram_pa as usize) / HOST_SLAB_BYTES;
                                        #[cfg(target_os = "linux")]
                                        if !writes_raw
                                            && should_skip_linux_all_hole_slab(
                                                phys,
                                                backing_size,
                                                slab_idx,
                                                kind_raw,
                                                avail_mem_bytes,
                                            )
                                        {
                                            probe_skipped_all_hole = true;
                                            let rem_in_slab = (HOST_SLAB_BYTES as u64)
                                                - (dram_pa % (HOST_SLAB_BYTES as u64));
                                            off = off.saturating_add(rem_in_slab.max(PAGE_SIZE));
                                            continue;
                                        }
                                        probe_slab = Some(slab_idx);
                                        return;
                                    }
                                    off = off.saturating_add(PAGE_SIZE);
                                }
                            },
                        );
                        if let Some(slab_idx) = probe_slab {
                            #[cfg(target_os = "linux")]
                            if !was_initialized {
                                cold_candidate_slabs.insert(slab_idx);
                            }
                            let mut slabs_view = match shared_slabs.as_deref_mut() {
                                Some(shared) => HostSlabsMut::Shared {
                                    backing_base,
                                    slabs: &mut shared.slabs,
                                    pending_unpins: &mut shared.pending_unpins,
                                },
                                None => HostSlabsMut::Local {
                                    slabs: &mut self.host_slabs,
                                    pending_unpins: &mut self.pending_unpins,
                                },
                            };
                            let _ = ensure_host_slab_in(
                                renderer,
                                phys,
                                backing_base,
                                backing_size,
                                &mut slabs_view,
                                &mut self.host_import_checked,
                                &mut self.host_import_supported,
                                slab_idx,
                            );
                            break 'probe;
                        }
                    }
                }
            }

            #[cfg(target_os = "linux")]
            let mut use_zero_copy = (self.host_import_supported
                || (!self.host_import_checked && probe_skipped_all_hole))
                && host_backing.is_some();
            #[cfg(not(target_os = "linux"))]
            let mut use_zero_copy = self.host_import_supported && host_backing.is_some();

            // Tables have no host slab addresses for pages that were overlaid when they were
            // built, so they are built again once such a buffer was evicted.
            self.scratch_holes.clear();
            if self.last_eviction_gen != buffer_cache.eviction_generation()
                || self.last_cache_id != buffer_cache.id()
            {
                self.last_eviction_gen = buffer_cache.eviction_generation();
                for (&l0, table) in &self.l2_tables {
                    if table.overlaid.is_empty() {
                        continue;
                    }
                    let mut has_holes = false;
                    for overlay in &table.overlaid {
                        has_holes |= collect_buffer_gaps(
                            buffer_cache,
                            overlay.start_pa,
                            overlay.end_pa,
                            &mut self.scratch_buffers,
                            &mut self.scratch_holes,
                        );
                    }
                    if has_holes {
                        forced_rebuild_l0s.insert(l0);
                        if !dirty_l0.contains(&l0) {
                            dirty_l0.push(l0);
                        }
                    }
                }
                dirty_l0.sort_unstable();
                merge_ranges(&mut self.scratch_holes);
                if !use_zero_copy {
                    // About to be backed once more, as far as they are still mapped.
                    let bytes = self.scratch_holes.iter().map(|&(start, end)| end - start);
                    self.auto_backed_bytes = self.auto_backed_bytes.saturating_sub(bytes.sum());
                }
            }

            // Note: `promote_for_write` and `prune_slabs` no longer force full
            // L2 table rebuilds into `dirty_l0`: Step 2 promotes unoverlaid
            // buffers incrementally via `refresh_overlay_deltas`, and Step 3
            // recomputes `used_slabs` and zeroes hidden `host_entries` in RAM
            // without PTE walks or full 128 KiB L2 uploads.

            if !bl_freed_windows.is_empty() {
                for &l0 in bl_freed_windows.keys() {
                    if !dirty_l0.contains(&l0) {
                        dirty_l0.push(l0);
                    }
                }
                dirty_l0.sort_unstable();
            }

            if use_zero_copy && tex_evict {
                if !large_bl_loaded {
                    self.cached_large_bl_ranges =
                        collect_large_bl.take().map_or_else(Vec::new, |f| f());
                    self.cached_large_bl_key = (tex_gen != 0).then_some((cache_id_for_bl, tex_gen));
                    large_bl_loaded = true;
                }
                if !self.cached_large_bl_ranges.is_empty() {
                    // Only revisit L0 tables whose PA bounding box actually overlaps
                    // a block-linear texture range (`O(log N + K)` via `l2_pa_index`).
                    if self.l2_pa_index_dirty {
                        self.rebuild_l2_pa_index();
                    }
                    self.scratch_candidate_l0s.clear();
                    collect_overlapping_l0s(
                        &self.l2_pa_index,
                        &self.cached_large_bl_ranges,
                        &mut self.scratch_candidate_l0s,
                    );
                    let mut pushed = false;
                    for &l0 in &self.scratch_candidate_l0s {
                        if self
                            .l2_tables
                            .get(&l0)
                            .is_some_and(|table| !table.used_slabs.is_empty())
                        {
                            forced_rebuild_l0s.insert(l0);
                            if !dirty_l0.contains(&l0) {
                                dirty_l0.push(l0);
                                pushed = true;
                            }
                        }
                    }
                    if pushed {
                        dirty_l0.sort_unstable();
                    }
                }
            }

            let mut l1_min_dirty = usize::MAX;
            let mut l1_max_dirty = 0usize;
            // Buffers of tables that are gone, to be deleted once the L1 directory is
            // rid of them.
            let mut emptied: Vec<BufferHandle> = Vec::new();
            let mut dirty_set: HashSet<usize> = HashSet::with_capacity(dirty_l0.len());
            // Set only when this sync genuinely leaves at least one clean buffer
            // unoverlaid (new clean buffer in a delta or rebuilt L0 table).
            let mut any_new_unoverlaid = false;

            // 1a. Gather mapped runs and ensure L2 table storage for every dirty
            //     L0 slot so cold-init and single-/multi-L0 remaps can pre-import
            //     all missing host DRAM slabs in parallel before building L2 tables.
            let mut active_dirty_l0: Vec<DirtyL0Plan> = Vec::with_capacity(dirty_l0.len());
            let mut emptied_l0s: Vec<usize> = Vec::new();
            let mut any_eligible_dirty_l0 = false;
            for l0 in dirty_l0 {
                let new_gen = memory_manager.l0_generation(l0);
                let forced_rebuild = forced_rebuild_l0s.contains(&l0);
                let freed_windows = bl_freed_windows.remove(&l0).unwrap_or_default();
                if use_zero_copy
                    && !forced_rebuild
                    && !freed_windows.is_empty()
                    && new_gen == self.l0_synced_gen[l0]
                {
                    // The mappings are still those of the table, so there is no need to walk
                    // the PTEs.
                    let diff = self
                        .l2_tables
                        .get(&l0)
                        .filter(|table| !table.has_hole_conflict())
                        .and_then(|table| {
                            diff_l0_runs(l0, &table.runs, &table.runs, &freed_windows)
                        });
                    if let Some(diff) = diff {
                        dirty_set.insert(l0);
                        any_eligible_dirty_l0 = true;
                        active_dirty_l0.push(DirtyL0Plan {
                            l0,
                            newly_created: false,
                            has_bda_eligible_run: true,
                            incremental: Some(diff),
                        });
                        continue;
                    }
                }
                let mut runs: Vec<(u64, u64, u64, u8)> = Vec::new();
                let mut min_pa = u64::MAX;
                let mut max_pa = 0u64;
                let mut pa_bloom = 0u64;
                let mut has_bda_eligible_run = false;
                memory_manager.for_each_mapped_run_in_l0(l0, |va, pa, size, kind| {
                    if size > 0 {
                        if pa != 0 {
                            let end_pa = pa.saturating_add(size);
                            min_pa = min_pa.min(pa);
                            max_pa = max_pa.max(end_pa);
                            pa_bloom |= pa_range_bloom(pa, end_pa);
                            has_bda_eligible_run |= is_bda_eligible_kind(kind);
                        }
                        runs.push((va, pa, size, kind));
                    }
                });
                self.l0_synced_gen[l0] = new_gen;

                // L0 slots with zero mapped runs need no table.
                if runs.is_empty() {
                    self.remove_non_bda_l0(l0);
                    if self.l2_tables.contains_key(&l0) {
                        dirty_set.insert(l0);
                        emptied_l0s.push(l0);
                    }
                    continue;
                }

                // Skip L0 slots that only hold non-BDA-eligible mappings (e.g.
                // block-linear / sparse virtual texture pages or null-PA sparse
                // reservations) and have zero overlapping `BufferCache` buffers:
                // every L2 entry in such a slot is guaranteed to be 0.
                if !has_bda_eligible_run {
                    let has_buf_overlap = min_pa < max_pa
                        && buffer_cache.has_physical_buffer_overlap(min_pa, max_pa - min_pa);
                    if !has_buf_overlap {
                        if min_pa < max_pa {
                            self.insert_non_bda_l0(l0, min_pa, max_pa, pa_bloom);
                        } else {
                            self.remove_non_bda_l0(l0);
                        }
                        if self.l2_tables.contains_key(&l0) {
                            dirty_set.insert(l0);
                            emptied_l0s.push(l0);
                        }
                        continue;
                    }
                    memory_manager.mark_l0_bda_eligible(l0);
                }
                self.remove_non_bda_l0(l0);

                // If this existing L0 table's mapped runs are unchanged and no
                // eviction/tex-evict/hole rebuild forced it, skip Step 1b/1c.
                if !forced_rebuild
                    && freed_windows.is_empty()
                    && self
                        .l2_tables
                        .get(&l0)
                        .is_some_and(|table| table.runs == runs)
                {
                    continue;
                }

                dirty_set.insert(l0);

                // Fallback auto-backing for GPUs without `VK_EXT_external_memory_host`.
                if has_bda_eligible_run
                    && !use_zero_copy
                    && self.auto_backed_bytes < AUTO_TOTAL_CAP_BYTES
                {
                    back_unbacked_runs(&mut self.auto_backed_bytes, buffer_cache, phys, &runs);
                }

                let mut newly_created = false;
                let table = self.l2_tables.entry(l0).or_insert_with(|| {
                    newly_created = true;
                    let handle = renderer.create_buffer(TABLE_BYTES, BufferAccess::DEFAULT);
                    let bda = renderer.get_buffer_device_address(handle);
                    L2Table {
                        handle,
                        bda,
                        runs: Vec::new(),
                        pa_bloom: 0,
                        pa_runs: Vec::new(),
                        min_pa: u64::MAX,
                        max_pa: 0,
                        host_entries: vec![0u64; L1_ENTRIES]
                            .into_boxed_slice()
                            .try_into()
                            .expect("L1_ENTRIES"),
                        zero_host_entry_count: 0,
                        entries: vec![0u64; L1_ENTRIES]
                            .into_boxed_slice()
                            .try_into()
                            .expect("L1_ENTRIES"),
                        used_slabs: Vec::new(),
                        excluded_bl_ranges: Vec::new(),
                        overlaid: Vec::new(),
                        has_unoverlaid: false,
                        unoverlaid_ranges: Vec::new(),
                        unoverlaid_overflow: false,
                        hides_slabs: false,
                        #[cfg(target_os = "linux")]
                        hole_watch_handles: Vec::new(),
                    }
                });
                // When an existing zero-copy L0 table has a localized VA remap
                // (not a forced rebuild), diff old vs new runs and update only
                // the changed L1 window instead of clearing all 16,384 entries
                // and tearing down unchanged Linux `hole_watch_handles`. Even
                // when `writes_raw && table.has_unoverlaid`, keep Step 1c
                // incremental and let Step 2 (`refresh_overlay_deltas`) promote
                // `table.unoverlaid_ranges` on the unchanged pages.
                let can_incremental = use_zero_copy
                    && !newly_created
                    && !forced_rebuild
                    && !table.has_hole_conflict();
                let incremental = if can_incremental {
                    diff_l0_runs(l0, &table.runs, &runs, &freed_windows)
                } else {
                    None
                };
                let prev_min_pa = table.min_pa;
                let prev_max_pa = table.max_pa;
                let prev_pa_bloom = table.pa_bloom;
                table.runs = runs;
                table.pa_bloom = rebuild_table_pa_index(&table.runs, &mut table.pa_runs);
                table.min_pa = min_pa;
                table.max_pa = max_pa;
                if newly_created
                    || prev_min_pa != min_pa
                    || prev_max_pa != max_pa
                    || prev_pa_bloom != table.pa_bloom
                {
                    self.l2_pa_index_dirty = true;
                }
                any_eligible_dirty_l0 |= has_bda_eligible_run;
                active_dirty_l0.push(DirtyL0Plan {
                    l0,
                    newly_created,
                    has_bda_eligible_run,
                    incremental,
                });
            }

            // 1b. Batch-discover missing zero-copy DRAM slabs whenever any
            //     eligible dirty L0 slot needs host slabs (including single-L0
            //     remaps importing >= `PARALLEL_SLAB_IMPORT_MIN` slabs) and import them in parallel.
            if use_zero_copy
                && any_eligible_dirty_l0
                && (!self.initialized || !active_dirty_l0.is_empty())
            {
                if let Some((backing_base, backing_size)) = host_backing {
                    if !large_bl_loaded {
                        self.cached_large_bl_ranges =
                            collect_large_bl.take().map_or_else(Vec::new, |f| f());
                        self.cached_large_bl_key =
                            (tex_gen != 0).then_some((cache_id_for_bl, tex_gen));
                        large_bl_loaded = true;
                    }
                    let large_bl_slice: &[(u64, u64)] = self.cached_large_bl_ranges.as_slice();
                    let mut slabs_view = match shared_slabs.as_deref_mut() {
                        Some(shared) => HostSlabsMut::Shared {
                            backing_base,
                            slabs: &mut shared.slabs,
                            pending_unpins: &mut shared.pending_unpins,
                        },
                        None => HostSlabsMut::Local {
                            slabs: &mut self.host_slabs,
                            pending_unpins: &mut self.pending_unpins,
                        },
                    };
                    let missing_slabs = collect_missing_host_slabs(
                        &active_dirty_l0,
                        &self.l2_tables,
                        buffer_cache,
                        phys,
                        backing_size,
                        &slabs_view,
                        large_bl_slice,
                        overlay_policy,
                        &mut self.scratch_buffers,
                        #[cfg(target_os = "linux")]
                        avail_mem_bytes,
                        #[cfg(target_os = "linux")]
                        if was_initialized {
                            None
                        } else {
                            Some(&mut cold_candidate_slabs)
                        },
                        #[cfg(target_os = "linux")]
                        if was_initialized {
                            None
                        } else {
                            Some(&mut cold_skipped_slabs)
                        },
                    );
                    if missing_slabs.len() >= PARALLEL_SLAB_IMPORT_MIN {
                        ensure_host_slabs_parallel_in(
                            renderer,
                            phys,
                            backing_base,
                            backing_size,
                            &mut slabs_view,
                            &mut self.host_import_checked,
                            &mut self.host_import_supported,
                            &missing_slabs,
                        );
                    }
                }
            }

            // Re-evaluate zero-copy after Step 1b in case an initial import
            // determined host-pointer import is unsupported; auto-back unbacked
            // runs before Step 1c so no mapped page is left with a null L2 entry.
            let prev_use_zero_copy = use_zero_copy;
            #[cfg(target_os = "linux")]
            {
                use_zero_copy = (self.host_import_supported
                    || (!self.host_import_checked && probe_skipped_all_hole))
                    && host_backing.is_some();
            }
            #[cfg(not(target_os = "linux"))]
            {
                use_zero_copy = self.host_import_supported && host_backing.is_some();
            }
            if prev_use_zero_copy && !use_zero_copy && self.auto_backed_bytes < AUTO_TOTAL_CAP_BYTES
            {
                for plan in &active_dirty_l0 {
                    if !plan.has_bda_eligible_run {
                        continue;
                    }
                    if let Some(table) = self.l2_tables.get(&plan.l0) {
                        back_unbacked_runs(
                            &mut self.auto_backed_bytes,
                            buffer_cache,
                            phys,
                            &table.runs,
                        );
                    }
                }
            }

            // 1c. Stamp overlays, fill L2 entries from pre-imported host slabs,
            //     and upload changed L2 tables (incrementally when `plan.incremental`
            //     is available and zero-copy stayed active).
            let zero_copy_fell_back = prev_use_zero_copy && !use_zero_copy;
            let mut incremental_l0s: HashSet<usize> = HashSet::new();
            for plan in active_dirty_l0 {
                let l0 = plan.l0;
                let newly_created = plan.newly_created;
                let has_bda_eligible_run = plan.has_bda_eligible_run;
                let table = self
                    .l2_tables
                    .get_mut(&l0)
                    .expect("active dirty L0 table inserted above");

                if let Some(diff) = plan
                    .incremental
                    .filter(|_| use_zero_copy && !zero_copy_fell_back)
                {
                    incremental_l0s.insert(l0);
                    let diff_windows = diff.windows;
                    let diff_window_count = diff.window_count;
                    let active_windows = &diff_windows[..diff_window_count];
                    let old_min_pa = diff.old_min_pa;
                    let old_max_pa = diff.old_max_pa;
                    let old_subruns = diff.old_subruns;
                    let new_subruns = diff.new_subruns;
                    let old_zeros =
                        count_zero_host_entries_for_runs(&table.host_entries, &old_subruns);
                    let mut old_had_host_entries = false;
                    for &(w_start, w_end) in active_windows {
                        old_had_host_entries |= table.host_entries[w_start..w_end]
                            .iter()
                            .any(|&addr| addr != 0);
                        table.host_entries[w_start..w_end].fill(0);
                        self.scratch_l2[w_start..w_end].fill(0);
                    }
                    #[cfg(target_os = "linux")]
                    if !table.hole_watch_handles.is_empty() && !old_subruns.is_empty() {
                        let table_runs: &[(u64, u64, u64, u8)] = &table.runs;
                        let table_pa_runs: &[(u64, u64, usize)] = &table.pa_runs;
                        let table_pa_bloom = table.pa_bloom;
                        table.hole_watch_handles.retain(|h| {
                            let h_start = h.address();
                            let h_end = h.end_address();
                            let hits_old = old_subruns.iter().any(|&(_, opa, olen, _)| {
                                opa != 0
                                    && olen != 0
                                    && h_start < opa.saturating_add(olen)
                                    && h_end > opa
                            });
                            !hits_old
                                || run_outside_windows_overlaps_pa(
                                    table_runs,
                                    table_pa_runs,
                                    table_pa_bloom,
                                    l0,
                                    active_windows,
                                    h_start,
                                    h_end,
                                )
                        });
                    }

                    let sub_might_overlap = diff.new_min_pa < diff.new_max_pa
                        && buffer_cache.has_physical_buffer_overlap(
                            diff.new_min_pa,
                            diff.new_max_pa - diff.new_min_pa,
                        );
                    let mut sub_has_unoverlaid = false;
                    let mut sub_unoverlaid_ranges: Vec<(u64, u64)> = Vec::new();
                    let mut sub_unoverlaid_overflow = false;
                    if sub_might_overlap {
                        for &(w_start, w_end) in active_windows {
                            self.scratch_buf_mask[w_start..w_end].fill(0);
                        }
                        stamp_buffer_overlays(
                            renderer,
                            buffer_cache,
                            &new_subruns,
                            &mut self.scratch_l2,
                            Some(&mut self.scratch_buf_mask),
                            &mut self.scratch_buffers,
                            &mut self.scratch_stamped,
                            &self.overlay_queue,
                            true,
                            overlay_policy,
                            &mut sub_has_unoverlaid,
                            &mut sub_unoverlaid_ranges,
                            &mut sub_unoverlaid_overflow,
                        );
                    }

                    #[cfg(target_os = "linux")]
                    let mut skipped_hole_ranges: Vec<(u64, u64)> = Vec::new();
                    #[cfg(target_os = "linux")]
                    let mut skipped_pa_ranges: Vec<(u64, u64)> = Vec::new();
                    let mut failed_slab_gaps: Vec<(u64, u64)> = Vec::new();
                    if let Some((backing_base, backing_size)) =
                        host_backing.filter(|_| has_bda_eligible_run && !new_subruns.is_empty())
                    {
                        if !large_bl_loaded {
                            self.cached_large_bl_ranges =
                                collect_large_bl.take().map_or_else(Vec::new, |f| f());
                            self.cached_large_bl_key =
                                (tex_gen != 0).then_some((cache_id_for_bl, tex_gen));
                            large_bl_loaded = true;
                        }
                        let large_bl_slice: &[(u64, u64)] = self.cached_large_bl_ranges.as_slice();
                        let mut cached_slab: (usize, u8, CachedSlabState) =
                            (usize::MAX, u8::MAX, CachedSlabState::Failed);
                        let mut slab_seen_last = usize::MAX;
                        for &(va_start, cpu_va_start, len, kind_raw) in &new_subruns {
                            if !is_bda_eligible_kind(kind_raw)
                                || cpu_va_start == 0
                                || !phys.is_mapped(cpu_va_start)
                            {
                                continue;
                            }
                            let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
                            let pages = (len >> 12) as usize;
                            let run_end_cva = cpu_va_start.saturating_add(len);
                            let mut bl_idx = if large_bl_slice.is_empty() {
                                0
                            } else {
                                large_bl_slice.partition_point(|&(_, e)| e <= cpu_va_start)
                            };
                            let mut p = 0usize;
                            while p < pages {
                                let idx = start_l1 + p;
                                if sub_might_overlap && self.scratch_buf_mask[idx] != 0 {
                                    p += 1;
                                    continue;
                                }
                                let cva = cpu_va_start.wrapping_add((p as u64) * PAGE_SIZE);
                                while bl_idx < large_bl_slice.len()
                                    && large_bl_slice[bl_idx].1 <= cva
                                {
                                    bl_idx += 1;
                                }
                                if bl_idx < large_bl_slice.len() && cva >= large_bl_slice[bl_idx].0
                                {
                                    let skip_end = large_bl_slice[bl_idx].1.min(run_end_cva);
                                    table.excluded_bl_ranges.push((cva, skip_end));
                                    let next_p =
                                        ((skip_end.saturating_sub(cpu_va_start) + PAGE_SIZE - 1)
                                            >> 12) as usize;
                                    p = next_p.max(p + 1);
                                    continue;
                                }
                                let mut limit_cva = run_end_cva;
                                if bl_idx < large_bl_slice.len() {
                                    limit_cva = limit_cva.min(large_bl_slice[bl_idx].0);
                                }
                                let avail_bytes = limit_cva.saturating_sub(cva).max(PAGE_SIZE);
                                let (dram_pa, contig_bytes) = if let Some((pa, contig)) =
                                    phys.translate_contiguous_backing_run(cva, avail_bytes)
                                {
                                    (pa, contig)
                                } else if let Some(pa) = phys.translate_to_backing_pa(cva) {
                                    (pa, PAGE_SIZE)
                                } else {
                                    p += 1;
                                    continue;
                                };
                                let slab_idx = (dram_pa as usize) / HOST_SLAB_BYTES;
                                let in_slab = (dram_pa as usize) % HOST_SLAB_BYTES;
                                let rem_in_slab = (HOST_SLAB_BYTES - in_slab) as u64;
                                let step_bytes = contig_bytes.min(rem_in_slab).min(avail_bytes);
                                let step_pages =
                                    ((step_bytes >> 12) as usize).max(1).min(pages - p);
                                let slab_state =
                                    if slab_idx == cached_slab.0 && kind_raw == cached_slab.1 {
                                        cached_slab.2
                                    } else {
                                        let mut slabs_view = match shared_slabs.as_deref_mut() {
                                            Some(shared) => HostSlabsMut::Shared {
                                                backing_base,
                                                slabs: &mut shared.slabs,
                                                pending_unpins: &mut shared.pending_unpins,
                                            },
                                            None => HostSlabsMut::Local {
                                                slabs: &mut self.host_slabs,
                                                pending_unpins: &mut self.pending_unpins,
                                            },
                                        };
                                        let state =
                                            if let Some(bda) = slabs_view.slab_address(slab_idx) {
                                                CachedSlabState::Imported(bda)
                                            } else {
                                                #[cfg(target_os = "linux")]
                                                {
                                                    let skip_hole = !writes_raw
                                                        && should_skip_linux_all_hole_slab(
                                                            phys,
                                                            backing_size,
                                                            slab_idx,
                                                            kind_raw,
                                                            avail_mem_bytes,
                                                        );
                                                    if skip_hole {
                                                        CachedSlabState::SkippedAllHole
                                                    } else {
                                                        match ensure_host_slab_in(
                                                            renderer,
                                                            phys,
                                                            backing_base,
                                                            backing_size,
                                                            &mut slabs_view,
                                                            &mut self.host_import_checked,
                                                            &mut self.host_import_supported,
                                                            slab_idx,
                                                        ) {
                                                            Some(bda) if bda != 0 => {
                                                                CachedSlabState::Imported(bda)
                                                            }
                                                            _ => CachedSlabState::Failed,
                                                        }
                                                    }
                                                }
                                                #[cfg(not(target_os = "linux"))]
                                                {
                                                    match ensure_host_slab_in(
                                                        renderer,
                                                        phys,
                                                        backing_base,
                                                        backing_size,
                                                        &mut slabs_view,
                                                        &mut self.host_import_checked,
                                                        &mut self.host_import_supported,
                                                        slab_idx,
                                                    ) {
                                                        Some(bda) if bda != 0 => {
                                                            CachedSlabState::Imported(bda)
                                                        }
                                                        _ => CachedSlabState::Failed,
                                                    }
                                                }
                                            };
                                        cached_slab = (slab_idx, kind_raw, state);
                                        state
                                    };
                                match slab_state {
                                    CachedSlabState::Imported(slab_bda) => {
                                        let mut addr = slab_bda.wrapping_add(in_slab as u64);
                                        if sub_might_overlap {
                                            let mut any_filled = false;
                                            for k in 0..step_pages {
                                                let cur_idx = idx + k;
                                                if self.scratch_buf_mask[cur_idx] == 0 {
                                                    table.host_entries[cur_idx] = addr;
                                                    self.scratch_l2[cur_idx] = addr;
                                                    any_filled = true;
                                                }
                                                addr = addr.wrapping_add(PAGE_SIZE);
                                            }
                                            if any_filled && slab_idx != slab_seen_last {
                                                if !table.used_slabs.contains(&slab_idx) {
                                                    table.used_slabs.push(slab_idx);
                                                }
                                                slab_seen_last = slab_idx;
                                            }
                                        } else {
                                            if slab_idx != slab_seen_last {
                                                if !table.used_slabs.contains(&slab_idx) {
                                                    table.used_slabs.push(slab_idx);
                                                }
                                                slab_seen_last = slab_idx;
                                            }
                                            for (h, s) in table.host_entries[idx..idx + step_pages]
                                                .iter_mut()
                                                .zip(&mut self.scratch_l2[idx..idx + step_pages])
                                            {
                                                *h = addr;
                                                *s = addr;
                                                addr = addr.wrapping_add(PAGE_SIZE);
                                            }
                                        }
                                    }
                                    #[cfg(target_os = "linux")]
                                    CachedSlabState::SkippedAllHole => {
                                        let mut any_skipped = false;
                                        if sub_might_overlap {
                                            for k in 0..step_pages {
                                                if self.scratch_buf_mask[idx + k] != 0 {
                                                    continue;
                                                }
                                                any_skipped = true;
                                                let page_cva =
                                                    cva.wrapping_add((k as u64) * PAGE_SIZE);
                                                let page_end = page_cva.saturating_add(PAGE_SIZE);
                                                match skipped_hole_ranges.last_mut() {
                                                    Some(last) if last.1 == page_cva => {
                                                        last.1 = page_end;
                                                    }
                                                    _ => skipped_hole_ranges
                                                        .push((page_cva, page_end)),
                                                }
                                            }
                                        } else {
                                            any_skipped = true;
                                            let span_end =
                                                cva.saturating_add((step_pages as u64) * PAGE_SIZE);
                                            match skipped_hole_ranges.last_mut() {
                                                Some(last) if last.1 == cva => last.1 = span_end,
                                                _ => skipped_hole_ranges.push((cva, span_end)),
                                            }
                                        }
                                        if any_skipped {
                                            if let Some(slab_off) =
                                                slab_idx.checked_mul(HOST_SLAB_BYTES)
                                            {
                                                if slab_off < backing_size {
                                                    let slab_len = (backing_size - slab_off)
                                                        .min(HOST_SLAB_BYTES);
                                                    let pa_s = slab_off as u64;
                                                    let pa_e = pa_s.saturating_add(slab_len as u64);
                                                    if skipped_pa_ranges.last()
                                                        != Some(&(pa_s, pa_e))
                                                    {
                                                        skipped_pa_ranges.push((pa_s, pa_e));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    CachedSlabState::Failed => {
                                        if sub_might_overlap {
                                            for k in 0..step_pages {
                                                if self.scratch_buf_mask[idx + k] != 0 {
                                                    continue;
                                                }
                                                let page_cva =
                                                    cva.wrapping_add((k as u64) * PAGE_SIZE);
                                                let page_end = page_cva.saturating_add(PAGE_SIZE);
                                                match failed_slab_gaps.last_mut() {
                                                    Some(last) if last.1 == page_cva => {
                                                        last.1 = page_end;
                                                    }
                                                    _ => {
                                                        failed_slab_gaps.push((page_cva, page_end));
                                                    }
                                                }
                                            }
                                        } else {
                                            let span_end =
                                                cva.saturating_add((step_pages as u64) * PAGE_SIZE);
                                            match failed_slab_gaps.last_mut() {
                                                Some(last) if last.1 == cva => last.1 = span_end,
                                                _ => failed_slab_gaps.push((cva, span_end)),
                                            }
                                        }
                                    }
                                }
                                p += step_pages;
                            }
                        }
                    }
                    #[cfg(target_os = "linux")]
                    if !skipped_hole_ranges.is_empty() {
                        any_new_skipped_holes = true;
                        let mut new_hole_handles = Vec::new();
                        arm_hole_write_watches(
                            phys,
                            l0,
                            &mut skipped_hole_ranges,
                            &mut skipped_pa_ranges,
                            &self.hole_slab_dirty_gen,
                            &self.dirty_hole_l0s,
                            &mut new_hole_handles,
                        );
                        table.hole_watch_handles.extend(new_hole_handles);
                    }
                    let had_failed_slab_gaps = !failed_slab_gaps.is_empty();
                    if had_failed_slab_gaps {
                        merge_ranges(&mut failed_slab_gaps);
                        for &(gap_start, gap_end) in &failed_slab_gaps {
                            let mut cur = gap_start;
                            buffer_cache.find_physical_buffer_overlaps_into(
                                gap_start,
                                gap_end - gap_start,
                                &mut self.scratch_buffers,
                            );
                            for ov in self.scratch_buffers.drain(..) {
                                let ov_start = ov.address().max(gap_start);
                                let ov_end = ov.end_address().min(gap_end);
                                if cur < ov_start {
                                    back_gap_budgeted(
                                        &mut self.auto_backed_bytes,
                                        buffer_cache,
                                        cur,
                                        ov_start,
                                    );
                                }
                                cur = cur.max(ov_end);
                            }
                            if cur < gap_end {
                                back_gap_budgeted(
                                    &mut self.auto_backed_bytes,
                                    buffer_cache,
                                    cur,
                                    gap_end,
                                );
                            }
                        }
                    }
                    if (sub_might_overlap && sub_has_unoverlaid) || had_failed_slab_gaps {
                        sub_has_unoverlaid = false;
                        sub_unoverlaid_ranges.clear();
                        sub_unoverlaid_overflow = false;
                        stamp_buffer_overlays(
                            renderer,
                            buffer_cache,
                            &new_subruns,
                            &mut self.scratch_l2,
                            None,
                            &mut self.scratch_buffers,
                            &mut self.scratch_stamped,
                            &self.overlay_queue,
                            false,
                            overlay_policy,
                            &mut sub_has_unoverlaid,
                            &mut sub_unoverlaid_ranges,
                            &mut sub_unoverlaid_overflow,
                        );
                    }
                    let old_overlaps_overlay = old_min_pa < old_max_pa
                        && overlaid_overlaps_range(&table.overlaid, old_min_pa, old_max_pa);
                    if old_overlaps_overlay {
                        let table_runs: &[(u64, u64, u64, u8)] = &table.runs;
                        let table_pa_runs: &[(u64, u64, usize)] = &table.pa_runs;
                        let table_pa_bloom = table.pa_bloom;
                        let is_dropped = |ov: &Overlay| {
                            let hits_old = old_subruns.iter().any(|&(_, opa, olen, _)| {
                                opa != 0
                                    && olen != 0
                                    && ov.start_pa < opa.saturating_add(olen)
                                    && ov.end_pa > opa
                            });
                            hits_old
                                && !run_outside_windows_overlaps_pa(
                                    table_runs,
                                    table_pa_runs,
                                    table_pa_bloom,
                                    l0,
                                    active_windows,
                                    ov.start_pa,
                                    ov.end_pa,
                                )
                        };
                        // Avoid duplicating overlays that remain retained on
                        // unchanged pages outside `[l1_start, l1_end)`.
                        self.scratch_stamped.retain(|buf| {
                            let key = Arc::as_ptr(buf) as usize;
                            !table
                                .overlaid
                                .iter()
                                .any(|ov| ov.key == key && !is_dropped(ov))
                        });
                        self.overlay_refs.update(
                            &mut table.overlaid,
                            &mut self.scratch_stamped,
                            is_dropped,
                        );
                    } else if !self.scratch_stamped.is_empty() {
                        // Avoid duplicating overlays already retained on unchanged
                        // pages of this L2 table.
                        self.scratch_stamped.retain(|buf| {
                            let key = Arc::as_ptr(buf) as usize;
                            !table.overlaid.iter().any(|ov| ov.key == key)
                        });
                        if !self.scratch_stamped.is_empty() {
                            self.overlay_refs.update(
                                &mut table.overlaid,
                                &mut self.scratch_stamped,
                                |_| false,
                            );
                        }
                    }
                    if sub_unoverlaid_overflow {
                        table.unoverlaid_overflow = true;
                        table.unoverlaid_ranges.clear();
                        table.has_unoverlaid = true;
                    } else if sub_has_unoverlaid {
                        table.has_unoverlaid = true;
                        for &(s, e) in &sub_unoverlaid_ranges {
                            record_unoverlaid_range(
                                &mut table.unoverlaid_ranges,
                                &mut table.unoverlaid_overflow,
                                s,
                                e,
                            );
                        }
                    }
                    let new_zeros =
                        count_zero_host_entries_for_runs(&table.host_entries, &new_subruns);
                    if !table.excluded_bl_ranges.is_empty() {
                        merge_ranges(&mut table.excluded_bl_ranges);
                        buffer_cache
                            .excluded_bl_ranges_mut()
                            .add(&table.excluded_bl_ranges);
                    }
                    table.zero_host_entry_count = table
                        .zero_host_entry_count
                        .saturating_sub(old_zeros)
                        .saturating_add(new_zeros);
                    let mut sub_hides_slabs = false;
                    for &(w_start, w_end) in active_windows {
                        sub_hides_slabs |= table.host_entries[w_start..w_end]
                            .iter()
                            .zip(&self.scratch_l2[w_start..w_end])
                            .any(|(&host, &entry)| host != 0 && host != entry);
                    }
                    table.hides_slabs |= old_had_host_entries || sub_hides_slabs;
                    for &(w_start, w_end) in active_windows {
                        upload_l2_diff_range(renderer, table, &self.scratch_l2, w_start, w_end);
                    }
                    let has_unoverlaid = table.has_unoverlaid;
                    self.set_l0_unoverlaid(l0, has_unoverlaid);
                    if sub_has_unoverlaid {
                        any_new_unoverlaid = true;
                    }
                    continue;
                }

                #[cfg(test)]
                {
                    self.last_sync_rebuilt_l0s += 1;
                }

                // Stamp `BufferCache` overlays first into `scratch_l2` and mark covered
                // pages so we skip importing redundant host slabs for buffer pages. With
                // zero-copy, that is just the buffers which need it in any case, however
                // many slabs there are already.
                self.scratch_l2.fill(0);
                let might_overlap = table.min_pa < table.max_pa
                    && buffer_cache
                        .has_physical_buffer_overlap(table.min_pa, table.max_pa - table.min_pa);
                table.has_unoverlaid = false;
                table.unoverlaid_ranges.clear();
                table.unoverlaid_overflow = false;
                if might_overlap {
                    self.scratch_buf_mask.fill(0);
                    stamp_buffer_overlays(
                        renderer,
                        buffer_cache,
                        &table.runs,
                        &mut self.scratch_l2,
                        Some(&mut self.scratch_buf_mask),
                        &mut self.scratch_buffers,
                        &mut self.scratch_stamped,
                        &self.overlay_queue,
                        use_zero_copy,
                        overlay_policy,
                        &mut table.has_unoverlaid,
                        &mut table.unoverlaid_ranges,
                        &mut table.unoverlaid_overflow,
                    );
                }

                // Populate `table.host_entries` for non-texture, non-overlaid pages.
                table.host_entries.fill(0);
                table.used_slabs.clear();
                table.excluded_bl_ranges.clear();
                #[cfg(target_os = "linux")]
                table.hole_watch_handles.clear();
                #[cfg(target_os = "linux")]
                let mut skipped_hole_ranges: Vec<(u64, u64)> = Vec::new();
                #[cfg(target_os = "linux")]
                let mut skipped_pa_ranges: Vec<(u64, u64)> = Vec::new();
                let mut failed_slab_gaps: Vec<(u64, u64)> = Vec::new();
                if let Some((backing_base, backing_size)) =
                    host_backing.filter(|_| use_zero_copy && has_bda_eligible_run)
                {
                    if !large_bl_loaded {
                        self.cached_large_bl_ranges =
                            collect_large_bl.take().map_or_else(Vec::new, |f| f());
                        self.cached_large_bl_key =
                            (tex_gen != 0).then_some((cache_id_for_bl, tex_gen));
                        large_bl_loaded = true;
                    }
                    let large_bl_slice: &[(u64, u64)] = self.cached_large_bl_ranges.as_slice();
                    let mut cached_slab: (usize, u8, CachedSlabState) =
                        (usize::MAX, u8::MAX, CachedSlabState::Failed);
                    let mut slab_seen_last = usize::MAX;
                    for &(va_start, cpu_va_start, len, kind_raw) in &table.runs {
                        if !is_bda_eligible_kind(kind_raw)
                            || cpu_va_start == 0
                            || !phys.is_mapped(cpu_va_start)
                        {
                            continue;
                        }
                        let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
                        let pages = (len >> 12) as usize;
                        let run_end_cva = cpu_va_start.saturating_add(len);
                        let mut bl_idx = if large_bl_slice.is_empty() {
                            0
                        } else {
                            large_bl_slice.partition_point(|&(_, e)| e <= cpu_va_start)
                        };
                        let mut p = 0usize;
                        while p < pages {
                            let idx = start_l1 + p;
                            if might_overlap && self.scratch_buf_mask[idx] != 0 {
                                p += 1;
                                continue;
                            }
                            let cva = cpu_va_start.wrapping_add((p as u64) * PAGE_SIZE);
                            while bl_idx < large_bl_slice.len() && large_bl_slice[bl_idx].1 <= cva {
                                bl_idx += 1;
                            }
                            if bl_idx < large_bl_slice.len() && cva >= large_bl_slice[bl_idx].0 {
                                let skip_end = large_bl_slice[bl_idx].1.min(run_end_cva);
                                table.excluded_bl_ranges.push((cva, skip_end));
                                let next_p = ((skip_end.saturating_sub(cpu_va_start) + PAGE_SIZE
                                    - 1)
                                    >> 12) as usize;
                                p = next_p.max(p + 1);
                                continue;
                            }
                            let mut limit_cva = run_end_cva;
                            if bl_idx < large_bl_slice.len() {
                                limit_cva = limit_cva.min(large_bl_slice[bl_idx].0);
                            }
                            let avail_bytes = limit_cva.saturating_sub(cva).max(PAGE_SIZE);
                            let (dram_pa, contig_bytes) = if let Some((pa, contig)) =
                                phys.translate_contiguous_backing_run(cva, avail_bytes)
                            {
                                (pa, contig)
                            } else if let Some(pa) = phys.translate_to_backing_pa(cva) {
                                (pa, PAGE_SIZE)
                            } else {
                                p += 1;
                                continue;
                            };
                            let slab_idx = (dram_pa as usize) / HOST_SLAB_BYTES;
                            let in_slab = (dram_pa as usize) % HOST_SLAB_BYTES;
                            let rem_in_slab = (HOST_SLAB_BYTES - in_slab) as u64;
                            let step_bytes = contig_bytes.min(rem_in_slab).min(avail_bytes);
                            let step_pages = ((step_bytes >> 12) as usize).max(1).min(pages - p);
                            let slab_state = if slab_idx == cached_slab.0
                                && kind_raw == cached_slab.1
                            {
                                cached_slab.2
                            } else {
                                let mut slabs_view = match shared_slabs.as_deref_mut() {
                                    Some(shared) => HostSlabsMut::Shared {
                                        backing_base,
                                        slabs: &mut shared.slabs,
                                        pending_unpins: &mut shared.pending_unpins,
                                    },
                                    None => HostSlabsMut::Local {
                                        slabs: &mut self.host_slabs,
                                        pending_unpins: &mut self.pending_unpins,
                                    },
                                };
                                let state = if let Some(bda) = slabs_view.slab_address(slab_idx) {
                                    CachedSlabState::Imported(bda)
                                } else {
                                    #[cfg(target_os = "linux")]
                                    {
                                        let skip_hole = !writes_raw
                                            && should_skip_linux_all_hole_slab(
                                                phys,
                                                backing_size,
                                                slab_idx,
                                                kind_raw,
                                                avail_mem_bytes,
                                            );
                                        if !was_initialized {
                                            cold_candidate_slabs.insert(slab_idx);
                                        }
                                        if skip_hole {
                                            if !was_initialized {
                                                cold_skipped_slabs.insert(slab_idx);
                                            }
                                            CachedSlabState::SkippedAllHole
                                        } else {
                                            match ensure_host_slab_in(
                                                renderer,
                                                phys,
                                                backing_base,
                                                backing_size,
                                                &mut slabs_view,
                                                &mut self.host_import_checked,
                                                &mut self.host_import_supported,
                                                slab_idx,
                                            ) {
                                                Some(bda) if bda != 0 => {
                                                    CachedSlabState::Imported(bda)
                                                }
                                                _ => CachedSlabState::Failed,
                                            }
                                        }
                                    }
                                    #[cfg(not(target_os = "linux"))]
                                    {
                                        match ensure_host_slab_in(
                                            renderer,
                                            phys,
                                            backing_base,
                                            backing_size,
                                            &mut slabs_view,
                                            &mut self.host_import_checked,
                                            &mut self.host_import_supported,
                                            slab_idx,
                                        ) {
                                            Some(bda) if bda != 0 => CachedSlabState::Imported(bda),
                                            _ => CachedSlabState::Failed,
                                        }
                                    }
                                };
                                cached_slab = (slab_idx, kind_raw, state);
                                state
                            };
                            match slab_state {
                                CachedSlabState::Imported(slab_bda) => {
                                    let mut addr = slab_bda.wrapping_add(in_slab as u64);
                                    if might_overlap {
                                        let mut any_filled = false;
                                        for k in 0..step_pages {
                                            let cur_idx = idx + k;
                                            if self.scratch_buf_mask[cur_idx] == 0 {
                                                table.host_entries[cur_idx] = addr;
                                                self.scratch_l2[cur_idx] = addr;
                                                any_filled = true;
                                            }
                                            addr = addr.wrapping_add(PAGE_SIZE);
                                        }
                                        if any_filled && slab_idx != slab_seen_last {
                                            if !table.used_slabs.contains(&slab_idx) {
                                                table.used_slabs.push(slab_idx);
                                            }
                                            slab_seen_last = slab_idx;
                                        }
                                    } else {
                                        if slab_idx != slab_seen_last {
                                            if !table.used_slabs.contains(&slab_idx) {
                                                table.used_slabs.push(slab_idx);
                                            }
                                            slab_seen_last = slab_idx;
                                        }
                                        for (h, s) in table.host_entries[idx..idx + step_pages]
                                            .iter_mut()
                                            .zip(&mut self.scratch_l2[idx..idx + step_pages])
                                        {
                                            *h = addr;
                                            *s = addr;
                                            addr = addr.wrapping_add(PAGE_SIZE);
                                        }
                                    }
                                }
                                #[cfg(target_os = "linux")]
                                CachedSlabState::SkippedAllHole => {
                                    let mut any_skipped = false;
                                    if might_overlap {
                                        for k in 0..step_pages {
                                            if self.scratch_buf_mask[idx + k] != 0 {
                                                continue;
                                            }
                                            any_skipped = true;
                                            let page_cva = cva.wrapping_add((k as u64) * PAGE_SIZE);
                                            let page_end = page_cva.saturating_add(PAGE_SIZE);
                                            match skipped_hole_ranges.last_mut() {
                                                Some(last) if last.1 == page_cva => {
                                                    last.1 = page_end;
                                                }
                                                _ => skipped_hole_ranges.push((page_cva, page_end)),
                                            }
                                        }
                                    } else {
                                        any_skipped = true;
                                        let span_end =
                                            cva.saturating_add((step_pages as u64) * PAGE_SIZE);
                                        match skipped_hole_ranges.last_mut() {
                                            Some(last) if last.1 == cva => last.1 = span_end,
                                            _ => skipped_hole_ranges.push((cva, span_end)),
                                        }
                                    }
                                    if any_skipped {
                                        if let Some(slab_off) =
                                            slab_idx.checked_mul(HOST_SLAB_BYTES)
                                        {
                                            if slab_off < backing_size {
                                                let slab_len =
                                                    (backing_size - slab_off).min(HOST_SLAB_BYTES);
                                                let pa_s = slab_off as u64;
                                                let pa_e = pa_s.saturating_add(slab_len as u64);
                                                if skipped_pa_ranges.last() != Some(&(pa_s, pa_e)) {
                                                    skipped_pa_ranges.push((pa_s, pa_e));
                                                }
                                            }
                                        }
                                    }
                                }
                                CachedSlabState::Failed => {
                                    if might_overlap {
                                        for k in 0..step_pages {
                                            if self.scratch_buf_mask[idx + k] != 0 {
                                                continue;
                                            }
                                            let page_cva = cva.wrapping_add((k as u64) * PAGE_SIZE);
                                            let page_end = page_cva.saturating_add(PAGE_SIZE);
                                            match failed_slab_gaps.last_mut() {
                                                Some(last) if last.1 == page_cva => {
                                                    last.1 = page_end;
                                                }
                                                _ => failed_slab_gaps.push((page_cva, page_end)),
                                            }
                                        }
                                    } else {
                                        let span_end =
                                            cva.saturating_add((step_pages as u64) * PAGE_SIZE);
                                        match failed_slab_gaps.last_mut() {
                                            Some(last) if last.1 == cva => last.1 = span_end,
                                            _ => failed_slab_gaps.push((cva, span_end)),
                                        }
                                    }
                                }
                            }
                            p += step_pages;
                        }
                    }
                }
                #[cfg(target_os = "linux")]
                if !skipped_hole_ranges.is_empty() {
                    any_new_skipped_holes = true;
                    arm_hole_write_watches(
                        phys,
                        l0,
                        &mut skipped_hole_ranges,
                        &mut skipped_pa_ranges,
                        &self.hole_slab_dirty_gen,
                        &self.dirty_hole_l0s,
                        &mut table.hole_watch_handles,
                    );
                }
                // If any individual host slab failed to import transiently while
                // zero-copy remains active, back only its unbacked PA gaps via
                // regular buffers so no mapped page is ever stamped with `0x0`.
                let had_failed_slab_gaps = !failed_slab_gaps.is_empty();
                if had_failed_slab_gaps {
                    merge_ranges(&mut failed_slab_gaps);
                    for &(gap_start, gap_end) in &failed_slab_gaps {
                        let mut cur = gap_start;
                        buffer_cache.find_physical_buffer_overlaps_into(
                            gap_start,
                            gap_end - gap_start,
                            &mut self.scratch_buffers,
                        );
                        for ov in self.scratch_buffers.drain(..) {
                            let ov_start = ov.address().max(gap_start);
                            let ov_end = ov.end_address().min(gap_end);
                            if cur < ov_start {
                                back_gap_budgeted(
                                    &mut self.auto_backed_bytes,
                                    buffer_cache,
                                    cur,
                                    ov_start,
                                );
                            }
                            cur = cur.max(ov_end);
                        }
                        if cur < gap_end {
                            back_gap_budgeted(
                                &mut self.auto_backed_bytes,
                                buffer_cache,
                                cur,
                                gap_end,
                            );
                        }
                    }
                }
                // Now that it is known which pages have a host slab, overlay the buffers
                // that shaders cannot reach otherwise. When Pass 1 skipped zero clean
                // buffers (`!table.has_unoverlaid`) and no slab import failed, every
                // overlapping buffer is already stamped and recorded in `scratch_stamped`.
                if use_zero_copy
                    && ((might_overlap && table.has_unoverlaid) || had_failed_slab_gaps)
                {
                    table.has_unoverlaid = false;
                    table.unoverlaid_ranges.clear();
                    table.unoverlaid_overflow = false;
                    stamp_buffer_overlays(
                        renderer,
                        buffer_cache,
                        &table.runs,
                        &mut self.scratch_l2,
                        None,
                        &mut self.scratch_buffers,
                        &mut self.scratch_stamped,
                        &self.overlay_queue,
                        false,
                        overlay_policy,
                        &mut table.has_unoverlaid,
                        &mut table.unoverlaid_ranges,
                        &mut table.unoverlaid_overflow,
                    );
                }
                self.overlay_refs
                    .update(&mut table.overlaid, &mut self.scratch_stamped, |_| true);
                if !table.excluded_bl_ranges.is_empty() {
                    merge_ranges(&mut table.excluded_bl_ranges);
                    buffer_cache
                        .excluded_bl_ranges_mut()
                        .add(&table.excluded_bl_ranges);
                }
                table.zero_host_entry_count =
                    count_zero_host_entries_for_runs(&table.host_entries, &table.runs);
                table.hides_slabs = hides_host_entries(&table.host_entries, &self.scratch_l2);

                upload_l2_diff(renderer, table, &self.scratch_l2, newly_created);
                let table_bda = table.bda;
                let has_unoverlaid = table.has_unoverlaid;
                if newly_created && self.l1_entries[l0] != table_bda {
                    self.l1_entries[l0] = table_bda;
                    l1_min_dirty = l1_min_dirty.min(l0);
                    l1_max_dirty = l1_max_dirty.max(l0);
                }
                self.set_l0_unoverlaid(l0, has_unoverlaid);
                if has_unoverlaid {
                    any_new_unoverlaid = true;
                }
            }
            for l0 in emptied_l0s {
                if let Some(mut table) = self.l2_tables.remove(&l0) {
                    self.overlay_refs.update(
                        &mut table.overlaid,
                        &mut self.scratch_stamped,
                        |_| true,
                    );
                    self.l1_entries[l0] = 0;
                    l1_min_dirty = l1_min_dirty.min(l0);
                    l1_max_dirty = l1_max_dirty.max(l0);
                    emptied.push(table.handle);
                    self.l2_pa_index_dirty = true;
                    self.set_l0_unoverlaid(l0, false);
                }
            }
            if self.l2_pa_index_dirty {
                self.rebuild_l2_pa_index();
            }

            // Evicted buffers are back to where neither a host slab nor the fallback above
            // stands in for them. The refresh below adds them to the tables.
            let mut holes_backed = false;
            if !self.scratch_holes.is_empty() {
                for l0 in &dirty_set {
                    if let Some(table) = self.l2_tables.get(l0) {
                        holes_backed |= back_holes(buffer_cache, phys, table, &self.scratch_holes);
                    }
                }
            }

            // 2. If `BufferCache` changed or buffers diverged from guest memory, refresh
            //    overlays ONLY on existing L0 tables not already rebuilt above: just the
            //    pages of the physical ranges whose buffers did (located in `O(log N + K)`
            //    via `l2_pa_index`), or every overlaid table once those are unknown (first
            //    use, in-place backing replacement, too many changes at once). Ahead of a
            //    raw write, also every table listed in `unoverlaid_l0s`.
            //    Zero PTE / DRAM-PA walks!
            let mut buf_l0_touched = 0usize;
            let mut needs_hidden_rescan = !dirty_set.is_empty();
            // Backing gaps above may have merged or added buffers other tables refer to.
            let buf_changed = buf_changed
                || buffer_cache.generation() != buf_gen
                || self.last_delta_cursor != buffer_cache.physical_delta_cursor();
            let promote_for_write =
                promote_for_write || (writes_raw && !self.unoverlaid_l0s.is_empty());
            if buf_changed || !diverged.is_empty() || promote_for_write {
                let deltas_known = self.last_cache_id == buffer_cache.id()
                    && self.last_backing_gen == buffer_cache.backing_generation()
                    && buffer_cache
                        .physical_deltas_since(self.last_delta_cursor, &mut self.scratch_deltas);
                if deltas_known && !diverged.is_empty() {
                    self.scratch_deltas.extend_from_slice(&diverged);
                    merge_ranges(&mut self.scratch_deltas);
                }
                let deltas_bounds = if deltas_known {
                    self.scratch_deltas
                        .first()
                        .zip(self.scratch_deltas.last())
                        .map(|(&(s, _), &(_, e))| (s, e))
                } else {
                    None
                };
                let deltas_overlap_any_l2 = deltas_bounds.is_some_and(|(d_min, d_max)| {
                    self.global_l2_min_pa < self.global_l2_max_pa
                        && d_max > self.global_l2_min_pa
                        && d_min < self.global_l2_max_pa
                });
                if !(deltas_known && !deltas_overlap_any_l2 && !promote_for_write) {
                    if deltas_known {
                        self.scratch_candidate_l0s.clear();
                        if deltas_overlap_any_l2 {
                            collect_overlapping_l0s(
                                &self.l2_pa_index,
                                &self.scratch_deltas,
                                &mut self.scratch_candidate_l0s,
                            );
                        }
                        if promote_for_write && !self.unoverlaid_l0s.is_empty() {
                            let had_delta_cands = !self.scratch_candidate_l0s.is_empty();
                            self.scratch_candidate_l0s
                                .extend_from_slice(&self.unoverlaid_l0s);
                            if had_delta_cands {
                                self.scratch_candidate_l0s.sort_unstable();
                                self.scratch_candidate_l0s.dedup();
                            }
                        }
                        for cand_idx in 0..self.scratch_candidate_l0s.len() {
                            let l0 = self.scratch_candidate_l0s[cand_idx];
                            if dirty_set.contains(&l0)
                                && !holes_backed
                                && !incremental_l0s.contains(&l0)
                            {
                                continue;
                            }
                            let Some(table) = self.l2_tables.get_mut(&l0) else {
                                continue;
                            };
                            if writes_raw && table.has_unoverlaid && table.unoverlaid_overflow {
                                let touched = rebuild_table_overlays(
                                    renderer,
                                    buffer_cache,
                                    table,
                                    &mut self.scratch_l2,
                                    &mut self.scratch_buffers,
                                    &mut self.scratch_stamped,
                                    &mut self.overlay_refs,
                                    &self.overlay_queue,
                                    overlay_policy,
                                );
                                if touched {
                                    buf_l0_touched += 1;
                                }
                                needs_hidden_rescan = true;
                                let now_unoverlaid = table.has_unoverlaid;
                                self.set_l0_unoverlaid(l0, now_unoverlaid);
                                if now_unoverlaid {
                                    any_new_unoverlaid = true;
                                }
                                continue;
                            }
                            let overlaps_deltas = deltas_bounds.is_some_and(|(d_min, d_max)| {
                                table.min_pa < table.max_pa
                                    && table.max_pa > d_min
                                    && table.min_pa < d_max
                            });
                            if (!writes_raw || !table.has_unoverlaid) && !overlaps_deltas {
                                continue;
                            }
                            let (touched, skipped_clean) = if writes_raw && table.has_unoverlaid {
                                self.scratch_combined.clear();
                                if overlaps_deltas {
                                    self.scratch_combined
                                        .extend_from_slice(&self.scratch_deltas);
                                }
                                self.scratch_combined
                                    .extend_from_slice(&table.unoverlaid_ranges);
                                merge_ranges(&mut self.scratch_combined);
                                table.has_unoverlaid = false;
                                table.unoverlaid_ranges.clear();
                                table.unoverlaid_overflow = false;
                                refresh_overlay_deltas(
                                    renderer,
                                    buffer_cache,
                                    table,
                                    &self.scratch_combined,
                                    &mut self.scratch_l2,
                                    &mut self.scratch_buffers,
                                    &mut self.scratch_stamped,
                                    &mut self.scratch_dirty_spans,
                                    &mut self.overlay_refs,
                                    &self.overlay_queue,
                                    overlay_policy,
                                )
                            } else {
                                let res = refresh_overlay_deltas(
                                    renderer,
                                    buffer_cache,
                                    table,
                                    &self.scratch_deltas,
                                    &mut self.scratch_l2,
                                    &mut self.scratch_buffers,
                                    &mut self.scratch_stamped,
                                    &mut self.scratch_dirty_spans,
                                    &mut self.overlay_refs,
                                    &self.overlay_queue,
                                    overlay_policy,
                                );
                                if !res.1 && table.has_unoverlaid && !table.unoverlaid_overflow {
                                    table.unoverlaid_ranges.retain(|&(u_start, u_end)| {
                                        let idx = self
                                            .scratch_deltas
                                            .partition_point(|&(_, d_end)| d_end <= u_start);
                                        !self.scratch_deltas.get(idx).is_some_and(
                                            |&(d_start, d_end)| {
                                                d_start <= u_start && d_end >= u_end
                                            },
                                        )
                                    });
                                    if table.unoverlaid_ranges.is_empty() {
                                        table.has_unoverlaid = false;
                                    }
                                }
                                res
                            };
                            if touched {
                                buf_l0_touched += 1;
                            }
                            self.has_hidden_slabs |= table.hides_slabs;
                            let now_unoverlaid = table.has_unoverlaid;
                            self.set_l0_unoverlaid(l0, now_unoverlaid);
                            if skipped_clean {
                                any_new_unoverlaid = true;
                            }
                        }
                    } else {
                        needs_hidden_rescan = true;
                        for (&l0, table) in &mut self.l2_tables {
                            if dirty_set.contains(&l0)
                                && !holes_backed
                                && !incremental_l0s.contains(&l0)
                            {
                                continue;
                            }
                            let touched = rebuild_table_overlays(
                                renderer,
                                buffer_cache,
                                table,
                                &mut self.scratch_l2,
                                &mut self.scratch_buffers,
                                &mut self.scratch_stamped,
                                &mut self.overlay_refs,
                                &self.overlay_queue,
                                overlay_policy,
                            );
                            if touched {
                                buf_l0_touched += 1;
                            }
                            if table.has_unoverlaid {
                                any_new_unoverlaid = true;
                            }
                        }
                        self.unoverlaid_l0s.clear();
                        for (&l0, table) in &self.l2_tables {
                            if table.has_unoverlaid {
                                self.unoverlaid_l0s.push(l0);
                            }
                        }
                    }
                }
                self.last_cache_id = buffer_cache.id();
                self.last_backing_gen = buffer_cache.backing_generation();
                self.last_delta_cursor = buffer_cache.physical_delta_cursor();
            }
            if !self.overlay_refs.unused.is_empty() {
                self.overlay_refs.release_unused();
            }
            self.has_unoverlaid_buffers = !self.unoverlaid_l0s.is_empty();
            #[cfg(target_os = "linux")]
            {
                self.has_skipped_hole_slabs = self
                    .l2_tables
                    .values()
                    .any(|table| !table.hole_watch_handles.is_empty());
            }
            if needs_hidden_rescan {
                self.has_hidden_slabs = self.l2_tables.values().any(|table| table.hides_slabs);
            }
            #[cfg(target_os = "linux")]
            let skipped_holes_need_write_promote =
                any_new_skipped_holes && self.has_skipped_hole_slabs;
            #[cfg(not(target_os = "linux"))]
            let skipped_holes_need_write_promote = false;
            if (any_new_unoverlaid && self.has_unoverlaid_buffers)
                || skipped_holes_need_write_promote
            {
                BDA_UNOVERLAID_GEN_BY_MM[bda_unoverlaid_bucket(memory_manager.id())]
                    .fetch_add(1, std::sync::atomic::Ordering::Release);
                #[cfg(test)]
                {
                    self.last_sync_bumped_unoverlaid_gen = true;
                }
            }

            if l1_min_dirty <= l1_max_dirty {
                let slice = &self.l1_entries[l1_min_dirty..=l1_max_dirty];
                renderer.set_buffer_data(
                    self.l1_handle,
                    (l1_min_dirty * 8) as i32,
                    as_u8_slice(slice),
                );
            }
            for handle in emptied {
                if handle != BufferHandle::NULL {
                    renderer.delete_buffer(handle);
                }
            }

            // 3. Evict any zero-copy DRAM slabs no longer referenced by any L2 table
            //    (fast O(L2_tables * ~8 slabs) scan). Rely on frame-throttled
            //    `prune_slabs` / `tex_evict` and emergency memory pressure
            //    (`>= 2 GiB` slabs or low Linux `MemAvailable`) instead of
            //    evicting on every remap so VA remap bursts don't thrash
            //    `delete_buffer` + `vkAllocateMemory` / `pin_user_pages`.
            let cur_slab_count = shared_slabs
                .as_deref()
                .map_or_else(|| self.host_slabs.len(), |s| s.slabs.len());
            #[cfg(target_os = "linux")]
            let emergency_mem_pressure = cur_slab_count >= TEX_EVICT_EMERGENCY_SLABS
                || (avail_mem_bytes > 0 && avail_mem_bytes < LINUX_HOLE_SKIP_PITCH_MEM_FLOOR_BYTES);
            #[cfg(not(target_os = "linux"))]
            let emergency_mem_pressure = cur_slab_count >= TEX_EVICT_EMERGENCY_SLABS;
            let mut freed_slabs = 0usize;
            if ((remap_changed && !dirty_set.is_empty() && emergency_mem_pressure)
                || tex_evict
                || prune_slabs)
                && use_zero_copy
                && cur_slab_count > 0
            {
                if prune_slabs {
                    // Recompute `used_slabs` in RAM for every L2 table with
                    // hidden host slab entries and zero hidden `host_entries`
                    // so reclaimed slab BDAs can never be restored later,
                    // avoiding full PTE rebuilds and 128 KiB GPU L2 uploads.
                    for table in self.l2_tables.values_mut() {
                        if !table.hides_slabs {
                            continue;
                        }
                        table.used_slabs.clear();
                        let mut slab_seen_last = usize::MAX;
                        for &(va_start, cpu_va_start, len, kind_raw) in &table.runs {
                            if !is_bda_eligible_kind(kind_raw) || cpu_va_start == 0 {
                                continue;
                            }
                            let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
                            let pages = (len >> 12) as usize;
                            for p in 0..pages {
                                let idx = start_l1 + p;
                                let host_bda = table.host_entries[idx];
                                if host_bda == 0 {
                                    continue;
                                }
                                if table.entries[idx] != host_bda {
                                    table.host_entries[idx] = 0;
                                    table.zero_host_entry_count =
                                        table.zero_host_entry_count.saturating_add(1);
                                    continue;
                                }
                                let cva = cpu_va_start.wrapping_add((p as u64) * PAGE_SIZE);
                                if let Some(dram_pa) = phys.translate_to_backing_pa(cva) {
                                    let slab_idx = (dram_pa as usize) / HOST_SLAB_BYTES;
                                    if slab_idx != slab_seen_last {
                                        if !table.used_slabs.contains(&slab_idx) {
                                            table.used_slabs.push(slab_idx);
                                        }
                                        slab_seen_last = slab_idx;
                                    }
                                }
                            }
                        }
                        table.hides_slabs = false;
                    }
                    self.has_hidden_slabs = false;
                }
                if shared_slabs.is_some() {
                    // Shared slabs may be referenced by sibling address spaces
                    // in `BdaPageTables`; defer cross-table eviction to caller.
                    request_shared_slab_prune = true;
                } else {
                    let mut used_slabs: HashSet<usize> =
                        HashSet::with_capacity(self.host_slabs.len());
                    for table in self.l2_tables.values() {
                        used_slabs.extend(table.used_slabs.iter().copied());
                    }
                    self.host_slabs.retain(|slab_idx, slab| {
                        if used_slabs.contains(slab_idx) {
                            true
                        } else {
                            self.pending_unpins.delete(renderer, slab);
                            freed_slabs += 1;
                            false
                        }
                    });
                }
            }

            #[cfg(target_os = "linux")]
            if !was_initialized && bda_diag_stats_enabled() {
                let bbase = self.backing_base;
                cold_skipped_slabs.retain(|slab_idx| match shared_slabs.as_deref() {
                    Some(shared) => !shared.slabs.contains_key(&(bbase, *slab_idx)),
                    None => !self.host_slabs.contains_key(slab_idx),
                });
                let imported = shared_slabs
                    .as_deref()
                    .map_or_else(|| self.host_slabs.len(), |s| s.slabs.len());
                let skipped_all_hole = cold_skipped_slabs.len();
                let candidates = cold_candidate_slabs.len().max(imported + skipped_all_hole);
                let watched_ranges: usize = self
                    .l2_tables
                    .values()
                    .map(|t| t.hole_watch_handles.len())
                    .sum();
                let mem_avail_mib =
                    ryujinx_common::system_interop::available_physical_memory_bytes()
                        / (1024 * 1024);
                eprintln!(
                    "[diag-bda-slabs] candidates={candidates} imported={imported} skipped_all_hole={skipped_all_hole} watched_ranges={watched_ranges} mem_avail_mib={mem_avail_mib}"
                );
            }

            static GTS_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *GTS_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GTS_TRACE").is_some()) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let dt_us = t0.elapsed().as_micros();
                if n < 12 || n % 100 == 0 || dt_us >= 20_000 {
                    eprintln!(
                        "[bda-pt] #{n} mode={} dirty_l0={} buf_l0={} l2_tables={} slabs={}({}MB) freed={} dt={}us l1_bda={:#x}",
                        if use_zero_copy {
                            "zero-copy"
                        } else {
                            "fallback"
                        },
                        dirty_set.len(),
                        buf_l0_touched,
                        self.l2_tables.len(),
                        shared_slabs
                            .as_deref()
                            .map_or_else(|| self.host_slabs.len(), |s| s.slabs.len()),
                        (shared_slabs
                            .as_deref()
                            .map_or_else(|| self.host_slabs.len(), |s| s.slabs.len())
                            * HOST_SLAB_BYTES)
                            / (1024 * 1024),
                        freed_slabs,
                        dt_us,
                        self.l1_bda,
                    );
                }
            }

            self.last_remap_gen = remap_gen;
            self.last_buf_gen = buffer_cache.generation();
            if !self.initialized || tex_evict {
                self.last_tex_gen = tex_gen;
                if tex_evict {
                    self.last_tex_evict_frame = cur_frame;
                    if freed_slabs > 0 {
                        self.tex_evict_interval = TEX_EVICT_GEN_INTERVAL;
                    } else {
                        self.tex_evict_interval = self
                            .tex_evict_interval
                            .saturating_mul(2)
                            .min(TEX_EVICT_GEN_MAX_INTERVAL);
                    }
                }
            }
            if (remap_changed && freed_slabs == 0 && !dirty_set.is_empty())
                || (promote_for_write && freed_slabs > 0)
            {
                self.tex_evict_interval = TEX_EVICT_GEN_INTERVAL;
            }
            if prune_slabs {
                self.last_slab_prune_frame = cur_frame;
                self.slab_prune_frame_interval = if freed_slabs > 0 {
                    TEX_EVICT_SLAB_PRUNE_MIN_FRAMES
                } else {
                    self.slab_prune_frame_interval
                        .saturating_mul(2)
                        .clamp(TEX_EVICT_SLAB_PRUNE_MIN_FRAMES, SLAB_PRUNE_MAX_FRAMES)
                };
                self.is_promote_prune_owed = false;
            }
            self.initialized = true;
        }

        // Host slabs stand in for evicted buffers, but all there is without them is to
        // upload the guest memory again.
        if !self.host_import_supported {
            self.touch_overlaid_buffers(cur_frame);
        }

        // Buffers not stamped into any table are out of reach for the shader.
        let mut buf_sync_ns = 0u64;
        if buffer_cache.has_pending_bda_sync(cur_seq) {
            let t_buf = bda_diag_stats_enabled().then(std::time::Instant::now);
            buffer_cache.synchronize_bda_buffers(cur_seq);
            if let Some(t0) = t_buf {
                buf_sync_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            }
        }
        LAST_SYNC_BUF_NS.with(|cell| cell.set(buf_sync_ns));
        if let Some(shared) = shared_slabs.filter(|_| self.host_import_checked) {
            shared.import_checked = true;
            shared.import_supported |= self.host_import_supported;
        }

        (self.l1_bda, request_shared_slab_prune)
    }

    /// Marks all overlaid buffers as used in `frame`, once per frame. Nobody else knows that
    /// those which are not bound as well are not idle.
    fn touch_overlaid_buffers(&mut self, frame: u64) {
        if self.last_touched_frame == frame {
            return;
        }
        self.last_touched_frame = frame;
        for (buffer, _) in self.overlay_refs.counts.values() {
            if let Some(buffer) = buffer.upgrade() {
                buffer.touch_used_frame(frame);
            }
        }
    }

    /// Destroys all host Vulkan buffers allocated by this page table. The guest memory of host
    /// slabs stays pinned until a later sync.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        if self.l1_handle != BufferHandle::NULL {
            renderer.delete_buffer(self.l1_handle);
            self.l1_handle = BufferHandle::NULL;
            self.l1_bda = 0;
        }
        for (_, table) in self.l2_tables.drain() {
            if table.handle != BufferHandle::NULL {
                renderer.delete_buffer(table.handle);
            }
        }
        self.l2_pa_index.clear();
        self.l2_pa_index_dirty = false;
        self.global_l2_min_pa = u64::MAX;
        self.global_l2_max_pa = 0;
        self.global_l2_pa_bloom = 0;
        self.unoverlaid_l0s.clear();
        self.scratch_candidate_l0s.clear();
        self.non_bda_l0s.clear();
        self.non_bda_pa_index.clear();
        self.non_bda_pa_bloom = 0;
        self.non_bda_min_pa = u64::MAX;
        self.non_bda_max_pa = 0;
        self.non_bda_bounds_dirty = false;
        self.scratch_dirty_spans.clear();
        self.cached_large_bl_key = None;
        self.cached_large_bl_ranges.clear();
        self.checked_large_bl_key = None;
        self.overlay_refs.release_all();
        for (_, slab) in self.host_slabs.drain() {
            self.pending_unpins.delete(renderer, &slab);
        }
        self.l1_entries.fill(0);
        self.l0_synced_gen.fill(0);
        self.has_unoverlaid_buffers = false;
        self.has_hidden_slabs = false;
        self.last_slab_prune_frame = 0;
        self.slab_prune_frame_interval = TEX_EVICT_SLAB_PRUNE_MIN_FRAMES;
        self.last_tex_evict_frame = 0;
        self.is_promote_prune_owed = false;
        self.last_writes_raw_frame = 0;
        self.has_seen_writes_raw = false;
        #[cfg(target_os = "linux")]
        {
            self.dirty_hole_l0s.lock().clear();
            self.has_skipped_hole_slabs = false;
            self.last_hole_slab_dirty_gen = self
                .hole_slab_dirty_gen
                .load(std::sync::atomic::Ordering::Acquire);
            self.last_untracked_hole_wake_gen =
                LINUX_UNTRACKED_HOLE_WAKE_GEN.load(std::sync::atomic::Ordering::Acquire);
            self.cached_avail_mem_bytes = 0;
            self.cached_avail_mem_frame = u64::MAX;
        }
        self.initialized = false;
        #[cfg(test)]
        {
            self.last_sync_bumped_unoverlaid_gen = false;
        }
    }
}

impl Default for BdaPageTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Guest DRAM that [`PhysicalMemoryOps::commit_backing_range`] pinned for an import.
#[derive(Clone)]
struct BackingPin {
    /// Other memory can have the same backing base later, and pins of its own. `None` if it
    /// cannot be referenced, in which case the pin stays.
    memory: Option<Weak<dyn PhysicalMemoryOps>>,
    offset: usize,
    len: usize,
}

impl BackingPin {
    fn release(&self) {
        if let Some(memory) = self.memory.as_ref().and_then(Weak::upgrade) {
            memory.release_backing_range(self.offset, self.len);
        }
    }
}

/// Imported slab of guest DRAM.
#[derive(Clone)]
struct HostSlab {
    handle: BufferHandle,
    /// Device address, which is never 0 for slabs in use.
    address: u64,
    pin: BackingPin,
}

/// Pins of imports that were deleted, which the GPU may still use. The OS must not get the
/// memory back before that is over.
#[derive(Default)]
struct PendingUnpins {
    /// Each with the first sync point that can have been created after the deletion, once
    /// that is known.
    pins: Vec<(BackingPin, Option<u64>)>,
}

impl PendingUnpins {
    /// Deletes the buffer of `slab`, and releases the memory behind it some time after.
    fn delete<R: Renderer>(&mut self, renderer: &R, slab: &HostSlab) {
        if slab.handle != BufferHandle::NULL {
            renderer.delete_buffer(slab.handle);
        }
        self.pins.push((slab.pin.clone(), None));
    }

    /// Releases the pins whose imports are gone, where `next_sync` is the number of the next
    /// sync point.
    ///
    /// Another thread may be creating that one right now, and may have been since before the
    /// deletion. So only those after it tell that the import is gone.
    fn release_unused<R: Renderer>(&mut self, renderer: &R, next_sync: u64) {
        if self.pins.is_empty() {
            return;
        }
        let cleanup_sync = renderer.get_cleanup_sync();
        self.pins.retain_mut(|(pin, sync)| {
            let is_used = cleanup_sync <= *sync.get_or_insert(next_sync);
            if !is_used {
                pin.release();
            }
            is_used
        });
    }
}

/// Shared zero-copy host DRAM slabs owned by [`BdaPageTables`] and keyed by
/// `(backing_base, slab_idx)` so multiple GPU channels / address spaces
/// mapping the same guest physical DRAM import each 16 MiB slab once.
#[derive(Default)]
struct SharedHostSlabs {
    slabs: HashMap<(usize, usize), HostSlab>,
    /// Pins of deleted [`Self::slabs`].
    pending_unpins: PendingUnpins,
    import_checked: bool,
    import_supported: bool,
}

/// Mutable view over either a standalone [`BdaPageTable`]'s local slab map or
/// [`BdaPageTables`]'s shared `(backing_base, slab_idx)` slab map.
enum HostSlabsMut<'a> {
    Local {
        slabs: &'a mut HashMap<usize, HostSlab>,
        pending_unpins: &'a mut PendingUnpins,
    },
    Shared {
        backing_base: usize,
        slabs: &'a mut HashMap<(usize, usize), HostSlab>,
        pending_unpins: &'a mut PendingUnpins,
    },
}

impl HostSlabsMut<'_> {
    #[inline]
    fn contains_slab(&self, slab_idx: usize) -> bool {
        self.slab_address(slab_idx).is_some()
    }

    #[inline]
    fn slab_address(&self, slab_idx: usize) -> Option<u64> {
        let slab = match self {
            Self::Local { slabs, .. } => slabs.get(&slab_idx),
            Self::Shared {
                backing_base,
                slabs,
                ..
            } => slabs.get(&(*backing_base, slab_idx)),
        };
        slab.map(|slab| slab.address)
    }

    /// Adds `slab`, and deletes the one that was there before.
    fn insert_slab<R: Renderer>(&mut self, renderer: &R, slab_idx: usize, slab: HostSlab) {
        let old = match self {
            Self::Local { slabs, .. } => slabs.insert(slab_idx, slab),
            Self::Shared {
                backing_base,
                slabs,
                ..
            } => slabs.insert((*backing_base, slab_idx), slab),
        };
        if let Some(old) = old {
            self.delete_slab(renderer, &old);
        }
    }

    /// Deletes a slab that is not in the map.
    fn delete_slab<R: Renderer>(&mut self, renderer: &R, slab: &HostSlab) {
        match self {
            Self::Local { pending_unpins, .. } | Self::Shared { pending_unpins, .. } => {
                pending_unpins.delete(renderer, slab);
            }
        }
    }
}

/// A [`BdaPageTable`] for each address space that shaders use raw pointers of.
///
/// A single one would have to be built all over whenever a channel with another address
/// space takes turns, if it noticed at all: the generations it goes by are those of just
/// one [`MemoryManager`]. Zero-copy host DRAM slabs are shared across all address spaces
/// keyed by `(backing_base, slab_idx)` so multi-channel titles never import the same host
/// DRAM twice.
#[derive(Default)]
pub struct BdaPageTables {
    /// Keyed by [`MemoryManager::id`].
    tables: HashMap<u64, AddressSpaceTable>,
    /// Shared zero-copy host DRAM slabs across all active address spaces.
    shared_slabs: SharedHostSlabs,
    /// Number of times [`Self::sync`] was called.
    syncs: u64,
}

/// The page table of one address space.
struct AddressSpaceTable {
    table: BdaPageTable,
    /// See [`MemoryManager::liveness`].
    owner: Weak<()>,
    /// [`BdaPageTables::syncs`] as of the last one of this table.
    last_sync: u64,
}

impl BdaPageTables {
    /// [`BdaPageTable::sync`] of the one for the address space of `memory_manager`.
    #[allow(clippy::too_many_arguments)]
    pub fn sync<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        cur_seq: i32,
        tex_gen: u64,
        writes_raw: bool,
        collect_large_bl: impl FnOnce() -> Vec<(u64, u64)>,
    ) -> u64 {
        let id = memory_manager.id();
        if !self.tables.contains_key(&id) {
            self.make_room(renderer);
        }
        self.syncs += 1;
        let entry = self.tables.entry(id).or_insert_with(|| AddressSpaceTable {
            table: BdaPageTable::new(),
            owner: memory_manager.liveness(),
            last_sync: 0,
        });
        entry.last_sync = self.syncs;
        let (l1_bda, prune_shared) = entry.table.sync_with_shared_slabs(
            renderer,
            buffer_cache,
            memory_manager,
            cur_seq,
            tex_gen,
            writes_raw,
            collect_large_bl,
            Some(&mut self.shared_slabs),
        );
        if prune_shared {
            self.prune_unused_shared_slabs(renderer);
        }
        self.shared_slabs
            .pending_unpins
            .release_unused(renderer, buffer_cache.sync_number());
        l1_bda
    }

    /// Destroys any shared host DRAM slab no longer referenced by any live
    /// [`BdaPageTable`] in [`Self::tables`].
    fn prune_unused_shared_slabs<R: Renderer>(&mut self, renderer: &R) {
        if self.shared_slabs.slabs.is_empty() {
            return;
        }
        let mut used: HashSet<(usize, usize)> =
            HashSet::with_capacity(self.shared_slabs.slabs.len());
        for entry in self.tables.values() {
            let bbase = entry.table.backing_base;
            for table in entry.table.l2_tables.values() {
                for &slab_idx in &table.used_slabs {
                    used.insert((bbase, slab_idx));
                }
            }
        }
        let SharedHostSlabs {
            slabs,
            pending_unpins,
            ..
        } = &mut self.shared_slabs;
        slabs.retain(|key, slab| {
            let is_used = used.contains(key);
            if !is_used {
                pending_unpins.delete(renderer, slab);
            }
            is_used
        });
    }

    /// Disposes of the tables whose address space is gone, and then of the one that was not
    /// used for the longest time if there is still no room for another.
    fn make_room<R: Renderer>(&mut self, renderer: &R) {
        let mut removed_any = false;
        self.tables.retain(|_, entry| {
            let is_alive = entry.owner.strong_count() != 0;
            if !is_alive {
                entry.table.dispose(renderer);
                removed_any = true;
            }
            is_alive
        });
        if self.tables.len() >= MAX_ADDRESS_SPACES {
            let oldest = self.tables.iter().min_by_key(|(_, entry)| entry.last_sync);
            if let Some(mut entry) = oldest
                .map(|(&id, _)| id)
                .and_then(|id| self.tables.remove(&id))
            {
                entry.table.dispose(renderer);
                removed_any = true;
            }
        }
        if removed_any {
            self.prune_unused_shared_slabs(renderer);
        }
    }

    /// Destroys all host buffers of all page tables and shared host DRAM slabs, whose guest
    /// memory stays pinned until a later sync.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        for (_, mut entry) in self.tables.drain() {
            entry.table.dispose(renderer);
        }
        let shared = &mut self.shared_slabs;
        for (_, slab) in shared.slabs.drain() {
            shared.pending_unpins.delete(renderer, &slab);
        }
    }
}

/// Backs the physical gap `[start, end)` with fallback buffers up to `AUTO_TOTAL_CAP_BYTES`.
fn back_gap_budgeted(
    auto_backed_bytes: &mut u64,
    buffer_cache: &mut BufferCache,
    mut start: u64,
    end: u64,
) {
    while start < end && *auto_backed_bytes < AUTO_TOTAL_CAP_BYTES {
        let rem_cap = AUTO_TOTAL_CAP_BYTES - *auto_backed_bytes;
        let len = (end - start).min(AUTO_CHUNK_BYTES).min(rem_cap);
        if len == 0 {
            break;
        }
        // Must not cost any of the buffers that are about to be overlaid.
        buffer_cache.without_evictions(|cache| cache.create_buffer(start, len, BufferStage::None));
        *auto_backed_bytes += len;
        start += len;
    }
}

/// Backs all unbacked BDA-eligible gaps across `runs` up to `AUTO_TOTAL_CAP_BYTES`.
fn back_unbacked_runs(
    auto_backed_bytes: &mut u64,
    buffer_cache: &mut BufferCache,
    phys: &dyn PhysicalMemoryOps,
    runs: &[(u64, u64, u64, u8)],
) {
    for &(_, cpu_pa, size, kind_raw) in runs {
        if *auto_backed_bytes >= AUTO_TOTAL_CAP_BYTES {
            break;
        }
        if !is_bda_eligible_kind(kind_raw) || cpu_pa == 0 || !phys.is_mapped(cpu_pa) {
            continue;
        }
        let run_end = cpu_pa.saturating_add(size);
        let overlaps = buffer_cache.find_physical_buffer_overlaps(cpu_pa, size);
        let mut cur = cpu_pa;
        for ov in &overlaps {
            let ov_start = ov.address().max(cpu_pa);
            let ov_end = ov.end_address().min(run_end);
            if cur < ov_start {
                back_gap_budgeted(auto_backed_bytes, buffer_cache, cur, ov_start);
            }
            cur = cur.max(ov_end);
        }
        if cur < run_end {
            back_gap_budgeted(auto_backed_bytes, buffer_cache, cur, run_end);
        }
    }
}

#[inline]
pub(crate) const fn is_bda_eligible_kind(kind_raw: u8) -> bool {
    kind_raw == PteKind::Pitch as u8
        || kind_raw == SWITCH2_GSV_SPARSE_KIND
        || kind_raw == AMPERE_GENERIC_KIND
}

/// Counts mapped pages in `runs` (`cpu_va != 0`) whose `host_entries[i] == 0`.
#[inline]
fn count_zero_host_entries_for_runs(
    host_entries: &[u64; L1_ENTRIES],
    runs: &[(u64, u64, u64, u8)],
) -> u32 {
    let mut zeros = 0u32;
    for &(va_start, cpu_va_start, len, _) in runs {
        if cpu_va_start == 0 || len == 0 {
            continue;
        }
        let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
        let pages = (len >> 12) as usize;
        let end_l1 = (start_l1 + pages).min(L1_ENTRIES);
        for &entry in &host_entries[start_l1..end_l1] {
            if entry == 0 {
                zeros += 1;
            }
        }
    }
    zeros
}

/// Whether any page that has an address in `host_entries` got another one in `entries`.
fn hides_host_entries(host_entries: &[u64; L1_ENTRIES], entries: &[u64; L1_ENTRIES]) -> bool {
    let mut pages = host_entries.iter().zip(entries);
    pages.any(|(&host, &entry)| host != 0 && host != entry)
}

/// Whether all of the range `start..end` is within one of `ranges`, which are sorted and
/// neither overlap nor touch.
fn is_covered_by(ranges: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    let idx = ranges.partition_point(|&(_, range_end)| range_end <= start);
    ranges
        .get(idx)
        .is_some_and(|&(range_start, range_end)| range_start <= start && range_end >= end)
}

/// Removes the parts of the sorted, disjoint ranges in `excluded` that none of
/// `large_bl_ranges` is in anymore, and returns the pages that are not left out anymore.
///
/// Textures are not necessarily page-aligned. Pages are left out if they start in one, like
/// in [`BdaPageTable::sync`].
fn take_freed_ranges(
    excluded: &mut Vec<(u64, u64)>,
    large_bl_ranges: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    if excluded
        .iter()
        .all(|&range| is_covered_by(large_bl_ranges, range))
    {
        return Vec::new();
    }
    let mut freed: Vec<(u64, u64)> = Vec::new();
    let mut add_pages = |start: u64, end: u64| {
        let range = (
            start.next_multiple_of(PAGE_SIZE),
            end.next_multiple_of(PAGE_SIZE),
        );
        if range.0 < range.1 {
            freed.push(range);
        }
    };
    let mut kept: Vec<(u64, u64)> = Vec::with_capacity(excluded.len());
    for &(start, end) in excluded.iter() {
        let mut cur = start;
        let from = large_bl_ranges.partition_point(|&(_, bl_end)| bl_end <= start);
        for &(bl_start, bl_end) in &large_bl_ranges[from..] {
            if bl_start >= end {
                break;
            }
            let kept_range = (bl_start.max(start), bl_end.min(end));
            add_pages(cur, kept_range.0);
            kept.push(kept_range);
            cur = kept_range.1;
        }
        add_pages(cur, end);
    }
    *excluded = kept;
    freed
}

/// Sorted, disjoint L1 windows of the pages of an L2 table that are in one of the
/// page-aligned physical `ranges` and get addresses of host slabs. `pa_runs` is the index
/// that [`rebuild_table_pa_index`] makes of `runs`.
fn l1_windows_of(
    runs: &[(u64, u64, u64, u8)],
    pa_runs: &[(u64, u64, usize)],
    ranges: &[(u64, u64)],
) -> Vec<(usize, usize)> {
    let mut windows = Vec::new();
    for &(start, end) in ranges {
        let hi = pa_runs.partition_point(|&(start_pa, _, _)| start_pa < end);
        for &(_, prefix_max_end, run_idx) in pa_runs[..hi].iter().rev() {
            if prefix_max_end <= start {
                break;
            }
            let (va, pa, len, kind_raw) = runs[run_idx];
            let (from, to) = (start.max(pa), end.min(pa.saturating_add(len)));
            if from >= to || !is_bda_eligible_kind(kind_raw) {
                continue;
            }
            let start_l1 = (((va + (from - pa)) >> 12) & 0x3FFF) as usize;
            windows.push((start_l1, start_l1 + ((to - from) >> 12) as usize));
        }
    }
    merge_ranges(&mut windows);
    windows
}

/// Sorts `ranges` and joins those that overlap or touch.
fn merge_ranges<T: Copy + Ord>(ranges: &mut Vec<(T, T)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, merged| {
        let joins = next.0 <= merged.1;
        if joins {
            merged.1 = merged.1.max(next.1);
        }
        joins
    });
}

/// Adds the parts of the physical range `[start, end)` that no cached buffer covers to
/// `gaps`. Returns `true` if there were any.
fn collect_buffer_gaps(
    buffer_cache: &BufferCache,
    start: u64,
    end: u64,
    overlaps: &mut Vec<Arc<Buffer>>,
    gaps: &mut Vec<(u64, u64)>,
) -> bool {
    let count = gaps.len();
    buffer_cache.find_physical_buffer_overlaps_into(start, end - start, overlaps);
    let mut cur = start;
    for buf in overlaps.drain(..) {
        if cur < buf.address() {
            gaps.push((cur, buf.address()));
        }
        cur = cur.max(buf.end_address());
    }
    if cur < end {
        gaps.push((cur, end));
    }
    gaps.len() != count
}

/// Creates buffers for those of the sorted, disjoint physical ranges in `holes` that
/// `table` maps without having an address for all of their pages. Returns `true` if there
/// were any.
fn back_holes(
    buffer_cache: &mut BufferCache,
    phys: &dyn PhysicalMemoryOps,
    table: &L2Table,
    holes: &[(u64, u64)],
) -> bool {
    let mut backed = false;
    for &(gpu_va, cpu_va, size, _) in &table.runs {
        if size == 0 || cpu_va == 0 {
            continue;
        }
        let run_end_pa = cpu_va.saturating_add(size);
        let from = holes.partition_point(|&(_, end)| end <= cpu_va);
        for &(hole_start, hole_end) in &holes[from..] {
            if hole_start >= run_end_pa {
                break;
            }
            // Runs and physical buffers are both page-aligned.
            let pa_start = hole_start.max(cpu_va);
            let len = hole_end.min(run_end_pa) - pa_start;
            let va_start = gpu_va + (pa_start - cpu_va);
            let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
            let end_l1 = start_l1 + (len >> 12) as usize;
            if table.entries[start_l1..end_l1].contains(&0) && phys.is_mapped(pa_start) {
                buffer_cache.without_evictions(|cache| {
                    cache.create_buffer(pa_start, len, BufferStage::None);
                });
                backed = true;
            }
        }
    }
    backed
}

/// Raw-write overlay policy for a [`BdaPageTable::sync`] pass.
#[derive(Clone, Copy)]
struct WritesRawOverlayPolicy {
    /// True only when the current dispatch itself may write raw BDA addresses.
    writes_raw: bool,
    /// True when `writes_raw` or inside the `WRITES_RAW_HYSTERESIS_FRAMES` window.
    hysteresis_active: bool,
}

impl WritesRawOverlayPolicy {
    /// Returns whether `buf` must be overlaid on this pass.
    ///
    /// While `hysteresis_active` is true (a `writes_raw` dispatch ran within
    /// `WRITES_RAW_HYSTERESIS_FRAMES`), overlay all buffers including pure-UBO
    /// arenas so read-only draws/dispatches do not ping-pong
    /// `BDA_UNOVERLAID_GEN_BY_MM` ahead of the next `writes_raw` dispatch.
    /// Once hysteresis expires (`!hysteresis_active`), clean pure-UBO buffers
    /// stay unoverlaid on zero-copy host slabs until a real `writes_raw`
    /// dispatch or GPU divergence occurs.
    #[inline]
    fn needs_overlay(self, buf: &Buffer) -> bool {
        let buf_writes_raw = self.writes_raw || self.hysteresis_active;
        buf.needs_bda_overlay(buf_writes_raw)
    }
}

/// Stamps `BufferCache` physical buffer BDAs for `runs` into `dst_l2` (and
/// optionally sets `dst_mask[idx] = 1` for covered pages), marking those buffers
/// as BDA-exposed and adding them to `stamped`, once per run.
///
/// Leaves out buffers that do not need it as long as `dst_l2` has host slab addresses
/// for all of their pages, and has them reported to `queue` once they do. With
/// `only_needed`, those addresses are yet to come, and such buffers are always left out.
/// With `overlay_policy.writes_raw`, all buffers need it. Sets `skipped_clean` if any
/// was left out.
fn stamp_buffer_overlays<R: Renderer>(
    renderer: &R,
    buffer_cache: &mut BufferCache,
    runs: &[(u64, u64, u64, u8)],
    dst_l2: &mut [u64; L1_ENTRIES],
    mut dst_mask: Option<&mut [u8; L1_ENTRIES]>,
    overlaps: &mut Vec<Arc<Buffer>>,
    stamped: &mut Vec<Arc<Buffer>>,
    queue: &Arc<BdaOverlayQueue>,
    only_needed: bool,
    overlay_policy: WritesRawOverlayPolicy,
    skipped_clean: &mut bool,
    unoverlaid_ranges: &mut Vec<(u64, u64)>,
    unoverlaid_overflow: &mut bool,
) {
    for &(gpu_va, cpu_va, size, _) in runs {
        if size == 0 || cpu_va == 0 {
            continue;
        }
        buffer_cache.find_physical_buffer_overlaps_into(cpu_va, size, overlaps);
        let run_end_pa = cpu_va.saturating_add(size);
        for buf in overlaps.drain(..) {
            let ov_pa_start = buf.address().max(cpu_va);
            let ov_pa_end = buf.end_address().min(run_end_pa);
            if ov_pa_start >= ov_pa_end {
                continue;
            }
            let va_start = gpu_va + (ov_pa_start - cpu_va);
            let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
            let pages = ((ov_pa_end - ov_pa_start) >> 12) as usize;
            if !overlay_policy.needs_overlay(&buf) {
                let is_mapped = dst_l2[start_l1..start_l1 + pages]
                    .iter()
                    .all(|&addr| addr != 0);
                if only_needed || (is_mapped && buf.watch_gpu_divergence(queue)) {
                    *skipped_clean = true;
                    record_unoverlaid_range(
                        unoverlaid_ranges,
                        unoverlaid_overflow,
                        buf.address(),
                        buf.end_address(),
                    );
                    continue;
                }
            }
            let host_bda = buf.cached_host_bda(renderer);
            if host_bda == 0 {
                continue;
            }
            buffer_cache.expose_buffer_to_bda(&buf);
            let base_host = host_bda.wrapping_add(ov_pa_start.wrapping_sub(buf.address()));
            for p in 0..pages {
                let idx = start_l1 + p;
                dst_l2[idx] = base_host.wrapping_add((p as u64) * PAGE_SIZE);
                if let Some(mask) = dst_mask.as_deref_mut() {
                    mask[idx] = 1;
                }
            }
            stamped.push(buf);
        }
    }
}

/// Rebuilds all `BufferCache` overlays on `table` from its cached
/// `host_entries`, returning `true` if `table`'s GPU entries were rebuilt.
fn rebuild_table_overlays<R: Renderer>(
    renderer: &R,
    buffer_cache: &mut BufferCache,
    table: &mut L2Table,
    scratch_l2: &mut [u64; L1_ENTRIES],
    scratch_buffers: &mut Vec<Arc<Buffer>>,
    scratch_stamped: &mut Vec<Arc<Buffer>>,
    overlay_refs: &mut OverlayRefs,
    overlay_queue: &Arc<BdaOverlayQueue>,
    overlay_policy: WritesRawOverlayPolicy,
) -> bool {
    let might_overlap = table.min_pa < table.max_pa
        && buffer_cache.has_physical_buffer_overlap(table.min_pa, table.max_pa - table.min_pa);
    table.has_unoverlaid = false;
    table.unoverlaid_ranges.clear();
    table.unoverlaid_overflow = false;
    if !might_overlap && table.overlaid.is_empty() {
        table.hides_slabs = false;
        return false;
    }
    if !overlay_policy.writes_raw && table.overlaid.is_empty() && might_overlap {
        scratch_buffers.clear();
        let mut any_needs_overlay = false;
        'check_runs: for &(va_start, cpu_va, size, _) in &table.runs {
            if size == 0 || cpu_va == 0 {
                continue;
            }
            let before = scratch_buffers.len();
            buffer_cache.append_physical_buffer_overlaps_into(cpu_va, size, scratch_buffers);
            let run_end_pa = cpu_va.saturating_add(size);
            for buf in &scratch_buffers[before..] {
                if overlay_policy.needs_overlay(buf) {
                    any_needs_overlay = true;
                    break 'check_runs;
                }
                let ov_pa_start = buf.address().max(cpu_va);
                let ov_pa_end = buf.end_address().min(run_end_pa);
                if ov_pa_start < ov_pa_end {
                    let b_va = va_start + (ov_pa_start - cpu_va);
                    let b_l1 = ((b_va >> 12) & 0x3FFF) as usize;
                    let b_pages = ((ov_pa_end - ov_pa_start) >> 12) as usize;
                    if table.zero_host_entry_count != 0
                        && table.host_entries[b_l1..b_l1 + b_pages].contains(&0)
                    {
                        any_needs_overlay = true;
                        break 'check_runs;
                    }
                }
            }
        }
        if any_needs_overlay {
            scratch_buffers.clear();
        } else {
            let mut all_watched = true;
            for buf in scratch_buffers.drain(..) {
                if buf.watch_gpu_divergence(overlay_queue) {
                    table.has_unoverlaid = true;
                    record_unoverlaid_range(
                        &mut table.unoverlaid_ranges,
                        &mut table.unoverlaid_overflow,
                        buf.address(),
                        buf.end_address(),
                    );
                } else {
                    all_watched = false;
                    break;
                }
            }
            scratch_buffers.clear();
            if all_watched {
                table.hides_slabs = false;
                return false;
            }
            table.has_unoverlaid = false;
            table.unoverlaid_ranges.clear();
            table.unoverlaid_overflow = false;
        }
    }
    scratch_l2.copy_from_slice(&*table.host_entries);
    if might_overlap {
        stamp_buffer_overlays(
            renderer,
            buffer_cache,
            &table.runs,
            scratch_l2,
            None,
            scratch_buffers,
            scratch_stamped,
            overlay_queue,
            false,
            overlay_policy,
            &mut table.has_unoverlaid,
            &mut table.unoverlaid_ranges,
            &mut table.unoverlaid_overflow,
        );
    }
    overlay_refs.update(&mut table.overlaid, scratch_stamped, |_| true);
    table.hides_slabs = hides_host_entries(&table.host_entries, scratch_l2);
    upload_l2_diff(renderer, table, scratch_l2, false);
    true
}

/// Refreshes only the pages of `table` that map one of the sorted, disjoint
/// physical ranges in `deltas`, using their slots of `scratch_l2`. Returns
/// `(touched, skipped_clean)` where `touched` is `true` if any page overlay
/// was refreshed and `skipped_clean` is `true` if at least one clean buffer
/// in `deltas` was left unoverlaid.
///
/// Every buffer that was added, removed or changed has to be in there as a whole, so that
/// those `table` had before are either refreshed entirely or not at all.
fn refresh_overlay_deltas<R: Renderer>(
    renderer: &R,
    buffer_cache: &mut BufferCache,
    table: &mut L2Table,
    deltas: &[(u64, u64)],
    scratch_l2: &mut [u64; L1_ENTRIES],
    overlaps: &mut Vec<Arc<Buffer>>,
    stamped: &mut Vec<Arc<Buffer>>,
    dirty_spans: &mut Vec<(usize, usize)>,
    overlay_refs: &mut OverlayRefs,
    queue: &Arc<BdaOverlayQueue>,
    overlay_policy: WritesRawOverlayPolicy,
) -> (bool, bool) {
    // Only the deltas inside the table's bounding box are worth looking at.
    let first = deltas.partition_point(|&(_, end)| end <= table.min_pa);
    let last = deltas.partition_point(|&(start, _)| start < table.max_pa);
    if first >= last {
        return (false, false);
    }
    let deltas = &deltas[first..last];
    let deltas_bloom = pa_ranges_bloom(deltas);
    if (table.pa_bloom & deltas_bloom) == 0 {
        return (false, false);
    }

    let has_existing_overlay = overlaid_overlaps_deltas(&table.overlaid, deltas);

    let mut touched = false;
    let mut skipped_clean = false;
    dirty_spans.clear();
    let mut cur_dirty_start = usize::MAX;
    let mut cur_dirty_end = 0usize;
    for &(delta_start, delta_end) in deltas {
        if delta_start >= delta_end
            || (table.pa_bloom & pa_range_bloom(delta_start, delta_end)) == 0
        {
            continue;
        }
        let hi = table
            .pa_runs
            .partition_point(|&(start_pa, _, _)| start_pa < delta_end);
        for &(_, prefix_max_end, run_idx) in table.pa_runs[..hi].iter().rev() {
            if prefix_max_end <= delta_start {
                break;
            }
            let (gpu_va, cpu_va, size, kind) = table.runs[run_idx];
            let run_end_pa = cpu_va.saturating_add(size);
            if run_end_pa <= delta_start {
                continue;
            }
            // Runs and physical buffers are both page-aligned.
            let pa_start = delta_start.max(cpu_va);
            let len = delta_end.min(run_end_pa) - pa_start;
            let va_start = gpu_va + (pa_start - cpu_va);
            let start_l1 = ((va_start >> 12) & 0x3FFF) as usize;
            let end_l1 = start_l1 + (len >> 12) as usize;

            // Fast path for read-only BDA syncs when no existing overlay covers
            // this delta: if every overlapping buffer is clean (non-divergent)
            // and backed by zero-copy host slabs, register divergence watchers
            // directly without copying `scratch_l2` or scanning L2 entries.
            if !overlay_policy.writes_raw && !has_existing_overlay {
                buffer_cache.find_physical_buffer_overlaps_into(pa_start, len, overlaps);
                let mut any_needs_overlay = false;
                for buf in &*overlaps {
                    if overlay_policy.needs_overlay(buf) {
                        any_needs_overlay = true;
                        break;
                    }
                    let ov_pa_start = buf.address().max(pa_start);
                    let ov_pa_end = buf.end_address().min(pa_start + len);
                    if ov_pa_start < ov_pa_end {
                        let b_va = va_start + (ov_pa_start - pa_start);
                        let b_l1 = ((b_va >> 12) & 0x3FFF) as usize;
                        let b_pages = ((ov_pa_end - ov_pa_start) >> 12) as usize;
                        if table.zero_host_entry_count != 0
                            && table.host_entries[b_l1..b_l1 + b_pages].contains(&0)
                        {
                            any_needs_overlay = true;
                            break;
                        }
                    }
                }
                if any_needs_overlay {
                    overlaps.clear();
                } else {
                    let mut all_watched = true;
                    for buf in overlaps.drain(..) {
                        if buf.watch_gpu_divergence(queue) {
                            skipped_clean = true;
                            record_unoverlaid_range(
                                &mut table.unoverlaid_ranges,
                                &mut table.unoverlaid_overflow,
                                buf.address(),
                                buf.end_address(),
                            );
                        } else {
                            all_watched = false;
                        }
                    }
                    if all_watched {
                        continue;
                    }
                }
            }

            scratch_l2[start_l1..end_l1].copy_from_slice(&table.host_entries[start_l1..end_l1]);
            stamp_buffer_overlays(
                renderer,
                buffer_cache,
                &[(va_start, pa_start, len, kind)],
                scratch_l2,
                None,
                overlaps,
                stamped,
                queue,
                false,
                overlay_policy,
                &mut skipped_clean,
                &mut table.unoverlaid_ranges,
                &mut table.unoverlaid_overflow,
            );
            touched = true;
            for i in start_l1..end_l1 {
                table.hides_slabs |=
                    table.host_entries[i] != 0 && table.host_entries[i] != scratch_l2[i];
                if table.entries[i] != scratch_l2[i] {
                    table.entries[i] = scratch_l2[i];
                    if cur_dirty_start == usize::MAX {
                        cur_dirty_start = i;
                        cur_dirty_end = i;
                    } else if i > cur_dirty_end
                        && i - cur_dirty_end - 1 <= L2_UPLOAD_MAX_GAP_ENTRIES
                    {
                        cur_dirty_end = i;
                    } else {
                        dirty_spans.push((cur_dirty_start, cur_dirty_end));
                        cur_dirty_start = i;
                        cur_dirty_end = i;
                    }
                }
            }
        }
    }
    // Buffers outside of the deltas may have been left out before.
    table.has_unoverlaid |= skipped_clean;
    if has_existing_overlay || !stamped.is_empty() {
        overlay_refs.update(&mut table.overlaid, stamped, |overlay| {
            let next = deltas.partition_point(|&(_, end)| end <= overlay.start_pa);
            deltas
                .get(next)
                .is_some_and(|&(start, _)| start < overlay.end_pa)
        });
    }
    if cur_dirty_start != usize::MAX {
        if dirty_spans.is_empty() {
            let slice = &table.entries[cur_dirty_start..=cur_dirty_end];
            renderer.set_buffer_data(
                table.handle,
                (cur_dirty_start * 8) as i32,
                as_u8_slice(slice),
            );
        } else {
            dirty_spans.push((cur_dirty_start, cur_dirty_end));
            flush_l2_dirty_spans(renderer, table, dirty_spans);
        }
    }
    (touched, skipped_clean)
}

/// Coalesces overlapping/nearby inclusive L2 entry spans (gap `<= L2_UPLOAD_MAX_GAP_ENTRIES`)
/// and uploads each resulting span to `table.handle`.
fn flush_l2_dirty_spans<R: Renderer>(
    renderer: &R,
    table: &L2Table,
    dirty_spans: &mut [(usize, usize)],
) {
    if dirty_spans.is_empty() {
        return;
    }
    if !dirty_spans.is_sorted_by_key(|&(s, _)| s) {
        dirty_spans.sort_unstable_by_key(|&(s, _)| s);
    }
    let mut cur = dirty_spans[0];
    for &(s, e) in &dirty_spans[1..] {
        if s <= cur.1.saturating_add(1 + L2_UPLOAD_MAX_GAP_ENTRIES) {
            cur.1 = cur.1.max(e);
        } else {
            let slice = &table.entries[cur.0..=cur.1];
            renderer.set_buffer_data(table.handle, (cur.0 * 8) as i32, as_u8_slice(slice));
            cur = (s, e);
        }
    }
    let slice = &table.entries[cur.0..=cur.1];
    renderer.set_buffer_data(table.handle, (cur.0 * 8) as i32, as_u8_slice(slice));
}

/// Updates `table.entries[range_start..range_end]` from `scratch_l2` and
/// uploads changed spans, splitting whenever a clean gap exceeds
/// [`L2_UPLOAD_MAX_GAP_ENTRIES`] (`64` entries = `512 B`).
fn upload_l2_diff_range<R: Renderer>(
    renderer: &R,
    table: &mut L2Table,
    scratch_l2: &[u64; L1_ENTRIES],
    range_start: usize,
    range_end: usize,
) {
    let mut cur_start = usize::MAX;
    let mut cur_end = 0usize;
    for idx in range_start..range_end {
        if table.entries[idx] != scratch_l2[idx] {
            table.entries[idx] = scratch_l2[idx];
            if cur_start == usize::MAX {
                cur_start = idx;
                cur_end = idx;
            } else if idx - cur_end - 1 <= L2_UPLOAD_MAX_GAP_ENTRIES {
                cur_end = idx;
            } else {
                let slice = &table.entries[cur_start..=cur_end];
                renderer.set_buffer_data(table.handle, (cur_start * 8) as i32, as_u8_slice(slice));
                cur_start = idx;
                cur_end = idx;
            }
        }
    }
    if cur_start != usize::MAX {
        let slice = &table.entries[cur_start..=cur_end];
        renderer.set_buffer_data(table.handle, (cur_start * 8) as i32, as_u8_slice(slice));
    }
}

/// Uploads the changed spans (or entire table if newly created) of `scratch_l2`
/// into `table`'s GPU buffer.
fn upload_l2_diff<R: Renderer>(
    renderer: &R,
    table: &mut L2Table,
    scratch_l2: &[u64; L1_ENTRIES],
    newly_created: bool,
) {
    if newly_created {
        table.entries.copy_from_slice(scratch_l2);
        renderer.set_buffer_data(table.handle, 0, as_u8_slice(&*table.entries));
        return;
    }
    upload_l2_diff_range(renderer, table, scratch_l2, 0, L1_ENTRIES);
}

/// Maximum disjoint changed L1 windows handled incrementally per L0 slot.
const MAX_INCREMENTAL_L0_WINDOWS: usize = 4;
/// Maximum total changed L1 pages handled incrementally (`3/4` of L1).
const MAX_INCREMENTAL_L0_PAGES: usize = (L1_ENTRIES * 3) / 4;

/// Result of diffing an existing L0 table's old vs new sorted mapped runs.
struct IncrementalL0Diff {
    windows: [(usize, usize); MAX_INCREMENTAL_L0_WINDOWS],
    window_count: usize,
    old_min_pa: u64,
    old_max_pa: u64,
    new_min_pa: u64,
    new_max_pa: u64,
    old_subruns: Vec<(u64, u64, u64, u8)>,
    new_subruns: Vec<(u64, u64, u64, u8)>,
}

/// Returns `true` if any page of `runs` strictly outside all `windows`
/// (sorted, disjoint `[l1_start, l1_end)` windows in `l0`) maps a physical
/// address overlapping `[pa_start, pa_end)`.
fn run_outside_windows_overlaps_pa(
    runs: &[(u64, u64, u64, u8)],
    pa_runs: &[(u64, u64, usize)],
    pa_bloom: u64,
    l0: usize,
    windows: &[(usize, usize)],
    pa_start: u64,
    pa_end: u64,
) -> bool {
    if (pa_bloom & pa_range_bloom(pa_start, pa_end)) == 0 {
        return false;
    }
    let l0_base_va = (l0 as u64) << 26;
    let hi = pa_runs.partition_point(|&(start_pa, _, _)| start_pa < pa_end);
    for &(_, prefix_max_end, run_idx) in pa_runs[..hi].iter().rev() {
        if prefix_max_end <= pa_start {
            break;
        }
        let (va, pa, len, _) = runs[run_idx];
        if pa == 0 || len == 0 || pa.saturating_add(len) <= pa_start {
            continue;
        }
        let run_end = va.saturating_add(len);
        let mut cur_va = va;
        for &(w_start, w_end) in windows {
            let win_start_va = l0_base_va + (w_start as u64) * PAGE_SIZE;
            let win_end_va = l0_base_va + (w_end as u64) * PAGE_SIZE;
            if win_end_va <= cur_va {
                continue;
            }
            if win_start_va >= run_end {
                break;
            }
            if cur_va < win_start_va {
                let seg_len = win_start_va - cur_va;
                let seg_pa = pa.wrapping_add(cur_va - va);
                if seg_pa < pa_end && seg_pa.saturating_add(seg_len) > pa_start {
                    return true;
                }
            }
            cur_va = cur_va.max(win_end_va);
            if cur_va >= run_end {
                break;
            }
        }
        if cur_va < run_end {
            let seg_len = run_end - cur_va;
            let seg_pa = pa.wrapping_add(cur_va - va);
            if seg_pa < pa_end && seg_pa.saturating_add(seg_len) > pa_start {
                return true;
            }
        }
    }
    false
}

/// Per-dirty-L0 build plan carried from Step 1a through Step 1b and Step 1c.
struct DirtyL0Plan {
    l0: usize,
    newly_created: bool,
    has_bda_eligible_run: bool,
    incremental: Option<IncrementalL0Diff>,
}

/// Clips `runs` to the union of sorted, disjoint L1 page `windows` inside
/// slot `l0`, returning `(clipped_runs, min_pa, max_pa)` in ascending VA order.
fn clip_runs_to_l1_windows(
    runs: &[(u64, u64, u64, u8)],
    l0: usize,
    windows: &[(usize, usize)],
) -> (Vec<(u64, u64, u64, u8)>, u64, u64) {
    let l0_base_va = (l0 as u64) << 26;
    let mut out = Vec::new();
    let mut min_pa = u64::MAX;
    let mut max_pa = 0u64;
    for &(va, pa, len, kind) in runs {
        let run_end = va.saturating_add(len);
        for &(w_start, w_end) in windows {
            let win_start = l0_base_va + (w_start as u64) * PAGE_SIZE;
            let win_end = l0_base_va + (w_end as u64) * PAGE_SIZE;
            if run_end <= win_start {
                break;
            }
            if va >= win_end {
                continue;
            }
            let c_start = va.max(win_start);
            let c_end = run_end.min(win_end);
            let c_len = c_end.saturating_sub(c_start);
            if c_len == 0 {
                continue;
            }
            let c_pa = if pa == 0 {
                0
            } else {
                let p = pa.wrapping_add(c_start - va);
                min_pa = min_pa.min(p);
                max_pa = max_pa.max(p.saturating_add(c_len));
                p
            };
            out.push((c_start, c_pa, c_len, kind));
        }
    }
    (out, min_pa, max_pa)
}

/// Computes up to [`MAX_INCREMENTAL_L0_WINDOWS`] (`4`) sorted, disjoint L1
/// page windows covering every page whose `(pa, kind)` mapping differs
/// between `old_runs` and `new_runs`, and all of the sorted, disjoint
/// `freed_windows`, whose pages need another address in any case.
///
/// Returns `None` to fall back to a full L0 rebuild if total changed pages
/// exceed `3/4` of L1 (`12,288` pages) or runs are not strictly ordered and
/// page-aligned within `l0`.
fn diff_l0_runs(
    l0: usize,
    old_runs: &[(u64, u64, u64, u8)],
    new_runs: &[(u64, u64, u64, u8)],
    freed_windows: &[(usize, usize)],
) -> Option<IncrementalL0Diff> {
    let l0_base_va = (l0 as u64) << 26;
    let l0_end_va = l0_base_va + (L1_ENTRIES as u64) * PAGE_SIZE;
    let mut prefix = 0usize;
    while prefix < old_runs.len() && prefix < new_runs.len() && old_runs[prefix] == new_runs[prefix]
    {
        prefix += 1;
    }
    let mut old_tail = old_runs.len();
    let mut new_tail = new_runs.len();
    while old_tail > prefix && new_tail > prefix {
        if old_runs[old_tail - 1] != new_runs[new_tail - 1] {
            break;
        }
        old_tail -= 1;
        new_tail -= 1;
    }
    let old_mid = &old_runs[prefix..old_tail];
    let new_mid = &new_runs[prefix..new_tail];
    if old_mid.is_empty() && new_mid.is_empty() && freed_windows.is_empty() {
        return None;
    }
    let valid_slice = |slice: &[(u64, u64, u64, u8)]| -> bool {
        let mut prev_end = l0_base_va;
        for &(va, _, len, _) in slice {
            if len == 0
                || (va & (PAGE_SIZE - 1)) != 0
                || (len & (PAGE_SIZE - 1)) != 0
                || va < prev_end
            {
                return false;
            }
            let Some(end) = va.checked_add(len) else {
                return false;
            };
            if end > l0_end_va {
                return false;
            }
            prev_end = end;
        }
        true
    };
    if !valid_slice(old_mid) || !valid_slice(new_mid) {
        return None;
    }
    let mut raw_windows: Vec<(usize, usize)> = Vec::new();
    let mut oi = 0usize;
    let mut ni = 0usize;
    let mut va = match (old_mid.first(), new_mid.first()) {
        (Some(&(ova, ..)), Some(&(nva, ..))) => ova.min(nva),
        (Some(&(ova, ..)), None) => ova,
        (None, Some(&(nva, ..))) => nva,
        (None, None) => l0_end_va,
    };
    while oi < old_mid.len() || ni < new_mid.len() {
        while oi < old_mid.len() && old_mid[oi].0 + old_mid[oi].2 <= va {
            oi += 1;
        }
        while ni < new_mid.len() && new_mid[ni].0 + new_mid[ni].2 <= va {
            ni += 1;
        }
        if oi >= old_mid.len() && ni >= new_mid.len() {
            break;
        }
        let o_covers = oi < old_mid.len() && old_mid[oi].0 <= va;
        let n_covers = ni < new_mid.len() && new_mid[ni].0 <= va;
        if !o_covers && !n_covers {
            va = match (old_mid.get(oi), new_mid.get(ni)) {
                (Some(&(ova, ..)), Some(&(nva, ..))) => ova.min(nva),
                (Some(&(ova, ..)), None) => ova,
                (None, Some(&(nva, ..))) => nva,
                (None, None) => break,
            };
            continue;
        }
        let (o_state, o_limit) = if o_covers {
            let (ova, opa, olen, ok) = old_mid[oi];
            let cur_pa = if opa == 0 {
                0
            } else {
                opa.wrapping_add(va - ova)
            };
            (Some((cur_pa, ok)), ova + olen)
        } else {
            (None, old_mid.get(oi).map_or(l0_end_va, |&(ova, ..)| ova))
        };
        let (n_state, n_limit) = if n_covers {
            let (nva, npa, nlen, nk) = new_mid[ni];
            let cur_pa = if npa == 0 {
                0
            } else {
                npa.wrapping_add(va - nva)
            };
            (Some((cur_pa, nk)), nva + nlen)
        } else {
            (None, new_mid.get(ni).map_or(l0_end_va, |&(nva, ..)| nva))
        };
        let step_end = o_limit.min(n_limit);
        if step_end <= va {
            return None;
        }
        if o_state != n_state {
            let w_start = ((va - l0_base_va) >> 12) as usize;
            let w_end = ((step_end - l0_base_va) >> 12) as usize;
            if w_end > L1_ENTRIES || w_start >= w_end {
                return None;
            }
            if let Some(last) = raw_windows.last_mut() {
                if w_start <= last.1 {
                    last.1 = last.1.max(w_end);
                } else {
                    raw_windows.push((w_start, w_end));
                }
            } else {
                raw_windows.push((w_start, w_end));
            }
        }
        va = step_end;
    }
    if !freed_windows.is_empty() {
        raw_windows.extend_from_slice(freed_windows);
        merge_ranges(&mut raw_windows);
    }
    if raw_windows.is_empty() {
        return None;
    }
    // Fold closest gaps down to at most `MAX_INCREMENTAL_L0_WINDOWS` (4)
    // windows, then verify total covered pages <= `3/4` of L1.
    while raw_windows.len() > MAX_INCREMENTAL_L0_WINDOWS {
        let mut best_i = 0usize;
        let mut best_gap = usize::MAX;
        for i in 0..raw_windows.len() - 1 {
            let gap = raw_windows[i + 1].0.saturating_sub(raw_windows[i].1);
            if gap < best_gap {
                best_gap = gap;
                best_i = i;
            }
        }
        raw_windows[best_i].1 = raw_windows[best_i + 1].1;
        raw_windows.remove(best_i + 1);
    }
    let total_pages: usize = raw_windows.iter().map(|&(s, e)| e - s).sum();
    if total_pages == 0 || total_pages > MAX_INCREMENTAL_L0_PAGES {
        return None;
    }
    let mut windows = [(0usize, 0usize); MAX_INCREMENTAL_L0_WINDOWS];
    let window_count = raw_windows.len();
    windows[..window_count].copy_from_slice(&raw_windows);
    // All changed pages are in those runs, but freed ones may be anywhere.
    let (old_clipped, new_clipped) = if freed_windows.is_empty() {
        (old_mid, new_mid)
    } else {
        (old_runs, new_runs)
    };
    let (old_subruns, old_min_pa, old_max_pa) =
        clip_runs_to_l1_windows(old_clipped, l0, &windows[..window_count]);
    let (new_subruns, new_min_pa, new_max_pa) =
        clip_runs_to_l1_windows(new_clipped, l0, &windows[..window_count]);
    Some(IncrementalL0Diff {
        windows,
        window_count,
        old_min_pa,
        old_max_pa,
        new_min_pa,
        new_max_pa,
        old_subruns,
        new_subruns,
    })
}

/// Per-slab resolution state cached across contiguous pages in Step 1c.
#[derive(Clone, Copy)]
enum CachedSlabState {
    Imported(u64),
    #[cfg(target_os = "linux")]
    SkippedAllHole,
    Failed,
}

/// Returns `true` on Linux when `slab_idx` is 100% unallocated sparse holes
/// (`!backing_range_has_data`) and should be skipped instead of pinned into
/// `Shmem` (`kind_raw != Pitch` or `MemAvailable < 2.5 GiB`).
#[cfg(target_os = "linux")]
#[inline]
fn should_skip_linux_all_hole_slab(
    phys: &dyn PhysicalMemoryOps,
    backing_size: usize,
    slab_idx: usize,
    kind_raw: u8,
    avail_mem_bytes: u64,
) -> bool {
    let skip_eligible = kind_raw != PteKind::Pitch as u8
        || (avail_mem_bytes > 0 && avail_mem_bytes < LINUX_HOLE_SKIP_PITCH_MEM_FLOOR_BYTES);
    if !skip_eligible {
        return false;
    }
    let Some(slab_off) = slab_idx.checked_mul(HOST_SLAB_BYTES) else {
        return false;
    };
    if slab_off >= backing_size {
        return false;
    }
    let slab_len = (backing_size - slab_off).min(HOST_SLAB_BYTES);
    !phys.backing_range_has_data(slab_off as u64, slab_len)
}

/// Returns `true` on Linux when `[slab_off, slab_off + slab_len)` contains any
/// sparse hole and live host `MemAvailable` is below the 1.5 GiB hard safety floor.
#[cfg(target_os = "linux")]
#[inline]
fn linux_sparse_slab_mem_blocked(
    phys: &dyn PhysicalMemoryOps,
    slab_off: usize,
    slab_len: usize,
) -> bool {
    if !phys.backing_range_has_hole(slab_off as u64, slab_len) {
        return false;
    }
    let avail = ryujinx_common::system_interop::available_physical_memory_bytes();
    avail > 0 && avail < LINUX_SPARSE_SLAB_HARD_MEM_FLOOR_BYTES
}

/// Registers write-only `MemoryTracking` handles over skipped 100%-all-hole
/// Linux ranges in `l0` so guest CPU writes lazily wake up `BdaPageTable::sync`
/// to import only the newly populated slab(s).
#[cfg(target_os = "linux")]
fn arm_hole_write_watches(
    phys: &dyn PhysicalMemoryOps,
    l0: usize,
    skipped_hole_ranges: &mut Vec<(u64, u64)>,
    skipped_pa_ranges: &mut Vec<(u64, u64)>,
    hole_slab_dirty_gen: &Arc<std::sync::atomic::AtomicU64>,
    dirty_hole_l0s: &Arc<parking_lot::Mutex<Vec<usize>>>,
    out_handles: &mut Vec<ryujinx_memory::tracking::RegionHandle>,
) {
    out_handles.clear();
    if skipped_hole_ranges.is_empty() {
        return;
    }
    merge_ranges(skipped_hole_ranges);
    for &(start, end) in skipped_hole_ranges.iter() {
        let len = end.saturating_sub(start);
        if len == 0 {
            continue;
        }
        if let Some(handle) = phys.begin_hole_write_tracking(start, len) {
            let dirty_gen = Arc::clone(hole_slab_dirty_gen);
            let dirty_l0s = Arc::clone(dirty_hole_l0s);
            let fired = std::sync::atomic::AtomicBool::new(false);
            handle.register_dirty_event(Box::new(move || {
                if !fired.swap(true, std::sync::atomic::Ordering::AcqRel) {
                    {
                        let mut list = dirty_l0s.lock();
                        if !list.contains(&l0) {
                            list.push(l0);
                        }
                    }
                    dirty_gen.fetch_add(1, std::sync::atomic::Ordering::Release);
                    LINUX_HOLE_SLAB_DIRTY_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                }
            }));
            handle.reprotect(false);
            out_handles.push(handle);
        }
    }
    // Close the TOCTOU window between `backing_range_has_data == false` and
    // `handle.reprotect(false)` (`mprotect(PROT_READ)`): if a guest CPU write
    // populated a skipped slab before the write-watch armed, wake `l0` on the
    // next sync.
    if !out_handles.is_empty() && !skipped_pa_ranges.is_empty() {
        merge_ranges(skipped_pa_ranges);
        for &(pa_start, pa_end) in skipped_pa_ranges.iter() {
            if pa_end <= pa_start {
                continue;
            }
            let first_slab = (pa_start as usize) / HOST_SLAB_BYTES;
            let last_slab = ((pa_end - 1) as usize) / HOST_SLAB_BYTES;
            for slab in first_slab..=last_slab.min(LINUX_SKIPPED_HOLE_MAX_SLABS - 1) {
                let word = slab / 64;
                let bit = 1u64 << (slab % 64);
                LINUX_SKIPPED_HOLE_SLAB_BITS[word]
                    .fetch_or(bit, std::sync::atomic::Ordering::Release);
            }
        }
        LINUX_SKIPPED_HOLE_SLAB_ACTIVE.store(true, std::sync::atomic::Ordering::Release);
        let raced = skipped_pa_ranges.iter().any(|&(pa_start, pa_end)| {
            let pa_len = usize::try_from(pa_end.saturating_sub(pa_start)).unwrap_or(0);
            pa_len > 0 && phys.backing_range_has_data(pa_start, pa_len)
        });
        if raced {
            {
                let mut list = dirty_hole_l0s.lock();
                if !list.contains(&l0) {
                    list.push(l0);
                }
            }
            hole_slab_dirty_gen.fetch_add(1, std::sync::atomic::Ordering::Release);
            LINUX_HOLE_SLAB_DIRTY_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Outcome of importing a single DRAM slab on a worker thread.
#[derive(Clone)]
enum SlabImportOutcome {
    /// Successfully imported with an address other than `0`.
    Imported(HostSlab),
    /// Buffer handle was created, but its BDA resolved to `0` and must be deleted.
    ZeroBda(HostSlab),
    /// `create_buffer_from_host_memory` returned `BufferHandle::NULL`.
    Failed,
}

/// Collects sorted, merged PA intervals in `runs` (within `[min_pa, max_pa)`)
/// that will be overlaid by `BufferCache` in Pass 1 (`overlay_policy.needs_overlay(buf)`).
fn collect_overlaid_pa_ranges(
    runs: &[(u64, u64, u64, u8)],
    min_pa: u64,
    max_pa: u64,
    buffer_cache: &BufferCache,
    overlay_policy: WritesRawOverlayPolicy,
    scratch_buffers: &mut Vec<Arc<Buffer>>,
    out: &mut Vec<(u64, u64)>,
) {
    out.clear();
    if min_pa >= max_pa || !buffer_cache.has_physical_buffer_overlap(min_pa, max_pa - min_pa) {
        return;
    }
    for &(_, cpu_va, size, _) in runs {
        if size == 0 || cpu_va == 0 {
            continue;
        }
        buffer_cache.find_physical_buffer_overlaps_into(cpu_va, size, scratch_buffers);
        let run_end_pa = cpu_va.saturating_add(size);
        for buf in scratch_buffers.drain(..) {
            if !overlay_policy.needs_overlay(&buf) {
                continue;
            }
            let ov_start = buf.address().max(cpu_va);
            let ov_end = buf.end_address().min(run_end_pa);
            if ov_start < ov_end {
                out.push((ov_start, ov_end));
            }
        }
    }
    if out.len() > 1 {
        merge_ranges(out);
    }
}

/// Advances `cursor` past ranges ending at or before `cva`, returning `Some(next_p)`
/// when `cva` falls inside the active skipped range.
#[inline]
fn skip_sorted_range(
    ranges: &[(u64, u64)],
    cursor: &mut usize,
    cva: u64,
    cpu_va_start: u64,
    run_end_cva: u64,
    cur_p: usize,
) -> Option<usize> {
    while *cursor < ranges.len() && ranges[*cursor].1 <= cva {
        *cursor += 1;
    }
    if *cursor < ranges.len() && cva >= ranges[*cursor].0 {
        let skip_end = ranges[*cursor].1.min(run_end_cva);
        let next_p = ((skip_end.saturating_sub(cpu_va_start) + PAGE_SIZE - 1) >> 12) as usize;
        return Some(next_p.max(cur_p + 1));
    }
    None
}

/// Scans `active_dirty_l0` and returns the sorted, deduplicated indices of all
/// host DRAM slabs needed for non-overlaid, non-texture pages not yet in `host_slabs`.
#[allow(clippy::too_many_arguments)]
fn collect_missing_host_slabs(
    active_dirty_l0: &[DirtyL0Plan],
    l2_tables: &HashMap<usize, L2Table>,
    buffer_cache: &BufferCache,
    phys: &dyn PhysicalMemoryOps,
    backing_size: usize,
    host_slabs: &HostSlabsMut<'_>,
    large_bl_slice: &[(u64, u64)],
    overlay_policy: WritesRawOverlayPolicy,
    scratch_buffers: &mut Vec<Arc<Buffer>>,
    #[cfg(target_os = "linux")] avail_mem_bytes: u64,
    #[cfg(target_os = "linux")] mut cold_candidates: Option<&mut HashSet<usize>>,
    #[cfg(target_os = "linux")] mut cold_skipped: Option<&mut HashSet<usize>>,
) -> Vec<usize> {
    let mut missing: Vec<usize> = Vec::new();
    let mut overlaid_pa: Vec<(u64, u64)> = Vec::new();
    for plan in active_dirty_l0 {
        if !plan.has_bda_eligible_run {
            continue;
        }
        let Some(table) = l2_tables.get(&plan.l0) else {
            continue;
        };
        let (scan_runs, min_pa, max_pa): (&[(u64, u64, u64, u8)], u64, u64) =
            if let Some(ref diff) = plan.incremental {
                (&diff.new_subruns, diff.new_min_pa, diff.new_max_pa)
            } else {
                (&table.runs, table.min_pa, table.max_pa)
            };
        collect_overlaid_pa_ranges(
            scan_runs,
            min_pa,
            max_pa,
            buffer_cache,
            overlay_policy,
            scratch_buffers,
            &mut overlaid_pa,
        );
        for &(_, cpu_va_start, len, kind_raw) in scan_runs {
            if !is_bda_eligible_kind(kind_raw) || cpu_va_start == 0 || !phys.is_mapped(cpu_va_start)
            {
                continue;
            }
            let mut last_slab = usize::MAX;
            let pages = (len >> 12) as usize;
            let run_end_cva = cpu_va_start.saturating_add(len);
            let mut bl_idx = large_bl_slice.partition_point(|&(_, e)| e <= cpu_va_start);
            let mut overlay_pos = overlaid_pa.partition_point(|&(_, e)| e <= cpu_va_start);
            let mut p = 0usize;
            while p < pages {
                let cva = cpu_va_start.wrapping_add((p as u64) * PAGE_SIZE);
                if let Some(next_p) = skip_sorted_range(
                    &overlaid_pa,
                    &mut overlay_pos,
                    cva,
                    cpu_va_start,
                    run_end_cva,
                    p,
                ) {
                    p = next_p;
                    continue;
                }
                if let Some(next_p) = skip_sorted_range(
                    large_bl_slice,
                    &mut bl_idx,
                    cva,
                    cpu_va_start,
                    run_end_cva,
                    p,
                ) {
                    p = next_p;
                    continue;
                }
                let mut limit_cva = run_end_cva;
                if overlay_pos < overlaid_pa.len() {
                    limit_cva = limit_cva.min(overlaid_pa[overlay_pos].0);
                }
                if bl_idx < large_bl_slice.len() {
                    limit_cva = limit_cva.min(large_bl_slice[bl_idx].0);
                }
                let avail_bytes = limit_cva.saturating_sub(cva).max(PAGE_SIZE);
                let (dram_pa, contig_bytes) = if let Some((pa, contig)) =
                    phys.translate_contiguous_backing_run(cva, avail_bytes)
                {
                    (pa, contig)
                } else if let Some(pa) = phys.translate_to_backing_pa(cva) {
                    (pa, PAGE_SIZE)
                } else {
                    p += 1;
                    continue;
                };
                let slab_idx = (dram_pa as usize) / HOST_SLAB_BYTES;
                let in_slab = (dram_pa as usize) % HOST_SLAB_BYTES;
                let rem_in_slab = (HOST_SLAB_BYTES - in_slab) as u64;
                let step_bytes = contig_bytes.min(rem_in_slab).min(avail_bytes);
                let step_pages = ((step_bytes >> 12) as usize).max(1).min(pages - p);
                if slab_idx != last_slab {
                    last_slab = slab_idx;
                    if !host_slabs.contains_slab(slab_idx)
                        && slab_idx
                            .checked_mul(HOST_SLAB_BYTES)
                            .is_some_and(|off| off < backing_size)
                    {
                        #[cfg(target_os = "linux")]
                        {
                            if let Some(cands) = cold_candidates.as_deref_mut() {
                                cands.insert(slab_idx);
                            }
                            if should_skip_linux_all_hole_slab(
                                phys,
                                backing_size,
                                slab_idx,
                                kind_raw,
                                avail_mem_bytes,
                            ) {
                                if let Some(skipped) = cold_skipped.as_deref_mut() {
                                    skipped.insert(slab_idx);
                                }
                                p += step_pages;
                                continue;
                            }
                        }
                        missing.push(slab_idx);
                    }
                }
                p += step_pages;
            }
        }
    }
    missing.sort_unstable();
    missing.dedup();
    missing
}

/// Commits and imports one DRAM slab, possibly on a worker thread. Returns `None` for
/// out-of-range or uncommitted slabs that should be skipped without disabling
/// host-memory import globally.
fn import_single_host_slab<R: Renderer>(
    renderer: &R,
    phys: &dyn PhysicalMemoryOps,
    backing_base: usize,
    backing_size: usize,
    slab_idx: usize,
) -> Option<SlabImportOutcome> {
    let slab_off = slab_idx.checked_mul(HOST_SLAB_BYTES)?;
    if slab_off >= backing_size {
        return None;
    }
    let slab_len = (backing_size - slab_off).min(HOST_SLAB_BYTES);
    let slab_len_i32 = i32::try_from(slab_len).ok()?;
    let host_ptr = backing_base.checked_add(slab_off)?;
    #[cfg(target_os = "linux")]
    if linux_sparse_slab_mem_blocked(phys, slab_off, slab_len) {
        return None;
    }
    if !phys.commit_backing_range(slab_off, slab_len) {
        return None;
    }
    let handle = renderer.create_buffer_from_host_memory(host_ptr, slab_len_i32);
    if handle == BufferHandle::NULL {
        // Nothing was imported that the GPU could use.
        phys.release_backing_range(slab_off, slab_len);
        return Some(SlabImportOutcome::Failed);
    }
    let slab = HostSlab {
        handle,
        address: renderer.get_buffer_device_address(handle),
        pin: BackingPin {
            memory: phys.downgrade(),
            offset: slab_off,
            len: slab_len,
        },
    };
    Some(if slab.address == 0 {
        SlabImportOutcome::ZeroBda(slab)
    } else {
        SlabImportOutcome::Imported(slab)
    })
}

/// Applies sorted worker [`SlabImportOutcome`]s to `host_slabs` on the caller thread.
/// Returns `true` if any worker outcome failed or returned a zero BDA.
fn apply_slab_import_outcomes<R: Renderer>(
    renderer: &R,
    host_slabs: &mut HostSlabsMut<'_>,
    checked: &mut bool,
    supported: &mut bool,
    mut outcomes: Vec<(usize, SlabImportOutcome)>,
) -> bool {
    let was_supported = *checked && *supported;
    outcomes.sort_unstable_by_key(|&(slab_idx, _)| slab_idx);
    let mut any_failed = false;
    let mut any_succeeded = false;
    for (slab_idx, outcome) in outcomes {
        *checked = true;
        match outcome {
            SlabImportOutcome::Imported(slab) => {
                any_succeeded = true;
                host_slabs.insert_slab(renderer, slab_idx, slab);
            }
            SlabImportOutcome::ZeroBda(slab) => {
                any_failed = true;
                host_slabs.delete_slab(renderer, &slab);
            }
            SlabImportOutcome::Failed => {
                any_failed = true;
            }
        }
    }
    // Only mark host-pointer import permanently unsupported if it has never
    // been confirmed to work. Once confirmed supported (or another slab in this
    // batch succeeded), a transient slab import failure must not permanently
    // disable zero-copy for the remainder of the session.
    if any_succeeded {
        *supported = true;
    } else if any_failed && !was_supported {
        *supported = false;
    }
    any_failed
}

/// Imports `slab_indices` into `host_slabs` in parallel across worker threads,
/// inserting results in deterministic ascending `slab_idx` order on the caller thread.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn ensure_host_slabs_parallel<R: Renderer>(
    renderer: &R,
    phys: &dyn PhysicalMemoryOps,
    backing_base: usize,
    backing_size: usize,
    host_slabs: &mut HashMap<usize, HostSlab>,
    checked: &mut bool,
    supported: &mut bool,
    slab_indices: &[usize],
) {
    let mut view = HostSlabsMut::Local {
        slabs: host_slabs,
        pending_unpins: &mut PendingUnpins::default(),
    };
    ensure_host_slabs_parallel_in(
        renderer,
        phys,
        backing_base,
        backing_size,
        &mut view,
        checked,
        supported,
        slab_indices,
    );
}

/// Shared/local implementation of parallel host DRAM slab import.
#[allow(clippy::too_many_arguments)]
fn ensure_host_slabs_parallel_in<R: Renderer>(
    renderer: &R,
    phys: &dyn PhysicalMemoryOps,
    backing_base: usize,
    backing_size: usize,
    host_slabs: &mut HostSlabsMut<'_>,
    checked: &mut bool,
    supported: &mut bool,
    slab_indices: &[usize],
) {
    if slab_indices.is_empty() || (*checked && !*supported) {
        return;
    }
    #[cfg(windows)]
    let max_workers =
        if renderer.get_capabilities().maximum_gpu_memory > PARALLEL_SLAB_IMPORT_HIGH_VRAM_BYTES {
            PARALLEL_SLAB_IMPORT_MAX_WORKERS_HIGH_VRAM
        } else {
            PARALLEL_SLAB_IMPORT_MAX_WORKERS
        };
    #[cfg(not(windows))]
    let max_workers = PARALLEL_SLAB_IMPORT_MAX_WORKERS;
    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(max_workers)
        .min(slab_indices.len());
    if workers <= 1 || slab_indices.len() < PARALLEL_SLAB_IMPORT_MIN {
        for &slab_idx in slab_indices {
            let _ = ensure_host_slab_in(
                renderer,
                phys,
                backing_base,
                backing_size,
                host_slabs,
                checked,
                supported,
                slab_idx,
            );
            if *checked && !*supported {
                break;
            }
        }
        return;
    }

    let was_supported = *checked && *supported;
    let next_pos = std::sync::atomic::AtomicUsize::new(0);
    let aborted = std::sync::atomic::AtomicBool::new(false);
    let mut per_worker: Vec<Vec<(usize, SlabImportOutcome)>> = vec![Vec::new(); workers];

    std::thread::scope(|scope| {
        for bucket in &mut per_worker {
            let next_pos = &next_pos;
            let aborted = &aborted;
            scope.spawn(move || {
                while !aborted.load(std::sync::atomic::Ordering::Acquire) {
                    let pos = next_pos.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&slab_idx) = slab_indices.get(pos) else {
                        break;
                    };
                    let Some(outcome) = import_single_host_slab(
                        renderer,
                        phys,
                        backing_base,
                        backing_size,
                        slab_idx,
                    ) else {
                        continue;
                    };
                    // Once host-pointer import is confirmed supported, a single
                    // transient slab failure must not abort peer workers or
                    // serialize the remaining slab imports on the main thread.
                    let stop =
                        !was_supported && !matches!(outcome, SlabImportOutcome::Imported(..));
                    bucket.push((slab_idx, outcome));
                    if stop {
                        aborted.store(true, std::sync::atomic::Ordering::Release);
                        break;
                    }
                }
            });
        }
    });

    let mut outcomes: Vec<(usize, SlabImportOutcome)> = Vec::with_capacity(slab_indices.len());
    for batch in per_worker {
        outcomes.extend(batch);
    }
    let any_failed = apply_slab_import_outcomes(renderer, host_slabs, checked, supported, outcomes);
    if !was_supported
        && (any_failed || aborted.load(std::sync::atomic::Ordering::Acquire))
        && *supported
    {
        for &slab_idx in slab_indices {
            if host_slabs.contains_slab(slab_idx) {
                continue;
            }
            let _ = ensure_host_slab_in(
                renderer,
                phys,
                backing_base,
                backing_size,
                host_slabs,
                checked,
                supported,
                slab_idx,
            );
            if *checked && !*supported {
                break;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn ensure_host_slab<R: Renderer>(
    renderer: &R,
    phys: &dyn PhysicalMemoryOps,
    backing_base: usize,
    backing_size: usize,
    host_slabs: &mut HashMap<usize, HostSlab>,
    checked: &mut bool,
    supported: &mut bool,
    slab_idx: usize,
) -> Option<u64> {
    let mut view = HostSlabsMut::Local {
        slabs: host_slabs,
        pending_unpins: &mut PendingUnpins::default(),
    };
    ensure_host_slab_in(
        renderer,
        phys,
        backing_base,
        backing_size,
        &mut view,
        checked,
        supported,
        slab_idx,
    )
}

#[allow(clippy::too_many_arguments)]
fn ensure_host_slab_in<R: Renderer>(
    renderer: &R,
    phys: &dyn PhysicalMemoryOps,
    backing_base: usize,
    backing_size: usize,
    host_slabs: &mut HostSlabsMut<'_>,
    checked: &mut bool,
    supported: &mut bool,
    slab_idx: usize,
) -> Option<u64> {
    if let Some(bda) = host_slabs.slab_address(slab_idx) {
        return Some(bda);
    }
    if *checked && !*supported {
        return None;
    }
    let outcome = import_single_host_slab(renderer, phys, backing_base, backing_size, slab_idx)?;
    let outcomes = vec![(slab_idx, outcome)];
    apply_slab_import_outcomes(renderer, host_slabs, checked, supported, outcomes);
    host_slabs.slab_address(slab_idx)
}

#[inline]
fn as_u8_slice(words: &[u64]) -> &[u8] {
    // SAFETY: `u64` has no padding or invalid bit patterns; lifetime matches `words`.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use ryujinx_graphics_gal::enums::CounterType;
    use ryujinx_graphics_gal::traits::{
        BackendRenderer, GraphicsDebugLevel, ShaderInfo, ShaderSource,
    };
    use ryujinx_graphics_gal::types::{
        BufferRange, Capabilities, HardwareInfo, SamplerCreateInfo, ScreenCaptureImageInfo,
        TextureCreateInfo,
    };

    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::memory::buffer::BufferContextOps;
    use crate::memory::buffer::tests_support::{MockContextOps, make_test_deps};

    /// Where the tests map `PA` for shaders.
    const VA: u64 = 0x10_0000;
    const PA: u64 = 0x1_0000;

    /// [`MockRenderer`] whose buffers have a device address, and which imports host memory.
    struct AddressedRenderer {
        inner: MockRenderer,
        next_handle: AtomicU64,
        deleted: Mutex<Vec<BufferHandle>>,
        can_import: AtomicBool,
        /// What was deleted before this sync point is gone.
        cleanup_sync: AtomicU64,
        /// Offset and size of everything that was written to buffers.
        uploads: Mutex<Vec<(BufferHandle, usize, usize)>>,
    }

    impl AddressedRenderer {
        fn new() -> Self {
            Self {
                inner: MockRenderer,
                // Out of the way of what `make_test_deps` hands out.
                next_handle: AtomicU64::new(0x100),
                deleted: Mutex::new(Vec::new()),
                can_import: AtomicBool::new(true),
                cleanup_sync: AtomicU64::new(0),
                uploads: Mutex::new(Vec::new()),
            }
        }

        fn take_uploads(&self) -> Vec<(BufferHandle, usize, usize)> {
            std::mem::take(&mut self.uploads.lock().unwrap())
        }

        fn next_buffer(&self) -> BufferHandle {
            BufferHandle::from_raw(self.next_handle.fetch_add(1, Ordering::Relaxed))
        }
    }

    impl BackendRenderer for AddressedRenderer {
        type Pipeline = <MockRenderer as BackendRenderer>::Pipeline;
        type Window = <MockRenderer as BackendRenderer>::Window;
        type Texture = <MockRenderer as BackendRenderer>::Texture;
        type Program = <MockRenderer as BackendRenderer>::Program;
        type Sampler = <MockRenderer as BackendRenderer>::Sampler;
        type CounterEvent = <MockRenderer as BackendRenderer>::CounterEvent;
        type ImageArray = <MockRenderer as BackendRenderer>::ImageArray;
        type TextureArray = <MockRenderer as BackendRenderer>::TextureArray;
        type InterruptAction = <MockRenderer as BackendRenderer>::InterruptAction;

        fn get_buffer_device_address(&self, buffer: BufferHandle) -> u64 {
            device_address(buffer)
        }
        fn create_buffer_from_host_memory(&self, _host_ptr: usize, _size: i32) -> BufferHandle {
            if self.can_import.load(Ordering::Relaxed) {
                self.next_buffer()
            } else {
                BufferHandle::NULL
            }
        }
        fn create_buffer(&self, _size: i32, _access: BufferAccess) -> BufferHandle {
            self.next_buffer()
        }
        fn get_cleanup_sync(&self) -> u64 {
            self.cleanup_sync.load(Ordering::Relaxed)
        }

        fn prefer_threading(&self) -> bool {
            self.inner.prefer_threading()
        }
        fn pipeline(&self) -> &Self::Pipeline {
            self.inner.pipeline()
        }
        fn window(&self) -> &Self::Window {
            self.inner.window()
        }
        fn program_count(&self) -> u32 {
            self.inner.program_count()
        }
        fn initialize(&mut self, log_level: GraphicsDebugLevel) {
            self.inner.initialize(log_level);
        }
        fn background_context_action(&self, action: Box<dyn FnOnce() + Send>, always: bool) {
            self.inner.background_context_action(action, always);
        }
        fn create_buffer_from_host(&self, pointer: *const u8, size: i32) -> BufferHandle {
            self.inner.create_buffer_from_host(pointer, size)
        }
        fn create_buffer_sparse(&self, storage_buffers: &[BufferRange]) -> BufferHandle {
            self.inner.create_buffer_sparse(storage_buffers)
        }
        fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
            self.inner.create_image_array(size, is_buffer)
        }
        fn create_program(&self, shaders: &[ShaderSource], info: ShaderInfo) -> Self::Program {
            self.inner.create_program(shaders, info)
        }
        fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler {
            self.inner.create_sampler(info)
        }
        fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
            self.inner.create_texture(info)
        }
        fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
            self.inner.create_texture_array(size, is_buffer)
        }
        fn prepare_host_mapping(&self, address: usize, size: u64) -> bool {
            self.inner.prepare_host_mapping(address, size)
        }
        fn create_sync(&self, id: u64, strict: bool) {
            self.inner.create_sync(id, strict);
        }
        fn delete_buffer(&self, buffer: BufferHandle) {
            self.deleted.lock().unwrap().push(buffer);
        }
        fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
            self.inner.get_buffer_data(buffer, offset, size)
        }
        fn get_capabilities(&self) -> Capabilities {
            self.inner.get_capabilities()
        }
        fn get_current_sync(&self) -> u64 {
            self.inner.get_current_sync()
        }
        fn get_hardware_info(&self) -> HardwareInfo {
            self.inner.get_hardware_info()
        }
        fn load_program_binary(
            &self,
            program_binary: &[u8],
            has_fragment_shader: bool,
            info: ShaderInfo,
        ) -> Self::Program {
            self.inner
                .load_program_binary(program_binary, has_fragment_shader, info)
        }
        fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            let upload = (buffer, offset as usize, data.len());
            self.uploads.lock().unwrap().push(upload);
            self.inner.set_buffer_data(buffer, offset, data);
        }
        fn update_counters(&self) {
            self.inner.update_counters();
        }
        fn pre_frame(&self) {
            self.inner.pre_frame();
        }
        fn report_counter(
            &self,
            counter_type: CounterType,
            divisor: f32,
            host_reserved: bool,
        ) -> Self::CounterEvent {
            self.inner
                .report_counter(counter_type, divisor, host_reserved)
        }
        fn reset_counter(&self, counter_type: CounterType) {
            self.inner.reset_counter(counter_type);
        }
        fn wait_sync(&self, id: u64) {
            self.inner.wait_sync(id);
        }
        fn set_interrupt_action(&self, action: Box<Self::InterruptAction>) {
            self.inner.set_interrupt_action(action);
        }
        fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
            self.inner.screenshot()
        }
    }

    fn device_address(buffer: BufferHandle) -> u64 {
        buffer.as_raw() << 32
    }

    /// Guest DRAM that is imported as a single slab. Nothing in here accesses it.
    pub struct ImportedDram;

    impl PhysicalMemoryOps for ImportedDram {
        fn read(&self, _pa: u64, _data: &mut [u8]) {}
        fn read_tracked(&self, _pa: u64, _data: &mut [u8]) {}
        fn get_span(&self, _pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
            vec![0; size]
        }
        fn write(&self, _pa: u64, _data: &[u8]) {}
        fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
        fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
        fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
            false
        }
        fn is_mapped(&self, _pa: u64) -> bool {
            true
        }
        fn backing_host_info(&self) -> Option<(usize, usize)> {
            Some((HOST_SLAB_BYTES, HOST_SLAB_BYTES))
        }
        fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
            Some(pa)
        }
        fn commit_backing_range(&self, _backing_offset: usize, _len: usize) -> bool {
            true
        }
    }

    /// Guest DRAM of which each page is in a slab of its own. Nothing in here accesses it.
    struct ScatteredDram;

    /// Number of slabs in [`ScatteredDram`].
    const SCATTERED_SLABS: usize = 1024;

    impl PhysicalMemoryOps for ScatteredDram {
        fn read(&self, pa: u64, data: &mut [u8]) {
            ImportedDram.read(pa, data);
        }
        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            ImportedDram.read_tracked(pa, data);
        }
        fn get_span(&self, pa: u64, size: usize, tracked: bool) -> Vec<u8> {
            ImportedDram.get_span(pa, size, tracked)
        }
        fn write(&self, _pa: u64, _data: &[u8]) {}
        fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
        fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
        fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
            false
        }
        fn is_mapped(&self, _pa: u64) -> bool {
            true
        }
        fn backing_host_info(&self) -> Option<(usize, usize)> {
            Some((HOST_SLAB_BYTES, SCATTERED_SLABS * HOST_SLAB_BYTES))
        }
        fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
            Some((pa / PAGE_SIZE) * HOST_SLAB_BYTES as u64 + pa % PAGE_SIZE)
        }
        fn commit_backing_range(&self, _backing_offset: usize, _len: usize) -> bool {
            true
        }
    }

    /// [`ScatteredDram`] that knows what of it is pinned.
    #[derive(Default)]
    struct PinnedDram {
        /// How often each `(offset, length)` is pinned.
        pins: Mutex<HashMap<(usize, usize), usize>>,
        released: Mutex<Vec<(usize, usize)>>,
    }

    impl PinnedDram {
        fn pin_count(&self) -> usize {
            self.pins.lock().unwrap().values().sum()
        }
    }

    impl PhysicalMemoryOps for PinnedDram {
        fn read(&self, pa: u64, data: &mut [u8]) {
            ScatteredDram.read(pa, data);
        }
        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            ScatteredDram.read_tracked(pa, data);
        }
        fn get_span(&self, pa: u64, size: usize, tracked: bool) -> Vec<u8> {
            ScatteredDram.get_span(pa, size, tracked)
        }
        fn write(&self, _pa: u64, _data: &[u8]) {}
        fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
        fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
        fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
            false
        }
        fn is_mapped(&self, _pa: u64) -> bool {
            true
        }
        fn backing_host_info(&self) -> Option<(usize, usize)> {
            ScatteredDram.backing_host_info()
        }
        fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
            ScatteredDram.translate_to_backing_pa(pa)
        }
        fn commit_backing_range(&self, backing_offset: usize, len: usize) -> bool {
            let mut pins = self.pins.lock().unwrap();
            *pins.entry((backing_offset, len)).or_default() += 1;
            true
        }
        fn release_backing_range(&self, backing_offset: usize, len: usize) -> bool {
            let range = (backing_offset, len);
            let mut pins = self.pins.lock().unwrap();
            let count = pins.get_mut(&range).expect("range is not pinned");
            *count -= 1;
            if *count == 0 {
                pins.remove(&range);
            }
            self.released.lock().unwrap().push(range);
            true
        }
    }

    /// Pages from `PA` on that are mapped at `VA`, each in a slab of its own.
    struct Scattered {
        renderer: AddressedRenderer,
        context: Arc<MockContextOps>,
        cache: BufferCache,
        memory_manager: MemoryManager,
        table: BdaPageTable,
        pages: u64,
    }

    impl Scattered {
        /// The first `buffers` out of `pages` have a buffer.
        fn new(pages: u64, buffers: u64) -> Self {
            Self::with_dram(pages, buffers, Box::new(ScatteredDram))
        }

        fn with_dram(pages: u64, buffers: u64, dram: Box<dyn PhysicalMemoryOps>) -> Self {
            let (renderer, phys, _) = make_test_deps(0x40_0000);
            let context = Arc::new(MockContextOps::new());
            let context_ops: Arc<dyn BufferContextOps> = context.clone();
            let mut cache = BufferCache::new(renderer, phys, context_ops);
            for page in 0..buffers {
                cache.create_buffer(PA + page * PAGE_SIZE, PAGE_SIZE, BufferStage::None);
            }
            let memory_manager = MemoryManager::new(dram);
            memory_manager.map(PA, VA, pages * PAGE_SIZE, PteKind::Pitch);
            Self {
                renderer: AddressedRenderer::new(),
                context,
                cache,
                memory_manager,
                table: BdaPageTable::new(),
                pages,
            }
        }

        fn advance_frames(&self, frames: u64) {
            self.context
                .frame_number
                .fetch_add(frames, Ordering::Relaxed);
        }

        /// Returns the number of slabs there are afterwards.
        fn sync(&mut self, writes_raw: bool) -> usize {
            self.table.sync(
                &self.renderer,
                &mut self.cache,
                &self.memory_manager,
                0,
                0,
                writes_raw,
                Vec::new,
            );
            self.table.host_slabs.len()
        }

        /// Same with one of several tables, if there are any.
        fn sync_any(&mut self, tables: Option<&mut BdaPageTables>, writes_raw: bool) -> usize {
            let Some(tables) = tables else {
                return self.sync(writes_raw);
            };
            tables.sync(
                &self.renderer,
                &mut self.cache,
                &self.memory_manager,
                0,
                0,
                writes_raw,
                Vec::new,
            );
            tables.shared_slabs.slabs.len()
        }

        fn buffer(&self, page: u64) -> Arc<Buffer> {
            buffer_at(&self.cache, PA + page * PAGE_SIZE)
        }

        /// Checks that shaders get to the first `overlaid` pages through their buffer, and
        /// to the others through a slab that still exists.
        fn assert_addresses(&self, overlaid: u64) {
            let deleted = self.renderer.deleted.lock().unwrap();
            for page in 0..self.pages {
                let expected = if page < overlaid {
                    device_address(self.buffer(page).handle())
                } else {
                    let slab = (PA / PAGE_SIZE + page) as usize;
                    let slab = &self.table.host_slabs[&slab];
                    assert!(!deleted.contains(&slab.handle));
                    slab.address
                };
                let offset = page * PAGE_SIZE;
                assert_eq!(address_at(&self.table, offset), expected, "page {page}");
            }
        }
    }

    /// A cache with a buffer of one page at `PA` and another at `PA + 0x2000`, and four
    /// pages mapped from `PA` on.
    fn make_cache_and_mappings() -> (BufferCache, MemoryManager) {
        make_cache_and_mappings_with(Arc::new(MockContextOps::new()))
    }

    fn make_cache_and_mappings_with(
        context: Arc<dyn BufferContextOps>,
    ) -> (BufferCache, MemoryManager) {
        let (renderer, phys, _) = make_test_deps(0x4_0000);
        let mut cache = BufferCache::new(renderer, phys, context);
        cache.create_buffer(PA, 0x1000, BufferStage::None);
        cache.create_buffer(PA + 0x2000, 0x1000, BufferStage::None);
        let memory_manager = MemoryManager::new(Box::new(ImportedDram));
        memory_manager.map(PA, VA, 0x4000, PteKind::Pitch);
        (cache, memory_manager)
    }

    fn buffer_at(cache: &BufferCache, pa: u64) -> Arc<Buffer> {
        cache.find_physical_buffer_overlaps(pa, 0x1000).remove(0)
    }

    /// What shaders get for the page `offset` bytes from `VA`.
    fn address_at(table: &BdaPageTable, offset: u64) -> u64 {
        let va = VA + offset;
        table.l2_tables[&((va >> 26) as usize)].entries[((va >> 12) & 0x3FFF) as usize]
    }

    /// Same, if they get guest DRAM there.
    fn dram_address_at(table: &BdaPageTable, offset: u64) -> u64 {
        table.host_slabs[&0].address + PA + offset
    }

    #[test]
    fn buffers_are_overlaid_once_they_diverge_from_guest_memory() {
        let (mut cache, memory_manager) = make_cache_and_mappings();
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        let (first, second) = (buffer_at(&cache, PA), buffer_at(&cache, PA + 0x2000));

        assert_ne!(
            table.sync(
                &renderer,
                &mut cache,
                &memory_manager,
                0,
                0,
                false,
                Vec::new
            ),
            0
        );
        for offset in [0, 0x1000, 0x2000, 0x3000] {
            assert_eq!(address_at(&table, offset), dram_address_at(&table, offset));
        }
        assert!(!first.is_bda_exposed());
        assert!(!second.is_bda_exposed());

        // Nothing but the buffer that diverged changes.
        assert!(second.mark_gpu_divergent());
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert_eq!(address_at(&table, 0x2000), device_address(second.handle()));
        assert!(second.is_bda_exposed());
        for offset in [0, 0x1000, 0x3000] {
            assert_eq!(address_at(&table, offset), dram_address_at(&table, offset));
        }
        assert!(!first.is_bda_exposed());

        // Tables that are rebuilt overlay it as well.
        assert!(first.mark_gpu_divergent());
        memory_manager.map(PA, VA, 0x4000, PteKind::Pitch);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert_eq!(address_at(&table, 0), device_address(first.handle()));
        assert_eq!(address_at(&table, 0x2000), device_address(second.handle()));
        assert_eq!(address_at(&table, 0x3000), dram_address_at(&table, 0x3000));
        assert!(!table.overlay_queue.has_pending());
    }

    #[test]
    fn buffers_created_later_are_left_out_until_they_diverge() {
        let (mut cache, memory_manager) = make_cache_and_mappings();
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );

        cache.create_buffer(PA + 0x3000, 0x1000, BufferStage::None);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert_eq!(address_at(&table, 0x3000), dram_address_at(&table, 0x3000));

        let buffer = buffer_at(&cache, PA + 0x3000);
        assert!(!buffer.is_bda_exposed());
        buffer.mark_gpu_divergent();
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        let offset_in_buffer = PA + 0x3000 - buffer.address();
        assert_eq!(
            address_at(&table, 0x3000),
            device_address(buffer.handle()) + offset_in_buffer
        );
    }

    #[test]
    fn buffers_without_host_slab_are_overlaid_right_away() {
        let (mut cache, memory_manager) = make_cache_and_mappings();
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();

        // Not imported because of a texture.
        table.sync(&renderer, &mut cache, &memory_manager, 0, 0, false, || {
            vec![(PA + 0x2000, PA + 0x4000)]
        });
        let (first, second) = (buffer_at(&cache, PA), buffer_at(&cache, PA + 0x2000));
        assert_eq!(address_at(&table, 0), dram_address_at(&table, 0));
        assert_eq!(address_at(&table, 0x2000), device_address(second.handle()));
        assert_eq!(address_at(&table, 0x3000), 0);
        assert!(!first.is_bda_exposed());
        assert!(second.is_bda_exposed());
    }

    #[test]
    fn clean_buffer_stays_unoverlaid_after_past_bda_write_when_draw_is_read_only() {
        let context = Arc::new(MockContextOps::new());
        context.bda_write_epoch.store(3, Ordering::Relaxed);
        let (mut cache, memory_manager) = make_cache_and_mappings_with(context.clone());
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        let mut buffers = vec![buffer_at(&cache, PA), buffer_at(&cache, PA + 0x2000)];

        for _ in 0..2 {
            table.sync(
                &renderer,
                &mut cache,
                &memory_manager,
                0,
                0,
                false,
                Vec::new,
            );
            for offset in [0, 0x1000, 0x2000, 0x3000] {
                assert_eq!(address_at(&table, offset), dram_address_at(&table, offset));
            }
            assert!(table.has_unoverlaid_buffers);
            for buffer in &buffers {
                assert!(!buffer.is_bda_exposed());
                assert!(buffer.is_safe_to_evict());
            }
        }

        // Same for one that was not there yet when a shader wrote to all others.
        table.sync(&renderer, &mut cache, &memory_manager, 0, 0, true, Vec::new);
        context.bda_write_epoch.fetch_add(1, Ordering::Relaxed);
        cache.create_buffer(PA + 0x3000, 0x1000, BufferStage::None);
        buffers.push(buffer_at(&cache, PA + 0x3000));
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        let is_exposed: Vec<_> = buffers.iter().map(|buf| buf.is_bda_exposed()).collect();
        assert_eq!(is_exposed, [true, true, false]);
        assert_eq!(address_at(&table, 0x3000), dram_address_at(&table, 0x3000));
        for (offset, buffer) in [(0, &buffers[0]), (0x2000, &buffers[1])] {
            assert_eq!(address_at(&table, offset), device_address(buffer.handle()));
        }
        assert!(table.has_unoverlaid_buffers);
    }

    /// The shader would write to guest memory otherwise, where bindings of the buffers do
    /// not see it.
    #[test]
    fn writes_raw_promotes_all_unoverlaid_buffers_before_dispatch() {
        /// In another L0 slot than `VA`.
        const OTHER_VA: u64 = VA + (1 << 26);
        type Prepare = fn(&mut BufferCache, &MemoryManager);
        let prepares: [Prepare; 4] = [
            // Nothing but the shader is different.
            |_, _| {},
            // These have tables looked at, but not all buffers in them.
            |cache, _| assert!(buffer_at(cache, PA + 0x2000).mark_gpu_divergent()),
            |cache, _| cache.create_buffer(PA + 0x3000, 0x1000, BufferStage::None),
            // One of the tables is built again.
            |_, memory_manager| {
                memory_manager.map(PA + 0x9000, OTHER_VA + 0x1000, 0x1000, PteKind::Pitch);
            },
        ];
        for (index, prepare) in prepares.into_iter().enumerate() {
            let (mut cache, memory_manager) = make_cache_and_mappings();
            cache.create_buffer(PA + 0x8000, 0x1000, BufferStage::None);
            memory_manager.map(PA + 0x8000, OTHER_VA, 0x1000, PteKind::Pitch);
            let renderer = AddressedRenderer::new();
            let mut table = BdaPageTable::new();
            let buffers = [
                (0, buffer_at(&cache, PA)),
                (0x2000, buffer_at(&cache, PA + 0x2000)),
                (OTHER_VA - VA, buffer_at(&cache, PA + 0x8000)),
            ];

            table.sync(
                &renderer,
                &mut cache,
                &memory_manager,
                0,
                0,
                false,
                Vec::new,
            );
            assert!(table.has_unoverlaid_buffers);
            assert!(buffers.iter().all(|(_, buffer)| !buffer.is_bda_exposed()));

            prepare(&mut cache, &memory_manager);
            table.sync(&renderer, &mut cache, &memory_manager, 0, 0, true, Vec::new);
            // They have to stay there for whoever reads it.
            for writes_raw in [false, true] {
                for (offset, buffer) in &buffers {
                    assert_eq!(
                        address_at(&table, *offset),
                        device_address(buffer.handle()),
                        "{index}: {offset:#x}"
                    );
                    assert!(buffer.is_bda_exposed());
                }
                assert!(!table.has_unoverlaid_buffers, "{index}");
                assert_eq!(address_at(&table, 0x1000), dram_address_at(&table, 0x1000));
                table.sync(
                    &renderer,
                    &mut cache,
                    &memory_manager,
                    0,
                    0,
                    writes_raw,
                    Vec::new,
                );
            }

            // Including those that are only created later on.
            cache.create_buffer(PA + 0x1000, 0x1000, BufferStage::None);
            table.sync(&renderer, &mut cache, &memory_manager, 0, 0, true, Vec::new);
            let late = buffer_at(&cache, PA + 0x1000);
            assert_eq!(address_at(&table, 0x1000), device_address(late.handle()));
            assert!(late.is_bda_exposed());
            assert!(!table.has_unoverlaid_buffers);
        }
    }

    #[test]
    fn writes_raw_promotion_reclaims_overlaid_host_slabs() {
        const BUFFERS: u64 = PROMOTE_PRUNE_SLAB_THRESHOLD as u64;
        const OTHERS: u64 = 4;

        let mut f = Scattered::new(BUFFERS + OTHERS, BUFFERS);
        assert_eq!(f.sync(false), (BUFFERS + OTHERS) as usize);
        f.assert_addresses(0);
        f.table.tex_evict_interval = TEX_EVICT_GEN_MAX_INTERVAL;

        f.advance_frames(PROMOTE_PRUNE_COOLDOWN_FRAMES);
        assert_eq!(f.sync(true), OTHERS as usize);
        f.assert_addresses(BUFFERS);
        assert_eq!(f.renderer.deleted.lock().unwrap().len(), BUFFERS as usize);
        assert_eq!(f.table.tex_evict_interval, TEX_EVICT_GEN_INTERVAL);
        assert!(!f.table.has_hidden_slabs);

        // They stay that way, and later buffers are treated the same.
        for writes_raw in [false, true] {
            assert_eq!(f.sync(writes_raw), OTHERS as usize);
            f.assert_addresses(BUFFERS);
        }

        // Once the buffers are gone, there is nothing but guest memory to read.
        assert_eq!(f.cache.evict_all_physical_buffers(), BUFFERS as usize);
        assert_eq!(f.sync(false), (BUFFERS + OTHERS) as usize);
        f.assert_addresses(0);

        // With just a few, it is not worth the effort.
        let mut f = Scattered::new(8, 8);
        assert_eq!(f.sync(false), 8);
        assert_eq!(f.sync(true), 8);
        f.assert_addresses(8);
    }

    #[test]
    fn pins_of_deleted_host_slabs_are_released_once_the_gpu_is_done() {
        const BUFFERS: usize = PROMOTE_PRUNE_SLAB_THRESHOLD;
        const OTHERS: usize = 4;
        const ALL: usize = BUFFERS + OTHERS;

        for mut tables in [None, Some(BdaPageTables::default())] {
            let dram = Arc::new(PinnedDram::default());
            let dram_ops = Box::new(Arc::clone(&dram));
            let mut f = Scattered::with_dram(ALL as u64, BUFFERS as u64, dram_ops);
            f.context.sync_number.store(7, Ordering::Relaxed);
            assert_eq!(f.sync_any(tables.as_mut(), false), ALL);
            assert_eq!(dram.pin_count(), ALL);

            f.advance_frames(PROMOTE_PRUNE_COOLDOWN_FRAMES);
            assert_eq!(f.sync_any(tables.as_mut(), true), OTHERS);
            let deleted = f.renderer.deleted.lock().unwrap().len();
            assert_eq!(deleted, BUFFERS);
            assert_eq!(dram.pin_count(), ALL);
            // The next sync point could have been on its way already, and later ones do not
            // matter.
            f.context.sync_number.store(20, Ordering::Relaxed);
            for completed in [0, 6, 7] {
                f.renderer.cleanup_sync.store(completed, Ordering::Relaxed);
                assert_eq!(f.sync_any(tables.as_mut(), true), OTHERS);
                assert_eq!(dram.pin_count(), ALL, "after {completed}");
            }
            f.renderer.cleanup_sync.store(8, Ordering::Relaxed);
            assert_eq!(f.sync_any(tables.as_mut(), true), OTHERS);
            assert_eq!(dram.pin_count(), OTHERS);
            let slabs: HashSet<usize> = (0..BUFFERS)
                .map(|page| PA as usize / PAGE_SIZE as usize + page)
                .collect();
            let released = std::mem::take(&mut *dram.released.lock().unwrap());
            assert_eq!(released.len(), BUFFERS);
            for (offset, len) in released {
                assert_eq!((offset % HOST_SLAB_BYTES, len), (0, HOST_SLAB_BYTES));
                assert!(slabs.contains(&(offset / HOST_SLAB_BYTES)));
            }

            // The same goes for what is deleted along with the table, even if it is imported
            // again in the meantime.
            match &mut tables {
                Some(tables) => tables.dispose(&f.renderer),
                None => f.table.dispose(&f.renderer),
            }
            assert_eq!(dram.pin_count(), OTHERS);
            for completed in [8, 20] {
                f.renderer.cleanup_sync.store(completed, Ordering::Relaxed);
                let imported = f.sync_any(tables.as_mut(), false);
                assert!(imported >= OTHERS);
                assert_eq!(dram.pin_count(), imported + OTHERS, "after {completed}");
            }
            f.renderer.cleanup_sync.store(21, Ordering::Relaxed);
            let imported = f.sync_any(tables.as_mut(), false);
            assert_eq!(dram.pin_count(), imported);
        }
    }

    #[test]
    fn pins_of_failed_imports_are_released_right_away() {
        let (backing_base, _) = ScatteredDram.backing_host_info().unwrap();
        // There is just a page in the last slab.
        let backing_size = PARALLEL_SLAB_IMPORT_MIN * HOST_SLAB_BYTES + PAGE_SIZE as usize;
        let all: Vec<usize> = (0..=PARALLEL_SLAB_IMPORT_MIN).collect();
        let range = |&slab: &usize| {
            let offset = slab * HOST_SLAB_BYTES;
            (offset, HOST_SLAB_BYTES.min(backing_size - offset))
        };
        for slabs in [&all[PARALLEL_SLAB_IMPORT_MIN..], &all] {
            for was_supported in [false, true] {
                let dram = PinnedDram::default();
                let renderer = AddressedRenderer::new();
                renderer.can_import.store(false, Ordering::Relaxed);
                let mut host_slabs = HashMap::new();
                let mut checked = was_supported;
                let mut supported = was_supported;
                ensure_host_slabs_parallel(
                    &renderer,
                    &dram,
                    backing_base,
                    backing_size,
                    &mut host_slabs,
                    &mut checked,
                    &mut supported,
                    slabs,
                );
                assert!(host_slabs.is_empty());
                assert_eq!((checked, supported), (true, was_supported));
                assert_eq!(dram.pin_count(), 0);
                let mut released = std::mem::take(&mut *dram.released.lock().unwrap());
                released.sort_unstable();
                if was_supported {
                    let expected: Vec<_> = slabs.iter().map(range).collect();
                    assert_eq!(released, expected);
                } else {
                    // The others are not tried after that.
                    assert_ne!(released, []);
                }
            }
        }
    }

    #[test]
    fn pins_of_imports_without_an_address_are_released_once_the_gpu_is_done() {
        let (backing_base, backing_size) = ScatteredDram.backing_host_info().unwrap();
        let mut renderer = HostPtrKeyedRenderer::new();
        renderer.fail_zero_bda_ptr = Some(backing_base + 5 * HOST_SLAB_BYTES);
        let mut pending_unpins = PendingUnpins::default();
        let mut import = |dram: &Arc<PinnedDram>| {
            let mut slabs = HashMap::new();
            let mut view = HostSlabsMut::Local {
                slabs: &mut slabs,
                pending_unpins: &mut pending_unpins,
            };
            let address = ensure_host_slab_in(
                &renderer,
                dram,
                backing_base,
                backing_size,
                &mut view,
                &mut false,
                &mut false,
                5,
            );
            assert_eq!(address, None);
            assert!(slabs.is_empty());
        };
        let [first, second] = [(); 2].map(|()| Arc::new(PinnedDram::default()));
        import(&first);
        import(&second);
        assert_eq!(renderer.inner.deleted.lock().unwrap().len(), 2);

        // Memory that is gone has no pins, and those of other memory at the same place are
        // none of its business.
        drop(second);
        let second = PinnedDram::default();
        assert!(second.commit_backing_range(5 * HOST_SLAB_BYTES, HOST_SLAB_BYTES));
        for (completed, pin_count) in [(0, 1), (3, 1), (4, 0), (5, 0)] {
            let cleanup_sync = &renderer.inner.cleanup_sync;
            cleanup_sync.store(completed, Ordering::Relaxed);
            pending_unpins.release_unused(&renderer, 3 + completed);
            assert_eq!(first.pin_count(), pin_count, "after {completed}");
            assert_eq!(second.pin_count(), 1);
        }
        assert!(pending_unpins.pins.is_empty());
    }

    #[test]
    fn host_slabs_behind_diverged_buffers_are_reclaimed_once_there_are_many() {
        const PAGES: u64 = TEX_EVICT_SLAB_THRESHOLD as u64 + 8;

        for diverged in [1, PAGES] {
            let mut f = Scattered::new(PAGES, PAGES);
            assert_eq!(f.sync(false), PAGES as usize);
            for page in 0..diverged {
                f.buffer(page).mark_gpu_divergent();
            }
            f.sync(false);
            f.assert_addresses(diverged);
            assert!(f.table.has_hidden_slabs);
            // Those that did not are still read through theirs, rather than searched.
            f.advance_frames(TEX_EVICT_SLAB_PRUNE_MIN_FRAMES);
            for _ in 0..3 {
                assert_eq!(f.sync(false), (PAGES - diverged) as usize);
                f.assert_addresses(diverged);
                assert!(!f.table.has_hidden_slabs);
                let is_exposed = |&page: &u64| f.buffer(page).is_bda_exposed();
                assert_eq!((0..PAGES).filter(is_exposed).count() as u64, diverged);
            }

            // Until a shader may write to them.
            f.advance_frames(PROMOTE_PRUNE_COOLDOWN_FRAMES);
            assert_eq!(f.sync(true), 0);
            f.assert_addresses(PAGES);
            assert!((0..PAGES).all(|page| f.buffer(page).is_bda_exposed()));
        }

        // There are too few of them to look for any.
        let mut f = Scattered::new(PAGES / 2, PAGES / 2);
        f.sync(false);
        f.buffer(0).mark_gpu_divergent();
        f.sync(false);
        assert_eq!(f.sync(false), PAGES as usize / 2);
        f.assert_addresses(1);
    }

    #[test]
    fn searches_for_unused_host_slabs_back_off() {
        const PAGES: u64 = TEX_EVICT_SLAB_THRESHOLD as u64 + 8;

        let mut f = Scattered::new(PAGES, 0);
        assert_eq!(f.sync(false), PAGES as usize);
        let mut searches = 0;
        for _ in 0..500 {
            f.advance_frames(1);
            // As if there was something that cannot be helped.
            f.table.has_hidden_slabs = true;
            let last = f.table.last_slab_prune_frame;
            assert_eq!(f.sync(false), PAGES as usize);
            searches += u32::from(f.table.last_slab_prune_frame != last);
        }
        assert_eq!(searches, 5);
        assert_eq!(f.table.slab_prune_frame_interval, SLAB_PRUNE_MAX_FRAMES);
        f.assert_addresses(0);
    }

    /// Otherwise, all of them would be searched for guest writes for as long as they exist.
    #[test]
    fn clean_buffers_are_not_overlaid_however_many_host_slabs_there_are() {
        /// In another L0 slot than `VA`.
        const OTHER_VA: u64 = VA + (1 << 26);
        const PAGES: u64 = TEX_EVICT_SLAB_THRESHOLD as u64;
        const OTHER_PA: u64 = PA + 2 * PAGES * PAGE_SIZE;

        for pages in [PAGES - 1, PAGES, PAGES + 8] {
            let mut f = Scattered::new(pages, 0);
            assert_eq!(f.sync(false), pages as usize);
            f.cache
                .create_buffer(OTHER_PA, PAGE_SIZE, BufferStage::None);
            f.memory_manager
                .map(OTHER_PA, OTHER_VA, 2 * PAGE_SIZE, PteKind::Pitch);
            let buffer = buffer_at(&f.cache, OTHER_PA);
            let address_of_buffer = device_address(buffer.handle());
            for _ in 0..3 {
                assert_eq!(f.sync(false), pages as usize + 2);
                f.assert_addresses(0);
                assert!(!buffer.is_bda_exposed());
                let address = address_at(&f.table, OTHER_VA - VA);
                assert!(address != 0 && address != address_of_buffer);
                assert_ne!(address_at(&f.table, OTHER_VA - VA + PAGE_SIZE), 0);
            }

            // Only the page without a buffer still needs its slab.
            f.advance_frames(PROMOTE_PRUNE_COOLDOWN_FRAMES);
            assert_eq!(f.sync(true), pages as usize + 1);
            assert!(buffer.is_bda_exposed());
            assert_eq!(address_at(&f.table, OTHER_VA - VA), address_of_buffer);
            assert_ne!(address_at(&f.table, OTHER_VA - VA + PAGE_SIZE), 0);
        }
    }

    #[test]
    fn separate_memory_managers_do_not_thrash_or_alias() {
        let (renderer, phys, context) = make_test_deps(0x4_0000);
        let mut cache = BufferCache::new(renderer, phys, context);
        let renderer = AddressedRenderer::new();
        let mut tables = BdaPageTables::default();
        let make_space = |pa| {
            let memory_manager = MemoryManager::new(Box::new(ImportedDram));
            memory_manager.map(pa, VA, 0x1000, PteKind::Pitch);
            memory_manager
        };
        let mut sync = |tables: &mut BdaPageTables, memory_manager: &MemoryManager| {
            tables.sync(&renderer, &mut cache, memory_manager, 0, 0, false, Vec::new)
        };
        // What tells them apart is not how often anything was mapped.
        let spaces = [make_space(PA), make_space(PA + 0x5000)];
        assert_ne!(spaces[0].id(), spaces[1].id());
        assert_eq!(spaces[0].remap_generation(), spaces[1].remap_generation());

        let directories = [0, 1].map(|i| sync(&mut tables, &spaces[i]));
        assert_ne!(directories[0], directories[1]);
        let created = renderer.next_handle.load(Ordering::Relaxed);
        assert_eq!(
            tables.shared_slabs.slabs.len(),
            1,
            "multiple address spaces mapping the same backing DRAM must share one imported host slab"
        );
        for _ in 0..3 {
            for (i, pa) in [(0, PA), (1, PA + 0x5000)] {
                assert_eq!(sync(&mut tables, &spaces[i]), directories[i]);
                let table = &tables.tables[&spaces[i].id()].table;
                let shared_bda = tables.shared_slabs.slabs[&(table.backing_base, 0)].address;
                assert_eq!(address_at(table, 0), shared_bda + pa);
            }
        }
        // Nothing was built again.
        assert_eq!(renderer.next_handle.load(Ordering::Relaxed), created);
        assert!(renderer.deleted.lock().unwrap().is_empty());

        // The tables of those that are gone make room for others.
        let [first, second] = spaces;
        let is_deleted = |directory: u64| {
            let deleted = renderer.deleted.lock().unwrap();
            deleted.iter().any(|&h| device_address(h) == directory)
        };
        drop(second);
        let mut others: Vec<_> = (0..MAX_ADDRESS_SPACES - 1)
            .map(|_| make_space(PA))
            .collect();
        for other in &others {
            sync(&mut tables, other);
        }
        assert!(is_deleted(directories[1]));
        assert_eq!(tables.tables.len(), MAX_ADDRESS_SPACES);

        // As does the one that was used the longest ago.
        assert_eq!(sync(&mut tables, &first), directories[0]);
        others.push(make_space(PA));
        sync(&mut tables, &others[MAX_ADDRESS_SPACES - 1]);
        assert_eq!(tables.tables.len(), MAX_ADDRESS_SPACES);
        assert!(!tables.tables.contains_key(&others[0].id()));
        assert!(!is_deleted(directories[0]));

        tables.dispose(&renderer);
        assert!(tables.tables.is_empty());
        let created = renderer.next_handle.load(Ordering::Relaxed) - 0x100;
        assert_eq!(renderer.deleted.lock().unwrap().len() as u64, created);
    }

    #[test]
    fn buffers_are_withdrawn_once_they_are_not_mapped_anymore() {
        /// In another L0 slot than `VA`.
        const OTHER_VA: u64 = VA + (1 << 26);

        let (mut cache, memory_manager) = make_cache_and_mappings();
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        let (first, second) = (buffer_at(&cache, PA), buffer_at(&cache, PA + 0x2000));
        first.mark_gpu_divergent();
        second.mark_gpu_divergent();
        memory_manager.map(PA, OTHER_VA, 0x1000, PteKind::Pitch);
        let mut is_exposed = || {
            table.sync(
                &renderer,
                &mut cache,
                &memory_manager,
                0,
                0,
                false,
                Vec::new,
            );
            let is_exposed = [&first, &second].map(|buffer| buffer.is_bda_exposed());
            let expected_count = is_exposed.iter().filter(|&&is_exposed| is_exposed).count();
            assert_eq!(table.overlay_refs.counts.len(), expected_count);
            is_exposed
        };
        assert_eq!(is_exposed(), [true, true]);

        // Mapping something else in their place leaves just the other address of the first.
        memory_manager.map(PA + 0x8000, VA, 0x4000, PteKind::Pitch);
        assert_eq!(is_exposed(), [true, false]);
        memory_manager.unmap(OTHER_VA, 0x1000);
        assert_eq!(is_exposed(), [false, false]);

        // They are back as soon as they are mapped again, and may move around.
        memory_manager.map(PA, VA, 0x4000, PteKind::Pitch);
        assert_eq!(is_exposed(), [true, true]);
        memory_manager.unmap(VA, 0x4000);
        memory_manager.map(PA, OTHER_VA, 0x4000, PteKind::Pitch);
        assert_eq!(is_exposed(), [true, true]);
        memory_manager.unmap(OTHER_VA + 0x2000, 0x1000);
        assert_eq!(is_exposed(), [true, false]);
    }

    #[test]
    fn buffers_stay_exposed_as_long_as_any_page_table_has_them() {
        let (mut cache, memory_manager) = make_cache_and_mappings();
        let renderer = AddressedRenderer::new();
        let buffer = buffer_at(&cache, PA);
        buffer.mark_gpu_divergent();
        let mut tables = [BdaPageTable::new(), BdaPageTable::new()];
        for table in &mut tables {
            table.sync(
                &renderer,
                &mut cache,
                &memory_manager,
                0,
                0,
                false,
                Vec::new,
            );
        }

        let [first, second] = &mut tables;
        first.dispose(&renderer);
        assert!(buffer.is_bda_exposed());
        second.dispose(&renderer);
        assert!(!buffer.is_bda_exposed());

        first.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert!(buffer.is_bda_exposed());
        assert_eq!(address_at(first, 0), device_address(buffer.handle()));
    }

    #[test]
    fn merged_buffers_take_the_place_of_what_they_replace() {
        let (mut cache, memory_manager) = make_cache_and_mappings();
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        let parts = [buffer_at(&cache, PA), buffer_at(&cache, PA + 0x2000)];
        for part in &parts {
            part.mark_gpu_divergent();
        }
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert_eq!(table.overlay_refs.counts.len(), 2);

        // Changes elsewhere in the same table do not affect them.
        cache.create_buffer(PA + 0x3000, 0x1000, BufferStage::None);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert_eq!(table.overlay_refs.counts.len(), 2);
        assert!(parts.iter().all(|part| part.is_bda_exposed()));

        cache.create_buffer(PA, 0x3000, BufferStage::None);
        let merged = buffer_at(&cache, PA);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        let counts = &table.overlay_refs.counts;
        assert_eq!(counts.len(), 1);
        assert_eq!(counts[&(Arc::as_ptr(&merged) as usize)].1, 1);
        assert_eq!(
            address_at(&table, 0x1000),
            device_address(merged.handle()) + 0x1000
        );
        assert!(merged.is_bda_exposed());
        assert!(!parts.iter().any(|part| part.is_bda_exposed()));

        memory_manager.unmap(VA, 0x4000);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert!(!merged.is_bda_exposed());
        assert_eq!(table.overlay_refs.counts.len(), 0);
    }

    #[test]
    fn unmapping_l0_deletes_empty_l2_table_and_releases_overlays() {
        const L0: usize = (VA >> 26) as usize;

        let (mut cache, memory_manager) = make_cache_and_mappings();
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        let buffer = buffer_at(&cache, PA);
        buffer.mark_gpu_divergent();
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        let handle = table.l2_tables[&L0].handle;
        assert_eq!(table.l1_entries[L0], device_address(handle));
        assert!(buffer.is_bda_exposed());

        // Not before all of it is unmapped.
        memory_manager.unmap(VA + 0x1000, 0x3000);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert_eq!(table.l2_tables[&L0].handle, handle);
        assert!(buffer.is_bda_exposed());
        assert!(!renderer.deleted.lock().unwrap().contains(&handle));

        memory_manager.unmap(VA, 0x1000);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert!(table.l2_tables.is_empty());
        assert_eq!(table.l1_entries[L0], 0);
        assert!(!buffer.is_bda_exposed());
        assert!(table.overlay_refs.counts.is_empty());
        let deletions = |handle| {
            let deleted = renderer.deleted.lock().unwrap();
            deleted.iter().filter(|&&other| other == handle).count()
        };
        assert_eq!(deletions(handle), 1);

        // It gets a new one as soon as there is anything mapped again.
        memory_manager.map(PA, VA, 0x4000, PteKind::Pitch);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        let new_handle = table.l2_tables[&L0].handle;
        assert_ne!(new_handle, handle);
        assert_eq!(table.l1_entries[L0], device_address(new_handle));
        assert_eq!(address_at(&table, 0), device_address(buffer.handle()));
        assert!(buffer.is_bda_exposed());

        table.dispose(&renderer);
        assert_eq!(table.l1_entries[L0], 0);
        assert_eq!([deletions(handle), deletions(new_handle)], [1, 1]);
    }

    #[test]
    fn host_slabs_take_the_place_of_evicted_buffers() {
        let (mut cache, memory_manager) = make_cache_and_mappings();
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        let first = buffer_at(&cache, PA);
        first.mark_gpu_divergent();
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert_eq!(address_at(&table, 0), device_address(first.handle()));

        assert_eq!(cache.evict_all_physical_buffers(), 2);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        for offset in [0, 0x1000, 0x2000, 0x3000] {
            assert_eq!(address_at(&table, offset), dram_address_at(&table, offset));
        }
        assert!(table.overlay_refs.counts.is_empty());
        assert_eq!(cache.buffer_count(), 0);
    }

    #[test]
    fn evicted_buffers_without_host_slab_are_created_again() {
        /// In another L0 slot than `VA`.
        const OTHER_VA: u64 = VA + (1 << 26);

        let (mut cache, memory_manager) = make_cache_and_mappings();
        memory_manager.map(PA, OTHER_VA, 0x4000, PteKind::Pitch);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        // Not imported because of a texture.
        let textures = || vec![(PA + 0x2000, PA + 0x4000)];
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            textures,
        );

        assert_eq!(cache.evict_all_physical_buffers(), 2);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            textures,
        );
        assert_eq!(cache.buffer_count(), 1);
        let second = buffer_at(&cache, PA + 0x2000);
        assert_eq!((second.address(), second.size()), (PA + 0x2000, 0x1000));
        assert!(second.is_bda_exposed());
        for offset in [0, OTHER_VA - VA] {
            assert_eq!(address_at(&table, offset), dram_address_at(&table, 0));
            assert_eq!(
                address_at(&table, offset + 0x2000),
                device_address(second.handle())
            );
            assert_eq!(address_at(&table, offset + 0x3000), 0);
        }
        let counts = &table.overlay_refs.counts;
        assert_eq!(counts.len(), 1);
        assert_eq!(counts[&(Arc::as_ptr(&second) as usize)].1, 2);
    }

    #[test]
    fn evicted_buffers_are_backed_again_without_host_import() {
        let (renderer, phys, context) = make_test_deps(0x4_0000);
        let memory_manager = MemoryManager::new(Box::new(Arc::clone(&phys)));
        memory_manager.map(PA, VA, 0x4000, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer, phys, context);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();

        for _ in 0..3 {
            table.sync(
                &renderer,
                &mut cache,
                &memory_manager,
                0,
                0,
                false,
                Vec::new,
            );
            assert_eq!(cache.buffer_count(), 1);
            let buffer = buffer_at(&cache, PA);
            for offset in [0, 0x1000, 0x2000, 0x3000] {
                assert_eq!(
                    address_at(&table, offset),
                    device_address(buffer.handle()) + offset
                );
            }
            assert_eq!(table.overlay_refs.counts.len(), 1);
            assert_eq!(table.auto_backed_bytes, 0x4000);
            assert_eq!(cache.evict_all_physical_buffers(), 1);
        }

        // Nothing is left to back once it is not mapped anymore.
        memory_manager.unmap(VA, 0x4000);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert_eq!(cache.buffer_count(), 0);
        assert_eq!(table.auto_backed_bytes, 0);
    }

    #[test]
    fn only_buffers_without_a_host_slab_to_fall_back_to_are_in_use_every_frame() {
        // The frame number of these is always zero.
        let (renderer, phys, context) = make_test_deps(0x4_0000);
        let memory_manager = MemoryManager::new(Box::new(Arc::clone(&phys)));
        memory_manager.map(PA, VA, 0x4000, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer, phys, context);
        cache.create_buffer(PA, 0x4000, BufferStage::None);
        let buffer = buffer_at(&cache, PA);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        buffer.touch_used_frame(7);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert_eq!(buffer.last_used_frame(), 0);

        let (mut cache, memory_manager) = make_cache_and_mappings();
        let buffer = buffer_at(&cache, PA);
        buffer.mark_gpu_divergent();
        let mut table = BdaPageTable::new();
        buffer.touch_used_frame(7);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert!(buffer.is_bda_exposed());
        assert_eq!(buffer.last_used_frame(), 7);
    }

    #[test]
    fn merged_ranges_are_sorted_and_disjoint() {
        let mut ranges = vec![(8, 9), (1, 3), (2, 4), (4, 5), (1, 2)];
        merge_ranges(&mut ranges);
        assert_eq!(ranges, vec![(1, 5), (8, 9)]);
    }

    #[test]
    fn l2_pa_index_matches_full_scan_for_overlapping_and_adjacent_ranges() {
        // Includes nested ranges inside a wide enclosing span, exact touching
        // endpoints, duplicate `min_pa` values, and disjoint high-PA intervals.
        let raw: &[(u64, u64, usize)] = &[
            (0x1000, 0x10_0000, 0),
            (0x2000, 0x4000, 1),
            (0x4000, 0x6000, 2),
            (0x4000, 0x9000, 3),
            (0x5_0000, 0x6_0000, 4),
            (0x10_0000, 0x12_0000, 5),
            (0x20_0000, 0x21_0000, 6),
        ];
        let mut index: Vec<L2PaIndexEntry> = raw
            .iter()
            .map(|&(min_pa, max_pa, l0)| L2PaIndexEntry {
                min_pa,
                max_pa,
                prefix_max_pa: max_pa,
                pa_bloom: pa_range_bloom(min_pa, max_pa),
                l0,
            })
            .collect();
        index.sort_unstable_by_key(|e| (e.min_pa, e.max_pa, e.l0));
        let mut running_max = 0u64;
        for entry in &mut index {
            running_max = running_max.max(entry.max_pa);
            entry.prefix_max_pa = running_max;
        }

        let queries: &[&[(u64, u64)]] = &[
            &[],
            &[(0x0, 0x1000)],
            &[(0x1000, 0x2000)],
            &[(0x3000, 0x4000)],
            &[(0x4000, 0x5000)],
            &[(0x6000, 0x7000)],
            &[(0x9000, 0x5_0000)],
            &[(0x10_0000, 0x11_0000)],
            &[(0x12_0000, 0x20_0000)],
            &[(0x21_0000, 0x22_0000)],
            &[(0x2000, 0x3000), (0x20_0000, 0x20_1000)],
            &[(0x5_5000, 0x5_8000), (0x11_0000, 0x11_5000)],
            &[(0x0, 0x30_0000)],
        ];

        let mut actual = Vec::new();
        for &deltas in queries {
            actual.clear();
            collect_overlapping_l0s(&index, deltas, &mut actual);
            let mut deduped = actual.clone();
            deduped.sort_unstable();
            deduped.dedup();
            assert_eq!(actual.len(), deduped.len(), "duplicate l0 for {deltas:?}");

            let mut expected: Vec<usize> = raw
                .iter()
                .filter_map(|&(min_pa, max_pa, l0)| {
                    deltas
                        .iter()
                        .any(|&(s, e)| s < max_pa && e > min_pa)
                        .then_some(l0)
                })
                .collect();
            expected.sort_unstable();
            assert_eq!(deduped, expected, "mismatch for {deltas:?}");
        }
    }

    #[test]
    fn unoverlaid_l0s_and_conditional_unoverlaid_gen_stay_in_sync() {
        const L0_0: usize = (VA >> 26) as usize;
        const VA_1: u64 = VA + (1 << 26);
        const L0_1: usize = (VA_1 >> 26) as usize;
        const VA_2: u64 = VA + (2 << 26);
        const L0_2: usize = (VA_2 >> 26) as usize;

        let (mut cache, memory_manager) = make_cache_and_mappings();
        // L0_1 maps PA + 0x5000..0x6000 (initially no buffer).
        memory_manager.map(PA + 0x5000, VA_1, 0x1000, PteKind::Pitch);
        // L0_2 maps PA + 0x8000..0x9000 with a clean buffer.
        cache.create_buffer(PA + 0x8000, 0x1000, BufferStage::None);
        memory_manager.map(PA + 0x8000, VA_2, 0x1000, PteKind::Pitch);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        let mm_id = memory_manager.id();

        let b0 = buffer_at(&cache, PA);
        let b0_second = buffer_at(&cache, PA + 0x2000);
        let b2 = buffer_at(&cache, PA + 0x8000);

        // Initial read-only sync leaves L0_0 and L0_2 unoverlaid and bumps the gen.
        let gen0 = bda_unoverlaid_gen_for_mm(mm_id);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert!(table.has_unoverlaid_buffers);
        assert!(table.last_sync_bumped_unoverlaid_gen);
        assert!(bda_unoverlaid_gen_for_mm(mm_id) > gen0);
        let mut unov = table.unoverlaid_l0s.clone();
        unov.sort_unstable();
        assert_eq!(unov, vec![L0_0, L0_2]);

        // Diverging both buffers in L0_0 overlays them via `l2_pa_index` delta path
        // without adding any new unoverlaid buffer -> must NOT bump unoverlaid gen.
        assert!(b0.mark_gpu_divergent());
        assert!(b0_second.mark_gpu_divergent());
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert!(table.has_unoverlaid_buffers);
        assert!(!table.last_sync_bumped_unoverlaid_gen);
        assert_eq!(address_at(&table, 0), device_address(b0.handle()));
        assert_eq!(
            address_at(&table, 0x2000),
            device_address(b0_second.handle())
        );
        // `unoverlaid_l0s` stays in exact parity with `table.l2_tables`.
        let mut expected_unov: Vec<usize> = table
            .l2_tables
            .iter()
            .filter_map(|(&l0, t)| t.has_unoverlaid.then_some(l0))
            .collect();
        expected_unov.sort_unstable();
        let mut actual_unov = table.unoverlaid_l0s.clone();
        actual_unov.sort_unstable();
        assert_eq!(actual_unov, expected_unov);

        // Creating a new clean buffer in L0_1 leaves it unoverlaid -> MUST bump gen
        // and add L0_1 to `unoverlaid_l0s`.
        let gen_before_new = bda_unoverlaid_gen_for_mm(mm_id);
        cache.create_buffer(PA + 0x5000, 0x1000, BufferStage::None);
        let b1 = buffer_at(&cache, PA + 0x5000);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert!(table.has_unoverlaid_buffers);
        assert!(table.last_sync_bumped_unoverlaid_gen);
        assert!(bda_unoverlaid_gen_for_mm(mm_id) > gen_before_new);
        assert!(table.unoverlaid_l0s.contains(&L0_1));
        assert!(table.unoverlaid_l0s.contains(&L0_2));

        // Write-capable sync promotes ONLY `unoverlaid_l0s` and clears
        // `unoverlaid_l0s` without bumping the unoverlaid gen.
        table.sync(&renderer, &mut cache, &memory_manager, 0, 0, true, Vec::new);
        assert!(!table.has_unoverlaid_buffers);
        assert!(!table.last_sync_bumped_unoverlaid_gen);
        assert_eq!(table.unoverlaid_l0s, [] as [usize; 0]);
        assert_eq!(address_at(&table, VA_1 - VA), device_address(b1.handle()));
        assert_eq!(address_at(&table, VA_2 - VA), device_address(b2.handle()));
        assert!(b1.is_bda_exposed());
        assert!(b2.is_bda_exposed());

        // Remapping L0_2 onto a fresh clean buffer adds L0_2 back to `unoverlaid_l0s`,
        // and unmapping L0_2 removes it cleanly from both `unoverlaid_l0s` and `l2_pa_index`.
        cache.create_buffer(PA + 0xA000, 0x1000, BufferStage::None);
        memory_manager.map(PA + 0xA000, VA_2, 0x1000, PteKind::Pitch);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert!(table.has_unoverlaid_buffers);
        assert!(table.last_sync_bumped_unoverlaid_gen);
        assert_eq!(table.unoverlaid_l0s, vec![L0_2]);
        assert!(table.l2_pa_index.iter().any(|e| e.l0 == L0_2));

        memory_manager.unmap(VA_2, 0x1000);
        table.sync(
            &renderer,
            &mut cache,
            &memory_manager,
            0,
            0,
            false,
            Vec::new,
        );
        assert!(!table.has_unoverlaid_buffers);
        assert!(!table.last_sync_bumped_unoverlaid_gen);
        assert_eq!(table.unoverlaid_l0s, [] as [usize; 0]);
        assert!(!table.l2_pa_index.iter().any(|e| e.l0 == L0_2));
    }

    #[test]
    fn writes_raw_hysteresis_overlays_clean_buffers_for_eight_frames_and_expires() {
        let mut s = Scattered::new(6, 1);
        let mm_id = s.memory_manager.id();

        // Pure read-only workload on frame 1 leaves clean buffers unoverlaid.
        s.advance_frames(1);
        s.sync(false);
        assert!(s.table.has_unoverlaid_buffers);
        assert!(s.table.last_sync_bumped_unoverlaid_gen);

        // First `writes_raw = true` sync on frame 1 overlays existing clean buffers
        // and arms the 8-frame hysteresis window.
        s.sync(true);
        assert!(!s.table.has_unoverlaid_buffers);
        assert!(!s.table.last_sync_bumped_unoverlaid_gen);

        // New clean buffer created on frame 2 (delta = 1 <= 8) synced read-only
        // must be overlaid immediately without bumping `BDA_UNOVERLAID_GEN_BY_MM`.
        s.advance_frames(1);
        let gen_before = bda_unoverlaid_gen_for_mm(mm_id);
        s.cache
            .create_buffer(PA + PAGE_SIZE, PAGE_SIZE, BufferStage::None);
        s.sync(false);
        assert!(!s.table.has_unoverlaid_buffers);
        assert!(!s.table.last_sync_bumped_unoverlaid_gen);
        assert_eq!(bda_unoverlaid_gen_for_mm(mm_id), gen_before);
        assert_eq!(
            address_at(&s.table, PAGE_SIZE),
            device_address(s.buffer(1).handle())
        );

        // Frame `1 + WRITES_RAW_HYSTERESIS_FRAMES` (`delta == 2`) is still inside
        // the hysteresis window.
        s.advance_frames(WRITES_RAW_HYSTERESIS_FRAMES - 1);
        s.cache
            .create_buffer(PA + 2 * PAGE_SIZE, PAGE_SIZE, BufferStage::None);
        s.sync(false);
        assert!(!s.table.has_unoverlaid_buffers);
        assert!(!s.table.last_sync_bumped_unoverlaid_gen);
        assert_eq!(
            address_at(&s.table, 2 * PAGE_SIZE),
            device_address(s.buffer(2).handle())
        );

        // Frame `2 + WRITES_RAW_HYSTERESIS_FRAMES` (`delta == 3 > 2`) expires hysteresis:
        // a newly created clean buffer stays unoverlaid on a read-only sync.
        s.advance_frames(1);
        let gen_before_expire = bda_unoverlaid_gen_for_mm(mm_id);
        s.cache
            .create_buffer(PA + 3 * PAGE_SIZE, PAGE_SIZE, BufferStage::None);
        s.sync(false);
        assert!(s.table.has_unoverlaid_buffers);
        assert!(s.table.last_sync_bumped_unoverlaid_gen);
        assert!(bda_unoverlaid_gen_for_mm(mm_id) > gen_before_expire);
    }

    /// Renderer whose host-memory imports derive deterministic handles from
    /// `host_ptr` and support optional failure injection for parallel cold-init tests.
    struct HostPtrKeyedRenderer {
        inner: AddressedRenderer,
        import_counts: Mutex<HashMap<usize, usize>>,
        fail_null_ptr: Option<usize>,
        fail_zero_bda_ptr: Option<usize>,
    }

    impl HostPtrKeyedRenderer {
        fn new() -> Self {
            Self {
                inner: AddressedRenderer::new(),
                import_counts: Mutex::new(HashMap::new()),
                fail_null_ptr: None,
                fail_zero_bda_ptr: None,
            }
        }
    }

    impl BackendRenderer for HostPtrKeyedRenderer {
        type Pipeline = <AddressedRenderer as BackendRenderer>::Pipeline;
        type Window = <AddressedRenderer as BackendRenderer>::Window;
        type Texture = <AddressedRenderer as BackendRenderer>::Texture;
        type Program = <AddressedRenderer as BackendRenderer>::Program;
        type Sampler = <AddressedRenderer as BackendRenderer>::Sampler;
        type CounterEvent = <AddressedRenderer as BackendRenderer>::CounterEvent;
        type ImageArray = <AddressedRenderer as BackendRenderer>::ImageArray;
        type TextureArray = <AddressedRenderer as BackendRenderer>::TextureArray;
        type InterruptAction = <AddressedRenderer as BackendRenderer>::InterruptAction;

        fn get_buffer_device_address(&self, buffer: BufferHandle) -> u64 {
            if let Some(fail_ptr) = self.fail_zero_bda_ptr {
                let fail_raw = (fail_ptr / HOST_SLAB_BYTES) as u64 + 0x1000;
                if buffer.as_raw() == fail_raw {
                    return 0;
                }
            }
            self.inner.get_buffer_device_address(buffer)
        }
        fn create_buffer_from_host_memory(&self, host_ptr: usize, _size: i32) -> BufferHandle {
            *self
                .import_counts
                .lock()
                .unwrap()
                .entry(host_ptr)
                .or_insert(0) += 1;
            if self.fail_null_ptr == Some(host_ptr) {
                return BufferHandle::NULL;
            }
            BufferHandle::from_raw((host_ptr / HOST_SLAB_BYTES) as u64 + 0x1000)
        }
        fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle {
            self.inner.create_buffer(size, access)
        }
        fn delete_buffer(&self, buffer: BufferHandle) {
            self.inner.delete_buffer(buffer);
        }
        fn get_cleanup_sync(&self) -> u64 {
            self.inner.get_cleanup_sync()
        }
        fn prefer_threading(&self) -> bool {
            self.inner.prefer_threading()
        }
        fn pipeline(&self) -> &Self::Pipeline {
            self.inner.pipeline()
        }
        fn window(&self) -> &Self::Window {
            self.inner.window()
        }
        fn program_count(&self) -> u32 {
            self.inner.program_count()
        }
        fn initialize(&mut self, log_level: GraphicsDebugLevel) {
            self.inner.initialize(log_level);
        }
        fn background_context_action(&self, action: Box<dyn FnOnce() + Send>, always: bool) {
            self.inner.background_context_action(action, always);
        }
        fn create_program(&self, sources: &[ShaderSource], info: ShaderInfo) -> Self::Program {
            self.inner.create_program(sources, info)
        }
        fn create_buffer_from_host(&self, pointer: *const u8, size: i32) -> BufferHandle {
            self.inner.create_buffer_from_host(pointer, size)
        }
        fn prepare_host_mapping(&self, address: usize, size: u64) -> bool {
            self.inner.prepare_host_mapping(address, size)
        }
        fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
            self.inner.create_texture(info)
        }
        fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler {
            self.inner.create_sampler(info)
        }
        fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
            self.inner.create_texture_array(size, is_buffer)
        }
        fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
            self.inner.create_image_array(size, is_buffer)
        }
        fn create_sync(&self, id: u64, strict: bool) {
            self.inner.create_sync(id, strict);
        }
        fn get_current_sync(&self) -> u64 {
            self.inner.get_current_sync()
        }
        fn get_capabilities(&self) -> Capabilities {
            self.inner.get_capabilities()
        }
        fn get_hardware_info(&self) -> HardwareInfo {
            self.inner.get_hardware_info()
        }
        fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
            self.inner.get_buffer_data(buffer, offset, size)
        }
        fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            self.inner.set_buffer_data(buffer, offset, data);
        }
        fn update_counters(&self) {
            self.inner.update_counters();
        }
        fn pre_frame(&self) {
            self.inner.pre_frame();
        }
        fn report_counter(
            &self,
            counter_type: CounterType,
            divisor: f32,
            host_reserved: bool,
        ) -> Self::CounterEvent {
            self.inner
                .report_counter(counter_type, divisor, host_reserved)
        }
        fn reset_counter(&self, counter_type: CounterType) {
            self.inner.reset_counter(counter_type);
        }
        fn wait_sync(&self, id: u64) {
            self.inner.wait_sync(id);
        }
        fn set_interrupt_action(&self, action: Box<Self::InterruptAction>) {
            self.inner.set_interrupt_action(action);
        }
        fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
            self.inner.screenshot()
        }
        fn create_buffer_sparse(&self, storage_buffers: &[BufferRange]) -> BufferHandle {
            self.inner.create_buffer_sparse(storage_buffers)
        }
        fn load_program_binary(
            &self,
            program_binary: &[u8],
            has_fragment_shader: bool,
            info: ShaderInfo,
        ) -> Self::Program {
            self.inner
                .load_program_binary(program_binary, has_fragment_shader, info)
        }
    }

    #[test]
    fn parallel_cold_init_matches_sequential_slabs_and_l2_entries() {
        const L0_STRIDE: u64 = 1u64 << 26;

        let (buf_renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mut cache = BufferCache::new(buf_renderer, phys, ctx);
        // Page 0 has a GPU-divergent buffer (overlaid in Pass 1 -> slab skipped),
        // while pages 1..=11 span 11 distinct DRAM slabs with duplicate aliases
        // across three L0 slots (`L0 = 0, 1, 2`).
        cache.create_buffer(PA, PAGE_SIZE, BufferStage::None);
        let overlaid_buf = buffer_at(&cache, PA);
        overlaid_buf.force_dirty(PA, 4);

        let mm = MemoryManager::new(Box::new(ScatteredDram));
        mm.map(PA, VA, 12 * PAGE_SIZE, PteKind::Pitch);
        // Duplicate aliases into L0=1 and L0=2 referencing overlapping & fresh slabs.
        mm.map(
            PA + 2 * PAGE_SIZE,
            L0_STRIDE + VA,
            6 * PAGE_SIZE,
            PteKind::Pitch,
        );
        mm.map(
            PA + 6 * PAGE_SIZE,
            2 * L0_STRIDE + VA,
            10 * PAGE_SIZE,
            PteKind::Pitch,
        );

        let parallel_renderer = HostPtrKeyedRenderer::new();
        let mut parallel_table = BdaPageTable::new();
        let l1_bda =
            parallel_table.sync(&parallel_renderer, &mut cache, &mm, 0, 0, false, Vec::new);
        assert_ne!(l1_bda, 0);
        assert!(parallel_table.host_import_supported);

        // Every imported host pointer must be imported at most once (zero duplicate
        // imports across duplicate aliases in L0=0, L0=1, L0=2).
        {
            let counts = parallel_renderer.import_counts.lock().unwrap();
            assert!(counts.len() >= PARALLEL_SLAB_IMPORT_MIN);
            for (&ptr, &count) in &*counts {
                assert_eq!(count, 1, "host_ptr {ptr:#x} imported {count} times");
            }
        }

        // Build a sequential reference slab table with `ensure_host_slab` over the
        // exact same slab indices and verify 100% identical `(handle, bda)` and L2 entries.
        let seq_renderer = HostPtrKeyedRenderer::new();
        let mut seq_slabs = HashMap::new();
        let mut seq_checked = false;
        let mut seq_supported = false;
        let (backing_base, backing_size) = ScatteredDram.backing_host_info().unwrap();
        let mut sorted_slabs: Vec<usize> = parallel_table.host_slabs.keys().copied().collect();
        sorted_slabs.sort_unstable();
        for &slab_idx in &sorted_slabs {
            let bda = ensure_host_slab(
                &seq_renderer,
                &ScatteredDram,
                backing_base,
                backing_size,
                &mut seq_slabs,
                &mut seq_checked,
                &mut seq_supported,
                slab_idx,
            )
            .expect("sequential import");
            assert_eq!(parallel_table.host_slabs[&slab_idx].address, bda);
        }
        let buffers = |slabs: &HashMap<usize, HostSlab>| -> HashMap<_, _> {
            let slabs = slabs.iter();
            slabs
                .map(|(&slab_idx, slab)| (slab_idx, (slab.handle, slab.address)))
                .collect()
        };
        assert_eq!(buffers(&parallel_table.host_slabs), buffers(&seq_slabs));

        // Verify every mapped page across L0=0, 1, 2 resolved to the expected BDA.
        assert_eq!(
            address_at(&parallel_table, 0),
            device_address(overlaid_buf.handle())
        );
        let expected_bda = |page: u64| {
            let dram_pa = ScatteredDram
                .translate_to_backing_pa(PA + page * PAGE_SIZE)
                .unwrap();
            let slab_idx = (dram_pa as usize) / HOST_SLAB_BYTES;
            seq_slabs[&slab_idx].address + (dram_pa % (HOST_SLAB_BYTES as u64))
        };
        for (l0, start_i, base_page, count) in
            [(0usize, 1u64, 0u64, 12u64), (1, 0, 2, 6), (2, 0, 6, 10)]
        {
            let l2 = &parallel_table.l2_tables[&l0];
            for i in start_i..count {
                let l1_idx = (((VA + i * PAGE_SIZE) >> 12) & 0x3FFF) as usize;
                assert_eq!(l2.entries[l1_idx], expected_bda(base_page + i));
            }
        }
        parallel_table.dispose(&parallel_renderer);
    }

    #[test]
    fn parallel_slab_import_handles_failure_without_leaking_buffers() {
        let (backing_base, backing_size) = ScatteredDram.backing_host_info().unwrap();
        let slabs: Vec<usize> = (1..=12).collect();

        // Case 1: `get_buffer_device_address` returns 0 on slab 5 AFTER zero-copy
        // was already confirmed supported -> handle must be deleted without leak,
        // slab 5 stays absent from `host_slabs`, `supported` stays `true`, and all
        // remaining 11 slabs still import via sequential retry.
        {
            let mut renderer = HostPtrKeyedRenderer::new();
            let fail_ptr = backing_base + 5 * HOST_SLAB_BYTES;
            renderer.fail_zero_bda_ptr = Some(fail_ptr);
            let mut host_slabs = HashMap::new();
            let mut checked = true;
            let mut supported = true;
            ensure_host_slabs_parallel(
                &renderer,
                &ScatteredDram,
                backing_base,
                backing_size,
                &mut host_slabs,
                &mut checked,
                &mut supported,
                &slabs,
            );
            assert!(checked);
            assert!(supported);
            assert!(!host_slabs.contains_key(&5));
            assert_eq!(host_slabs.len(), 11);
            let expected_deleted =
                BufferHandle::from_raw((fail_ptr / HOST_SLAB_BYTES) as u64 + 0x1000);
            assert!(
                renderer
                    .inner
                    .deleted
                    .lock()
                    .unwrap()
                    .contains(&expected_deleted),
                "zero-BDA handle must be deleted without leaking"
            );
            for slab in host_slabs.into_values() {
                renderer.delete_buffer(slab.handle);
            }
        }

        // Case 2: `create_buffer_from_host_memory` returns NULL on slab 4 AFTER
        // zero-copy was confirmed supported -> `supported` stays `true`, no NULL
        // handle enters `host_slabs`, and all remaining 11 slabs import cleanly.
        {
            let mut renderer = HostPtrKeyedRenderer::new();
            renderer.fail_null_ptr = Some(backing_base + 4 * HOST_SLAB_BYTES);
            let mut host_slabs = HashMap::new();
            let mut checked = true;
            let mut supported = true;
            ensure_host_slabs_parallel(
                &renderer,
                &ScatteredDram,
                backing_base,
                backing_size,
                &mut host_slabs,
                &mut checked,
                &mut supported,
                &slabs,
            );
            assert!(checked);
            assert!(supported);
            assert!(!host_slabs.contains_key(&4));
            assert_eq!(host_slabs.len(), 11);
            assert!(
                host_slabs
                    .values()
                    .all(|slab| slab.handle != BufferHandle::NULL && slab.address != 0)
            );
        }

        // Case 3: initial probe (`checked = false, supported = false`) fails with
        // zero successes -> `supported` is set `false` and handle deleted without leak.
        {
            let mut renderer = HostPtrKeyedRenderer::new();
            let fail_ptr = backing_base + 5 * HOST_SLAB_BYTES;
            renderer.fail_zero_bda_ptr = Some(fail_ptr);
            let mut host_slabs = HashMap::new();
            let mut checked = false;
            let mut supported = false;
            ensure_host_slabs_parallel(
                &renderer,
                &ScatteredDram,
                backing_base,
                backing_size,
                &mut host_slabs,
                &mut checked,
                &mut supported,
                &[5],
            );
            assert!(checked);
            assert!(!supported);
            assert!(host_slabs.is_empty());
            let expected_deleted =
                BufferHandle::from_raw((fail_ptr / HOST_SLAB_BYTES) as u64 + 0x1000);
            assert!(
                renderer
                    .inner
                    .deleted
                    .lock()
                    .unwrap()
                    .contains(&expected_deleted),
                "initial-probe zero-BDA handle must be deleted without leaking"
            );
        }
    }

    #[test]
    fn parallel_slab_failure_after_probe_preserves_zero_copy_and_backs_missing_slab() {
        let (backing_base, _) = ScatteredDram.backing_host_info().unwrap();
        let (buf_renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mut cache = BufferCache::new(buf_renderer, phys, ctx);
        let mm = MemoryManager::new(Box::new(ScatteredDram));
        mm.map(PA, VA, 12 * PAGE_SIZE, PteKind::Pitch);

        // Page 0 (`slab_idx = 16`) succeeds during the initial probe, proving
        // zero-copy is supported; page 5 (`slab_idx = 21`) fails during Step 1b
        // parallel slab import and sequential retry.
        let failed_page = 5u64;
        let failed_dram_pa = ScatteredDram
            .translate_to_backing_pa(PA + failed_page * PAGE_SIZE)
            .unwrap();
        let failed_slab_idx = (failed_dram_pa as usize) / HOST_SLAB_BYTES;
        let mut renderer = HostPtrKeyedRenderer::new();
        renderer.fail_null_ptr = Some(backing_base + failed_slab_idx * HOST_SLAB_BYTES);

        let mut table = BdaPageTable::new();
        let l1_bda = table.sync(&renderer, &mut cache, &mm, 0, 0, false, Vec::new);
        assert_ne!(l1_bda, 0);
        assert!(
            table.host_import_supported,
            "transient slab failure after successful probe must not disable zero-copy"
        );
        assert!(!table.host_slabs.contains_key(&failed_slab_idx));
        assert_eq!(table.host_slabs.len(), 11);

        // Every mapped page must have a non-zero L2 BDA: page 5 backed by a
        // fallback BufferCache entry, all other 11 pages backed by host slabs.
        let fallback_buf = buffer_at(&cache, PA + failed_page * PAGE_SIZE);
        for i in 0..12u64 {
            let entry = address_at(&table, i * PAGE_SIZE);
            assert_ne!(entry, 0, "mapped page {i} must never have a null L2 entry");
            if i == failed_page {
                assert_eq!(entry, device_address(fallback_buf.handle()));
            } else {
                let dram_pa = ScatteredDram
                    .translate_to_backing_pa(PA + i * PAGE_SIZE)
                    .unwrap();
                let slab_idx = (dram_pa as usize) / HOST_SLAB_BYTES;
                let expected =
                    table.host_slabs[&slab_idx].address + (dram_pa % (HOST_SLAB_BYTES as u64));
                assert_eq!(entry, expected);
            }
        }
        table.dispose(&renderer);
    }

    #[test]
    fn pure_ubo_buffers_overlay_during_hysteresis_and_skip_after_expiry() {
        let mut s = Scattered::new(6, 1);

        // Arm the 8-frame `writes_raw` hysteresis window on frame 1.
        s.advance_frames(1);
        s.sync(true);
        assert!(!s.table.has_unoverlaid_buffers);

        // On frame 2 (inside hysteresis), create a bound pure-UBO buffer and
        // sync read-only (`writes_raw = false`): it MUST overlay immediately so
        // `BDA_UNOVERLAID_GEN_BY_MM` does not ping-pong before the next
        // `writes_raw` compute dispatch in the same hysteresis window.
        let unoverlaid_before = bda_unoverlaid_gen_for_mm(s.memory_manager.id());
        s.advance_frames(1);
        s.cache
            .create_buffer(PA + PAGE_SIZE, PAGE_SIZE, BufferStage::None);
        let ubo_buf = s.buffer(1);
        ubo_buf.mark_bound_kind(crate::memory::buffer::BOUND_KIND_UBO);
        assert!(ubo_buf.is_bound_pure_ubo_only());

        s.sync(false);
        assert!(!s.table.has_unoverlaid_buffers);
        assert!(ubo_buf.is_bda_exposed());
        assert_eq!(
            address_at(&s.table, PAGE_SIZE),
            device_address(ubo_buf.handle())
        );
        assert_eq!(
            bda_unoverlaid_gen_for_mm(s.memory_manager.id()),
            unoverlaid_before,
            "pure-UBO buffer during active hysteresis must not bump BDA_UNOVERLAID_GEN"
        );

        // After hysteresis expires (`> WRITES_RAW_HYSTERESIS_FRAMES`), a new
        // pure-UBO buffer stays unoverlaid on its zero-copy host slab on
        // read-only syncs until a real `writes_raw = true` or GPU divergence.
        s.advance_frames(WRITES_RAW_HYSTERESIS_FRAMES + 1);
        s.cache
            .create_buffer(PA + 2 * PAGE_SIZE, PAGE_SIZE, BufferStage::None);
        let ubo_buf2 = s.buffer(2);
        ubo_buf2.mark_bound_kind(crate::memory::buffer::BOUND_KIND_UBO);
        s.sync(false);
        assert!(s.table.has_unoverlaid_buffers);
        assert!(!ubo_buf2.is_bda_exposed());
        assert_ne!(
            address_at(&s.table, 2 * PAGE_SIZE),
            device_address(ubo_buf2.handle())
        );

        // GPU divergence overlays it immediately even without `writes_raw`.
        assert!(ubo_buf2.mark_gpu_divergent());
        s.sync(false);
        assert!(!s.table.has_unoverlaid_buffers);
        assert!(ubo_buf2.is_bda_exposed());
        assert_eq!(
            address_at(&s.table, 2 * PAGE_SIZE),
            device_address(ubo_buf2.handle())
        );

        // And a fresh pure-UBO buffer after expiry promotes on `writes_raw = true`.
        s.cache
            .create_buffer(PA + 3 * PAGE_SIZE, PAGE_SIZE, BufferStage::None);
        let ubo_buf3 = s.buffer(3);
        ubo_buf3.mark_bound_kind(crate::memory::buffer::BOUND_KIND_UBO);
        s.sync(false);
        assert!(s.table.has_unoverlaid_buffers);
        assert!(!ubo_buf3.is_bda_exposed());
        s.sync(true);
        assert!(!s.table.has_unoverlaid_buffers);
        assert!(ubo_buf3.is_bda_exposed());
        assert_eq!(
            address_at(&s.table, 3 * PAGE_SIZE),
            device_address(ubo_buf3.handle())
        );
    }

    #[cfg(target_os = "linux")]
    struct SparseWatchDram {
        populated_slabs: Mutex<HashSet<usize>>,
        tracking: ryujinx_memory::tracking::MemoryTracking,
    }

    #[cfg(target_os = "linux")]
    struct NoopTrackable;

    #[cfg(target_os = "linux")]
    impl ryujinx_memory::tracking::TrackableMemory for NoopTrackable {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn tracking_reprotect(
            &self,
            _va: u64,
            _size: u64,
            _perm: ryujinx_memory::MemoryPermission,
            _guest: bool,
        ) {
        }
    }

    #[cfg(target_os = "linux")]
    impl SparseWatchDram {
        fn new(populated: &[usize]) -> Arc<Self> {
            let tracking = ryujinx_memory::tracking::MemoryTracking::new(
                Box::new(NoopTrackable),
                PAGE_SIZE as usize,
                false,
            );
            tracking.map(PA, 64 * PAGE_SIZE);
            Arc::new(Self {
                populated_slabs: Mutex::new(populated.iter().copied().collect()),
                tracking,
            })
        }

        fn slab_for_page(page: u64) -> usize {
            ((PA / PAGE_SIZE) + page) as usize
        }

        fn simulate_guest_write(&self, page: u64) {
            let slab = Self::slab_for_page(page);
            self.populated_slabs.lock().unwrap().insert(slab);
            let va = PA + page * PAGE_SIZE;
            let _ = self
                .tracking
                .virtual_memory_event(va, PAGE_SIZE, true, false, None, true);
        }
    }

    #[cfg(target_os = "linux")]
    impl PhysicalMemoryOps for SparseWatchDram {
        fn read(&self, pa: u64, data: &mut [u8]) {
            ImportedDram.read(pa, data);
        }
        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            ImportedDram.read_tracked(pa, data);
        }
        fn get_span(&self, pa: u64, size: usize, tracked: bool) -> Vec<u8> {
            ImportedDram.get_span(pa, size, tracked)
        }
        fn write(&self, _pa: u64, _data: &[u8]) {}
        fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
        fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
        fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
            false
        }
        fn is_mapped(&self, _pa: u64) -> bool {
            true
        }
        fn backing_host_info(&self) -> Option<(usize, usize)> {
            Some((HOST_SLAB_BYTES, SCATTERED_SLABS * HOST_SLAB_BYTES))
        }
        fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
            Some((pa / PAGE_SIZE) * HOST_SLAB_BYTES as u64 + pa % PAGE_SIZE)
        }
        fn commit_backing_range(&self, _backing_offset: usize, _len: usize) -> bool {
            true
        }
        fn backing_range_has_data(&self, backing_pa: u64, size: usize) -> bool {
            if size == 0 {
                return false;
            }
            let first = (backing_pa as usize) / HOST_SLAB_BYTES;
            let last = ((backing_pa as usize).saturating_add(size - 1)) / HOST_SLAB_BYTES;
            let populated = self.populated_slabs.lock().unwrap();
            (first..=last).any(|s| populated.contains(&s))
        }
        fn backing_range_has_hole(&self, backing_pa: u64, size: usize) -> bool {
            !self.backing_range_has_data(backing_pa, size)
        }
        fn begin_hole_write_tracking(
            &self,
            pa: u64,
            size: u64,
        ) -> Option<ryujinx_memory::tracking::RegionHandle> {
            Some(self.tracking.begin_tracking(
                pa,
                size,
                0,
                ryujinx_memory::tracking::RegionFlags::NONE,
            ))
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_all_hole_generic_slabs_are_skipped_while_populated_slabs_import() {
        let generic_kind = PteKind::Z16MS162C; // raw 0x06 == AMPERE_GENERIC_KIND
        assert_eq!(generic_kind as u8, AMPERE_GENERIC_KIND);

        let slab_0 = SparseWatchDram::slab_for_page(0);
        let slab_1 = SparseWatchDram::slab_for_page(1);
        let slab_2 = SparseWatchDram::slab_for_page(2);
        let slab_3 = SparseWatchDram::slab_for_page(3);
        let dram = SparseWatchDram::new(&[slab_1, slab_3]);

        let (buf_renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mut cache = BufferCache::new(buf_renderer, phys, ctx);
        let mm = MemoryManager::new(Box::new(Arc::clone(&dram)));
        mm.map(PA, VA, 4 * PAGE_SIZE, generic_kind);

        let renderer = HostPtrKeyedRenderer::new();
        let mut table = BdaPageTable::new();
        let l1_bda = table.sync(&renderer, &mut cache, &mm, 0, 0, false, Vec::new);
        assert_ne!(l1_bda, 0);
        assert!(table.host_import_supported);

        // Only populated slabs (pages 1 & 3) are imported; all-hole 0x06 slabs
        // (pages 0 & 2) are skipped and NOT auto-backed via `failed_slab_gaps`.
        assert_eq!(table.host_slabs.len(), 2);
        assert!(!table.host_slabs.contains_key(&slab_0));
        assert!(table.host_slabs.contains_key(&slab_1));
        assert!(!table.host_slabs.contains_key(&slab_2));
        assert!(table.host_slabs.contains_key(&slab_3));
        assert_eq!(table.auto_backed_bytes, 0);
        assert!(
            cache
                .find_physical_buffer_overlaps(PA, 4 * PAGE_SIZE)
                .is_empty(),
            "skipped all-hole slabs must not be pushed into failed_slab_gaps auto-backing"
        );

        assert_eq!(address_at(&table, 0), 0);
        assert_eq!(
            address_at(&table, PAGE_SIZE),
            table.host_slabs[&slab_1].address
        );
        assert_eq!(address_at(&table, 2 * PAGE_SIZE), 0);
        assert_eq!(
            address_at(&table, 3 * PAGE_SIZE),
            table.host_slabs[&slab_3].address
        );

        let l0 = (VA >> 26) as usize;
        assert!(
            !table.l2_tables[&l0].hole_watch_handles.is_empty(),
            "skipped all-hole slabs must register write-watch handles"
        );
        table.dispose(&renderer);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_skipped_hole_slab_write_watch_wakes_and_imports_slab() {
        let generic_kind = PteKind::Z16MS162C; // raw 0x06 == AMPERE_GENERIC_KIND
        assert_eq!(generic_kind as u8, AMPERE_GENERIC_KIND);

        let slab_0 = SparseWatchDram::slab_for_page(0);
        let slab_1 = SparseWatchDram::slab_for_page(1);
        let slab_2 = SparseWatchDram::slab_for_page(2);
        let dram = SparseWatchDram::new(&[slab_1]);

        let (buf_renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mut cache = BufferCache::new(buf_renderer, phys, ctx);
        let mm = MemoryManager::new(Box::new(Arc::clone(&dram)));
        mm.map(PA, VA, 3 * PAGE_SIZE, generic_kind);

        let renderer = HostPtrKeyedRenderer::new();
        let mut table = BdaPageTable::new();
        assert_ne!(
            table.sync(&renderer, &mut cache, &mm, 0, 0, false, Vec::new),
            0
        );
        assert_eq!(table.host_slabs.len(), 1);
        assert_eq!(address_at(&table, 0), 0);
        assert_eq!(
            address_at(&table, PAGE_SIZE),
            table.host_slabs[&slab_1].address
        );
        assert_eq!(address_at(&table, 2 * PAGE_SIZE), 0);

        // Idle sync with no CPU writes keeps all-hole slabs skipped.
        table.sync(&renderer, &mut cache, &mm, 0, 0, false, Vec::new);
        assert_eq!(table.host_slabs.len(), 1);
        assert_eq!(address_at(&table, 0), 0);

        // Simulate a guest CPU write landing on skipped page 0 (slab_0):
        // its write-watch fires and the next sync imports ONLY slab_0 while
        // keeping untouched slab_2 skipped.
        let gen_before = table.hole_slab_dirty_gen.load(Ordering::Acquire);
        dram.simulate_guest_write(0);
        assert!(table.hole_slab_dirty_gen.load(Ordering::Acquire) > gen_before);

        table.sync(&renderer, &mut cache, &mm, 0, 0, false, Vec::new);
        assert_eq!(table.host_slabs.len(), 2);
        assert!(table.host_slabs.contains_key(&slab_0));
        assert!(table.host_slabs.contains_key(&slab_1));
        assert!(!table.host_slabs.contains_key(&slab_2));
        assert_eq!(address_at(&table, 0), table.host_slabs[&slab_0].address);
        assert_eq!(
            address_at(&table, PAGE_SIZE),
            table.host_slabs[&slab_1].address
        );
        assert_eq!(address_at(&table, 2 * PAGE_SIZE), 0);
        assert_eq!(table.auto_backed_bytes, 0);

        table.dispose(&renderer);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_writes_raw_materializes_previously_skipped_hole_slabs() {
        let generic_kind = PteKind::Z16MS162C; // raw 0x06 == AMPERE_GENERIC_KIND
        assert_eq!(generic_kind as u8, AMPERE_GENERIC_KIND);

        let slab_0 = SparseWatchDram::slab_for_page(0);
        let slab_1 = SparseWatchDram::slab_for_page(1);
        let dram = SparseWatchDram::new(&[slab_1]);

        let (buf_renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mut cache = BufferCache::new(buf_renderer, phys, ctx);
        let mm = MemoryManager::new(Box::new(Arc::clone(&dram)));
        mm.map(PA, VA, 2 * PAGE_SIZE, generic_kind);

        let renderer = HostPtrKeyedRenderer::new();
        let mut table = BdaPageTable::new();

        // Read-only sync skips untouched all-hole slab_0 and bumps unoverlaid gen.
        assert_ne!(
            table.sync(&renderer, &mut cache, &mm, 0, 0, false, Vec::new),
            0
        );
        assert!(table.has_skipped_hole_slabs);
        assert!(table.last_sync_bumped_unoverlaid_gen);
        assert_eq!(address_at(&table, 0), 0);
        assert_eq!(
            address_at(&table, PAGE_SIZE),
            table.host_slabs[&slab_1].address
        );

        // Subsequent `writes_raw = true` sync (with NO remap or CPU write!) must
        // materialize slab_0 so GPU global stores are not silently dropped.
        assert_ne!(
            table.sync(&renderer, &mut cache, &mm, 0, 0, true, Vec::new),
            0
        );
        assert!(!table.has_skipped_hole_slabs);
        assert!(table.host_slabs.contains_key(&slab_0));
        assert_eq!(address_at(&table, 0), table.host_slabs[&slab_0].address);
        assert_eq!(
            address_at(&table, PAGE_SIZE),
            table.host_slabs[&slab_1].address
        );
        let l0 = (VA >> 26) as usize;
        assert!(table.l2_tables[&l0].hole_watch_handles.is_empty());

        table.dispose(&renderer);
    }

    #[test]
    fn sparse_vt_non_bda_l0_remaps_skip_l2_build_and_promote_on_buffer_overlap() {
        const L0_STRIDE: u64 = 1u64 << 26;
        const VT_L0: usize = 2;
        const VT_VA: u64 = (VT_L0 as u64) * L0_STRIDE + 0x10_0000;
        const VT_PA: u64 = 0x20_0000;

        let (buf_renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mut cache = BufferCache::new(buf_renderer, phys, ctx);
        let mm = MemoryManager::new(Box::new(ImportedDram));
        // L0=0 holds a real Pitch mapping; L0=2 holds non-BDA block-linear / sparse-VT pages.
        mm.map(PA, VA, 2 * PAGE_SIZE, PteKind::Pitch);
        mm.map(VT_PA, VT_VA, 4 * PAGE_SIZE, PteKind::Z162C);

        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        let mut collect_calls = 0usize;
        let l1_bda = table.sync(&renderer, &mut cache, &mm, 0, 1, false, || {
            collect_calls += 1;
            Vec::new()
        });
        assert_ne!(l1_bda, 0);
        assert!(table.l2_tables.contains_key(&0));
        assert!(
            !table.l2_tables.contains_key(&VT_L0),
            "sparse-VT / non-BDA-eligible L0 without buffer overlap must not allocate an L2 table"
        );
        assert!(table.non_bda_l0s.contains_key(&VT_L0));
        assert_eq!(table.l1_entries[VT_L0], 0);
        assert_eq!(collect_calls, 1);

        // Repeated sparse-VT tile map/unmap churn inside L0=2 must NOT allocate
        // any GPU L2 buffers or re-invoke `collect_large_bl`.
        let handles_before = renderer.next_handle.load(Ordering::Relaxed);
        for step in 0..4u64 {
            let tile_va = VT_VA + (step + 4) * PAGE_SIZE;
            let tile_pa = VT_PA + (step + 4) * PAGE_SIZE;
            mm.map(tile_pa, tile_va, PAGE_SIZE, PteKind::Z162C);
            table.sync(&renderer, &mut cache, &mm, 0, 1, false, || {
                collect_calls += 1;
                Vec::new()
            });
            mm.unmap(tile_va, PAGE_SIZE);
            table.sync(&renderer, &mut cache, &mm, 0, 1, false, || {
                collect_calls += 1;
                Vec::new()
            });
        }
        assert_eq!(
            renderer.next_handle.load(Ordering::Relaxed),
            handles_before,
            "sparse-VT-only L0 remaps must not allocate any L2 table or host slab"
        );
        assert_eq!(
            collect_calls, 1,
            "cached large_bl_ranges must not re-scan TextureCache"
        );
        assert!(!table.l2_tables.contains_key(&VT_L0));

        // Creating a BufferCache buffer overlapping L0=2's PA range MUST
        // immediately promote L0=2 out of `non_bda_l0s` into a live L2 table.
        cache.create_buffer(VT_PA, PAGE_SIZE, BufferStage::None);
        let buf = buffer_at(&cache, VT_PA);
        buf.mark_gpu_divergent();
        table.sync(&renderer, &mut cache, &mm, 0, 1, false, || {
            collect_calls += 1;
            Vec::new()
        });
        assert!(!table.non_bda_l0s.contains_key(&VT_L0));
        assert!(table.l2_tables.contains_key(&VT_L0));
        let l1_idx = ((VT_VA >> 12) & 0x3FFF) as usize;
        assert_eq!(
            table.l2_tables[&VT_L0].entries[l1_idx],
            device_address(buf.handle())
        );

        table.dispose(&renderer);
    }

    /// Syncs while large block-linear textures are in `textures`.
    fn sync_with_textures(
        (table, renderer): (&mut BdaPageTable, &AddressedRenderer),
        (cache, memory_manager): (&mut BufferCache, &MemoryManager),
        tex_gen: u64,
        textures: &[(u64, u64)],
    ) {
        table.sync(renderer, cache, memory_manager, 0, tex_gen, false, || {
            textures.to_vec()
        });
    }

    /// A cache without buffers, and `size` bytes mapped from `PA` on.
    fn make_cache_and_dram(size: u64) -> (BufferCache, MemoryManager) {
        let (renderer, phys, context) = make_test_deps(0x40_0000);
        let memory_manager = MemoryManager::new(Box::new(ImportedDram));
        memory_manager.map(PA, VA, size, PteKind::Pitch);
        (BufferCache::new(renderer, phys, context), memory_manager)
    }

    #[test]
    fn pages_get_their_address_back_once_a_large_block_linear_texture_is_gone() {
        const FIRST: (u64, u64) = (PA + 0x10_0000, PA + 0x20_0000);
        const SECOND: (u64, u64) = (PA + 0x28_0000, PA + 0x38_0000);
        const UNRELATED: (u64, u64) = (PA + 0x20_0000, PA + 0x21_0000);

        let (mut cache, mm) = make_cache_and_dram(0x38_0000);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        let assert_excluded = |table: &BdaPageTable, excluded: &[(u64, u64)]| {
            for offset in (0..0x38_0000).step_by(PAGE_SIZE as usize) {
                let pa = PA + offset;
                let expected = if excluded.iter().any(|&(s, e)| (s..e).contains(&pa)) {
                    0
                } else {
                    dram_address_at(table, offset)
                };
                assert_eq!(address_at(table, offset), expected, "offset {offset:#x}");
            }
        };

        sync_with_textures(
            (&mut table, &renderer),
            (&mut cache, &mm),
            1,
            &[FIRST, SECOND],
        );
        assert_excluded(&table, &[FIRST, SECOND]);
        assert_eq!(cache.excluded_bl_ranges_mut().ranges, [FIRST, SECOND]);

        // Nothing else changed since, neither mappings nor buffers.
        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 2, &[SECOND]);
        assert_excluded(&table, &[SECOND]);
        assert_eq!(cache.excluded_bl_ranges_mut().ranges, [SECOND]);

        // Textures in other places do not matter: a rebuild would have left this one out.
        sync_with_textures(
            (&mut table, &renderer),
            (&mut cache, &mm),
            3,
            &[UNRELATED, SECOND],
        );
        assert_excluded(&table, &[SECOND]);
        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 4, &[SECOND]);
        assert_excluded(&table, &[SECOND]);

        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 5, &[]);
        assert_excluded(&table, &[]);
        assert_eq!(cache.excluded_bl_ranges_mut().ranges, []);

        table.dispose(&renderer);
    }

    #[test]
    fn only_the_freed_part_of_an_excluded_range_gets_addresses() {
        const START: u64 = PA + 0x10_0000;
        const MIDDLE: u64 = PA + 0x20_0000;
        const END: u64 = PA + 0x30_0000;

        let (mut cache, mm) = make_cache_and_dram(0x1000);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        sync_with_textures(
            (&mut table, &renderer),
            (&mut cache, &mm),
            1,
            &[(START, END)],
        );
        assert_eq!(cache.excluded_bl_ranges_mut().ranges, []);

        // Pages that are added to an existing table are remembered too. These belong to two
        // textures right behind each other.
        mm.map(START, VA + (START - PA), END - START, PteKind::Pitch);
        sync_with_textures(
            (&mut table, &renderer),
            (&mut cache, &mm),
            1,
            &[(START, END)],
        );
        assert_eq!(address_at(&table, START - PA), 0);
        assert_eq!(address_at(&table, MIDDLE - PA), 0);
        assert_eq!(cache.excluded_bl_ranges_mut().ranges, [(START, END)]);

        sync_with_textures(
            (&mut table, &renderer),
            (&mut cache, &mm),
            2,
            &[(MIDDLE, END)],
        );
        for offset in [START - PA, MIDDLE - PA - PAGE_SIZE] {
            assert_eq!(address_at(&table, offset), dram_address_at(&table, offset));
        }
        assert_eq!(address_at(&table, MIDDLE - PA), 0);
        assert_eq!(address_at(&table, END - PA - PAGE_SIZE), 0);
        assert_eq!(cache.excluded_bl_ranges_mut().ranges, [(MIDDLE, END)]);

        table.dispose(&renderer);
    }

    /// Index of the page at `offset` in its L2 table.
    const fn l1_of(offset: u64) -> usize {
        (((VA + offset) >> 12) & 0x3FFF) as usize
    }

    #[test]
    fn only_the_pages_of_a_removed_block_linear_texture_are_updated() {
        const SIZE: u64 = 0x38_0000;
        const TRANSIENT: (u64, u64) = (PA + 0x10_0000, PA + 0x20_0000);
        const PERSISTENT: (u64, u64) = (PA + 0x28_0000, PA + 0x38_0000);

        let (mut cache, mm) = make_cache_and_dram(SIZE);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        // Overlays in other places are none of the texture's business.
        cache.create_buffer(PA, PAGE_SIZE, BufferStage::None);
        let other = buffer_at(&cache, PA);
        other.mark_gpu_divergent();
        sync_with_textures(
            (&mut table, &renderer),
            (&mut cache, &mm),
            1,
            &[TRANSIENT, PERSISTENT],
        );
        assert_eq!(table.last_sync_rebuilt_l0s, 1);
        assert_eq!(address_at(&table, 0), device_address(other.handle()));
        let l2_handle = table.l2_tables[&0].handle;
        renderer.take_uploads();

        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 2, &[PERSISTENT]);
        let pages = ((TRANSIENT.1 - TRANSIENT.0) / PAGE_SIZE) as usize;
        assert_eq!(table.last_sync_rebuilt_l0s, 0);
        assert_eq!(
            renderer.take_uploads(),
            [(l2_handle, l1_of(TRANSIENT.0 - PA) * 8, pages * 8)]
        );
        for offset in (PAGE_SIZE..SIZE).step_by(PAGE_SIZE as usize) {
            let expected = if offset < PERSISTENT.0 - PA {
                dram_address_at(&table, offset)
            } else {
                0
            };
            assert_eq!(address_at(&table, offset), expected, "offset {offset:#x}");
        }
        assert_eq!(address_at(&table, 0), device_address(other.handle()));
        let l2_table = &table.l2_tables[&0];
        assert_eq!(l2_table.excluded_bl_ranges, [PERSISTENT]);
        assert_eq!(
            l2_table.zero_host_entry_count,
            count_zero_host_entries_for_runs(&l2_table.host_entries, &l2_table.runs)
        );

        // Nothing is left out for the next textures there, so those may come and go.
        for tex_gen in (3..19).step_by(2) {
            for (tex_gen, textures) in [
                (tex_gen, &[TRANSIENT, PERSISTENT][..]),
                (tex_gen + 1, &[PERSISTENT][..]),
            ] {
                cache.check_excluded_bl_ranges(tex_gen, || textures.to_vec());
                sync_with_textures(
                    (&mut table, &renderer),
                    (&mut cache, &mm),
                    tex_gen,
                    textures,
                );
                assert_eq!(table.last_sync_rebuilt_l0s, 0);
            }
        }
        assert_eq!(renderer.take_uploads(), []);

        table.dispose(&renderer);
    }

    #[test]
    fn removed_block_linear_textures_do_not_matter_once_their_pages_are_unmapped() {
        const TEXTURE: (u64, u64) = (PA + 0x10_0000, PA + 0x20_0000);

        let (mut cache, mm) = make_cache_and_dram(0x20_0000);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 1, &[TEXTURE]);
        assert_eq!(table.l2_tables[&0].excluded_bl_ranges, [TEXTURE]);

        mm.unmap(VA + (TEXTURE.0 - PA), TEXTURE.1 - TEXTURE.0);
        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 1, &[TEXTURE]);
        renderer.take_uploads();

        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 2, &[]);
        assert_eq!(table.last_sync_rebuilt_l0s, 0);
        assert_eq!(renderer.take_uploads(), []);
        assert_eq!(table.l2_tables[&0].excluded_bl_ranges, []);
        assert_eq!(address_at(&table, TEXTURE.0 - PA), 0);

        // They are just like any others when they are mapped again.
        mm.map(
            TEXTURE.0,
            VA + (TEXTURE.0 - PA),
            TEXTURE.1 - TEXTURE.0,
            PteKind::Pitch,
        );
        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 2, &[]);
        assert_eq!(
            address_at(&table, TEXTURE.0 - PA),
            dram_address_at(&table, TEXTURE.0 - PA)
        );

        table.dispose(&renderer);
    }

    #[test]
    fn freed_and_remapped_pages_are_updated_at_once() {
        const SIZE: u64 = 0x20_0000;
        const TEXTURE: (u64, u64) = (PA + 0x10_0000, PA + 0x20_0000);

        let (mut cache, mm) = make_cache_and_dram(SIZE);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 1, &[TEXTURE]);

        // Some of the freed pages are somewhere else now, and a few others are gone.
        const MOVED: u64 = SIZE + 0x1_0000;
        mm.unmap(VA + 0x10_0000, 4 * PAGE_SIZE);
        mm.map(TEXTURE.0, VA + MOVED, 4 * PAGE_SIZE, PteKind::Pitch);
        mm.unmap(VA, 2 * PAGE_SIZE);
        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 2, &[]);

        assert_eq!(table.last_sync_rebuilt_l0s, 0);
        for offset in (0..SIZE).step_by(PAGE_SIZE as usize) {
            let is_unmapped =
                offset < 2 * PAGE_SIZE || (0x10_0000..0x10_0000 + 4 * PAGE_SIZE).contains(&offset);
            let expected = if is_unmapped {
                0
            } else {
                dram_address_at(&table, offset)
            };
            assert_eq!(address_at(&table, offset), expected, "offset {offset:#x}");
        }
        for page in 0..4 {
            assert_eq!(
                address_at(&table, MOVED + page * PAGE_SIZE),
                dram_address_at(&table, 0x10_0000 + page * PAGE_SIZE)
            );
        }
        let l2_table = &table.l2_tables[&0];
        assert_eq!(
            l2_table.zero_host_entry_count,
            count_zero_host_entries_for_runs(&l2_table.host_entries, &l2_table.runs)
        );

        table.dispose(&renderer);
    }

    #[test]
    fn freed_pages_hide_no_buffer_that_shaders_need() {
        const TEXTURE: (u64, u64) = (PA + 0x10_0000, PA + 0x20_0000);

        let (mut cache, mm) = make_cache_and_dram(0x20_0000);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        cache.create_buffer(TEXTURE.0, PAGE_SIZE, BufferStage::None);
        cache.create_buffer(TEXTURE.0 + 0x1_0000, PAGE_SIZE, BufferStage::None);
        let diverged = buffer_at(&cache, TEXTURE.0);
        let clean = buffer_at(&cache, TEXTURE.0 + 0x1_0000);
        diverged.mark_gpu_divergent();
        // Buffers are all there is for the pages of a texture, so even those that did not
        // diverge are exposed. Shaders may write to them from then on.
        for (tex_gen, textures) in [(1, &[TEXTURE][..]), (2, &[][..])] {
            sync_with_textures(
                (&mut table, &renderer),
                (&mut cache, &mm),
                tex_gen,
                textures,
            );
            for (offset, buffer) in [(0x10_0000, &diverged), (0x11_0000, &clean)] {
                assert_eq!(address_at(&table, offset), device_address(buffer.handle()));
                assert!(buffer.is_bda_exposed());
                let after = offset + PAGE_SIZE;
                let expected = if textures.is_empty() {
                    dram_address_at(&table, after)
                } else {
                    0
                };
                assert_eq!(address_at(&table, after), expected);
            }
            assert_eq!(table.l2_tables[&0].overlaid.len(), 2);
        }
        assert_eq!(table.last_sync_rebuilt_l0s, 0);

        table.dispose(&renderer);
    }

    #[test]
    fn pages_are_freed_if_they_do_not_start_in_a_texture_anymore() {
        let excluded = vec![(0x1000, 0x5800), (0x8000, 0xA000)];

        let mut kept = excluded.clone();
        assert_eq!(take_freed_ranges(&mut kept, &[(0x0, 0xA000)]), []);
        assert_eq!(kept, excluded);

        assert_eq!(
            take_freed_ranges(&mut kept, &[(0x1000, 0x2800), (0x4800, 0x9000)]),
            [(0x3000, 0x5000), (0x9000, 0xA000)]
        );
        assert_eq!(kept, [(0x1000, 0x2800), (0x4800, 0x5800), (0x8000, 0x9000)]);

        // The page at 0x2000 was left out until now, unlike the one at 0x4000.
        assert_eq!(
            take_freed_ranges(&mut kept, &[]),
            [(0x1000, 0x3000), (0x5000, 0x6000), (0x8000, 0x9000)]
        );
        assert_eq!(kept, []);
    }

    #[test]
    fn removed_block_linear_textures_are_noticed_ahead_of_the_sync() {
        const TEXTURE: (u64, u64) = (PA + 0x10_0000, PA + 0x20_0000);

        let (mut cache, mm) = make_cache_and_dram(0x20_0000);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 1, &[TEXTURE]);
        assert_eq!(address_at(&table, 0x10_0000), 0);

        // What `BdaSyncKey`s consist of changes, whatever `tex_gen` rounds to in there.
        let (removed_gen, compute_gen) = (bl_range_removed_gen(), linux_hole_slab_dirty_gen());
        cache.check_excluded_bl_ranges(2, Vec::new);
        assert_ne!(bl_range_removed_gen(), removed_gen);
        assert_ne!(linux_hole_slab_dirty_gen(), compute_gen);
        assert_eq!(cache.excluded_bl_ranges_mut().ranges, []);

        // The table compares with what it left out itself, so that is not too late.
        sync_with_textures((&mut table, &renderer), (&mut cache, &mm), 2, &[]);
        assert_eq!(
            address_at(&table, 0x10_0000),
            dram_address_at(&table, 0x10_0000)
        );

        table.dispose(&renderer);
    }

    #[test]
    fn excluded_block_linear_ranges_are_compared_once_per_texture_generation() {
        let mut excluded = ExcludedBlRanges::default();
        // There is no need to know the textures as long as nothing is left out.
        excluded.check(1, || unreachable!());

        excluded.add(&[(0x40_0000, 0x50_0000)]);
        excluded.add(&[(0x10_0000, 0x20_0000), (0x20_0000, 0x30_0000)]);
        excluded.add(&[(0x18_0000, 0x28_0000)]);
        assert_eq!(
            excluded.ranges,
            [(0x10_0000, 0x30_0000), (0x40_0000, 0x50_0000)]
        );
        excluded.check(1, || unreachable!());

        // All of them are still in textures.
        excluded.check(2, || vec![(0x10_0000, 0x50_0000)]);
        assert_eq!(excluded.ranges.len(), 2);

        excluded.check(3, || vec![(0x10_0000, 0x2F_0000), (0x40_0000, 0x60_0000)]);
        assert_eq!(excluded.ranges, [(0x40_0000, 0x50_0000)]);
    }

    #[test]
    fn ranges_are_covered_by_a_single_range_only() {
        let ranges = [(0x1000, 0x3000), (0x5000, 0x6000)];
        assert!(is_covered_by(&ranges, (0x1000, 0x3000)));
        assert!(is_covered_by(&ranges, (0x2000, 0x3000)));
        assert!(is_covered_by(&ranges, (0x5000, 0x6000)));
        assert!(!is_covered_by(&ranges, (0x0, 0x2000)));
        assert!(!is_covered_by(&ranges, (0x2000, 0x4000)));
        assert!(!is_covered_by(&ranges, (0x1000, 0x6000)));
        assert!(!is_covered_by(&ranges, (0x3000, 0x4000)));
        assert!(!is_covered_by(&ranges, (0x6000, 0x7000)));
        assert!(!is_covered_by(&[], (0x1000, 0x2000)));
    }

    #[test]
    fn bda_page_table_sync_trims_stale_exposed_buffer_and_restores_host_slab_then_reexposes() {
        use crate::memory::buffer::tests_support::MockRendererOps;

        let (_, phys, _) = make_test_deps(0x40_0000);
        let buf_renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        ctx.frame_number.store(1, Ordering::Relaxed);
        ctx.sync_number.store(5, Ordering::Relaxed);

        phys.write_untracked(PA, &vec![0xA5; PAGE_SIZE as usize]);
        let mut cache = BufferCache::new(buf_renderer.clone(), Arc::clone(&phys), ctx.clone());
        cache.create_buffer(PA, PAGE_SIZE, BufferStage::None);
        cache.synchronize_buffer_range(PA, PAGE_SIZE);
        let buf = buffer_at(&cache, PA);

        let mm = MemoryManager::new(Box::new(ImportedDram));
        mm.map(PA, VA, PAGE_SIZE, PteKind::Pitch);

        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        table.sync(&renderer, &mut cache, &mm, 0, 0, true, Vec::new);
        assert!(table.host_import_supported);
        assert!(buf.is_bda_exposed());
        assert_eq!(address_at(&table, 0), device_address(buf.handle()));

        // Simulate continuous `writes_raw` frames (`last_bda_write_sync = 500`,
        // `current_sync = 498`, while exposure sync 5 has retired) and advance
        // past 300 idle frames.
        ctx.bda_write_epoch.store(1, Ordering::Relaxed);
        ctx.last_bda_write_sync.store(500, Ordering::Relaxed);
        buf_renderer.current_sync.store(498, Ordering::Relaxed);
        ctx.frame_number.store(305, Ordering::Relaxed);

        table.sync(&renderer, &mut cache, &mm, 1, 0, true, Vec::new);
        assert!(!buf.is_bda_exposed());
        assert!(
            cache
                .find_physical_buffer_overlaps(PA, PAGE_SIZE)
                .is_empty()
        );
        assert_eq!(
            address_at(&table, 0),
            dram_address_at(&table, 0),
            "withdrawn stale buffer must cleanly revert L2 entry to zero-copy host slab"
        );

        // Recreating a buffer at the same PA automatically re-overlays and re-exposes it.
        cache.create_buffer(PA, PAGE_SIZE, BufferStage::None);
        let fresh = buffer_at(&cache, PA);
        table.sync(&renderer, &mut cache, &mm, 2, 0, true, Vec::new);
        assert!(fresh.is_bda_exposed());
        assert_eq!(address_at(&table, 0), device_address(fresh.handle()));

        table.dispose(&renderer);
    }

    #[test]
    fn incremental_l0_diff_drops_unmapped_overlays_and_keeps_shared_overlays() {
        let (mut cache, memory_manager) = make_cache_and_mappings();
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();

        // Map three buffers in the same L0 slot:
        // - buf_unmap at VA + 0 (will be unmapped)
        // - buf_shared at BOTH VA + PAGE_SIZE (will be unmapped) AND VA + 8 * PAGE_SIZE (stays mapped)
        // - buf_untouched at VA + 16 * PAGE_SIZE (stays mapped outside diff window)
        // `make_cache_and_mappings` already created buffers at `PA` and
        // `PA + 2 * PAGE_SIZE` and mapped `[VA, VA + 0x4000)`.
        let pa_unmap = PA;
        let pa_shared = PA + 2 * PAGE_SIZE;
        let pa_untouched = PA + 4 * PAGE_SIZE;
        memory_manager.unmap(VA, 0x4000);
        memory_manager.map(pa_unmap, VA, PAGE_SIZE, PteKind::Pitch);
        memory_manager.map(pa_shared, VA + PAGE_SIZE, PAGE_SIZE, PteKind::Pitch);
        memory_manager.map(pa_shared, VA + 8 * PAGE_SIZE, PAGE_SIZE, PteKind::Pitch);
        memory_manager.map(pa_untouched, VA + 16 * PAGE_SIZE, PAGE_SIZE, PteKind::Pitch);
        cache.create_buffer(pa_untouched, PAGE_SIZE, BufferStage::None);
        let buf_unmap = buffer_at(&cache, pa_unmap);
        let buf_shared = buffer_at(&cache, pa_shared);
        let buf_untouched = buffer_at(&cache, pa_untouched);

        table.sync(&renderer, &mut cache, &memory_manager, 0, 0, true, Vec::new);
        assert!(buf_unmap.is_bda_exposed());
        assert!(buf_shared.is_bda_exposed());
        assert!(buf_untouched.is_bda_exposed());
        assert_eq!(address_at(&table, 0), device_address(buf_unmap.handle()));
        assert_eq!(
            address_at(&table, PAGE_SIZE),
            device_address(buf_shared.handle())
        );

        // Unmap `[VA, VA + 2 * PAGE_SIZE)` which overlaps both `buf_unmap` and
        // one mapping of `buf_shared`. Incremental diff MUST update only the
        // changed L1 window, withdraw `buf_unmap`, and preserve `buf_shared`
        // and `buf_untouched` without duplicate `table.overlaid` entries.
        memory_manager.unmap(VA, 2 * PAGE_SIZE);
        let l0 = (VA >> 26) as usize;
        let old_runs = table.l2_tables[&l0].runs.clone();
        let mut new_runs = Vec::new();
        memory_manager.for_each_mapped_run_in_l0(l0, |va, pa, sz, k| {
            new_runs.push((va, pa, sz, k));
        });
        assert!(
            diff_l0_runs(l0, &old_runs, &new_runs, &[]).is_some(),
            "localized unmap over overlays must produce an incremental diff"
        );

        table.sync(&renderer, &mut cache, &memory_manager, 1, 0, true, Vec::new);
        assert_eq!(address_at(&table, 0), 0);
        assert_eq!(address_at(&table, PAGE_SIZE), 0);
        assert_eq!(
            address_at(&table, 8 * PAGE_SIZE),
            device_address(buf_shared.handle())
        );
        assert_eq!(
            address_at(&table, 16 * PAGE_SIZE),
            device_address(buf_untouched.handle())
        );
        assert!(
            !buf_unmap.is_bda_exposed(),
            "overlay only mapped in removed window must be withdrawn"
        );
        assert!(
            buf_shared.is_bda_exposed(),
            "overlay still mapped outside diff window must remain exposed"
        );
        assert!(buf_untouched.is_bda_exposed());
        assert_eq!(table.l2_tables[&l0].overlaid.len(), 2);
        assert!(
            table.l2_tables[&l0]
                .overlaid
                .is_sorted_by_key(|ov| ov.start_pa)
        );

        table.dispose(&renderer);
    }

    #[test]
    fn diff_l0_runs_supports_up_to_four_disjoint_windows_and_three_quarters_cap() {
        let l0 = 2usize;
        let base = (l0 as u64) << 26;
        let kind = AMPERE_GENERIC_KIND;
        let old_runs = vec![
            (base, 0x1000_0000, 100 * PAGE_SIZE, kind),
            (base + 2000 * PAGE_SIZE, 0x2000_0000, 100 * PAGE_SIZE, kind),
            (base + 6000 * PAGE_SIZE, 0x3000_0000, 100 * PAGE_SIZE, kind),
            (base + 12000 * PAGE_SIZE, 0x4000_0000, 100 * PAGE_SIZE, kind),
        ];
        let new_runs = vec![
            (base, 0x1000_0000, 50 * PAGE_SIZE, kind),
            (base + 50 * PAGE_SIZE, 0x1500_0000, 50 * PAGE_SIZE, kind),
            (base + 2000 * PAGE_SIZE, 0x2000_0000, 80 * PAGE_SIZE, kind),
            (base + 6000 * PAGE_SIZE, 0x3000_0000, 100 * PAGE_SIZE, kind),
            (base + 6100 * PAGE_SIZE, 0x3500_0000, 10 * PAGE_SIZE, kind),
            (base + 12000 * PAGE_SIZE, 0x4500_0000, 100 * PAGE_SIZE, kind),
        ];
        let diff = diff_l0_runs(l0, &old_runs, &new_runs, &[]).expect("4 disjoint windows");
        assert_eq!(diff.window_count, 4);
        assert_eq!(
            &diff.windows[..diff.window_count],
            &[(50, 100), (2080, 2100), (6100, 6110), (12000, 12100)]
        );

        // Up to 3/4 of L1 (12,288 pages) succeeds; > 3/4 falls back to None.
        let at_cap = vec![(
            base,
            0x5000_0000,
            (MAX_INCREMENTAL_L0_PAGES as u64) * PAGE_SIZE,
            kind,
        )];
        assert!(diff_l0_runs(l0, &[], &at_cap, &[]).is_some());
        let over_cap = vec![(
            base,
            0x5000_0000,
            ((MAX_INCREMENTAL_L0_PAGES + 1) as u64) * PAGE_SIZE,
            kind,
        )];
        assert!(diff_l0_runs(l0, &[], &over_cap, &[]).is_none());
    }

    #[test]
    fn incremental_remap_under_writes_raw_promotes_unoverlaid_buffers_in_step2() {
        let (buf_renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mut cache = BufferCache::new(buf_renderer, phys, ctx);
        let mm = MemoryManager::new(Box::new(ImportedDram));

        // Map two disjoint runs on L0=0:
        // - Run A (`VA`, `PA`) holds a clean buffer left unoverlaid on a read-only sync.
        // - Run B (`VA + 0x10_0000`, `PA + 0x10_0000`) will be remapped when `writes_raw = true`.
        let va_a = VA;
        let pa_a = PA;
        let va_b = VA + 0x10_0000;
        let pa_b1 = PA + 0x10_0000;
        let pa_b2 = PA + 0x12_0000;
        mm.map(pa_a, va_a, 2 * PAGE_SIZE, PteKind::Pitch);
        mm.map(pa_b1, va_b, PAGE_SIZE, PteKind::Pitch);
        cache.create_buffer(pa_a, PAGE_SIZE, BufferStage::None);
        let buf_a = buffer_at(&cache, pa_a);

        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        // Initial read-only sync leaves clean `buf_a` unoverlaid (backed by host slab).
        table.sync(&renderer, &mut cache, &mm, 0, 1, false, Vec::new);
        assert!(table.l2_tables[&0].has_unoverlaid);
        assert!(!buf_a.is_bda_exposed());

        // Localized remap of Run B combined with `writes_raw = true` must stay
        // incremental in Step 1c (updating Run B) AND promote `buf_a` in Step 2!
        mm.map(pa_b2, va_b, PAGE_SIZE, PteKind::Pitch);
        table.sync(&renderer, &mut cache, &mm, 0, 1, true, Vec::new);
        assert!(!table.l2_tables[&0].has_unoverlaid);
        assert!(buf_a.is_bda_exposed());
        let l1_a = ((va_a >> 12) & 0x3FFF) as usize;
        assert_eq!(
            table.l2_tables[&0].entries[l1_a],
            device_address(buf_a.handle())
        );

        table.dispose(&renderer);
    }

    #[test]
    fn delta_only_fast_path_tracks_zero_host_entry_count_and_skips_disjoint_deltas() {
        let (buf_renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mut cache = BufferCache::new(buf_renderer, phys, ctx);
        let mm = MemoryManager::new(Box::new(ImportedDram));

        // Map one clean zero-copy run on L0=0 (`PA..PA + 2 * PAGE_SIZE`).
        mm.map(PA, VA, 2 * PAGE_SIZE, PteKind::Pitch);
        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        table.sync(&renderer, &mut cache, &mm, 0, 1, false, Vec::new);
        assert_eq!(table.l2_tables[&0].zero_host_entry_count, 0);
        assert_ne!(table.global_l2_pa_bloom, 0);
        let l1_0 = ((VA >> 12) & 0x3FFF) as usize;
        let orig_entry = table.l2_tables[&0].entries[l1_0];
        assert_ne!(orig_entry, 0);

        // Create a completely disjoint buffer outside `global_l2_min_pa..global_l2_max_pa`:
        // delta-only fast path updates `last_delta_cursor` without touching L2 tables.
        let disjoint_pa = PA + 0x20_0000;
        cache.create_buffer(disjoint_pa, PAGE_SIZE, BufferStage::None);
        table.sync(&renderer, &mut cache, &mm, 0, 1, false, Vec::new);
        assert_eq!(table.last_delta_cursor, cache.physical_delta_cursor());
        assert_eq!(table.l2_tables[&0].entries[l1_0], orig_entry);
        assert!(!table.l2_tables[&0].has_unoverlaid);

        // Create a clean buffer overlapping L0=0 (`PA`): delta-only fast path
        // uses O(1) `zero_host_entry_count == 0` to leave it unoverlaid and
        // register its divergence watch cleanly.
        cache.create_buffer(PA, PAGE_SIZE, BufferStage::None);
        let buf = buffer_at(&cache, PA);
        table.sync(&renderer, &mut cache, &mm, 0, 1, false, Vec::new);
        assert_eq!(table.last_delta_cursor, cache.physical_delta_cursor());
        assert!(table.l2_tables[&0].has_unoverlaid);
        assert!(!buf.is_bda_exposed());
        assert_eq!(table.l2_tables[&0].entries[l1_0], orig_entry);

        table.dispose(&renderer);
    }

    #[test]
    fn non_bda_pa_bloom_and_index_keep_disjoint_deltas_in_delta_fast_handled() {
        const L0_STRIDE: u64 = 1u64 << 26;
        const VT_L0_A: usize = 2;
        const VT_L0_B: usize = 3;
        const VT_VA_A: u64 = (VT_L0_A as u64) * L0_STRIDE + 0x10_0000;
        const VT_VA_B: u64 = (VT_L0_B as u64) * L0_STRIDE + 0x10_0000;
        const VT_PA_A: u64 = 0x10_0000;
        const MID_PA: u64 = 0x20_0000;
        const VT_PA_B: u64 = 0x30_0000;

        // 1) Pure bloom + per-entry `any_overlapping_l0` check across 64 MiB buckets:
        //    two non-BDA slots at 64 MiB and 256 MiB reject a middle delta at 128 MiB
        //    via `non_bda_pa_bloom` and per-entry `(min_pa, max_pa)` bounds.
        let bloom_a = pa_range_bloom(0x0400_0000, 0x0400_4000);
        let bloom_b = pa_range_bloom(0x1000_0000, 0x1000_4000);
        let idx = [
            L2PaIndexEntry {
                min_pa: 0x0400_0000,
                max_pa: 0x0400_4000,
                prefix_max_pa: 0x0400_4000,
                pa_bloom: bloom_a,
                l0: 10,
            },
            L2PaIndexEntry {
                min_pa: 0x1000_0000,
                max_pa: 0x1000_4000,
                prefix_max_pa: 0x1000_4000,
                pa_bloom: bloom_b,
                l0: 11,
            },
        ];
        let mid_delta = [(0x0800_0000, 0x0800_1000)];
        let mid_bloom = pa_ranges_bloom(&mid_delta);
        assert_eq!((bloom_a | bloom_b) & mid_bloom, 0);
        assert!(!any_overlapping_l0(&idx, &mid_delta, mid_bloom));
        let hit_delta = [(0x1000_1000, 0x1000_2000)];
        assert!(any_overlapping_l0(
            &idx,
            &hit_delta,
            pa_ranges_bloom(&hit_delta)
        ));

        // 2) Live `BdaPageTable`: two non-BDA L0 slots at `VT_PA_A` and `VT_PA_B`
        //    span coarse `[VT_PA_A, VT_PA_B + 4*PAGE_SIZE)`. A delta strictly
        //    between them at `MID_PA` MUST stay inside `delta_fast_handled`!
        let (buf_renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mut cache = BufferCache::new(buf_renderer, phys, ctx);
        let mm = MemoryManager::new(Box::new(ImportedDram));
        mm.map(PA, VA, 2 * PAGE_SIZE, PteKind::Pitch);
        mm.map(VT_PA_A, VT_VA_A, 2 * PAGE_SIZE, PteKind::Z162C);
        mm.map(VT_PA_B, VT_VA_B, 2 * PAGE_SIZE, PteKind::Z162C);

        let renderer = AddressedRenderer::new();
        let mut table = BdaPageTable::new();
        table.sync(&renderer, &mut cache, &mm, 0, 1, false, Vec::new);
        assert!(table.non_bda_l0s.contains_key(&VT_L0_A));
        assert!(table.non_bda_l0s.contains_key(&VT_L0_B));

        // Disjoint buffer at `MID_PA` (inside coarse `[VT_PA_A, VT_PA_B+8K)` box,
        // outside both individual non-BDA intervals) stays in `delta_fast_handled`.
        cache.create_buffer(MID_PA, PAGE_SIZE, BufferStage::None);
        table.sync(&renderer, &mut cache, &mm, 0, 1, false, Vec::new);
        assert!(
            table.last_sync_delta_fast_handled,
            "disjoint delta between non-BDA L0 intervals must stay in delta_fast_handled"
        );
        assert!(table.non_bda_l0s.contains_key(&VT_L0_A));
        assert!(table.non_bda_l0s.contains_key(&VT_L0_B));

        // Overlapping buffer at `VT_PA_B` exits `delta_fast_handled` and promotes
        // ONLY `VT_L0_B`, leaving `VT_L0_A` untouched in `non_bda_l0s`.
        cache.create_buffer(VT_PA_B, PAGE_SIZE, BufferStage::None);
        let buf_b = buffer_at(&cache, VT_PA_B);
        buf_b.mark_gpu_divergent();
        table.sync(&renderer, &mut cache, &mm, 0, 1, false, Vec::new);
        assert!(!table.last_sync_delta_fast_handled);
        assert!(table.non_bda_l0s.contains_key(&VT_L0_A));
        assert!(!table.non_bda_l0s.contains_key(&VT_L0_B));
        assert!(table.l2_tables.contains_key(&VT_L0_B));

        table.dispose(&renderer);
    }
}
