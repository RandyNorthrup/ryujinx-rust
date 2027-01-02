// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Native sparse virtual texture (megatexture / tiled streaming atlas) tracking
//! and tile-granular guest-to-host synchronization.
//!
//! Switch 2 open-world titles (e.g. *Mario Kart World*) allocate multi-GiB
//! virtual `Texture2DArray` surfaces (`8192x8192x68` `Astc8x8Srgb` / `Bc6HUfloat`,
//! up to 5.67 GiB virtual address space) backed by sparsely mapped `64 KiB`
//! guest GPU pages streamed via `NVGPU_AS_IOCTL_REMAP`, DMA copies, or CPU
//! writes. Instead of materializing the full multi-GiB virtual texture in host
//! RAM/VRAM, this module tracks only the mapped `64 KiB` guest tiles (using
//! [`MemoryManager::l0_generation`] for O(L0-slots) change detection), deswizzles
//! only newly mapped or modified tiles, and uploads them into a Vulkan
//! `SPARSE_BINDING | SPARSE_RESIDENCY` image on demand.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Once, OnceLock};

use parking_lot::{Condvar, Mutex, RwLock};
use ryujinx_common::utilities::bit_utils::{align_up_i32, div_round_up_i32};
use ryujinx_graphics_gal::{Capabilities, Rectangle};
use ryujinx_graphics_texture::block_linear_constants::{GOB_HEIGHT, GOB_SIZE, GOB_STRIDE};
use ryujinx_graphics_texture::decoders::astc;
use ryujinx_graphics_texture::encoders::bc7;
use ryujinx_graphics_texture::layout_converter::deswizzle_block_linear_tile;
use ryujinx_graphics_texture::size_info::SizeInfo;
use ryujinx_memory::range::{AddressRange, MultiRange};
use ryujinx_memory::tracking::{RegionFlags, RegionHandle};

use crate::image::TextureInfo;
use crate::image::host_data_cache::{self, HostDataKey};
use crate::image::texture::{convert_host_tile_if_needed, needs_host_tile_conversion};
use crate::image::texture_compatibility::can_recompress_astc_to_bc7;
use crate::memory::{MemoryManager, PTE_UNMAPPED, PhysicalMemory, ResourceKind};

/// Guest GPU big-page / sparse tile granularity (64 KiB).
const SPARSE_PAGE_SIZE: u64 = 65_536;
const SPARSE_PAGE_SHIFT: u32 = 16;
/// GPU L0 page-table slot span shift (64 MiB = `1 << 26` bytes).
const L0_SHIFT: u32 = 26;

/// Multiplicative hasher for 64 KiB page numbers. Every GPU write to a dense
/// texture probes the page registry once per 64 KiB it covers, where the default
/// `SipHash` dominates the cost of the lookup.
#[derive(Default)]
struct PageHasher(u64);

impl Hasher for PageHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, value: u64) {
        let h = (self.0 ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // The table index comes from the low bits, which a multiply mixes least.
        self.0 = h ^ (h >> 32);
    }
}

/// Hash map keyed by 64 KiB page number, page index or super-page slot.
type PageMap<V> = HashMap<u64, V, BuildHasherDefault<PageHasher>>;

/// Global monotonic counter bumped whenever any sparse virtual texture receives
/// a DMA write or tracked CPU write into one of its resident tiles.
static GLOBAL_SPARSE_DIRTY_GEN: AtomicU64 = AtomicU64::new(1);

// -- Diagnostics (`RYUJINX_DIAG_STATS=1`) --
static SPARSE_L0_SCANS: AtomicU64 = AtomicU64::new(0);
static SPARSE_SCAN_NS: AtomicU64 = AtomicU64::new(0);
static SPARSE_FLUSH_NS: AtomicU64 = AtomicU64::new(0);
static SPARSE_FLUSH_TEX_NS: AtomicU64 = AtomicU64::new(0);
static SPARSE_FLUSH_BUF_NS: AtomicU64 = AtomicU64::new(0);
static SPARSE_DECODE_NS: AtomicU64 = AtomicU64::new(0);
static SPARSE_JOBS_CNT: AtomicU64 = AtomicU64::new(0);
static SPARSE_CONV_JOBS: AtomicU64 = AtomicU64::new(0);
static SPARSE_NATIVE_JOBS: AtomicU64 = AtomicU64::new(0);
static SPARSE_ZERO_TILES: AtomicU64 = AtomicU64::new(0);
static SPARSE_CONV_DECODE_NS: AtomicU64 = AtomicU64::new(0);
static SPARSE_NAT_DECODE_NS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn sparse_diag_stats_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// Record texture vs buffer flush time breakdown inside `TextureCache`'s
/// `flush_pa_range` callback (`RYUJINX_DIAG_STATS=1`).
#[inline]
pub fn record_sparse_flush_split(tex_ns: u64, buf_ns: u64) {
    if tex_ns > 0 {
        SPARSE_FLUSH_TEX_NS.fetch_add(tex_ns, Ordering::Relaxed);
    }
    if buf_ns > 0 {
        SPARSE_FLUSH_BUF_NS.fetch_add(buf_ns, Ordering::Relaxed);
    }
}

/// Take and reset sparse sync diagnostic breakdown:
/// `(l0_scans, scan_ns, flush_ns, flush_tex_ns, flush_buf_ns, decode_ns, jobs, conv_jobs, native_jobs, zero_tiles, conv_ns, nat_ns)`.
#[must_use]
pub fn take_sparse_diag() -> (u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) {
    (
        SPARSE_L0_SCANS.swap(0, Ordering::Relaxed),
        SPARSE_SCAN_NS.swap(0, Ordering::Relaxed),
        SPARSE_FLUSH_NS.swap(0, Ordering::Relaxed),
        SPARSE_FLUSH_TEX_NS.swap(0, Ordering::Relaxed),
        SPARSE_FLUSH_BUF_NS.swap(0, Ordering::Relaxed),
        SPARSE_DECODE_NS.swap(0, Ordering::Relaxed),
        SPARSE_JOBS_CNT.swap(0, Ordering::Relaxed),
        SPARSE_CONV_JOBS.swap(0, Ordering::Relaxed),
        SPARSE_NATIVE_JOBS.swap(0, Ordering::Relaxed),
        SPARSE_ZERO_TILES.swap(0, Ordering::Relaxed),
        SPARSE_CONV_DECODE_NS.swap(0, Ordering::Relaxed),
        SPARSE_NAT_DECODE_NS.swap(0, Ordering::Relaxed),
    )
}

/// Read the global sparse-texture dirty generation.
#[inline]
#[must_use]
pub fn global_sparse_dirty_gen() -> u64 {
    GLOBAL_SPARSE_DIRTY_GEN.load(Ordering::Acquire)
}

/// Bump the global sparse-texture dirty generation.
#[inline]
pub fn bump_global_sparse_dirty_gen() {
    GLOBAL_SPARSE_DIRTY_GEN.fetch_add(1, Ordering::Release);
}

/// Number of currently registered sparse 64 KiB physical pages across all live
/// sparse virtual textures (`0` -> O(1) zero-lock fast path for non-sparse workloads).
static SPARSE_ACTIVE_PAGE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Returns `true` if any native sparse virtual texture currently has resident
/// 64 KiB physical pages that could alias other GPU writes.
#[inline]
#[must_use]
pub fn has_active_sparse_pages() -> bool {
    SPARSE_ACTIVE_PAGE_COUNT.load(Ordering::Acquire) > 0
}

/// Bumped whenever a 64 KiB physical page starts or stops backing a sparse tile.
/// Starts at 1, so that 0 can stand for "never checked" in cached overlap results.
static SPARSE_PA_REG_GEN: AtomicU64 = AtomicU64::new(1);

/// Read the sparse physical page registration generation.
///
/// The result of [`range_overlaps_sparse_pages`] for a fixed range can only
/// change when this does. Sample it *before* the check to cache the result.
#[inline]
#[must_use]
pub fn sparse_pa_reg_gen() -> u64 {
    SPARSE_PA_REG_GEN.load(Ordering::Acquire)
}

/// Number of 64 KiB pages in a 1 MiB super-page, as a shift.
const SUPER_PAGE_SHIFT: u32 = 20 - SPARSE_PAGE_SHIFT;
/// Number of super-pages the bitset tells apart (64 GiB of physical memory).
const SUPER_PAGE_SLOTS: u64 = 65_536;

/// One bit per 1 MiB super-page holding registered sparse pages, indexed by
/// `(pa >> 20) & 65535`. Super-pages 64 GiB apart share a bit, so a set bit only
/// means that the exact page map has to be checked, while a clear one is final.
static SPARSE_SUPER_PAGES: [AtomicU64; (SUPER_PAGE_SLOTS / 64) as usize] =
    [const { AtomicU64::new(0) }; (SUPER_PAGE_SLOTS / 64) as usize];

/// Bitset slot of the super-page containing 64 KiB page number `page`.
#[inline]
const fn super_page_slot(page: u64) -> u64 {
    (page >> SUPER_PAGE_SHIFT) & (SUPER_PAGE_SLOTS - 1)
}

/// Whether the super-page containing 64 KiB page number `page` may hold
/// registered sparse pages.
#[inline]
fn super_page_occupied(page: u64) -> bool {
    let slot = super_page_slot(page);
    SPARSE_SUPER_PAGES[(slot / 64) as usize].load(Ordering::Acquire) & (1 << (slot % 64)) != 0
}

/// Inclusive lower bound of registered sparse 64 KiB physical page numbers (`pa >> 16`).
static SPARSE_PA_PAGE_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
/// Inclusive upper bound of registered sparse 64 KiB physical page numbers (`pa >> 16`).
static SPARSE_PA_PAGE_MAX: AtomicU64 = AtomicU64::new(0);

/// Refcount of live sparse virtual texture tiles backed by each 64 KiB guest
/// physical page (`pa >> 16`), plus pending GPU-modified physical intervals
/// awaiting flush-and-sync into overlapping sparse textures.
struct SparsePaRegistry {
    pages: RwLock<SparsePaPages>,
    pending_gpu_mod_pas: Mutex<Vec<(u64, u64)>>,
}

#[derive(Default)]
struct SparsePaPages {
    /// 64 KiB physical page number -> number of live tiles it backs.
    refcounts: PageMap<u32>,
    /// Super-page slot -> number of `refcounts` pages in it, so that its bit is
    /// cleared with the last of them.
    super_page_counts: PageMap<u32>,
}

fn sparse_pa_registry() -> &'static SparsePaRegistry {
    static REGISTRY: OnceLock<SparsePaRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| SparsePaRegistry {
        pages: RwLock::new(SparsePaPages::default()),
        pending_gpu_mod_pas: Mutex::new(Vec::new()),
    })
}

fn register_sparse_pa_pages(pa_pages: &[u64]) {
    if pa_pages.is_empty() {
        return;
    }
    let reg = sparse_pa_registry();
    let mut pages = reg.pages.write();
    let SparsePaPages {
        refcounts,
        super_page_counts,
    } = &mut *pages;
    let mut added = 0u64;
    let mut min_p = SPARSE_PA_PAGE_MIN.load(Ordering::Relaxed);
    let mut max_p = SPARSE_PA_PAGE_MAX.load(Ordering::Relaxed);
    for &p in pa_pages {
        let rc = refcounts.entry(p).or_insert(0);
        if *rc == 0 {
            added += 1;
            let slot = super_page_slot(p);
            *super_page_counts.entry(slot).or_insert(0) += 1;
            SPARSE_SUPER_PAGES[(slot / 64) as usize].fetch_or(1 << (slot % 64), Ordering::Release);
            if p < min_p {
                min_p = p;
            }
            if p > max_p {
                max_p = p;
            }
        }
        *rc += 1;
    }
    if added > 0 {
        SPARSE_PA_PAGE_MIN.store(min_p, Ordering::Relaxed);
        SPARSE_PA_PAGE_MAX.store(max_p, Ordering::Relaxed);
        SPARSE_ACTIVE_PAGE_COUNT.fetch_add(added, Ordering::Release);
        // Last: whoever sees the new generation also sees the new pages.
        SPARSE_PA_REG_GEN.fetch_add(1, Ordering::Release);
    }
}

fn unregister_sparse_pa_pages(pa_pages: &[u64]) {
    if pa_pages.is_empty() {
        return;
    }
    let reg = sparse_pa_registry();
    let mut pages = reg.pages.write();
    let SparsePaPages {
        refcounts,
        super_page_counts,
    } = &mut *pages;
    let mut removed = 0u64;
    for &p in pa_pages {
        if let Some(rc) = refcounts.get_mut(&p) {
            *rc -= 1;
            if *rc == 0 {
                refcounts.remove(&p);
                removed += 1;
                let slot = super_page_slot(p);
                if let Some(count) = super_page_counts.get_mut(&slot) {
                    *count -= 1;
                    if *count == 0 {
                        super_page_counts.remove(&slot);
                        SPARSE_SUPER_PAGES[(slot / 64) as usize]
                            .fetch_and(!(1 << (slot % 64)), Ordering::Release);
                    }
                }
            }
        }
    }
    if removed > 0 {
        let prev = SPARSE_ACTIVE_PAGE_COUNT.fetch_sub(removed, Ordering::AcqRel);
        if prev <= removed {
            SPARSE_PA_PAGE_MIN.store(u64::MAX, Ordering::Relaxed);
            SPARSE_PA_PAGE_MAX.store(0, Ordering::Relaxed);
        }
        SPARSE_PA_REG_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Call `f(start, end)` for each mapped sub-range of `range` that contains
/// registered sparse pages, until it returns `false`.
///
/// Takes no lock when no sparse texture is active, or when the super-pages of
/// `range` hold no sparse pages.
fn for_each_sparse_overlap(range: &MultiRange, mut f: impl FnMut(u64, u64) -> bool) {
    if !has_active_sparse_pages() {
        return;
    }
    let min_p = SPARSE_PA_PAGE_MIN.load(Ordering::Relaxed);
    let max_p = SPARSE_PA_PAGE_MAX.load(Ordering::Relaxed);
    if min_p > max_p {
        return;
    }

    let mut guard: Option<parking_lot::RwLockReadGuard<'_, SparsePaPages>> = None;

    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        let addr = sub.address();
        let size = sub.size();
        if addr == PTE_UNMAPPED || size == 0 {
            continue;
        }
        let end = addr.saturating_add(size);
        let hi = ((end - 1) >> SPARSE_PAGE_SHIFT).min(max_p);
        let mut p = (addr >> SPARSE_PAGE_SHIFT).max(min_p);
        let mut hit = false;
        while p <= hi && !hit {
            let super_page_last = p | ((1 << SUPER_PAGE_SHIFT) - 1);
            if super_page_occupied(p) {
                let pages = guard.get_or_insert_with(|| sparse_pa_registry().pages.read());
                hit = (p..=super_page_last.min(hi)).any(|p| pages.refcounts.contains_key(&p));
            }
            p = super_page_last + 1;
        }
        if hit && !f(addr, end) {
            return;
        }
    }
}

/// Whether any mapped part of `range` shares a 64 KiB physical page with a
/// resident tile of a live sparse virtual texture.
#[must_use]
pub fn range_overlaps_sparse_pages(range: &MultiRange) -> bool {
    let mut overlaps = false;
    for_each_sparse_overlap(range, |_, _| {
        overlaps = true;
        false
    });
    overlaps
}

/// Notify live sparse virtual textures when a GPU-modified dense texture
/// (`TwodClass`, render target, `imageStore`, DMA fast path) writes to
/// physical memory `range`. Zero-lock O(1) fast path when no sparse textures
/// are active or when `range` lies outside the active sparse physical pool.
pub fn notify_gpu_modified_range(range: &MultiRange) {
    let mut matched: Vec<(u64, u64)> = Vec::new();
    for_each_sparse_overlap(range, |start, end| {
        matched.push((start, end));
        true
    });

    if !matched.is_empty() {
        sparse_pa_registry()
            .pending_gpu_mod_pas
            .lock()
            .extend(matched);
        bump_global_sparse_dirty_gen();
    }
}

/// Drain all queued GPU-modified physical address intervals overlapping active
/// sparse pages.
pub fn drain_pending_gpu_mod_pas() -> Vec<(u64, u64)> {
    let reg = sparse_pa_registry();
    let mut pending = reg.pending_gpu_mod_pas.lock();
    if pending.is_empty() {
        Vec::new()
    } else {
        std::mem::take(&mut *pending)
    }
}

/// Upper bound of threads converting sparse tiles and blocking ASTC uploads on
/// a host with `cpus` logical CPUs. Keeps `<= 6` CPUs conservative for guest
/// headroom while scaling `>= 8`-CPU hosts to `(cpus - 2).clamp(4, 8)`.
const fn max_tile_workers(cpus: usize) -> usize {
    match cpus {
        0..=1 => 1,
        2..=4 => 2,
        5 => 3,
        6..=7 => 4,
        _ => {
            let n = cpus - 2;
            if n < 4 {
                4
            } else if n > 8 {
                8
            } else {
                n
            }
        }
    }
}

/// Word-granularity all-zero check (auto-vectorizes to SIMD over 64 KiB tiles),
/// avoiding byte-by-byte Ampere GOB deswizzling on freshly mapped zero tiles.
#[inline]
fn is_all_zero(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    chunks.all(|c| u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) == 0)
        && chunks.remainder().iter().all(|&b| b == 0)
}

/// Fast zero-memset direct GOB deswizzler for aligned `Tiled64K` sparse tiles
/// (`vis_w_blks == aligned_w_blks`, `(vis_w_blks * bpp) % 64 == 0`,
/// `vis_h_blks == mip_gob_y * 8`, `raw.len() == out_len == 65536`), writing into
/// a caller-owned reusable buffer `dst` with zero per-tile allocation.
fn deswizzle_64k_aligned_tile_into(
    vis_w_blks: i32,
    vis_h_blks: i32,
    bpp: i32,
    mip_gob_y: i32,
    raw: &[u8],
    ampere_gob: bool,
    dst: &mut Vec<u8>,
) -> bool {
    if vis_w_blks <= 0 || vis_h_blks <= 0 || bpp <= 0 || mip_gob_y <= 0 {
        return false;
    }
    let mip_gob_y_u = mip_gob_y as u32;
    if !mip_gob_y_u.is_power_of_two() || vis_h_blks != mip_gob_y * GOB_HEIGHT {
        return false;
    }
    let Some(row_bytes) = (vis_w_blks as usize).checked_mul(bpp as usize) else {
        return false;
    };
    if row_bytes == 0 || (row_bytes & 63) != 0 {
        return false;
    }
    let Some(out_len) = row_bytes.checked_mul(vis_h_blks as usize) else {
        return false;
    };
    if out_len != raw.len() {
        return false;
    }
    let bh_shift = mip_gob_y_u.trailing_zeros();
    let bh_mask = (mip_gob_y as usize) - 1;
    let x_gobs = row_bytes >> 6;
    let x_shift = 9 + bh_shift;
    if (x_gobs << x_shift) != out_len {
        return false;
    }
    let x4_stride: usize = if ampere_gob { 0x40 } else { 0x20 };

    dst.clear();
    dst.reserve(out_len);
    let src_ptr = raw.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut out_pos = 0usize;

    for y in 0..(vis_h_blks as usize) {
        let yh = y >> 3;
        let intra_y = if ampere_gob {
            (((y & 7) >> 2) << 7) | (((y & 3) >> 1) << 5) | ((y & 1) << 4)
        } else {
            (((y & 7) >> 1) << 6) | ((y & 1) << 4)
        };
        let y_base = ((yh & bh_mask) << 9) | intra_y;
        for x_gob in 0..x_gobs {
            let off = (x_gob << x_shift) | y_base;
            // SAFETY: `off + 0x100 + x4_stride + 16 <= (x_gobs << x_shift) == raw.len()`
            // and `out_pos + 64 <= out_len <= dst.capacity()`. Every byte in `0..out_len`
            // is written exactly once before `dst.set_len(out_len)`.
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr.add(off), dst_ptr.add(out_pos), 16);
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(off + x4_stride),
                    dst_ptr.add(out_pos + 16),
                    16,
                );
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(off + 0x100),
                    dst_ptr.add(out_pos + 32),
                    16,
                );
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(off + 0x100 + x4_stride),
                    dst_ptr.add(out_pos + 48),
                    16,
                );
            }
            out_pos += 64;
        }
    }
    debug_assert_eq!(out_pos, out_len);
    // SAFETY: The loop above initialized all `out_len` bytes of `dst`.
    unsafe {
        dst.set_len(out_len);
    }
    true
}

/// Fast zero-memset direct GOB deswizzler for aligned `Tiled64K` sparse tiles
/// (`vis_w_blks == aligned_w_blks`, `(vis_w_blks * bpp) % 64 == 0`,
/// `vis_h_blks == mip_gob_y * 8`, `raw.len() == out_len == 65536`).
///
/// Avoids both the 64 KiB zero-initialization and the redundant second
/// `is_all_zero` scan performed by `deswizzle_block_linear_tile`, producing
/// bit-for-bit identical linear output for Ampere and Maxwell GOB orders.
fn deswizzle_64k_aligned_tile(
    vis_w_blks: i32,
    vis_h_blks: i32,
    bpp: i32,
    mip_gob_y: i32,
    raw: &[u8],
    ampere_gob: bool,
) -> Option<Vec<u8>> {
    let mut dst = Vec::new();
    deswizzle_64k_aligned_tile_into(
        vis_w_blks, vis_h_blks, bpp, mip_gob_y, raw, ampere_gob, &mut dst,
    )
    .then_some(dst)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ZeroAstcTileKey {
    format: ryujinx_graphics_gal::Format,
    target: ryujinx_graphics_gal::Target,
    recompress: bool,
    width: i32,
    height: i32,
    vis_w_blks: i32,
    vis_h_blks: i32,
    aligned_w_blks: i32,
    mip_gob_y: i32,
    ampere_gob: bool,
}

/// Small cache of decoded all-zero ASTC sparse tiles, avoiding `Hash128` over
/// 64 KiB + global `host_data_cache` contention when newly mapped sparse tiles
/// have not been streamed in yet.
fn get_or_decode_zero_astc_tile(
    key: ZeroAstcTileKey,
    decode: impl FnOnce() -> Vec<u8>,
) -> Arc<Vec<u8>> {
    const MAX_ZERO_ASTC_ENTRIES: usize = 32;
    static CACHE: OnceLock<Mutex<HashMap<ZeroAstcTileKey, Arc<Vec<u8>>>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = map.lock().get(&key) {
        return Arc::clone(hit);
    }
    let decoded = Arc::new(decode());
    let mut guard = map.lock();
    if guard.len() >= MAX_ZERO_ASTC_ENTRIES {
        guard.clear();
    }
    Arc::clone(guard.entry(key).or_insert_with(|| Arc::clone(&decoded)))
}

struct SparseTileJobState {
    generation: u64,
    item_count: usize,
    /// Type-erased pointer to `&(dyn Fn(usize) + Sync)` valid strictly while
    /// `active_workers > 0` and the submitting thread blocks inside `parallel_for`.
    task_fn: Option<*const (dyn Fn(usize) + Sync)>,
    active_workers: usize,
    /// Items for which `task_fn` panicked.
    failed_items: Vec<usize>,
}

// SAFETY: `task_fn` points to a `Sync` closure on the submitting thread's stack
// that remains alive until every worker decrements `active_workers` to zero.
unsafe impl Send for SparseTileJobState {}

/// Persistent zero-spawn worker pool for parallel sparse tile deswizzling and
/// decoding (avoids per-sync OS thread creation overhead).
struct SparseTilePool {
    max_workers: usize,
    /// Workers that could be spawned, each of which takes part in every job.
    worker_count: AtomicUsize,
    submit_lock: Mutex<()>,
    next_item: AtomicUsize,
    state: Mutex<SparseTileJobState>,
    wake_workers: Condvar,
    wake_caller: Condvar,
}

impl SparseTilePool {
    fn with_total_threads(total_threads: usize) -> Self {
        Self {
            max_workers: total_threads.saturating_sub(1),
            worker_count: AtomicUsize::new(0),
            submit_lock: Mutex::new(()),
            next_item: AtomicUsize::new(0),
            state: Mutex::new(SparseTileJobState {
                generation: 0,
                item_count: 0,
                task_fn: None,
                active_workers: 0,
                failed_items: Vec::new(),
            }),
            wake_workers: Condvar::new(),
            wake_caller: Condvar::new(),
        }
    }

    fn new() -> Self {
        let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        Self::with_total_threads(max_tile_workers(cpus))
    }

    fn worker_count(&self) -> usize {
        self.worker_count.load(Ordering::Acquire)
    }

    fn spawn_workers(pool: &'static Self) {
        pool.spawn_workers_with(|idx| {
            std::thread::Builder::new()
                .name(format!("sparse-tile-{idx}"))
                .spawn(move || pool.worker_loop())
                .map(drop)
        });
    }

    fn spawn_workers_with(&self, spawn: impl Fn(usize) -> std::io::Result<()>) {
        for idx in 0..self.max_workers {
            match spawn(idx) {
                Ok(()) => {
                    self.worker_count.fetch_add(1, Ordering::Release);
                }
                Err(error) => tracing::warn!("cannot spawn sparse tile worker {idx}: {error}"),
            }
        }
    }

    fn worker_loop(&'static self) {
        let mut seen_gen = 0u64;
        loop {
            let (cur_gen, item_count, fn_ptr) = {
                let mut st = self.state.lock();
                while st.generation == seen_gen {
                    self.wake_workers.wait(&mut st);
                }
                seen_gen = st.generation;
                (seen_gen, st.item_count, st.task_fn)
            };

            if let Some(ptr) = fn_ptr {
                // SAFETY: The submitting thread holds `submit_lock` and blocks on
                // `wake_caller` (including on panic via `WaitGuard`) until
                // `active_workers == 0`, so `ptr` stays valid for the duration.
                let f: &(dyn Fn(usize) + Sync) = unsafe { &*ptr };
                self.drain_items(item_count, f);
            }

            let mut st = self.state.lock();
            debug_assert_eq!(st.generation, cur_gen);
            st.active_workers = st.active_workers.saturating_sub(1);
            if st.active_workers == 0 {
                self.wake_caller.notify_one();
            }
        }
    }

    #[inline]
    fn drain_items(&self, item_count: usize, f: &(dyn Fn(usize) + Sync)) {
        loop {
            let idx = self.next_item.fetch_add(1, Ordering::Relaxed);
            if idx >= item_count {
                break;
            }
            // A worker that unwinds would never become inactive.
            if !Self::run_item(idx, f) {
                self.state.lock().failed_items.push(idx);
            }
        }
    }

    /// Returns whether `f` did not panic.
    fn run_item(idx: usize, f: &(dyn Fn(usize) + Sync)) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(idx))).is_ok()
    }

    /// Runs `f(0..item_count)` and returns the items for which it panicked, no matter on
    /// which thread.
    #[must_use]
    fn parallel_for(&'static self, item_count: usize, f: &(dyn Fn(usize) + Sync)) -> Vec<usize> {
        if item_count <= 1 || self.worker_count() == 0 {
            return (0..item_count)
                .filter(|&idx| !Self::run_item(idx, f))
                .collect();
        }

        let _submit_guard = self.submit_lock.lock();

        // SAFETY: Erases only the borrow lifetime of `f`; `WaitGuard` blocks
        // until every worker finishes and clears `st.task_fn` before return.
        // `ptr::cast` requires `Sized` and `as` cannot erase trait-object lifetimes.
        #[allow(clippy::transmute_ptr_to_ptr)]
        let fn_ptr: *const (dyn Fn(usize) + Sync) = unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync)>(
                std::ptr::from_ref(f),
            )
        };

        self.next_item.store(0, Ordering::Release);
        {
            let mut st = self.state.lock();
            st.item_count = item_count;
            st.task_fn = Some(fn_ptr);
            st.active_workers = self.worker_count();
            st.generation = st.generation.wrapping_add(1);
        }
        self.wake_workers.notify_all();

        struct WaitGuard<'a>(&'a SparseTilePool);
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.0.state.lock();
                while st.active_workers > 0 {
                    self.0.wake_caller.wait(&mut st);
                }
                st.task_fn = None;
            }
        }
        let wait_guard = WaitGuard(self);

        self.drain_items(item_count, f);
        drop(wait_guard);
        std::mem::take(&mut self.state.lock().failed_items)
    }
}

std::thread_local! {
    /// Guards against nested re-entrant `parallel_for_sparse_pool` calls on
    /// `SparseTilePool` workers (falls back to sequential to avoid `submit_lock`
    /// self-deadlock).
    static IN_SPARSE_TILE_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn sparse_tile_pool() -> &'static SparseTilePool {
    static POOL: OnceLock<SparseTilePool> = OnceLock::new();
    static SPAWNED: Once = Once::new();
    let pool = POOL.get_or_init(SparseTilePool::new);
    SPAWNED.call_once(|| SparseTilePool::spawn_workers(pool));
    pool
}

/// Runs `f(0..item_count)` across the shared [`SparseTilePool`] workers
/// (falling back to a sequential loop if `item_count <= 1` or called
/// re-entrantly from inside a pool task).
///
/// What `f` was supposed to write is missing for items for which it panics on the pool.
pub fn parallel_for_sparse_pool(item_count: usize, f: &(dyn Fn(usize) + Sync)) {
    if item_count <= 1 || IN_SPARSE_TILE_POOL.with(std::cell::Cell::get) {
        for idx in 0..item_count {
            f(idx);
        }
        return;
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            IN_SPARSE_TILE_POOL.with(|c| c.set(false));
        }
    }
    let failed = sparse_tile_pool().parallel_for(item_count, &|idx| {
        IN_SPARSE_TILE_POOL.with(|c| c.set(true));
        let _guard = Guard;
        f(idx);
    });
    if !failed.is_empty() {
        tracing::error!("{} of {item_count} texture jobs panicked", failed.len());
    }
}

/// Payload bytes for one sparse virtual texture tile upload, keeping cached
/// `HostDataCache` / zero-tile `Arc<Vec<u8>>` payloads zero-copy through
/// `SparseVirtualTexture::sync` and duplicate-tile resolution.
pub enum SparseTileData {
    Owned(Vec<u8>),
    Shared(Arc<Vec<u8>>),
}

impl SparseTileData {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Shared(a) => a.as_slice(),
        }
    }

    #[inline]
    fn clone_cheap(&self) -> Self {
        match self {
            Self::Owned(v) => Self::Owned(v.clone()),
            Self::Shared(a) => Self::Shared(Arc::clone(a)),
        }
    }

    #[inline]
    pub(crate) fn into_vec(self) -> Vec<u8> {
        match self {
            Self::Owned(v) => v,
            Self::Shared(a) => Arc::unwrap_or_clone(a),
        }
    }
}

/// One sparse tile upload region `(layer, level, rect, payload)`.
pub type SparseTileUpload = (i32, i32, Rectangle<i32>, SparseTileData);

/// `(layer, level, rectangle)` of what is uploaded as a unit.
pub type SparseTileRegion = (i32, i32, Rectangle<i32>);

/// What [`SparseVirtualTextureState::sync`] found.
#[derive(Default)]
pub struct SparseChanges {
    /// What the guest has nothing mapped for anymore.
    pub unmapped: Vec<SparseTileRegion>,
    pub uploads: Vec<SparseTileUpload>,
}

/// Worker count (including caller) for large full-texture ASTC decodes
/// (`>= 8,192` blocks, e.g. `1434x1434x46` arrays that otherwise stall
/// `GPU.MainThread` for 50-150 ms). Steady-state 64 KiB sparse tile updates
/// (`<= 4,096` blocks) stay on `sparse_tile_pool` so guest CPU cores are never
/// preempted during normal gameplay.
const fn max_large_astc_workers(cpus: usize) -> usize {
    match cpus {
        0..=2 => 1,
        3 => 2,
        4..=5 => 3,
        6..=7 => 4,
        _ => {
            let n = cpus - 2;
            if n < 4 {
                4
            } else if n > 8 {
                8
            } else {
                n
            }
        }
    }
}

fn large_astc_pool() -> &'static SparseTilePool {
    static POOL: OnceLock<SparseTilePool> = OnceLock::new();
    static SPAWNED: Once = Once::new();
    let pool = POOL.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        SparseTilePool::with_total_threads(max_large_astc_workers(cpus))
    });
    SPAWNED.call_once(|| SparseTilePool::spawn_workers(pool));
    pool
}

#[derive(Debug, Clone, Copy)]
enum MipTileKind {
    /// Each aligned `64 KiB` guest page inside this mip maps 1:1 to a
    /// contiguous `tile_w_blocks x tile_h_blocks` compressed/pixel tile.
    Tiled64K {
        tile_w_blocks: i32,
        tile_h_blocks: i32,
    },
    /// `rob_size > 64 KiB` and not divisible by `64 KiB`: upload by ROB row.
    RobRows { tile_h_blocks: i32 },
    /// Small mip / mip-tail (`rob_size < 64 KiB`): upload the whole mip slice.
    FullMip,
}

#[derive(Debug, Clone, Copy)]
struct MipTileLayout {
    level: i32,
    mip_w: i32,
    mip_h: i32,
    w_blocks: i32,
    h_blocks: i32,
    mip_gob_y: i32,
    aligned_w_blocks: i32,
    mip_offset: u64,
    level_size: u64,
    rob_size: u64,
    kind: MipTileKind,
}

/// Compact inline storage for the distinct 64 KiB physical pages (`pa >> 16`)
/// backing a single 64 KiB sparse tile. Avoids heap allocation for 100% of
/// aligned full-page tiles (`One` or `Two`).
enum TilePaPages {
    One(u64),
    Two([u64; 2]),
    Many(Vec<u64>),
}

impl TilePaPages {
    #[inline]
    fn from_range(p0: u64, p1: u64) -> Self {
        if p0 == p1 {
            Self::One(p0)
        } else if p1 == p0.wrapping_add(1) {
            Self::Two([p0, p1])
        } else {
            Self::Many((p0..=p1).collect())
        }
    }

    #[inline]
    fn from_vec(mut pages: Vec<u64>) -> Self {
        match pages.len() {
            1 => Self::One(pages[0]),
            2 => Self::Two([pages[0], pages[1]]),
            _ => {
                pages.shrink_to_fit();
                Self::Many(pages)
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::One(p) => std::slice::from_ref(p),
            Self::Two(pair) => pair.as_slice(),
            Self::Many(vec) => vec.as_slice(),
        }
    }
}

struct PageEntry {
    pa_hash: u64,
    pa: Option<u64>,
    /// Distinct 64 KiB physical page indices (`pa >> 16`) backing this tile.
    pa_pages: TilePaPages,
    handle: Option<RegionHandle>,
}

/// A [`SparseTileRegion`] and the guest memory with its contents.
struct TileJob {
    layer: i32,
    level: i32,
    rect: Rectangle<i32>,
    src_va: u64,
    src_len: usize,
    vis_w_blks: i32,
    vis_h_blks: i32,
    aligned_w_blks: i32,
    mip_gob_y: i32,
}

/// How often tiles are decoded again after a panic, and uploaded again after the host had
/// no memory for them.
const MAX_TILE_RETRIES: u32 = 3;

/// Per-texture state managing sparse page-table tracking, DMA invalidations,
/// GPU-alias coherency, and CPU write-tracking handles for a single sparse
/// virtual texture.
pub struct SparseVirtualTextureState {
    info: TextureInfo,
    physical_memory: Arc<PhysicalMemory>,
    base_va: u64,
    total_size: u64,
    layer_size: u64,
    layers: i32,
    l0_start: usize,
    l0_end: usize,
    l0_gens: Vec<u64>,
    /// Per-L0-slot list of mapped `page_idx` values currently present in
    /// `mapped_pages`, so unmap detection inspects only pages inside the
    /// changed L0 slot (`<= 1025`) instead of scanning the entire texture.
    l0_mapped_pages: Vec<Vec<u64>>,
    mips: Vec<MipTileLayout>,
    /// Mapped `64 KiB` page index (`(va - base_va) >> 16`) -> last synced PA
    /// fingerprint + optional CPU write-tracking handle.
    mapped_pages: PageMap<PageEntry>,
    /// Reverse index: 64 KiB physical page (`pa >> 16`) -> mapped virtual `page_idx`s.
    pa_to_pages: PageMap<Vec<u64>>,
    /// Reusable per-sync scratch buffers (zero heap churn on steady-state L0 scans).
    scratch_changed_full: Vec<(u64, u64, u64)>,
    scratch_partial_pages: PageMap<(u64, Vec<u64>)>,
    scratch_dirty_pages: Vec<u64>,
    scratch_reg_pa_pages: Vec<u64>,
    scratch_unreg_pa_pages: Vec<u64>,
    scratch_pa_spans: Vec<(u64, u64)>,
    /// Contiguous raw guest-byte arena shared read-only with parallel Phase 2
    /// workers so ASTC cache misses perform zero per-tile `Vec` allocations
    /// and deswizzle in parallel across workers.
    scratch_miss_raw: Vec<u8>,
    /// Set by any `RegionHandle` dirty callback when the CPU writes into a
    /// resident sparse tile.
    cpu_dirty: Arc<AtomicBool>,
    /// Pending GPU VA intervals written via `DmaClass` overlapping this texture.
    dma_dirty_va: Mutex<Vec<(u64, u64)>>,
    has_dma_dirty: AtomicBool,
    /// Syncs in a row after which some tiles were still missing.
    failed_syncs: u32,
    /// How often uploads that failed were repeated since pages were mapped or unmapped.
    upload_retries: u32,
}

impl Drop for SparseVirtualTextureState {
    fn drop(&mut self) {
        self.clear_all_handles();
    }
}

impl SparseVirtualTextureState {
    /// Construct sparse virtual texture tracking state for `(info, size_info)`.
    #[must_use]
    pub(crate) fn new(
        info: TextureInfo,
        size_info: &SizeInfo,
        physical_memory: Arc<PhysicalMemory>,
    ) -> Self {
        let base_va = info.gpu_address;
        let total_size = size_info.total_size_u64.max(1);
        let layer_size = size_info.layer_size_u64.max(1);
        let layers = info.get_layers().max(1);
        let l0_start = (base_va >> L0_SHIFT) as usize;
        let l0_end = ((base_va.saturating_add(total_size - 1)) >> L0_SHIFT) as usize;
        let l0_count = l0_end.saturating_sub(l0_start) + 1;
        let mips = build_mip_layouts(&info, size_info);

        Self {
            info,
            physical_memory,
            base_va,
            total_size,
            layer_size,
            layers,
            l0_start,
            l0_end,
            l0_gens: vec![u64::MAX; l0_count],
            l0_mapped_pages: vec![Vec::new(); l0_count],
            mips,
            mapped_pages: PageMap::default(),
            pa_to_pages: PageMap::default(),
            scratch_changed_full: Vec::new(),
            scratch_partial_pages: PageMap::default(),
            scratch_dirty_pages: Vec::new(),
            scratch_reg_pa_pages: Vec::new(),
            scratch_unreg_pa_pages: Vec::new(),
            scratch_pa_spans: Vec::new(),
            scratch_miss_raw: Vec::new(),
            cpu_dirty: Arc::new(AtomicBool::new(false)),
            dma_dirty_va: Mutex::new(Vec::new()),
            has_dma_dirty: AtomicBool::new(false),
            failed_syncs: 0,
            upload_retries: 0,
        }
    }

    /// Release all `RegionHandle`s registered on `PhysicalMemory` and unregister
    /// all physical pages from the global sparse-PA registry (safe to call
    /// multiple times, e.g. on disposal and `Drop`).
    pub(crate) fn clear_all_handles(&mut self) {
        if !self.mapped_pages.is_empty() {
            let mut to_unreg: Vec<u64> = Vec::with_capacity(self.mapped_pages.len());
            for entry in self.mapped_pages.values() {
                to_unreg.extend_from_slice(entry.pa_pages.as_slice());
            }
            unregister_sparse_pa_pages(&to_unreg);
            self.mapped_pages.clear();
            self.pa_to_pages.clear();
            for slot in &mut self.l0_mapped_pages {
                slot.clear();
            }
        }
    }

    /// Return `(gpu_va, physical_address)` pairs for mapped contiguous 64 KiB pages.
    pub(crate) fn mapped_page_pas(&self) -> Vec<(u64, u64)> {
        self.mapped_pages
            .iter()
            .filter_map(|(&page_idx, entry)| {
                entry
                    .pa
                    .map(|pa| (self.base_va + (page_idx << SPARSE_PAGE_SHIFT), pa))
            })
            .collect()
    }

    /// Record a DMA write over `[gpu_va, gpu_va + size)` if it overlaps this
    /// sparse texture's virtual address range.
    pub(crate) fn mark_dma_va_dirty(&self, gpu_va: u64, size: u64) {
        if size == 0 {
            return;
        }
        let end = gpu_va.saturating_add(size);
        let tex_end = self.base_va.saturating_add(self.total_size);
        let ov_start = gpu_va.max(self.base_va);
        let ov_end = end.min(tex_end);
        if ov_start < ov_end {
            self.dma_dirty_va.lock().push((ov_start, ov_end));
            self.has_dma_dirty.store(true, Ordering::Release);
            bump_global_sparse_dirty_gen();
        }
    }

    /// Synchronize any newly mapped, remapped, DMA-written, GPU-alias-modified,
    /// or CPU-written tiles against `mm`, invoking `flush_pa_range` on dirty
    /// physical ranges before reading guest memory so GPU-modified overlapping
    /// dense textures (`TwodClass`, render targets, `imageStore`, `BufferCache`)
    /// are flushed into guest memory first.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn sync(
        &mut self,
        mm: &MemoryManager,
        caps: &Capabilities,
        enable_texture_recompression: bool,
        gpu_mod_pas: &[(u64, u64)],
        flush_pa_range: &mut impl FnMut(u64, u64),
    ) -> SparseChanges {
        let diag = sparse_diag_stats_enabled();
        let t_scan = diag.then(std::time::Instant::now);
        let tex_end = self.base_va.saturating_add(self.total_size);
        let is_page_aligned = (self.base_va & (SPARSE_PAGE_SIZE - 1)) == 0;
        let mut dirty_pages = std::mem::take(&mut self.scratch_dirty_pages);
        let mut reg_pa_pages = std::mem::take(&mut self.scratch_reg_pa_pages);
        let mut unreg_pa_pages = std::mem::take(&mut self.scratch_unreg_pa_pages);
        dirty_pages.clear();
        reg_pa_pages.clear();
        unreg_pa_pages.clear();

        // 1. Scan only L0 page-table slots (64 MiB each) whose generation changed.
        //    Each 64 MiB L0 covers at most 1,025 64 KiB buckets (1,024 when aligned),
        //    so a 136-byte stack bitset + direct `mapped_pages` hash comparison
        //    detects unchanged tiles with ZERO heap allocations and checks unmaps in
        //    O(pages in this L0) instead of O(all mapped pages across 68 layers).
        let mut changed_full = std::mem::take(&mut self.scratch_changed_full);
        let mut partial_pages = std::mem::take(&mut self.scratch_partial_pages);
        let mut unmapped_pages: Vec<u64> = Vec::new();
        for l0 in self.l0_start..=self.l0_end {
            let slot_idx = l0 - self.l0_start;
            let cur_gen = mm.l0_generation(l0);
            if self.l0_gens[slot_idx] == cur_gen {
                continue;
            }
            self.l0_gens[slot_idx] = cur_gen;
            if diag {
                SPARSE_L0_SCANS.fetch_add(1, Ordering::Relaxed);
            }

            let slot_va_start = ((l0 as u64) << L0_SHIFT).max(self.base_va);
            let slot_va_end = (((l0 as u64) + 1) << L0_SHIFT).min(tex_end);
            if slot_va_start >= slot_va_end {
                continue;
            }

            let first_page = (slot_va_start - self.base_va) >> SPARSE_PAGE_SHIFT;
            let mut seen_bits = [0u64; 17];
            changed_full.clear();
            partial_pages.clear();

            {
                let base_va = self.base_va;
                let mapped_pages = &self.mapped_pages;
                mm.for_each_mapped_run_in_l0(l0, |run_va, run_pa, run_size, _kind| {
                    let ov_start = run_va.max(slot_va_start);
                    let ov_end = run_va.saturating_add(run_size).min(slot_va_end);
                    if ov_start >= ov_end {
                        return;
                    }
                    let mut cur_va = ov_start;
                    while cur_va < ov_end {
                        let rel = cur_va - base_va;
                        let page_idx = rel >> SPARSE_PAGE_SHIFT;
                        let page_off = rel & (SPARSE_PAGE_SIZE - 1);
                        let page_rem = SPARSE_PAGE_SIZE - page_off;
                        let chunk = (ov_end - cur_va).min(page_rem);
                        let cur_pa = run_pa.saturating_add(cur_va - run_va);

                        let local = (page_idx - first_page) as usize;
                        seen_bits[local >> 6] |= 1u64 << (local & 63);

                        if page_off == 0 && chunk == SPARSE_PAGE_SIZE {
                            let fp =
                                cur_pa.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
                            if mapped_pages.get(&page_idx).is_none_or(|e| e.pa_hash != fp) {
                                changed_full.push((page_idx, fp, cur_pa));
                            }
                        } else {
                            let p0 = cur_pa >> SPARSE_PAGE_SHIFT;
                            let p1 = (cur_pa.saturating_add(chunk - 1)) >> SPARSE_PAGE_SHIFT;
                            let entry = partial_pages
                                .entry(page_idx)
                                .or_insert_with(|| (0xCBF2_9CE4_8422_2325, Vec::new()));
                            let mix = cur_pa ^ (page_off << 40) ^ (chunk << 24);
                            entry.0 = (entry.0 ^ mix).wrapping_mul(0x0100_0000_01B3);
                            for p in p0..=p1 {
                                if !entry.1.contains(&p) {
                                    entry.1.push(p);
                                }
                            }
                        }
                        cur_va += chunk;
                    }
                });
            }

            // Drop handles and reverse PA mappings for pages in THIS L0 slot that were unmapped.
            {
                let mapped_pages = &mut self.mapped_pages;
                let pa_to_pages = &mut self.pa_to_pages;
                self.l0_mapped_pages[slot_idx].retain(|&page_idx| {
                    let local = (page_idx - first_page) as usize;
                    if (seen_bits[local >> 6] & (1u64 << (local & 63))) != 0 {
                        return true;
                    }
                    unmapped_pages.push(page_idx);
                    if let Some(old) = mapped_pages.remove(&page_idx) {
                        for &p in old.pa_pages.as_slice() {
                            unreg_pa_pages.push(p);
                            if let Some(vec) = pa_to_pages.get_mut(&p) {
                                vec.retain(|&idx| idx != page_idx);
                                if vec.is_empty() {
                                    pa_to_pages.remove(&p);
                                }
                            }
                        }
                    }
                    false
                });
            }

            // Apply newly mapped or remapped full 64 KiB pages; arm CPU write tracking BEFORE reading.
            for &(page_idx, pa_hash, full_pa) in &changed_full {
                let p0 = full_pa >> SPARSE_PAGE_SHIFT;
                let p1 = (full_pa.saturating_add(SPARSE_PAGE_SIZE - 1)) >> SPARSE_PAGE_SHIFT;
                let pa_pages = TilePaPages::from_range(p0, p1);
                let was_present = self.mapped_pages.remove(&page_idx).is_some_and(|old| {
                    for &p in old.pa_pages.as_slice() {
                        unreg_pa_pages.push(p);
                        if let Some(vec) = self.pa_to_pages.get_mut(&p) {
                            vec.retain(|&idx| idx != page_idx);
                            if vec.is_empty() {
                                self.pa_to_pages.remove(&p);
                            }
                        }
                    }
                    true
                });
                for &p in pa_pages.as_slice() {
                    reg_pa_pages.push(p);
                    self.pa_to_pages.entry(p).or_default().push(page_idx);
                }
                let handle = Some(self.create_tile_handle(full_pa));
                self.mapped_pages.insert(
                    page_idx,
                    PageEntry {
                        pa_hash,
                        pa: Some(full_pa),
                        pa_pages,
                        handle,
                    },
                );
                if !was_present
                    && (is_page_aligned || !self.l0_mapped_pages[slot_idx].contains(&page_idx))
                {
                    self.l0_mapped_pages[slot_idx].push(page_idx);
                }
                dirty_pages.push(page_idx);
            }

            // Apply rare partial (< 64 KiB) page buckets if any changed.
            for (page_idx, (pa_hash, pa_pages_vec)) in partial_pages.drain() {
                let changed = self
                    .mapped_pages
                    .get(&page_idx)
                    .is_none_or(|existing| existing.pa_hash != pa_hash);
                if changed {
                    let was_present = self.mapped_pages.remove(&page_idx).is_some_and(|old| {
                        for &p in old.pa_pages.as_slice() {
                            unreg_pa_pages.push(p);
                            if let Some(vec) = self.pa_to_pages.get_mut(&p) {
                                vec.retain(|&idx| idx != page_idx);
                                if vec.is_empty() {
                                    self.pa_to_pages.remove(&p);
                                }
                            }
                        }
                        true
                    });
                    let pa_pages = TilePaPages::from_vec(pa_pages_vec);
                    for &p in pa_pages.as_slice() {
                        reg_pa_pages.push(p);
                        self.pa_to_pages.entry(p).or_default().push(page_idx);
                    }
                    self.mapped_pages.insert(
                        page_idx,
                        PageEntry {
                            pa_hash,
                            pa: None,
                            pa_pages,
                            handle: None,
                        },
                    );
                    // Without alignment, it can be there because of another L0 slot.
                    let is_listed = if is_page_aligned {
                        was_present
                    } else {
                        self.l0_mapped_pages[slot_idx].contains(&page_idx)
                    };
                    if !is_listed {
                        self.l0_mapped_pages[slot_idx].push(page_idx);
                    }
                    dirty_pages.push(page_idx);
                }
            }
        }
        changed_full.clear();
        self.scratch_changed_full = changed_full;
        self.scratch_partial_pages = partial_pages;
        if !reg_pa_pages.is_empty() || !unmapped_pages.is_empty() {
            self.upload_retries = 0;
        }
        let unmapped = self.unmapped_regions(unmapped_pages);
        register_sparse_pa_pages(&reg_pa_pages);
        unregister_sparse_pa_pages(&unreg_pa_pages);
        reg_pa_pages.clear();
        unreg_pa_pages.clear();
        self.scratch_reg_pa_pages = reg_pa_pages;
        self.scratch_unreg_pa_pages = unreg_pa_pages;

        // 2. Drain any overlapping DMA writes into resident sparse tiles.
        if self.has_dma_dirty.swap(false, Ordering::AcqRel) {
            let ranges = std::mem::take(&mut *self.dma_dirty_va.lock());
            for (ov_start, ov_end) in ranges {
                if ov_start >= ov_end || ov_start < self.base_va {
                    continue;
                }
                let p0 = (ov_start - self.base_va) >> SPARSE_PAGE_SHIFT;
                let p1 = (ov_end - 1 - self.base_va) >> SPARSE_PAGE_SHIFT;
                for page_idx in p0..=p1 {
                    if self.mapped_pages.contains_key(&page_idx) {
                        dirty_pages.push(page_idx);
                    }
                }
            }
        }

        // 2b. Mark resident tiles overlapping any GPU-modified dense texture physical ranges.
        if !gpu_mod_pas.is_empty() && !self.pa_to_pages.is_empty() {
            for &(pa_start, pa_end) in gpu_mod_pas {
                if pa_start >= pa_end {
                    continue;
                }
                let p0 = pa_start >> SPARSE_PAGE_SHIFT;
                let p1 = (pa_end - 1) >> SPARSE_PAGE_SHIFT;
                for p in p0..=p1 {
                    if let Some(pages) = self.pa_to_pages.get(&p) {
                        dirty_pages.extend_from_slice(pages);
                    }
                }
            }
        }

        // 3. Check CPU write-tracked handles if any write fault fired.
        if self.cpu_dirty.swap(false, Ordering::AcqRel) {
            for (&page_idx, entry) in &self.mapped_pages {
                if let Some(ref handle) = entry.handle {
                    if handle.dirty() {
                        handle.reprotect(false);
                        dirty_pages.push(page_idx);
                    }
                }
            }
        }

        if let Some(t0) = t_scan {
            SPARSE_SCAN_NS.fetch_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }

        if dirty_pages.is_empty() {
            self.scratch_dirty_pages = dirty_pages;
            return SparseChanges {
                unmapped,
                ..SparseChanges::default()
            };
        }

        let from_remap_cnt = dirty_pages.len();
        dirty_pages.sort_unstable();
        dirty_pages.dedup();

        // 3b. Coalesce contiguous physical spans before flushing overlapping
        // GPU-modified dense textures or buffers (collapses 1,000+ per-page
        // interval-tree queries into a handful of contiguous span flushes).
        let t_flush = diag.then(std::time::Instant::now);
        let mut pa_spans = std::mem::take(&mut self.scratch_pa_spans);
        pa_spans.clear();
        for &page_idx in &dirty_pages {
            if let Some(entry) = self.mapped_pages.get(&page_idx) {
                if let Some(pa) = entry.pa {
                    pa_spans.push((pa, pa.saturating_add(SPARSE_PAGE_SIZE)));
                } else {
                    for &p in entry.pa_pages.as_slice() {
                        let start = p << SPARSE_PAGE_SHIFT;
                        pa_spans.push((start, start.saturating_add(SPARSE_PAGE_SIZE)));
                    }
                }
            }
        }
        if !pa_spans.is_empty() {
            pa_spans.sort_unstable();
            let mut cur_start = pa_spans[0].0;
            let mut cur_end = pa_spans[0].1;
            for &(s, e) in &pa_spans[1..] {
                if s <= cur_end {
                    cur_end = cur_end.max(e);
                } else {
                    flush_pa_range(cur_start, cur_end - cur_start);
                    cur_start = s;
                    cur_end = e;
                }
            }
            flush_pa_range(cur_start, cur_end - cur_start);
            // Commit sentinel `(0, 0)` lets callers batch all disjoint PA spans
            // into a single GPU sync + readback pass before tile reads begin.
            flush_pa_range(0, 0);
        }
        pa_spans.clear();
        self.scratch_pa_spans = pa_spans;
        if let Some(t0) = t_flush {
            SPARSE_FLUSH_NS.fetch_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }

        // 4. Plan deduplicated tile deswizzle/convert jobs, then execute them
        // in parallel across scoped workers when the batch is large and inner
        // decoding will not spawn nested threads (cuts MKW 8192x8192 sparse
        // tile streaming and mip-tail bursts by 5-8x on multi-core CPUs).
        let t_decode = diag.then(std::time::Instant::now);
        let bpp = i32::from(self.info.format_info.bytes_per_pixel).max(1);
        let needs_conv =
            needs_host_tile_conversion(self.info.format_info.format, self.info.target, caps);

        let jobs = self.tile_jobs(&dirty_pages);

        dirty_pages.clear();
        self.scratch_dirty_pages = dirty_pages;

        let inner_astc_parallel =
            needs_conv && !caps.supports_astc_compression && self.info.format_info.format.is_astc();

        let info = &self.info;
        // Tiles are commonly mapped before their contents are streamed in (all
        // zero) and unmapped/remapped as the player moves, so identical ASTC
        // tile bytes come back often: reuse their decode.
        let recompress =
            can_recompress_astc_to_bc7(info.target, caps, enable_texture_recompression);

        std::thread_local! {
            static SPARSE_RAW_BUF: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static SPARSE_LINEAR_BUF: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }

        type TileUpload = SparseTileUpload;
        let mut failed_tiles: Vec<(u64, u64)> = Vec::new();
        let mut take_uploads = |slots: Vec<Option<TileUpload>>| -> Vec<TileUpload> {
            for (job, slot) in jobs.iter().zip(&slots) {
                if slot.is_none() {
                    failed_tiles.push((job.src_va, job.src_len as u64));
                }
            }
            slots.into_iter().flatten().collect()
        };
        let uploads: Vec<TileUpload> = if inner_astc_parallel {
            struct AstcMiss {
                slot_idx: usize,
                key: Option<HostDataKey>,
                raw_off: usize,
                raw_len: usize,
            }
            let pool = sparse_tile_pool();
            let total_threads = pool.worker_count() + 1;
            let mut slots: Vec<Option<TileUpload>> = (0..jobs.len()).map(|_| None).collect();
            let mut misses: Vec<AstcMiss> = Vec::new();
            let mut miss_raw_arena = std::mem::take(&mut self.scratch_miss_raw);
            miss_raw_arena.clear();
            let mut batch_miss_by_key: HashMap<HostDataKey, usize> = HashMap::new();
            let mut dup_slots: Vec<(usize, usize)> = Vec::new();
            let block_w = usize::from(info.format_info.block_width).max(1);
            let block_h = usize::from(info.format_info.block_height).max(1);

            // Phase 1: Read guest bytes and resolve zero tiles + `host_data_cache`
            // hits immediately; copy only genuine ASTC miss raw bytes into a single
            // contiguous arena so GOB deswizzling + ASTC decoding both run in
            // parallel in Phase 2 with zero per-tile `Vec` allocations.
            SPARSE_RAW_BUF.with(|cell| {
                let mut raw_buf = cell.borrow_mut();
                for (slot_idx, job) in jobs.iter().enumerate() {
                    if raw_buf.len() < job.src_len {
                        raw_buf.resize(job.src_len, 0);
                    }
                    mm.read_bytes_into(job.src_va, &mut raw_buf[..job.src_len], false);
                    let raw = &raw_buf[..job.src_len];
                    if is_all_zero(raw) {
                        if diag {
                            SPARSE_ZERO_TILES.fetch_add(1, Ordering::Relaxed);
                        }
                        let zkey = ZeroAstcTileKey {
                            format: info.format_info.format,
                            target: info.target,
                            recompress,
                            width: job.rect.width,
                            height: job.rect.height,
                            vis_w_blks: job.vis_w_blks,
                            vis_h_blks: job.vis_h_blks,
                            aligned_w_blks: job.aligned_w_blks,
                            mip_gob_y: job.mip_gob_y,
                            ampere_gob: info.ampere_gob,
                        };
                        let host_data =
                            SparseTileData::Shared(get_or_decode_zero_astc_tile(zkey, || {
                                let out_len = (job.vis_w_blks as usize)
                                    .saturating_mul(job.vis_h_blks as usize)
                                    .saturating_mul(bpp as usize);
                                let linear = vec![0u8; out_len];
                                decode_astc_parallel(
                                    &linear,
                                    block_w,
                                    block_h,
                                    job.rect.width as usize,
                                    job.rect.height as usize,
                                    1,
                                    1,
                                    1,
                                    recompress,
                                )
                            }));
                        slots[slot_idx] = Some((job.layer, job.level, job.rect, host_data));
                        continue;
                    }
                    let key = if raw.len() >= host_data_cache::MIN_GUEST_BYTES {
                        let tile = [
                            job.rect.width,
                            job.rect.height,
                            job.vis_w_blks,
                            job.vis_h_blks,
                            job.aligned_w_blks,
                            job.mip_gob_y,
                        ];
                        let k = HostDataKey::for_tile(info, tile, raw, recompress);
                        if let Some(cached) = host_data_cache::try_get_cached(&k) {
                            slots[slot_idx] = Some((
                                job.layer,
                                job.level,
                                job.rect,
                                SparseTileData::Shared(cached),
                            ));
                            continue;
                        }
                        if let Some(&first_slot) = batch_miss_by_key.get(&k) {
                            dup_slots.push((slot_idx, first_slot));
                            continue;
                        }
                        batch_miss_by_key.insert(k, slot_idx);
                        Some(k)
                    } else {
                        None
                    };
                    let raw_off = miss_raw_arena.len();
                    miss_raw_arena.extend_from_slice(raw);
                    misses.push(AstcMiss {
                        slot_idx,
                        key,
                        raw_off,
                        raw_len: raw.len(),
                    });
                }
            });

            let deswizzle_miss_into = |job: &TileJob, raw: &[u8], linear_buf: &mut Vec<u8>| {
                let aligned_ok = job.vis_w_blks == job.aligned_w_blks
                    && deswizzle_64k_aligned_tile_into(
                        job.vis_w_blks,
                        job.vis_h_blks,
                        bpp,
                        job.mip_gob_y,
                        raw,
                        info.ampere_gob,
                        linear_buf,
                    );
                if !aligned_ok {
                    *linear_buf = deswizzle_block_linear_tile(
                        job.vis_w_blks,
                        job.vis_h_blks,
                        job.aligned_w_blks,
                        bpp,
                        job.mip_gob_y,
                        raw,
                        info.ampere_gob,
                    );
                }
            };

            // Phase 2: Large miss batches (`>= 2 * total_threads`) fan out both
            // GOB deswizzling and banded ASTC decoding across tiles in a single
            // `parallel_for` barrier; smaller multi-tile batches (`2..2*threads`)
            // fuse all miss strips into ONE strip-level `parallel_for` barrier
            // instead of paying one thread-pool barrier per tile.
            if misses.len() >= total_threads * 2 {
                #[derive(Clone, Copy)]
                struct SendSlotPtr(*mut Option<TileUpload>);
                // SAFETY: Every `AstcMiss` owns a strictly disjoint `slot_idx` in
                // `0..slots.len()`, so concurrent writes never alias.
                unsafe impl Send for SendSlotPtr {}
                unsafe impl Sync for SendSlotPtr {}

                let out_ptr = SendSlotPtr(slots.as_mut_ptr());
                let raw_arena = miss_raw_arena.as_slice();
                // The slots of those that fail stay empty.
                let _ = pool.parallel_for(misses.len(), &|m_idx| {
                    let miss = &misses[m_idx];
                    let job = &jobs[miss.slot_idx];
                    let raw = &raw_arena[miss.raw_off..miss.raw_off + miss.raw_len];
                    let t_dec = std::time::Instant::now();
                    let decoded = SPARSE_LINEAR_BUF.with(|cell| {
                        let mut linear_buf = cell.borrow_mut();
                        deswizzle_miss_into(job, raw, &mut linear_buf);
                        decode_astc_tile_banded(
                            &linear_buf,
                            info,
                            job.rect.width as usize,
                            job.rect.height as usize,
                            recompress,
                        )
                    });
                    let elapsed_ns = u64::try_from(t_dec.elapsed().as_nanos()).unwrap_or(0);
                    let host_data = if let Some(key) = miss.key {
                        let arc = Arc::new(decoded);
                        host_data_cache::insert_miss(key, Arc::clone(&arc), elapsed_ns);
                        SparseTileData::Shared(arc)
                    } else {
                        SparseTileData::Owned(decoded)
                    };
                    let ptr = out_ptr;
                    // SAFETY: `miss.slot_idx < slots.len()` and is unique to `m_idx`.
                    unsafe {
                        *ptr.0.add(miss.slot_idx) =
                            Some((job.layer, job.level, job.rect, host_data));
                    }
                });
            } else if misses.len() >= 2 && pool.worker_count() > 0 {
                struct FusedAstcStrip {
                    miss_idx: usize,
                    src_start: usize,
                    src_end: usize,
                    out_off: usize,
                    out_len: usize,
                    w_lvl: usize,
                    vis_h: usize,
                }
                #[derive(Clone, Copy)]
                struct SendMutPtr(*mut u8);
                // SAFETY: Every `FusedAstcStrip` writes a strictly disjoint
                // `[out_off..out_off + out_len)` range within `outputs[miss_idx]`.
                unsafe impl Send for SendMutPtr {}
                unsafe impl Sync for SendMutPtr {}

                let block = astc::BlockSize {
                    width: block_w,
                    height: block_h,
                };
                let band_px_h = if recompress {
                    astc_lcm(block.height, 4)
                } else {
                    block.height
                };
                let rows_per_band = if recompress {
                    band_px_h / block.height
                } else {
                    1
                };
                let raw_arena = miss_raw_arena.as_slice();
                let mut linear_arena: Vec<u8> = Vec::new();
                let mut outputs: Vec<Vec<u8>> = Vec::with_capacity(misses.len());
                let mut strips: Vec<FusedAstcStrip> = Vec::with_capacity(misses.len() * 32);
                let t_batch = std::time::Instant::now();

                SPARSE_LINEAR_BUF.with(|cell| {
                    let mut linear_buf = cell.borrow_mut();
                    for (m_idx, miss) in misses.iter().enumerate() {
                        let job = &jobs[miss.slot_idx];
                        let raw = &raw_arena[miss.raw_off..miss.raw_off + miss.raw_len];
                        deswizzle_miss_into(job, raw, &mut linear_buf);
                        let linear_off = linear_arena.len();
                        let linear_len = linear_buf.len();
                        linear_arena.extend_from_slice(&linear_buf);

                        let w_lvl = job.rect.width as usize;
                        let h_lvl = job.rect.height as usize;
                        if w_lvl == 0 || h_lvl == 0 {
                            outputs.push(Vec::new());
                            continue;
                        }
                        let bx = w_lvl.div_ceil(block.width);
                        let by = h_lvl.div_ceil(block.height);
                        let astc_row_bytes = bx * 16;
                        let bc7_row_bytes = w_lvl.div_ceil(4) * 16;
                        let rgba_row_bytes = w_lvl * 4;
                        let mut out_cursor = 0usize;
                        let mut start_by = 0usize;
                        while start_by < by {
                            let end_by = (start_by + rows_per_band).min(by);
                            let band_y0 = start_by * block.height;
                            let vis_h = h_lvl.saturating_sub(band_y0).min(band_px_h);
                            let out_len = if recompress {
                                vis_h.div_ceil(4) * bc7_row_bytes
                            } else {
                                vis_h * rgba_row_bytes
                            };
                            let src_start =
                                linear_off + (start_by * astc_row_bytes).min(linear_len);
                            let src_end = linear_off + (end_by * astc_row_bytes).min(linear_len);
                            strips.push(FusedAstcStrip {
                                miss_idx: m_idx,
                                src_start,
                                src_end,
                                out_off: out_cursor,
                                out_len,
                                w_lvl,
                                vis_h,
                            });
                            out_cursor += out_len;
                            start_by = end_by;
                        }
                        outputs.push(vec![0u8; out_cursor]);
                    }
                });

                let out_ptrs: Vec<SendMutPtr> = outputs
                    .iter_mut()
                    .map(|buf| SendMutPtr(buf.as_mut_ptr()))
                    .collect();
                let linear_slice = linear_arena.as_slice();
                let mut failed_misses = HashSet::new();
                if !strips.is_empty() {
                    let failed_strips = pool.parallel_for(strips.len(), &|s_idx| {
                        let s = &strips[s_idx];
                        if s.src_start >= s.src_end || s.vis_h == 0 || s.out_len == 0 {
                            return;
                        }
                        let ptr = out_ptrs[s.miss_idx];
                        // SAFETY: `s.out_off + s.out_len <= outputs[s.miss_idx].len()` and
                        // every strip targets a disjoint byte range.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(ptr.0.add(s.out_off), s.out_len)
                        };
                        if recompress {
                            astc::decode_to_bc7_single_threaded_into(
                                &linear_slice[s.src_start..s.src_end],
                                dst,
                                block,
                                s.w_lvl,
                                s.vis_h,
                            );
                        } else {
                            let _ = astc::decode_to_rgba8_single_threaded_into(
                                &linear_slice[s.src_start..s.src_end],
                                dst,
                                block,
                                s.w_lvl,
                                s.vis_h,
                            );
                        }
                    });
                    failed_misses.extend(failed_strips.iter().map(|&s_idx| strips[s_idx].miss_idx));
                }

                let miss_cnt = (misses.len() as u64).max(1);
                let per_tile_ns =
                    u64::try_from(t_batch.elapsed().as_nanos()).unwrap_or(0) / miss_cnt;
                for (m_idx, (miss, decoded)) in misses.into_iter().zip(outputs).enumerate() {
                    if failed_misses.contains(&m_idx) {
                        continue;
                    }
                    let job = &jobs[miss.slot_idx];
                    let host_data = if let Some(key) = miss.key {
                        let arc = Arc::new(decoded);
                        host_data_cache::insert_miss(key, Arc::clone(&arc), per_tile_ns);
                        SparseTileData::Shared(arc)
                    } else {
                        SparseTileData::Owned(decoded)
                    };
                    slots[miss.slot_idx] = Some((job.layer, job.level, job.rect, host_data));
                }
            } else {
                let raw_arena = miss_raw_arena.as_slice();
                SPARSE_LINEAR_BUF.with(|cell| {
                    let mut linear_buf = cell.borrow_mut();
                    for miss in misses {
                        let job = &jobs[miss.slot_idx];
                        let raw = &raw_arena[miss.raw_off..miss.raw_off + miss.raw_len];
                        let t_dec = std::time::Instant::now();
                        deswizzle_miss_into(job, raw, &mut linear_buf);
                        let Ok(decoded) = try_decode_astc_parallel(
                            &linear_buf,
                            block_w,
                            block_h,
                            job.rect.width as usize,
                            job.rect.height as usize,
                            1,
                            1,
                            1,
                            recompress,
                        ) else {
                            continue;
                        };
                        let elapsed_ns = u64::try_from(t_dec.elapsed().as_nanos()).unwrap_or(0);
                        let host_data = if let Some(key) = miss.key {
                            let arc = Arc::new(decoded);
                            host_data_cache::insert_miss(key, Arc::clone(&arc), elapsed_ns);
                            SparseTileData::Shared(arc)
                        } else {
                            SparseTileData::Owned(decoded)
                        };
                        slots[miss.slot_idx] = Some((job.layer, job.level, job.rect, host_data));
                    }
                });
            }
            // Cap retained arena capacity to 4 MiB so an occasional burst never
            // pins excessive steady-state host RAM.
            miss_raw_arena.clear();
            if miss_raw_arena.capacity() <= 4 * 1024 * 1024 {
                self.scratch_miss_raw = miss_raw_arena;
            }
            for (dup_slot_idx, first_slot) in dup_slots {
                if let Some((_, _, _, ref bytes)) = slots[first_slot] {
                    let job = &jobs[dup_slot_idx];
                    slots[dup_slot_idx] =
                        Some((job.layer, job.level, job.rect, bytes.clone_cheap()));
                }
            }
            take_uploads(slots)
        } else {
            let use_parallel = if needs_conv {
                jobs.len() >= 2
            } else {
                jobs.len() >= 8
            };
            let run_one = |job: &TileJob| -> TileUpload {
                SPARSE_RAW_BUF.with(|cell| {
                    let mut raw_buf = cell.borrow_mut();
                    if raw_buf.len() < job.src_len {
                        raw_buf.resize(job.src_len, 0);
                    }
                    mm.read_bytes_into(job.src_va, &mut raw_buf[..job.src_len], false);
                    let raw = &raw_buf[..job.src_len];
                    let all_zero = is_all_zero(raw);
                    let host_data = if needs_conv {
                        let linear = if all_zero {
                            let out_len = (job.vis_w_blks as usize)
                                .saturating_mul(job.vis_h_blks as usize)
                                .saturating_mul(bpp as usize);
                            vec![0u8; out_len]
                        } else if job.vis_w_blks == job.aligned_w_blks {
                            deswizzle_64k_aligned_tile(
                                job.vis_w_blks,
                                job.vis_h_blks,
                                bpp,
                                job.mip_gob_y,
                                raw,
                                info.ampere_gob,
                            )
                            .unwrap_or_else(|| {
                                deswizzle_block_linear_tile(
                                    job.vis_w_blks,
                                    job.vis_h_blks,
                                    job.aligned_w_blks,
                                    bpp,
                                    job.mip_gob_y,
                                    raw,
                                    info.ampere_gob,
                                )
                            })
                        } else {
                            deswizzle_block_linear_tile(
                                job.vis_w_blks,
                                job.vis_h_blks,
                                job.aligned_w_blks,
                                bpp,
                                job.mip_gob_y,
                                raw,
                                info.ampere_gob,
                            )
                        };
                        convert_host_tile_if_needed(
                            linear,
                            info,
                            job.rect.width,
                            job.rect.height,
                            caps,
                            enable_texture_recompression,
                        )
                    } else if all_zero {
                        if diag {
                            SPARSE_ZERO_TILES.fetch_add(1, Ordering::Relaxed);
                        }
                        let out_len = (job.vis_w_blks as usize)
                            .saturating_mul(job.vis_h_blks as usize)
                            .saturating_mul(bpp as usize);
                        vec![0u8; out_len]
                    } else if job.vis_w_blks == job.aligned_w_blks {
                        deswizzle_64k_aligned_tile(
                            job.vis_w_blks,
                            job.vis_h_blks,
                            bpp,
                            job.mip_gob_y,
                            raw,
                            info.ampere_gob,
                        )
                        .unwrap_or_else(|| {
                            deswizzle_block_linear_tile(
                                job.vis_w_blks,
                                job.vis_h_blks,
                                job.aligned_w_blks,
                                bpp,
                                job.mip_gob_y,
                                raw,
                                info.ampere_gob,
                            )
                        })
                    } else {
                        deswizzle_block_linear_tile(
                            job.vis_w_blks,
                            job.vis_h_blks,
                            job.aligned_w_blks,
                            bpp,
                            job.mip_gob_y,
                            raw,
                            info.ampere_gob,
                        )
                    };
                    (
                        job.layer,
                        job.level,
                        job.rect,
                        SparseTileData::Owned(host_data),
                    )
                })
            };

            if use_parallel {
                let mut slots: Vec<Option<TileUpload>> = (0..jobs.len()).map(|_| None).collect();
                #[derive(Clone, Copy)]
                struct SendSlotPtr(*mut Option<TileUpload>);
                // SAFETY: `parallel_for` visits every index in `0..jobs.len()` at
                // most once, so each worker writes to a strictly disjoint slot.
                unsafe impl Send for SendSlotPtr {}
                unsafe impl Sync for SendSlotPtr {}

                let out_ptr = SendSlotPtr(slots.as_mut_ptr());
                // The slots of those that fail stay empty.
                let _ = sparse_tile_pool().parallel_for(jobs.len(), &|idx| {
                    let upload = run_one(&jobs[idx]);
                    let ptr = out_ptr;
                    // SAFETY: `idx < jobs.len()` and `idx` is uniquely claimed.
                    unsafe {
                        *ptr.0.add(idx) = Some(upload);
                    }
                });
                take_uploads(slots)
            } else {
                jobs.iter().map(run_one).collect()
            }
        };

        if let Some(t0) = t_decode {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let cnt = jobs.len() as u64;
            SPARSE_JOBS_CNT.fetch_add(cnt, Ordering::Relaxed);
            if needs_conv {
                SPARSE_CONV_JOBS.fetch_add(cnt, Ordering::Relaxed);
                SPARSE_CONV_DECODE_NS.fetch_add(ns, Ordering::Relaxed);
            } else {
                SPARSE_NATIVE_JOBS.fetch_add(cnt, Ordering::Relaxed);
                SPARSE_NAT_DECODE_NS.fetch_add(ns, Ordering::Relaxed);
            }
            SPARSE_DECODE_NS.fetch_add(ns, Ordering::Relaxed);
        }

        static SPARSE_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SPARSE_DIAG.get_or_init(|| std::env::var_os("RYUJINX_SPARSE_DIAG").is_some())
            && !uploads.is_empty()
        {
            let mut zero_tiles = 0usize;
            let mut nonzero_tiles = 0usize;
            let mut zero_blocks_in_nz = 0usize;
            let mut sample_hex = String::new();
            let mut sample_loc = (0, 0, 0, 0);
            for (ly, lv, rect, data) in &uploads {
                let bytes = data.as_slice();
                if bytes.iter().all(|&b| b == 0) {
                    zero_tiles += 1;
                } else {
                    nonzero_tiles += 1;
                    for blk in bytes.chunks_exact(16) {
                        if blk.iter().all(|&b| b == 0) {
                            zero_blocks_in_nz += 1;
                        }
                    }
                    if sample_hex.is_empty() {
                        use std::fmt::Write;
                        sample_loc = (*ly, *lv, rect.x, rect.y);
                        for b in bytes.iter().take(16) {
                            let _ = write!(sample_hex, "{b:02x}");
                        }
                    }
                }
            }
            eprintln!(
                "[sparse-diag] va={:#x} fmt={:?} {}x{}x{} dirty={} uploads={} zero_tiles={} nz_tiles={} zero16_in_nz={} sample=({:?}:{})",
                self.base_va,
                self.info.format_info.format,
                self.info.width,
                self.info.height,
                self.layers,
                from_remap_cnt,
                uploads.len(),
                zero_tiles,
                nonzero_tiles,
                zero_blocks_in_nz,
                sample_loc,
                sample_hex
            );
        }

        self.retry_failed_tiles(&failed_tiles);
        SparseChanges { unmapped, uploads }
    }

    /// Everything that has a part in `pages`, each once.
    fn tile_jobs(&self, pages: &[u64]) -> Vec<TileJob> {
        let bw = i32::from(self.info.format_info.block_width).max(1);
        let bh = i32::from(self.info.format_info.block_height).max(1);
        let mut emitted_full_mips: HashSet<(i32, i32)> = HashSet::new();
        let mut emitted_rob_rows: HashSet<(i32, i32, i32)> = HashSet::new();
        let mut jobs: Vec<TileJob> = Vec::with_capacity(pages.len());

        for &page_idx in pages {
            let byte_off = page_idx << SPARSE_PAGE_SHIFT;
            let layer = (byte_off / self.layer_size) as i32;
            if layer < 0 || layer >= self.layers {
                continue;
            }
            let layer_rel = byte_off % self.layer_size;
            let page_end = layer_rel + SPARSE_PAGE_SIZE;

            for mip in &self.mips {
                let mip_end = mip.mip_offset + mip.level_size;
                if page_end <= mip.mip_offset || layer_rel >= mip_end {
                    continue;
                }
                match mip.kind {
                    MipTileKind::Tiled64K {
                        tile_w_blocks,
                        tile_h_blocks,
                    } => {
                        if layer_rel < mip.mip_offset {
                            continue;
                        }
                        let rel = layer_rel - mip.mip_offset;
                        let tile_y = (rel / mip.rob_size) as i32;
                        let tile_x = ((rel % mip.rob_size) / SPARSE_PAGE_SIZE) as i32;
                        let blk_x = tile_x * tile_w_blocks;
                        let blk_y = tile_y * tile_h_blocks;
                        if blk_x >= mip.w_blocks || blk_y >= mip.h_blocks {
                            continue;
                        }
                        let vis_w_blks = tile_w_blocks.min(mip.w_blocks - blk_x);
                        let vis_h_blks = tile_h_blocks.min(mip.h_blocks - blk_y);
                        let px_x = blk_x * bw;
                        let px_y = blk_y * bh;
                        let px_w = (vis_w_blks * bw).min(mip.mip_w - px_x);
                        let px_h = (vis_h_blks * bh).min(mip.mip_h - px_y);
                        if px_w <= 0 || px_h <= 0 {
                            continue;
                        }
                        jobs.push(TileJob {
                            layer,
                            level: mip.level,
                            rect: Rectangle::new(px_x, px_y, px_w, px_h),
                            src_va: self.base_va + byte_off,
                            src_len: SPARSE_PAGE_SIZE as usize,
                            vis_w_blks,
                            vis_h_blks,
                            aligned_w_blks: tile_w_blocks,
                            mip_gob_y: mip.mip_gob_y,
                        });
                    }
                    MipTileKind::FullMip => {
                        if !emitted_full_mips.insert((layer, mip.level)) {
                            continue;
                        }
                        let len = mip.level_size as usize;
                        if len == 0 {
                            continue;
                        }
                        let mip_va = self
                            .base_va
                            .saturating_add((layer as u64) * self.layer_size)
                            .saturating_add(mip.mip_offset);
                        jobs.push(TileJob {
                            layer,
                            level: mip.level,
                            rect: Rectangle::new(0, 0, mip.mip_w, mip.mip_h),
                            src_va: mip_va,
                            src_len: len,
                            vis_w_blks: mip.w_blocks,
                            vis_h_blks: mip.h_blocks,
                            aligned_w_blks: mip.aligned_w_blocks,
                            mip_gob_y: mip.mip_gob_y,
                        });
                    }
                    MipTileKind::RobRows { tile_h_blocks } => {
                        let ov_start = layer_rel.max(mip.mip_offset) - mip.mip_offset;
                        let ov_end = page_end.min(mip_end) - mip.mip_offset;
                        let row0 = (ov_start / mip.rob_size) as i32;
                        let row1 = ((ov_end - 1) / mip.rob_size) as i32;
                        for tile_y in row0..=row1 {
                            if !emitted_rob_rows.insert((layer, mip.level, tile_y)) {
                                continue;
                            }
                            let blk_y = tile_y * tile_h_blocks;
                            if blk_y >= mip.h_blocks {
                                continue;
                            }
                            let vis_h_blks = tile_h_blocks.min(mip.h_blocks - blk_y);
                            let px_y = blk_y * bh;
                            let px_h = (vis_h_blks * bh).min(mip.mip_h - px_y);
                            if px_h <= 0 {
                                continue;
                            }
                            let len = mip.rob_size as usize;
                            let row_va = self
                                .base_va
                                .saturating_add((layer as u64) * self.layer_size)
                                .saturating_add(mip.mip_offset)
                                .saturating_add((tile_y as u64) * mip.rob_size);
                            jobs.push(TileJob {
                                layer,
                                level: mip.level,
                                rect: Rectangle::new(0, px_y, mip.mip_w, px_h),
                                src_va: row_va,
                                src_len: len,
                                vis_w_blks: mip.w_blocks,
                                vis_h_blks,
                                aligned_w_blks: mip.aligned_w_blocks,
                                mip_gob_y: mip.mip_gob_y,
                            });
                        }
                    }
                }
            }
        }
        jobs
    }

    /// Whether the guest has something mapped in a page.
    fn is_page_mapped(&self, page_idx: u64) -> bool {
        if self.mapped_pages.contains_key(&page_idx) {
            return true;
        }
        // A page that two L0 slots have a part of is gone from `mapped_pages` as soon as
        // one of them has nothing mapped there.
        let start = self.base_va + (page_idx << SPARSE_PAGE_SHIFT);
        let slots = [start, start + SPARSE_PAGE_SIZE - 1].map(|va| (va >> L0_SHIFT) as usize);
        slots[0] != slots[1]
            && slots.iter().any(|slot| {
                let pages = self.l0_mapped_pages.get(slot - self.l0_start);
                pages.is_some_and(|pages| pages.contains(&page_idx))
            })
    }

    /// The regions that had something mapped only in `unmapped_pages`.
    fn unmapped_regions(&self, mut unmapped_pages: Vec<u64>) -> Vec<SparseTileRegion> {
        unmapped_pages.retain(|&page_idx| !self.is_page_mapped(page_idx));
        if unmapped_pages.is_empty() {
            return Vec::new();
        }
        self.tile_jobs(&unmapped_pages)
            .into_iter()
            .filter(|job| {
                let start = job.src_va - self.base_va;
                let last = start + (job.src_len as u64).max(1) - 1;
                let mut pages = start >> SPARSE_PAGE_SHIFT..=last >> SPARSE_PAGE_SHIFT;
                !pages.any(|page_idx| self.is_page_mapped(page_idx))
            })
            .map(|job| (job.layer, job.level, job.rect))
            .collect()
    }

    /// Have the next sync upload `failed` again, which the host had no memory for.
    ///
    /// Gives up after a few attempts, until the guest maps or unmaps something.
    pub(crate) fn retry_failed_uploads(&mut self, failed: &[SparseTileRegion]) {
        if failed.is_empty() || self.upload_retries >= MAX_TILE_RETRIES {
            return;
        }
        self.upload_retries += 1;
        let failed: HashSet<SparseTileRegion> = failed.iter().copied().collect();
        let pages: Vec<u64> = self.mapped_pages.keys().copied().collect();
        for job in self.tile_jobs(&pages) {
            if failed.contains(&(job.layer, job.level, job.rect)) {
                self.mark_dma_va_dirty(job.src_va, job.src_len as u64);
            }
        }
    }

    /// Have the next sync read the tiles in these ranges of GPU addresses again.
    ///
    /// Gives up after a few attempts, until something else makes them dirty.
    fn retry_failed_tiles(&mut self, failed_tiles: &[(u64, u64)]) {
        if failed_tiles.is_empty() {
            self.failed_syncs = 0;
            return;
        }
        self.failed_syncs += 1;
        let is_retried = self.failed_syncs <= MAX_TILE_RETRIES;
        tracing::error!(
            "decoding {} tiles of the sparse texture at {:#x} panicked{}",
            failed_tiles.len(),
            self.base_va,
            if is_retried { ", retrying" } else { "" }
        );
        if is_retried {
            for &(va, size) in failed_tiles {
                self.mark_dma_va_dirty(va, size);
            }
        } else {
            self.failed_syncs = 0;
        }
    }

    fn create_tile_handle(&self, pa: u64) -> RegionHandle {
        let handle = self.physical_memory.begin_tracking(
            pa,
            SPARSE_PAGE_SIZE,
            ResourceKind::Texture,
            RegionFlags::NONE,
        );
        let flag = Arc::clone(&self.cpu_dirty);
        handle.register_dirty_event(Box::new(move || {
            flag.store(true, Ordering::Release);
            bump_global_sparse_dirty_gen();
        }));
        // Arm write protection BEFORE reading tile bytes so any concurrent CPU
        // streaming write queues a clean re-sync on the next draw.
        handle.reprotect(false);
        handle
    }
}

const fn astc_gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

const fn astc_lcm(a: usize, b: usize) -> usize {
    (a / astc_gcd(a, b)) * b
}

/// Parallel ASTC decoder (to BC7 or RGBA8) running across normal-priority
/// `SparseTilePool` workers (avoiding the lowered thread priority and higher
/// threshold of `ryujinx_graphics_texture::worker_pool` while `GPU.MainThread`
/// blocks on the upload).
///
/// Safe to call from inside `parallel_for_sparse_pool(...)` — detects
/// re-entrancy via `IN_SPARSE_TILE_POOL` and runs the strip loop directly on
/// the current worker thread with zero nested pool submission or deadlock.
///
/// Parts for which the decoder panics on a worker are left zeroed.
#[allow(clippy::too_many_arguments)]
pub fn decode_astc_parallel(
    linear: &[u8],
    block_width: usize,
    block_height: usize,
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
    recompress: bool,
) -> Vec<u8> {
    try_decode_astc_parallel(
        linear,
        block_width,
        block_height,
        width,
        height,
        depth,
        levels,
        layers,
        recompress,
    )
    .unwrap_or_else(|partial| {
        tracing::error!("decoding a {width}x{height} ASTC texture panicked");
        partial
    })
}

/// [`decode_astc_parallel`] that returns incomplete data as an error.
#[allow(clippy::too_many_arguments)]
fn try_decode_astc_parallel(
    linear: &[u8],
    block_width: usize,
    block_height: usize,
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
    recompress: bool,
) -> Result<Vec<u8>, Vec<u8>> {
    let block = astc::BlockSize {
        width: block_width.max(1),
        height: block_height.max(1),
    };
    if width == 0 || height == 0 || depth == 0 || levels == 0 || layers == 0 {
        return Ok(Vec::new());
    }

    struct AstcStrip {
        src_start: usize,
        src_end: usize,
        out_off: usize,
        out_len: usize,
        w_lvl: usize,
        vis_h: usize,
        blocks: usize,
    }

    let band_px_h = if recompress {
        astc_lcm(block.height, 4)
    } else {
        block.height
    };
    let rows_per_band = if recompress {
        band_px_h / block.height
    } else {
        1
    };

    let mut strips: Vec<AstcStrip> = Vec::with_capacity(levels * layers * 8);
    let mut src_cursor = 0usize;
    let mut out_cursor = 0usize;
    let mut total_blocks = 0usize;

    for lvl in 0..levels {
        let w_lvl = (width >> lvl).max(1);
        let h_lvl = (height >> lvl).max(1);
        let d_lvl = (depth >> lvl).max(1);
        let bx = w_lvl.div_ceil(block.width);
        let by = h_lvl.div_ceil(block.height);
        let astc_row_bytes = bx * 16;
        let bc7_row_bytes = w_lvl.div_ceil(4) * 16;
        let rgba_row_bytes = w_lvl * 4;

        for _ in 0..layers {
            for _ in 0..d_lvl {
                let slice_base = src_cursor;
                let mut start_by = 0usize;
                while start_by < by {
                    let end_by = (start_by + rows_per_band).min(by);
                    let band_y0 = start_by * block.height;
                    let vis_h = h_lvl.saturating_sub(band_y0).min(band_px_h);
                    let out_len = if recompress {
                        vis_h.div_ceil(4) * bc7_row_bytes
                    } else {
                        vis_h * rgba_row_bytes
                    };
                    let src_start = slice_base + start_by * astc_row_bytes;
                    let src_end = (slice_base + end_by * astc_row_bytes).min(linear.len());
                    strips.push(AstcStrip {
                        src_start,
                        src_end,
                        out_off: out_cursor,
                        out_len,
                        w_lvl,
                        vis_h,
                        blocks: bx * (end_by - start_by),
                    });
                    out_cursor += out_len;
                    start_by = end_by;
                }
                src_cursor += by * astc_row_bytes;
                total_blocks += bx * by;
            }
        }
    }

    if IN_SPARSE_TILE_POOL.with(std::cell::Cell::get) {
        let mut output = vec![0u8; out_cursor];
        for s in &strips {
            if s.src_start >= s.src_end || s.vis_h == 0 || s.out_len == 0 {
                continue;
            }
            let dst = &mut output[s.out_off..s.out_off + s.out_len];
            if recompress {
                astc::decode_to_bc7_single_threaded_into(
                    &linear[s.src_start..s.src_end],
                    dst,
                    block,
                    s.w_lvl,
                    s.vis_h,
                );
            } else {
                let _ = astc::decode_to_rgba8_single_threaded_into(
                    &linear[s.src_start..s.src_end],
                    dst,
                    block,
                    s.w_lvl,
                    s.vis_h,
                );
            }
        }
        return Ok(output);
    }

    if total_blocks < 64 || strips.len() <= 1 {
        return Ok(if recompress {
            astc::decode_to_bc7(linear, block, width, height, depth, levels, layers)
        } else {
            astc::decode_to_rgba8(linear, block, width, height, depth, levels, layers).data
        });
    }

    // Large full-texture decodes (>= 8192 ASTC blocks, e.g. 512x512+ or
    // multi-layer arrays) use `large_astc_pool` (up to 4 threads on 6C+) to
    // cut multi-100ms GPU.MainThread stalls in half without affecting tiny
    // steady-state sparse tile updates (<= 4096 blocks).
    const LARGE_ASTC_BLOCK_THRESHOLD: usize = 8_192;
    let pool = if total_blocks >= LARGE_ASTC_BLOCK_THRESHOLD {
        large_astc_pool()
    } else {
        sparse_tile_pool()
    };
    if pool.worker_count() == 0 {
        return Ok(if recompress {
            astc::decode_to_bc7(linear, block, width, height, depth, levels, layers)
        } else {
            astc::decode_to_rgba8(linear, block, width, height, depth, levels, layers).data
        });
    }

    // Group strips into block-weighted chunks so Mip 0 and small mip tails
    // balance work evenly across workers instead of skewing by strip count.
    let total_threads = pool.worker_count() + 1;
    let target_blocks = (total_blocks / (total_threads * 8)).clamp(256, 4096);
    let mut chunks: Vec<(usize, usize)> = Vec::with_capacity(total_threads * 10);
    let mut chunk_start = 0usize;
    let mut chunk_blocks = 0usize;
    for (idx, s) in strips.iter().enumerate() {
        chunk_blocks += s.blocks;
        if chunk_blocks >= target_blocks {
            chunks.push((chunk_start, idx + 1));
            chunk_start = idx + 1;
            chunk_blocks = 0;
        }
    }
    if chunk_start < strips.len() {
        chunks.push((chunk_start, strips.len()));
    }

    let mut output = vec![0u8; out_cursor];
    #[derive(Clone, Copy)]
    struct SendMutPtr(*mut u8);
    // SAFETY: Every `AstcStrip` targets a strictly disjoint `[out_off..out_off + out_len)`
    // sub-slice of `output`.
    unsafe impl Send for SendMutPtr {}
    unsafe impl Sync for SendMutPtr {}

    let out_ptr = SendMutPtr(output.as_mut_ptr());
    let failed = pool.parallel_for(chunks.len(), &|chunk_idx| {
        let (start, end) = chunks[chunk_idx];
        let ptr = out_ptr;
        for s in &strips[start..end] {
            if s.src_start >= s.src_end || s.vis_h == 0 || s.out_len == 0 {
                continue;
            }
            // SAFETY: `s.out_off + s.out_len <= out_cursor` and strip ranges are disjoint.
            let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(s.out_off), s.out_len) };
            if recompress {
                astc::decode_to_bc7_single_threaded_into(
                    &linear[s.src_start..s.src_end],
                    dst,
                    block,
                    s.w_lvl,
                    s.vis_h,
                );
            } else {
                let _ = astc::decode_to_rgba8_single_threaded_into(
                    &linear[s.src_start..s.src_end],
                    dst,
                    block,
                    s.w_lvl,
                    s.vis_h,
                );
            }
        }
    });
    if failed.is_empty() {
        Ok(output)
    } else {
        Err(output)
    }
}

/// Decode a single deswizzled ASTC sparse tile to BC7 or RGBA8 directly into
/// one pre-sized output buffer in a single call (zero per-strip `Vec`
/// allocations and zero nested `worker_pool` dispatch). Output is bit-for-bit
/// identical to `astc::decode_to_bc7` / `astc::decode_to_rgba8`.
fn decode_astc_tile_banded(
    linear: &[u8],
    info: &TextureInfo,
    width: usize,
    height: usize,
    recompress: bool,
) -> Vec<u8> {
    let block = astc::BlockSize {
        width: usize::from(info.format_info.block_width).max(1),
        height: usize::from(info.format_info.block_height).max(1),
    };

    if recompress {
        let out_size = bc7::query_encoded_size(width, height, 1, 1, 1);
        if out_size == 0 {
            return Vec::new();
        }
        let mut out = vec![0u8; out_size];
        astc::decode_to_bc7_single_threaded_into(linear, &mut out, block, width, height);
        out
    } else {
        let out_size = width.saturating_mul(height).saturating_mul(4);
        if out_size == 0 {
            return Vec::new();
        }
        let mut out = vec![0u8; out_size];
        let _ = astc::decode_to_rgba8_single_threaded_into(linear, &mut out, block, width, height);
        out
    }
}

/// Precompute per-mip tiling geometry matching [`size_calculator::get_block_linear_texture_size`].
fn build_mip_layouts(info: &TextureInfo, size_info: &SizeInfo) -> Vec<MipTileLayout> {
    let bw = i32::from(info.format_info.block_width).max(1);
    let bh = i32::from(info.format_info.block_height).max(1);
    let bpp = i32::from(info.format_info.bytes_per_pixel).max(1);
    let gob_blocks_in_y = info.gob_blocks_in_y.max(1);
    let gob_blocks_in_z = info.gob_blocks_in_z.max(1);
    let gob_blocks_in_tile_x = info.gob_blocks_in_tile_x.max(1);
    let gob_width = (GOB_STRIDE / bpp) * gob_blocks_in_tile_x;
    let gob_height = gob_blocks_in_y * GOB_HEIGHT;
    let blks_per_gob_x = (GOB_STRIDE / bpp).max(1);

    let mut mip_gob_y = gob_blocks_in_y;
    let levels = info.levels.min(size_info.levels()).max(0);
    let mut mips = Vec::with_capacity(levels as usize);

    for level in 0..levels {
        let mip_w = (info.width >> level).max(1);
        let mip_h = (info.height >> level).max(1);
        let w_blocks = div_round_up_i32(mip_w, bw);
        let h_blocks = div_round_up_i32(mip_h, bh);

        while h_blocks <= (mip_gob_y >> 1) * GOB_HEIGHT && mip_gob_y != 1 {
            mip_gob_y >>= 1;
        }

        let raw_w_gobs = div_round_up_i32(w_blocks * bpp, GOB_STRIDE);
        let alignment = if 1 < gob_blocks_in_z || w_blocks <= gob_width || h_blocks <= gob_height {
            1
        } else {
            gob_blocks_in_tile_x
        };
        let width_in_gobs = align_up_i32(raw_w_gobs, alignment);
        let col_bytes = (mip_gob_y as u64) * (GOB_SIZE as u64);
        let rob_size = (width_in_gobs as u64) * col_bytes;
        let mip_offset = u64::try_from(size_info.get_mip_offset(level)).unwrap_or(0);
        let level_size = u64::try_from(size_info.level_sizes[level as usize]).unwrap_or(0);

        let kind = if rob_size >= SPARSE_PAGE_SIZE
            && (rob_size % SPARSE_PAGE_SIZE) == 0
            && col_bytes > 0
            && (SPARSE_PAGE_SIZE % col_bytes) == 0
        {
            let tile_w_gobs = (SPARSE_PAGE_SIZE / col_bytes) as i32;
            MipTileKind::Tiled64K {
                tile_w_blocks: tile_w_gobs * blks_per_gob_x,
                tile_h_blocks: mip_gob_y * GOB_HEIGHT,
            }
        } else if rob_size > SPARSE_PAGE_SIZE {
            MipTileKind::RobRows {
                tile_h_blocks: mip_gob_y * GOB_HEIGHT,
            }
        } else {
            MipTileKind::FullMip
        };

        mips.push(MipTileLayout {
            level,
            mip_w,
            mip_h,
            w_blocks,
            h_blocks,
            mip_gob_y,
            aligned_w_blocks: width_in_gobs * blks_per_gob_x,
            mip_offset,
            level_size,
            rob_size,
            kind,
        });
    }

    mips
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_context::tests::{MockRenderer, make_test_gpu_context};
    use crate::image::texture::Texture;
    use crate::image::{FormatInfo, TextureScaleMode};
    use crate::memory::PteKind;
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target};

    #[test]
    fn mkw_sparse_mip_layouts_match_64k_tiles_and_mip_tail() {
        let info = TextureInfo {
            gpu_address: 0x82_0f9b_0000,
            width: 8192,
            height: 8192,
            depth_or_layers: 68,
            levels: 12,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 8,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 16,
            ampere_gob: true,
            target: Target::Texture2DArray,
            format_info: FormatInfo::new(Format::Bc6HUfloat, 4, 4, 16, 4),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::One,
        };
        let si = info.calculate_size_info(0);
        assert_eq!(si.total_size_u64, 0x1_6AD8_0000);
        let mips = build_mip_layouts(&info, &si);
        assert_eq!(mips.len(), 12);
        // Mips 0..=5 (8192 down to 256) are exact 64 KiB 64x64-block (256x256 px) tiles.
        for lvl in 0..=5 {
            assert!(
                matches!(
                    mips[lvl].kind,
                    MipTileKind::Tiled64K {
                        tile_w_blocks: 64,
                        tile_h_blocks: 64
                    }
                ),
                "level {lvl} expected Tiled64K 64x64, got {:?}",
                mips[lvl].kind
            );
        }
        // Mips 6..=11 (128 down to 4) are FullMip inside the trailing 64 KiB mip-tail page.
        for lvl in 6..12 {
            assert!(
                matches!(mips[lvl].kind, MipTileKind::FullMip),
                "level {lvl} expected FullMip, got {:?}",
                mips[lvl].kind
            );
        }
    }

    /// Serializes the tests touching the process-wide sparse page registry.
    static REGISTRY_LOCK: Mutex<()> = Mutex::new(());

    fn rgba8() -> FormatInfo {
        FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4)
    }

    /// A 64x64 texture at physical address `pa` with an initialized group. Its
    /// memory does not have to be backed, as nothing here reads or writes it.
    fn make_dense(pa: u64, format_info: FormatInfo) -> Arc<Texture<MockRenderer>> {
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let info = TextureInfo {
            gpu_address: pa,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target: Target::Texture2D,
            format_info,
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let size = 64 * 64 * 4;
        let tex = Texture::new(
            ctx,
            Arc::new(make_test_physical_memory(0x1000)),
            info,
            SizeInfo::new_linear(size),
            MultiRange::single(pa, size as u64),
            TextureScaleMode::Undesired,
        );
        tex.initialize_group(false, false);
        tex.reprotect_without_upload();
        tex
    }

    #[test]
    fn dense_store_outside_sparse_pages_keeps_the_global_dirty_gen() {
        let _guard = REGISTRY_LOCK.lock();
        // Pages 0x9_0000 and 0x9_0002 back sparse tiles. The first dense texture
        // is between them, in the same super-page, and the second on the latter.
        let sparse_pages = [0x9_0000, 0x9_0002];
        let outside = make_dense(0x9_0001 << SPARSE_PAGE_SHIFT, rgba8());
        let inside = make_dense(0x9_0002 << SPARSE_PAGE_SHIFT, rgba8());
        register_sparse_pa_pages(&sparse_pages);
        assert!(has_active_sparse_pages());

        assert!(!outside.overlaps_sparse_fast());
        assert!(inside.overlaps_sparse_fast());

        let dirty_gen = global_sparse_dirty_gen();
        assert!(!outside.is_store_signal_noop(), "not marked modified yet");
        outside.signal_modified_bindless();
        assert!(outside.is_store_signal_noop());
        outside.signal_modified_bindless();
        outside.signal_modified();
        outside.signal_modifying(true);
        outside.signal_modifying(false);
        assert_eq!(global_sparse_dirty_gen(), dirty_gen);

        inside.signal_modified_bindless();
        let after_store = global_sparse_dirty_gen();
        assert!(after_store > dirty_gen);
        assert!(
            !inside.is_store_signal_noop(),
            "every store has to reach the tiles"
        );
        inside.signal_modified_bindless();
        assert!(global_sparse_dirty_gen() > after_store);

        // Without the tiles, there is nothing left to notify.
        unregister_sparse_pa_pages(&sparse_pages);
        assert!(!inside.overlaps_sparse_fast());
        assert!(inside.is_store_signal_noop());
        drop(drain_pending_gpu_mod_pas());
    }

    #[test]
    fn exposed_compressed_texture_never_notifies_the_tiles_it_backs() {
        let _guard = REGISTRY_LOCK.lock();
        let sparse_pages = [0xA_0000];
        let tex = make_dense(
            0xA_0000 << SPARSE_PAGE_SHIFT,
            FormatInfo::new(Format::Bc7Unorm, 4, 4, 16, 4),
        );
        register_sparse_pa_pages(&sparse_pages);
        assert!(tex.overlaps_sparse_fast());

        let dirty_gen = global_sparse_dirty_gen();
        tex.signal_modified_bindless();
        tex.signal_modified_bindless();
        assert_eq!(global_sparse_dirty_gen(), dirty_gen);
        // A copy, unlike a shader store, can write it.
        tex.signal_modified();
        assert!(global_sparse_dirty_gen() > dirty_gen);

        unregister_sparse_pa_pages(&sparse_pages);
        drop(drain_pending_gpu_mod_pas());
    }

    #[test]
    fn super_page_bits_follow_the_registered_pages() {
        let _guard = REGISTRY_LOCK.lock();
        let page = 0xB_0003;
        let aliased_page = page + (SUPER_PAGE_SLOTS << SUPER_PAGE_SHIFT);
        let range = |page: u64| MultiRange::single(page << SPARSE_PAGE_SHIFT, 0x100);

        let before = sparse_pa_reg_gen();
        assert!(!super_page_occupied(page));
        register_sparse_pa_pages(&[page, page + 1]);
        let registered = sparse_pa_reg_gen();
        assert!(registered > before);
        assert!(super_page_occupied(page));
        assert!(range_overlaps_sparse_pages(&range(page)));
        assert!(!range_overlaps_sparse_pages(&range(page + 2)));
        // 64 GiB further, the bit is shared, but not the page.
        assert!(super_page_occupied(aliased_page));
        assert!(!range_overlaps_sparse_pages(&range(aliased_page)));
        // A range crossing super-pages finds pages in any of them.
        assert!(range_overlaps_sparse_pages(&MultiRange::single(
            (page - 0x40) << SPARSE_PAGE_SHIFT,
            0x80 << SPARSE_PAGE_SHIFT,
        )));
        assert!(!range_overlaps_sparse_pages(&MultiRange::single(
            (page - 0x40) << SPARSE_PAGE_SHIFT,
            0x40 << SPARSE_PAGE_SHIFT,
        )));

        // Another tile on a registered page changes no overlap.
        register_sparse_pa_pages(&[page]);
        unregister_sparse_pa_pages(&[page]);
        assert_eq!(sparse_pa_reg_gen(), registered);

        // The bit stays until the last page of the super-page is gone.
        unregister_sparse_pa_pages(&[page]);
        assert!(super_page_occupied(page));
        assert!(!range_overlaps_sparse_pages(&range(page)));
        assert!(range_overlaps_sparse_pages(&range(page + 1)));
        unregister_sparse_pa_pages(&[page + 1]);
        assert!(!super_page_occupied(page));
        assert!(!range_overlaps_sparse_pages(&range(page + 1)));
        assert_eq!(sparse_pa_reg_gen(), registered + 2);
    }

    #[test]
    fn tile_pool_does_not_wait_for_workers_that_could_not_be_spawned() {
        let pool: &'static SparseTilePool =
            Box::leak(Box::new(SparseTilePool::with_total_threads(4)));
        let run = || {
            let runs: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
            let failed = pool.parallel_for(runs.len(), &|idx| {
                runs[idx].fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(failed, [] as [usize; 0]);
            assert!(runs.iter().all(|runs| runs.load(Ordering::Relaxed) == 1));
        };

        pool.spawn_workers_with(|_| Err(std::io::ErrorKind::OutOfMemory.into()));
        assert_eq!(pool.worker_count(), 0);
        run();

        pool.spawn_workers_with(|idx| {
            if idx != 1 {
                return Err(std::io::ErrorKind::OutOfMemory.into());
            }
            std::thread::Builder::new()
                .spawn(move || pool.worker_loop())
                .map(drop)
        });
        assert_eq!(pool.worker_count(), 1);
        run();
        run();
    }

    #[test]
    fn tile_pool_reports_the_items_that_panicked() {
        for threads in [1, 4] {
            let pool: &'static SparseTilePool =
                Box::leak(Box::new(SparseTilePool::with_total_threads(threads)));
            SparseTilePool::spawn_workers(pool);
            for item_count in [1, 32] {
                let done = AtomicUsize::new(0);
                let mut failed = pool.parallel_for(item_count, &|idx| {
                    assert_ne!(idx % 10, 0, "expected");
                    done.fetch_add(1, Ordering::Relaxed);
                });
                failed.sort_unstable();
                let expected: Vec<usize> = (0..item_count).step_by(10).collect();
                assert_eq!(failed, expected);
                assert_eq!(done.into_inner(), item_count - expected.len());
            }
            // All workers are still there, and the failures are forgotten.
            assert_eq!(pool.parallel_for(32, &|_| {}), [] as [usize; 0]);
        }
    }

    /// A block-linear RGBA8 texture with one level.
    fn rgba8_info(gpu_address: u64, width: i32, height: i32) -> TextureInfo {
        TextureInfo {
            gpu_address,
            width,
            height,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 16,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target: Target::Texture2D,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        }
    }

    /// A sparse texture without anything mapped, and the address space it is in.
    fn sparse_state(info: TextureInfo) -> (SparseVirtualTextureState, MemoryManager) {
        let pm = Arc::new(make_test_physical_memory(0x40_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        let state = SparseVirtualTextureState::new(info, &info.calculate_size_info(0), pm);
        (state, mm)
    }

    /// The regions that a sync of `state` finds to be unmapped, and those to upload.
    fn sync_regions(
        state: &mut SparseVirtualTextureState,
        mm: &MemoryManager,
    ) -> (Vec<SparseTileRegion>, Vec<SparseTileRegion>) {
        let SparseChanges { unmapped, uploads } =
            state.sync(mm, &Capabilities::default(), false, &[], &mut |_, _| {});
        let uploads = uploads.into_iter();
        let uploaded = uploads.map(|(layer, level, rect, _)| (layer, level, rect));
        (unmapped, uploaded.collect())
    }

    #[test]
    fn unmapped_tiles_are_reported_once() {
        let _guard = REGISTRY_LOCK.lock();
        let base_va = 0x10_0000;
        let (mut state, mm) = sparse_state(rgba8_info(base_va, 1024, 1024));
        let page_va = |page: u64| base_va + page * SPARSE_PAGE_SIZE;
        // Tiles are 128x128 pixels, and a row has 8.
        let tile = |page: i32| {
            let rect = Rectangle::new(page % 8 * 128, page / 8 * 128, 128, 128);
            (0, 0, rect)
        };
        mm.map(0x1_0000, page_va(0), 3 * SPARSE_PAGE_SIZE, PteKind::Pitch);
        mm.map(0x8_0000, page_va(9), SPARSE_PAGE_SIZE, PteKind::Pitch);
        let all = [0, 1, 2, 9].map(tile);
        assert_eq!(sync_regions(&mut state, &mm), (vec![], all.to_vec()));
        assert_eq!(sync_regions(&mut state, &mm), (vec![], vec![]));

        mm.unmap(page_va(1), SPARSE_PAGE_SIZE);
        mm.unmap(page_va(9), SPARSE_PAGE_SIZE);
        let (mut unmapped, uploads) = sync_regions(&mut state, &mm);
        unmapped.sort_unstable_by_key(|region| region.2.x + region.2.y);
        assert_eq!((unmapped, uploads), (vec![tile(1), tile(9)], vec![]));
        assert_eq!(sync_regions(&mut state, &mm), (vec![], vec![]));

        // A tile that has other memory now is still there. One can also be unmapped while
        // another one is mapped.
        mm.unmap(page_va(0), SPARSE_PAGE_SIZE);
        mm.map(0x9_0000, page_va(0), SPARSE_PAGE_SIZE, PteKind::Pitch);
        mm.unmap(page_va(2), SPARSE_PAGE_SIZE);
        mm.map(0x8_0000, page_va(9), SPARSE_PAGE_SIZE, PteKind::Pitch);
        assert_eq!(
            sync_regions(&mut state, &mm),
            (vec![tile(2)], vec![tile(0), tile(9)])
        );
    }

    #[test]
    fn regions_stay_until_all_of_their_pages_are_unmapped() {
        let _guard = REGISTRY_LOCK.lock();
        let base_va = 0x10_0000;
        let page_va = |page: u64| base_va + page * SPARSE_PAGE_SIZE;

        // Rows of 96 KiB, of which the second page has a part of both.
        let (mut state, mm) = sparse_state(rgba8_info(base_va, 192, 256));
        assert!(matches!(state.mips[0].kind, MipTileKind::RobRows { .. }));
        let rows = [0, 128].map(|y| (0, 0, Rectangle::new(0, y, 192, 128)));
        mm.map(0x1_0000, base_va, 3 * SPARSE_PAGE_SIZE, PteKind::Pitch);
        assert_eq!(sync_regions(&mut state, &mm), (vec![], rows.to_vec()));
        mm.unmap(page_va(0), SPARSE_PAGE_SIZE);
        assert_eq!(sync_regions(&mut state, &mm), (vec![], vec![]));
        mm.unmap(page_va(1), SPARSE_PAGE_SIZE);
        assert_eq!(sync_regions(&mut state, &mm), (vec![rows[0]], vec![]));
        mm.unmap(page_va(2), SPARSE_PAGE_SIZE);
        assert_eq!(sync_regions(&mut state, &mm), (vec![rows[1]], vec![]));

        // A level that is uploaded as a whole.
        let (mut state, mm) = sparse_state(rgba8_info(base_va, 64, 1024));
        assert!(matches!(state.mips[0].kind, MipTileKind::FullMip));
        let level = (0, 0, Rectangle::new(0, 0, 64, 1024));
        mm.map(0x1_0000, base_va, 4 * SPARSE_PAGE_SIZE, PteKind::Pitch);
        assert_eq!(sync_regions(&mut state, &mm), (vec![], vec![level]));
        mm.unmap(page_va(1), 3 * SPARSE_PAGE_SIZE);
        assert_eq!(sync_regions(&mut state, &mm), (vec![], vec![]));
        mm.unmap(page_va(0), SPARSE_PAGE_SIZE);
        assert_eq!(sync_regions(&mut state, &mm), (vec![level], vec![]));

        // A tile that is in the ranges of two L0 entries.
        let base_va = (4 << L0_SHIFT) - 0x8000;
        let (mut state, mm) = sparse_state(rgba8_info(base_va, 128, 128));
        let tile = (0, 0, Rectangle::new(0, 0, 128, 128));
        for (first, second) in [(0, 0x8000), (0x8000, 0)] {
            mm.map(0x1_0000, base_va, SPARSE_PAGE_SIZE, PteKind::Pitch);
            assert_eq!(sync_regions(&mut state, &mm), (vec![], vec![tile]));
            mm.unmap(base_va + first, 0x8000);
            assert_eq!(sync_regions(&mut state, &mm).0, []);
            mm.unmap(base_va + second, 0x8000);
            assert_eq!(sync_regions(&mut state, &mm), (vec![tile], vec![]));
        }
    }

    #[test]
    fn failed_uploads_are_repeated_a_few_times() {
        // Every retry advances the dirty generation that other tests compare.
        let _guard = REGISTRY_LOCK.lock();
        let base_va = 0x10_0000;
        let (mut state, mm) = sparse_state(rgba8_info(base_va, 1024, 1024));
        let tile = |page: i32| (0, 0, Rectangle::new(page * 128, 0, 128, 128));
        let page_va = |page: u64| base_va + page * SPARSE_PAGE_SIZE;
        mm.map(0x1_0000, base_va, 2 * SPARSE_PAGE_SIZE, PteKind::Pitch);
        assert_eq!(
            sync_regions(&mut state, &mm),
            (vec![], vec![tile(0), tile(1)])
        );

        for page in [3, 4] {
            // Nothing is mapped for the last one anymore.
            let failed = [tile(1), tile(7)];
            for _ in 0..MAX_TILE_RETRIES {
                state.retry_failed_uploads(&failed);
                assert_eq!(sync_regions(&mut state, &mm), (vec![], vec![tile(1)]));
                // It can take a while until the result is known.
                state.retry_failed_uploads(&[]);
                assert_eq!(sync_regions(&mut state, &mm), (vec![], vec![]));
            }
            state.retry_failed_uploads(&failed);
            assert_eq!(sync_regions(&mut state, &mm), (vec![], vec![]));

            // There could be memory again after a change.
            mm.map(0x8_0000, page_va(page), SPARSE_PAGE_SIZE, PteKind::Pitch);
            assert_eq!(sync_regions(&mut state, &mm).1, [tile(page as i32)]);
        }
    }

    #[test]
    fn sparse_textures_pass_unmapped_and_failed_tiles_to_the_host() {
        let _guard = REGISTRY_LOCK.lock();
        let base_va = 0x10_0000;
        let info = rgba8_info(base_va, 1024, 1024);
        let pm = Arc::new(make_test_physical_memory(0x40_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let tex = Texture::<MockRenderer>::new_sparse(ctx, pm, info, info.calculate_size_info(0));
        tex.create_sparse_host_texture();
        let host = tex.host_texture().expect("host texture");
        let tile = |page: i32| (0, 0, Rectangle::new(page * 128, 0, 128, 128));
        let sync = || {
            tex.sync_sparse(&mm, &[], &mut |_, _| {});
            let mut calls = host.sparse_calls();
            let uploaded = std::mem::take(&mut calls.uploaded);
            (std::mem::take(&mut calls.unbound), uploaded)
        };
        mm.map(0x1_0000, base_va, 2 * SPARSE_PAGE_SIZE, PteKind::Pitch);
        assert_eq!(sync(), (vec![], vec![tile(0), tile(1)]));

        host.sparse_calls().failed = vec![tile(1)];
        mm.unmap(base_va, SPARSE_PAGE_SIZE);
        assert_eq!(sync(), (vec![tile(0)], vec![tile(1)]));
        assert_eq!(sync(), (vec![], vec![]));
    }

    #[test]
    fn tiles_that_panicked_are_dirty_again_for_a_few_syncs() {
        // Every retry advances the dirty generation that other tests compare.
        let _guard = REGISTRY_LOCK.lock();
        let base_va = 0x10_0000;
        let info = rgba8_info(base_va, 1024, 1024);
        let pm = Arc::new(make_test_physical_memory(0x1_0000));
        let mut state = SparseVirtualTextureState::new(info, &info.calculate_size_info(0), pm);
        let tile = (base_va + SPARSE_PAGE_SIZE, SPARSE_PAGE_SIZE);
        let take_dirty = |state: &SparseVirtualTextureState| {
            let is_dirty = state.has_dma_dirty.swap(false, Ordering::AcqRel);
            let ranges = std::mem::take(&mut *state.dma_dirty_va.lock());
            assert_eq!(is_dirty, !ranges.is_empty());
            ranges
        };

        for _ in 0..2 {
            for _ in 0..MAX_TILE_RETRIES {
                let dirty_gen = global_sparse_dirty_gen();
                state.retry_failed_tiles(&[tile]);
                assert!(global_sparse_dirty_gen() > dirty_gen);
                assert_eq!(take_dirty(&state), [(tile.0, tile.0 + tile.1)]);
            }
            state.retry_failed_tiles(&[tile]);
            assert_eq!(take_dirty(&state), [] as [(u64, u64); 0]);
        }

        state.retry_failed_tiles(&[tile]);
        state.retry_failed_tiles(&[]);
        assert_eq!(state.failed_syncs, 0);
    }

    #[test]
    fn tile_workers_leave_cores_to_the_guest_on_small_cpus() {
        let tile_caps = [1, 2, 4, 5, 6, 7, 8, 10, 12, 16, 32].map(max_tile_workers);
        assert_eq!(tile_caps, [1, 2, 2, 3, 4, 4, 6, 8, 8, 8, 8]);
        let large_caps = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32].map(max_large_astc_workers);
        assert_eq!(large_caps, [1, 1, 2, 3, 3, 4, 4, 6, 8, 8, 8, 8]);
    }

    #[test]
    fn deswizzle_64k_aligned_tile_matches_reference_deswizzler() {
        let raw: Vec<u8> = (0..SPARSE_PAGE_SIZE as usize)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        let mut reused = Vec::new();
        for ampere_gob in [false, true] {
            for (vis_w_blks, vis_h_blks, bpp, mip_gob_y) in [
                (64, 64, 16, 8),
                (128, 32, 16, 4),
                (256, 16, 16, 2),
                (512, 8, 16, 1),
                (128, 64, 8, 8),
                (256, 64, 4, 8),
            ] {
                let fast = deswizzle_64k_aligned_tile(
                    vis_w_blks, vis_h_blks, bpp, mip_gob_y, &raw, ampere_gob,
                )
                .expect("aligned 64 KiB tile");
                assert!(deswizzle_64k_aligned_tile_into(
                    vis_w_blks,
                    vis_h_blks,
                    bpp,
                    mip_gob_y,
                    &raw,
                    ampere_gob,
                    &mut reused,
                ));
                let reference = deswizzle_block_linear_tile(
                    vis_w_blks, vis_h_blks, vis_w_blks, bpp, mip_gob_y, &raw, ampere_gob,
                );
                assert_eq!(
                    fast, reference,
                    "mismatch for {vis_w_blks}x{vis_h_blks} bpp={bpp} gob_y={mip_gob_y} ampere={ampere_gob}"
                );
                assert_eq!(
                    reused, reference,
                    "reused-buffer mismatch for {vis_w_blks}x{vis_h_blks} bpp={bpp} gob_y={mip_gob_y} ampere={ampere_gob}"
                );
            }
        }
    }

    #[test]
    fn decode_astc_tile_banded_matches_reference_decoder() {
        let formats = [
            // Single-shot fast path (`total_blocks <= 127` / `<= 255`).
            (Format::Astc4x4Unorm, 4u8, 4u8, 32usize, 32usize),
            (Format::Astc6x6Unorm, 6u8, 6u8, 48usize, 48usize),
            // Multi-row batched band path (`128..=4096` blocks).
            (Format::Astc4x4Unorm, 4u8, 4u8, 64usize, 64usize),
            (Format::Astc4x4Unorm, 4u8, 4u8, 256usize, 256usize),
            (Format::Astc6x6Unorm, 6u8, 6u8, 72usize, 72usize),
            (Format::Astc8x8Srgb, 8u8, 8u8, 128usize, 128usize),
            (Format::Astc8x8Srgb, 8u8, 8u8, 512usize, 512usize),
            (Format::Astc12x12Unorm, 12u8, 12u8, 96usize, 96usize),
        ];
        for (fmt, bw, bh, width, height) in formats {
            let bx = width.div_ceil(usize::from(bw));
            let by = height.div_ceil(usize::from(bh));
            // Valid ASTC void-extent LDR blocks (deterministic non-trivial color).
            let mut linear = vec![0u8; bx * by * 16];
            for i in 0..(bx * by) {
                let b = &mut linear[i * 16..(i + 1) * 16];
                b[0] = 0xFC;
                b[1] = 0xFD;
                b[2] = 0xFF;
                b[3] = 0xFF;
                b[4] = 0xFF;
                b[5] = 0xFF;
                b[6] = 0xFF;
                b[7] = 0xFF;
                let r = ((i * 37) & 0xFF) as u8;
                let g = ((i * 73) & 0xFF) as u8;
                let bl = ((i * 113) & 0xFF) as u8;
                b[8] = r;
                b[9] = r;
                b[10] = g;
                b[11] = g;
                b[12] = bl;
                b[13] = bl;
                b[14] = 0xFF;
                b[15] = 0xFF;
            }
            let info = TextureInfo {
                gpu_address: 0x1000,
                width: width as i32,
                height: height as i32,
                depth_or_layers: 1,
                levels: 1,
                samples_in_x: 1,
                samples_in_y: 1,
                stride: 0,
                is_linear: false,
                gob_blocks_in_y: 1,
                gob_blocks_in_z: 1,
                gob_blocks_in_tile_x: 1,
                ampere_gob: false,
                target: Target::Texture2D,
                format_info: FormatInfo::new(fmt, bw, bh, 16, 4),
                depth_stencil_mode: DepthStencilMode::Depth,
                swizzle_r: SwizzleComponent::Red,
                swizzle_g: SwizzleComponent::Green,
                swizzle_b: SwizzleComponent::Blue,
                swizzle_a: SwizzleComponent::Alpha,
            };
            let block = astc::BlockSize {
                width: usize::from(bw),
                height: usize::from(bh),
            };
            let ref_bc7 = astc::decode_to_bc7(&linear, block, width, height, 1, 1, 1);
            let fast_bc7 = decode_astc_tile_banded(&linear, &info, width, height, true);
            assert_eq!(fast_bc7, ref_bc7, "BC7 mismatch for {fmt:?}");

            let ref_rgba = astc::decode_to_rgba8(&linear, block, width, height, 1, 1, 1).data;
            let fast_rgba = decode_astc_tile_banded(&linear, &info, width, height, false);
            assert_eq!(fast_rgba, ref_rgba, "RGBA8 mismatch for {fmt:?}");
        }
    }

    #[test]
    fn decode_astc_parallel_matches_reference_multilevel_and_layers() {
        let cases = [
            (4usize, 4usize, 64usize, 64usize, 1usize, 3usize, 2usize),
            (6, 6, 72, 72, 1, 2, 1),
            (8, 8, 128, 128, 1, 2, 2),
            (8, 8, 64, 64, 2, 2, 1),
        ];
        for (bw, bh, width, height, depth, levels, layers) in cases {
            let mut total_blocks = 0usize;
            for lvl in 0..levels {
                let w = (width >> lvl).max(1);
                let h = (height >> lvl).max(1);
                let d = (depth >> lvl).max(1);
                total_blocks += w.div_ceil(bw) * h.div_ceil(bh) * d * layers;
            }
            let mut linear = vec![0u8; total_blocks * 16];
            for i in 0..total_blocks {
                let b = &mut linear[i * 16..(i + 1) * 16];
                b[0] = 0xFC;
                b[1] = 0xFD;
                b[2..8].fill(0xFF);
                let r = ((i * 29) & 0xFF) as u8;
                let g = ((i * 61) & 0xFF) as u8;
                let bl = ((i * 97) & 0xFF) as u8;
                b[8] = r;
                b[9] = r;
                b[10] = g;
                b[11] = g;
                b[12] = bl;
                b[13] = bl;
                b[14] = 0xFF;
                b[15] = 0xFF;
            }
            let block = astc::BlockSize {
                width: bw,
                height: bh,
            };
            let ref_bc7 = astc::decode_to_bc7(&linear, block, width, height, depth, levels, layers);
            let par_bc7 =
                decode_astc_parallel(&linear, bw, bh, width, height, depth, levels, layers, true);
            assert_eq!(par_bc7, ref_bc7, "BC7 mismatch for {bw}x{bh}");

            let ref_rgba =
                astc::decode_to_rgba8(&linear, block, width, height, depth, levels, layers).data;
            let par_rgba =
                decode_astc_parallel(&linear, bw, bh, width, height, depth, levels, layers, false);
            assert_eq!(par_rgba, ref_rgba, "RGBA8 mismatch for {bw}x{bh}");
        }
    }
}
