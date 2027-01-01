// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Constant buffer (UBO) updater -- batches inline uniform buffer writes.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.Threed.ConstantBufferUpdater`.
//!
//! Design note: In C#, this type holds references to `GpuChannel` and
//! `DeviceStateWithShadow<ThreedClassState>`. In Rust, `ThreedClassState`
//! does not implement Default (GAL enums lack zero variants), so we
//! pass the needed values (`UniformBufferState`, `MemoryManager`, etc.)
//! as method arguments instead. Callers read `UniformBufferState` from
//! state before calling, and write back offset changes after.

use std::sync::Arc;

use ryujinx_memory::range::AddressRange;

use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::threed::ShaderType;
use crate::engine::threed::state_structs::UniformBufferState;
use crate::memory::buffer_cache::BufferCache;
use crate::memory::buffer_manager::BufferManager;
use crate::memory::{Buffer, BufferStage, MemoryManager, PTE_UNMAPPED};

/// Maximum number of 32-bit words cached before a flush is forced.
const UNIFORM_DATA_CACHE_SIZE: usize = 512;

/// Number of direct-mapped 4 KiB GPU VA -> PA page translations cached on
/// [`ConstantBufferUpdater`] behind the L0 hot table.
const UBO_PAGE_CACHE_LEN: usize = 64;

/// Number of L0 hot 4 KiB UBO pages with cached linear-DRAM host pointers and
/// sole enclosing [`Buffer`] references (covers alternating 5-stage + ring CBU
/// pages across draws without thrashing).
const HOT_UBO_PAGES: usize = 32;

/// Number of distinct 4 KiB physical pages whose direct inline UBO dirty spans
/// are coalesced concurrently before flushing to `BufferCache` (stops
/// alternating VS <-> FS <-> GS <-> TESC dirty-flush ping-pong).
pub(crate) const PENDING_DIRTY_SLOTS: usize = 8;

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[inline]
fn has_avx2() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Zero-overhead `RYUJINX_DIAG_STATS=1` breakdown of inline UBO updates
/// (`[diag-ubo-upd]`).
pub(crate) mod ubo_diag {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    static ENABLED: OnceLock<bool> = OnceLock::new();
    static FLUSHES: AtomicU64 = AtomicU64::new(0);
    static DIRECT: AtomicU64 = AtomicU64::new(0);
    static L0_HOT: AtomicU64 = AtomicU64::new(0);
    static STAGED: AtomicU64 = AtomicU64::new(0);
    static BACKING_FAST: AtomicU64 = AtomicU64::new(0);
    static BACKING_FB: AtomicU64 = AtomicU64::new(0);
    static SAME_PAGE: AtomicU64 = AtomicU64::new(0);
    static MULTI_PAGE: AtomicU64 = AtomicU64::new(0);
    static CHANGED: AtomicU64 = AtomicU64::new(0);
    static REDUNDANT: AtomicU64 = AtomicU64::new(0);
    static DIRTY_FLUSHES: AtomicU64 = AtomicU64::new(0);
    static TLB_HIT: AtomicU64 = AtomicU64::new(0);
    static TLB_MISS: AtomicU64 = AtomicU64::new(0);
    static WORDS: AtomicU64 = AtomicU64::new(0);
    static WRITE_NS: AtomicU64 = AtomicU64::new(0);
    static DIRTY_NS: AtomicU64 = AtomicU64::new(0);

    /// Per-updater non-atomic counters flushed in 64-call batches so L0 hot
    /// hits pay zero global `LOCK XADD` atomics even when `RYUJINX_DIAG_STATS=1`.
    #[derive(Default)]
    pub(super) struct LocalCounters {
        flushes: u64,
        l0_hot: u64,
        changed: u64,
        redundant: u64,
        words: u64,
    }

    impl LocalCounters {
        #[inline]
        pub(super) const fn next_is_sample(&self) -> bool {
            (self.flushes & 63) == 63
        }

        #[inline]
        pub(super) fn record_l0_hot(&mut self, words: u64, changed: bool) {
            self.flushes += 1;
            self.l0_hot += 1;
            self.words += words;
            if changed {
                self.changed += 1;
            } else {
                self.redundant += 1;
            }
            if (self.flushes & 63) == 0 {
                self.flush();
            }
        }

        #[inline]
        pub(super) fn flush(&mut self) {
            if self.flushes == 0 {
                return;
            }
            let n = self.flushes;
            FLUSHES.fetch_add(n, Ordering::Relaxed);
            DIRECT.fetch_add(n, Ordering::Relaxed);
            L0_HOT.fetch_add(self.l0_hot, Ordering::Relaxed);
            BACKING_FAST.fetch_add(n, Ordering::Relaxed);
            SAME_PAGE.fetch_add(n, Ordering::Relaxed);
            TLB_HIT.fetch_add(n, Ordering::Relaxed);
            CHANGED.fetch_add(self.changed, Ordering::Relaxed);
            REDUNDANT.fetch_add(self.redundant, Ordering::Relaxed);
            WORDS.fetch_add(self.words, Ordering::Relaxed);
            self.flushes = 0;
            self.l0_hot = 0;
            self.changed = 0;
            self.redundant = 0;
            self.words = 0;
        }
    }

    #[inline]
    pub fn enabled() -> bool {
        *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
    }

    #[inline]
    pub fn begin_dirty_flush() -> bool {
        (DIRTY_FLUSHES.fetch_add(1, Ordering::Relaxed) & 63) == 0
    }

    #[inline]
    pub fn record_tlb(hit: bool) {
        if hit {
            TLB_HIT.fetch_add(1, Ordering::Relaxed);
        } else {
            TLB_MISS.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn begin_flush(words: u64, same_page: bool, direct: bool) -> bool {
        let n = FLUSHES.fetch_add(1, Ordering::Relaxed);
        WORDS.fetch_add(words, Ordering::Relaxed);
        if direct {
            DIRECT.fetch_add(1, Ordering::Relaxed);
        } else {
            STAGED.fetch_add(1, Ordering::Relaxed);
        }
        if same_page {
            SAME_PAGE.fetch_add(1, Ordering::Relaxed);
        } else {
            MULTI_PAGE.fetch_add(1, Ordering::Relaxed);
        }
        (n & 63) == 0
    }

    #[inline]
    pub fn record_outcome(changed: bool) {
        if changed {
            CHANGED.fetch_add(1, Ordering::Relaxed);
        } else {
            REDUNDANT.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_path(fast: bool) {
        if fast {
            BACKING_FAST.fetch_add(1, Ordering::Relaxed);
        } else {
            BACKING_FB.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_write_ns_sampled(ns: u64) {
        WRITE_NS.fetch_add(ns.saturating_mul(64), Ordering::Relaxed);
    }

    #[inline]
    pub fn record_dirty_ns_sampled(ns: u64) {
        DIRTY_NS.fetch_add(ns.saturating_mul(64), Ordering::Relaxed);
    }

    /// Emits `[diag-ubo-upd]` summary when `RYUJINX_DIAG_STATS=1` and resets
    /// accumulated counters so multi-channel drops never double-count.
    pub fn dump() {
        if !enabled() {
            return;
        }
        let flushes = FLUSHES.swap(0, Ordering::Relaxed);
        if flushes == 0 {
            return;
        }
        let direct = DIRECT.swap(0, Ordering::Relaxed);
        let l0_hot = L0_HOT.swap(0, Ordering::Relaxed);
        let staged = STAGED.swap(0, Ordering::Relaxed);
        let fast = BACKING_FAST.swap(0, Ordering::Relaxed);
        let fb = BACKING_FB.swap(0, Ordering::Relaxed);
        let same_pg = SAME_PAGE.swap(0, Ordering::Relaxed);
        let multi_pg = MULTI_PAGE.swap(0, Ordering::Relaxed);
        let changed = CHANGED.swap(0, Ordering::Relaxed);
        let redundant = REDUNDANT.swap(0, Ordering::Relaxed);
        let dflush = DIRTY_FLUSHES.swap(0, Ordering::Relaxed);
        let tlb_hit = TLB_HIT.swap(0, Ordering::Relaxed);
        let tlb_miss = TLB_MISS.swap(0, Ordering::Relaxed);
        let words = WORDS.swap(0, Ordering::Relaxed);
        let write_ms = WRITE_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let dirty_ms = DIRTY_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        eprintln!(
            "[diag-ubo-upd] flushes={flushes} (dir={direct},l0={l0_hot},stg={staged} fast={fast},fb={fb}) same_pg={same_pg} multi_pg={multi_pg} chg={changed} red={redundant} dflush={dflush} tlb={tlb_hit}/{tlb_miss} words={words} write={write_ms:.1}ms dirty={dirty_ms:.1}ms"
        );
    }
}

/// Cached 4 KiB GPU VA -> PA page entry plus:
/// - `no_tex_gen`: `TextureCache::generation()` at which `pa_page` was verified
///   to have zero overlapping cached textures (`u64::MAX` = unverified/overlap).
/// - `host_page_ptr`: pre-resolved unprotected linear DRAM backing address for
///   `pa_page` (`0` = unavailable/unaligned/unverified).
#[derive(Clone, Copy)]
struct UboPageEntry {
    va_page: u64,
    pa_page: u64,
    remap_gen: u64,
    no_tex_gen: u64,
    host_page_ptr: usize,
}

impl UboPageEntry {
    const EMPTY: Self = Self {
        va_page: u64::MAX,
        pa_page: PTE_UNMAPPED,
        remap_gen: u64::MAX,
        no_tex_gen: u64::MAX,
        host_page_ptr: 0,
    };
}

/// L0 hot 4 KiB UBO page entry caching both the linear-DRAM backing host
/// pointer and the sole enclosing [`Buffer`] covering `[pa_page, pa_page + 0x1000)`.
///
/// While `BufferCache::removal_generation() == buf_gen`, the enclosing buffer
/// is guaranteed live and the only physical buffer overlapping the 4 KiB page
/// (`NonOverlappingRangeList`), so `!buf.is_modified(pa_page, 0x1000)` checks
/// GPU modification live in a single `AtomicBool::load(Acquire)` across draws
/// and compute dispatches with zero per-draw invalidation churn.
struct HotUboPage {
    va_page: u64,
    pa_page: u64,
    remap_gen: u64,
    no_tex_gen: u64,
    host_page_ptr: usize,
    buf_gen: u64,
    buf_start: u64,
    buf_end: u64,
    enclosing_buf: Option<Arc<Buffer>>,
}

impl HotUboPage {
    const fn empty() -> Self {
        Self {
            va_page: u64::MAX,
            pa_page: PTE_UNMAPPED,
            remap_gen: u64::MAX,
            no_tex_gen: u64::MAX,
            host_page_ptr: 0,
            buf_gen: u64::MAX,
            buf_start: 0,
            buf_end: 0,
            enclosing_buf: None,
        }
    }
}

/// Active 4 KiB hot UBO page hoisted into locals inside a single uninterrupted
/// inline UBO update run (`ThreeDClass::consume_ubo_update_run`).
///
/// Within one uninterrupted UBO update run (zero draws, compute dispatches, or
/// GPU copies), `enclosing_buf.is_modified` cannot flip `false -> true`, so
/// consecutive packets targeting the same 4 KiB page bypass `hot_pages` search,
/// `Arc` deref, and `AtomicBool::load(Acquire)` as long as `buf_gen` still
/// matches `BufferCache::removal_generation()`.
#[derive(Clone, Copy)]
pub(crate) struct ActiveHotUboPage {
    va_page: u64,
    pa_page: u64,
    host_page_ptr: usize,
    buf_start: u64,
    buf_end: u64,
    buf_gen: u64,
    /// Hoisted slot index into `ConstantBufferUpdater::pending_dirty` for
    /// `pa_page` (`usize::MAX` until placed/invalidated), letting consecutive
    /// writes to the same 4 KiB page widen `[pa_start, pa_end)` in 2 branches
    /// with zero linear search or array rotation.
    pending_slot: usize,
}

impl ActiveHotUboPage {
    pub(crate) const EMPTY: Self = Self {
        va_page: u64::MAX,
        pa_page: PTE_UNMAPPED,
        host_page_ptr: 0,
        buf_start: 0,
        buf_end: 0,
        buf_gen: u64::MAX,
        pending_slot: usize::MAX,
    };

    /// Returns whether this cached active page matches `(va_page, buf_gen)`.
    #[inline]
    #[must_use]
    pub(crate) const fn is_valid_for(&self, va_page: u64, buf_gen: u64) -> bool {
        self.va_page == va_page && self.buf_gen == buf_gen
    }

    /// Physical 4 KiB page base of this active hot UBO page.
    #[inline]
    #[must_use]
    pub(crate) const fn pa_page(&self) -> u64 {
        self.pa_page
    }

    /// GPU virtual 4 KiB page base (`u64::MAX` when empty).
    #[inline]
    #[must_use]
    pub(crate) const fn va_page(&self) -> u64 {
        self.va_page
    }
}

/// Coalesced physical dirty span `[pa_start, pa_end)` already written to guest
/// RAM by the direct linear-DRAM path within a single 4 KiB page, awaiting a
/// batched `guest_writes.record` + `force_dirty_ubo_inline` flush.
#[derive(Clone, Copy)]
struct PendingDirtySpan {
    pa_start: u64,
    pa_end: u64,
    /// GPU VA 4 KiB page (`u64::MAX` if aliased across multiple VA pages).
    gpu_page: u64,
    /// Single-enclosing-buffer physical bounds `[bound_start, bound_end)` and
    /// `BufferCache::removal_generation()` (`bound_end == 0` until populated).
    bound_start: u64,
    bound_end: u64,
    bound_gen: u64,
}

impl PendingDirtySpan {
    const EMPTY: Self = Self {
        pa_start: 0,
        pa_end: 0,
        gpu_page: u64::MAX,
        bound_start: 0,
        bound_end: 0,
        bound_gen: u64::MAX,
    };
}

/// Constant buffer updater.
///
/// Batches consecutive inline uniform buffer data writes and flushes
/// them to physical memory in a single operation when the target address
/// changes or the cache is full.
pub struct ConstantBufferUpdater {
    /// CPU address where the current batch begins.
    ub_begin_cpu_address: u64,
    /// `TextureCache::generation()` at which `ub_begin_cpu_address`'s 4 KiB
    /// page was verified to have zero overlapping cached textures (`u64::MAX`
    /// if unverified or overlapping).
    ub_begin_no_tex_gen: u64,
    /// Expected GPU VA of the next consecutive write (0 = no pending data).
    ub_follow_up_address: u64,
    /// Number of bytes batched so far.
    ub_byte_count: u64,
    /// Current write index into `ub_data`.
    ub_index: usize,
    /// Cached uniform data words.
    ub_data: [i32; UNIFORM_DATA_CACHE_SIZE],
    /// Up to [`PENDING_DIRTY_SLOTS`] coalesced per-4-KiB-page physical dirty
    /// spans (`pending_dirty[..pending_dirty_len]`) already written to guest
    /// RAM by the direct linear-DRAM path, awaiting batched
    /// `guest_writes.record` + `force_dirty_ubo_inline`.
    pending_dirty: [PendingDirtySpan; PENDING_DIRTY_SLOTS],
    /// Number of active coalesced dirty spans in `pending_dirty`.
    pending_dirty_len: usize,
    /// 16-way MRU L0 hot UBO page cache with live enclosing [`Buffer`] refs
    /// (cleared immediately on `BufferCache::removal_generation()` change).
    hot_pages: [HotUboPage; HOT_UBO_PAGES],
    /// L0 single-page GPU VA -> PA translation cache (keyed on
    /// `MemoryManager::remap_generation`) for fallback/staged paths.
    last_page: UboPageEntry,
    /// 64-slot direct-mapped L1 4 KiB GPU VA -> PA translation cache behind
    /// the L0 hot slots so alternating constant-buffer ring pages never walk
    /// GPU page tables.
    page_cache: Box<[UboPageEntry; UBO_PAGE_CACHE_LEN]>,
    /// Cached `(mm_id, backing_host_info)` for the unprotected linear DRAM
    /// backing view (immutable for a given `MemoryManager`).
    backing_mm_id: u64,
    backing_host: Option<(usize, usize)>,
    /// Batched local diag counters for the L0 hot path.
    diag_local: ubo_diag::LocalCounters,
    /// Monotonic generation bumped whenever pending inline dirty spans or staged
    /// UBO data are flushed, letting burst-persisted [`ActiveHotUboPage`] caches
    /// detect flushes in O(1).
    active_page_flush_gen: u64,
    /// Where flushed updates are recorded.
    guest_writes: Arc<GuestWriteJournal>,
}

impl ConstantBufferUpdater {
    /// Creates a new constant buffer updater.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ub_begin_cpu_address: 0,
            ub_begin_no_tex_gen: u64::MAX,
            ub_follow_up_address: 0,
            ub_byte_count: 0,
            ub_index: 0,
            ub_data: [0i32; UNIFORM_DATA_CACHE_SIZE],
            pending_dirty: [PendingDirtySpan::EMPTY; PENDING_DIRTY_SLOTS],
            pending_dirty_len: 0,
            hot_pages: [const { HotUboPage::empty() }; HOT_UBO_PAGES],
            last_page: UboPageEntry::EMPTY,
            page_cache: Box::new([UboPageEntry::EMPTY; UBO_PAGE_CACHE_LEN]),
            backing_mm_id: u64::MAX,
            backing_host: None,
            diag_local: ubo_diag::LocalCounters::default(),
            active_page_flush_gen: 0,
            guest_writes: Arc::default(),
        }
    }

    /// Flushes any locally accumulated diag counters into global `ubo_diag`
    /// atomics (called before `ubo_diag::dump()` and on `Drop`).
    pub(crate) fn flush_diag_local(&mut self) {
        self.diag_local.flush();
    }

    /// Releases cached `Arc<Buffer>` references whose `removal_generation` is
    /// no longer current so evicted or merged buffers are dropped immediately.
    #[inline]
    fn clear_stale_hot_bufs(&mut self, cur_removal_gen: u64) {
        for slot in &mut self.hot_pages {
            if slot.buf_gen != cur_removal_gen && slot.enclosing_buf.is_some() {
                slot.enclosing_buf = None;
                slot.buf_gen = u64::MAX;
            }
        }
    }

    /// Inserts or promotes a verified hot UBO page into `self.hot_pages[0]`.
    #[inline]
    fn promote_hot_page(
        &mut self,
        va_page: u64,
        pa_page: u64,
        remap_gen: u64,
        no_tex_gen: u64,
        host_page_ptr: usize,
        buf_gen: u64,
        buf: Arc<Buffer>,
    ) {
        let buf_start = buf.address();
        let buf_end = buf.end_address();
        let existing = self.hot_pages.iter().position(|hp| hp.va_page == va_page);
        let idx = existing.unwrap_or(HOT_UBO_PAGES - 1);
        if idx != 0 {
            self.hot_pages[..=idx].rotate_right(1);
        }
        self.hot_pages[0] = HotUboPage {
            va_page,
            pa_page,
            remap_gen,
            no_tex_gen,
            host_page_ptr,
            buf_gen,
            buf_start,
            buf_end,
            enclosing_buf: Some(buf),
        };
    }

    #[inline]
    const fn page_slot(page: u64) -> usize {
        const { assert!(UBO_PAGE_CACHE_LEN == 64) };
        ((page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
    }

    /// Resolves the page-aligned unprotected linear DRAM backing host pointer
    /// for a 4 KiB physical page `pa_page` (`0` if unavailable or unaligned).
    #[inline]
    fn resolve_backing_page_ptr(
        backing_mm_id: &mut u64,
        backing_host: &mut Option<(usize, usize)>,
        memory_manager: &MemoryManager,
        pa_page: u64,
    ) -> usize {
        let mm_id = memory_manager.id();
        if *backing_mm_id != mm_id {
            *backing_mm_id = mm_id;
            *backing_host = memory_manager.physical().backing_host_info();
        }
        let Some((base, backing_size)) = *backing_host else {
            return 0;
        };
        if base == 0 {
            return 0;
        }
        let Some(backing_pa) = memory_manager.physical().translate_to_backing_pa(pa_page) else {
            return 0;
        };
        if (backing_pa & 0xFFF) != 0 {
            return 0;
        }
        let Ok(offset) = usize::try_from(backing_pa) else {
            return 0;
        };
        let Some(end) = offset.checked_add(0x1000) else {
            return 0;
        };
        if end > backing_size {
            return 0;
        }
        let Some(ptr_addr) = base.checked_add(offset) else {
            return 0;
        };
        if (ptr_addr & 3) != 0 {
            return 0;
        }
        ptr_addr
    }

    /// Translates `gpu_va` using an L0 1-entry + L1 64-slot direct-mapped
    /// 4 KiB page cache validated against `memory_manager.remap_generation()`.
    #[inline]
    fn translate_cached(&mut self, memory_manager: &MemoryManager, gpu_va: u64) -> u64 {
        self.translate_cached_with_tex(memory_manager, gpu_va, None)
            .0
    }

    /// Translates `gpu_va` using the L0 + L1 64-slot 4 KiB page cache and,
    /// when `tex_check` provides `(tex_gen, has_tex_overlap)`, tracks whether
    /// the translated physical page has zero overlapping cached textures and
    /// caches its linear DRAM backing page pointer.
    #[inline]
    fn translate_cached_with_tex(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        tex_check: Option<(u64, &mut dyn FnMut(u64) -> bool)>,
    ) -> (u64, bool, usize, u64) {
        let page = gpu_va & !0xFFF;
        let remap_gen = memory_manager.remap_generation();
        if page == self.last_page.va_page && remap_gen == self.last_page.remap_gen {
            if ubo_diag::enabled() {
                ubo_diag::record_tlb(true);
            }
            let pa_page = self.last_page.pa_page;
            let no_tex = if let Some((tex_gen, has_tex_overlap)) = tex_check {
                if self.last_page.no_tex_gen == tex_gen {
                    true
                } else if has_tex_overlap(pa_page) {
                    false
                } else {
                    self.last_page.no_tex_gen = tex_gen;
                    let idx = Self::page_slot(page);
                    if self.page_cache[idx].va_page == page
                        && self.page_cache[idx].remap_gen == remap_gen
                    {
                        self.page_cache[idx].no_tex_gen = tex_gen;
                    }
                    true
                }
            } else {
                false
            };
            let mut host_page_ptr = self.last_page.host_page_ptr;
            if host_page_ptr == 0 && no_tex {
                host_page_ptr = Self::resolve_backing_page_ptr(
                    &mut self.backing_mm_id,
                    &mut self.backing_host,
                    memory_manager,
                    pa_page,
                );
                if host_page_ptr != 0 {
                    self.last_page.host_page_ptr = host_page_ptr;
                    let idx = Self::page_slot(page);
                    if self.page_cache[idx].va_page == page
                        && self.page_cache[idx].remap_gen == remap_gen
                    {
                        self.page_cache[idx].host_page_ptr = host_page_ptr;
                    }
                }
            }
            return (pa_page | (gpu_va & 0xFFF), no_tex, host_page_ptr, remap_gen);
        }
        let idx = Self::page_slot(page);
        let slot = &mut self.page_cache[idx];
        if slot.va_page == page && slot.remap_gen == remap_gen {
            if ubo_diag::enabled() {
                ubo_diag::record_tlb(true);
            }
            let pa_page = slot.pa_page;
            let no_tex = if let Some((tex_gen, has_tex_overlap)) = tex_check {
                if slot.no_tex_gen == tex_gen {
                    true
                } else if has_tex_overlap(pa_page) {
                    false
                } else {
                    slot.no_tex_gen = tex_gen;
                    true
                }
            } else {
                false
            };
            if slot.host_page_ptr == 0 && no_tex {
                let ptr = Self::resolve_backing_page_ptr(
                    &mut self.backing_mm_id,
                    &mut self.backing_host,
                    memory_manager,
                    pa_page,
                );
                if ptr != 0 {
                    slot.host_page_ptr = ptr;
                }
            }
            let entry = *slot;
            self.last_page = entry;
            return (
                pa_page | (gpu_va & 0xFFF),
                no_tex,
                entry.host_page_ptr,
                remap_gen,
            );
        }
        if ubo_diag::enabled() {
            ubo_diag::record_tlb(false);
        }
        let pa = memory_manager.translate(gpu_va);
        if pa != PTE_UNMAPPED {
            let pa_page = pa & !0xFFF;
            let (no_tex, no_tex_gen) = if let Some((tex_gen, has_tex_overlap)) = tex_check {
                if has_tex_overlap(pa_page) {
                    (false, u64::MAX)
                } else {
                    (true, tex_gen)
                }
            } else {
                (false, u64::MAX)
            };
            let host_page_ptr = if no_tex {
                Self::resolve_backing_page_ptr(
                    &mut self.backing_mm_id,
                    &mut self.backing_host,
                    memory_manager,
                    pa_page,
                )
            } else {
                0
            };
            let entry = UboPageEntry {
                va_page: page,
                pa_page,
                remap_gen,
                no_tex_gen,
                host_page_ptr,
            };
            *slot = entry;
            self.last_page = entry;
            return (pa, no_tex, host_page_ptr, remap_gen);
        }
        (PTE_UNMAPPED, false, 0, remap_gen)
    }

    /// Records flushed updates in `guest_writes` from now on.
    pub fn share_guest_writes(&mut self, guest_writes: Arc<GuestWriteJournal>) {
        self.guest_writes = guest_writes;
    }

    /// Binds a uniform buffer for the vertex shader stage.
    pub fn bind_vertex(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::Vertex,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the tessellation control shader stage.
    pub fn bind_tess_control(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::TessellationControl,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the tessellation evaluation shader stage.
    pub fn bind_tess_evaluation(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::TessellationEvaluation,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the geometry shader stage.
    pub fn bind_geometry(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::Geometry,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the fragment shader stage.
    pub fn bind_fragment(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::Fragment,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the specified shader stage index (`0..5`:
    /// vertex, tessellation control, tessellation evaluation, geometry,
    /// fragment).
    #[inline]
    pub fn bind_stage(
        &mut self,
        stage: usize,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let enable = (argument & 1) != 0;
        let index = ((argument >> 4) & 0x1f) as usize;
        if index >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
            static CB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *CB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_CB_TRACE").is_some()) {
                eprintln!(
                    "[cb-hi] stage={stage} index={index} enable={enable} va={:#x} size={:#x}",
                    uniform_buffer.address.pack(),
                    uniform_buffer.size as u32
                );
            }
            return;
        }

        if enable {
            let address = uniform_buffer.address.pack();
            let size = u64::from(uniform_buffer.size as u32);
            // When `lazy_gp_ubos` is active, `set_graphics_uniform_buffer` only
            // records the pending `(va, size)` slot metadata without reading RAM
            // or uploading to GPU; `flush_ubo_dirty` runs at the draw/dispatch/read
            // boundary, so skipping per-bind overlapping flushes preserves coalescing.
            if self.pending_dirty_len != 0 && !buffer_manager.is_lazy_gp_ubos() {
                self.flush_pending_inline_dirty_overlapping(address, size, buffer_cache);
            }
            if self.ub_follow_up_address != 0 {
                let start_gpu_va = self.ub_follow_up_address - self.ub_byte_count;
                if address < self.ub_follow_up_address
                    && address.saturating_add(size) > start_gpu_va
                {
                    self.flush_ubo_dirty_inner(memory_manager, buffer_cache);
                }
            }

            buffer_manager.set_graphics_uniform_buffer(
                buffer_cache,
                memory_manager,
                stage,
                index,
                address,
                size,
            );
        } else {
            buffer_manager.set_graphics_uniform_buffer(
                buffer_cache,
                memory_manager,
                stage,
                index,
                0,
                0,
            );
        }
    }

    /// Fast path for [`Self::bind_stage`] when the bind argument is already
    /// known to have `enable == true`, avoiding repacking `UniformBufferState`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn bind_stage_enabled_direct(
        &mut self,
        stage: usize,
        index: usize,
        address: u64,
        size: u64,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        if index >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
            static CB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *CB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_CB_TRACE").is_some()) {
                eprintln!(
                    "[cb-hi] stage={stage} index={index} enable=true va={address:#x} size={size:#x}"
                );
            }
            return;
        }
        if self.pending_dirty_len != 0 && !buffer_manager.is_lazy_gp_ubos() {
            self.flush_pending_inline_dirty_overlapping(address, size, buffer_cache);
        }
        if self.ub_follow_up_address != 0 {
            let start_gpu_va = self.ub_follow_up_address - self.ub_byte_count;
            if address < self.ub_follow_up_address && address.saturating_add(size) > start_gpu_va {
                self.flush_ubo_dirty_inner(memory_manager, buffer_cache);
            }
        }
        buffer_manager.set_graphics_uniform_buffer(
            buffer_cache,
            memory_manager,
            stage,
            index,
            address,
            size,
        );
    }

    /// Binds a uniform buffer for the specified shader stage.
    #[inline]
    fn bind(
        &mut self,
        argument: i32,
        shader_type: ShaderType,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind_stage(
            shader_type as usize,
            argument,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Returns whether any inline UBO words or coalesced direct dirty spans are
    /// awaiting flush to `BufferCache` / `GuestWriteJournal`.
    #[must_use]
    pub const fn has_pending_dirty(&self) -> bool {
        self.ub_follow_up_address != 0 || self.pending_dirty_len != 0
    }

    /// Returns whether any inline UBO words are staged in `ub_data` and not
    /// yet written to guest RAM (excludes coalesced direct dirty spans whose
    /// bytes are already live in guest RAM).
    #[inline]
    #[must_use]
    pub(crate) const fn has_staged_data(&self) -> bool {
        self.ub_follow_up_address != 0
    }

    /// Monotonic generation bumped whenever pending inline dirty spans or staged
    /// UBO data are flushed.
    #[inline]
    #[must_use]
    pub(crate) const fn active_page_flush_gen(&self) -> u64 {
        self.active_page_flush_gen
    }

    /// Number of active coalesced direct dirty spans in `pending_dirty`.
    #[inline]
    #[must_use]
    pub(crate) const fn pending_dirty_len(&self) -> usize {
        self.pending_dirty_len
    }

    /// Returns `true` when there is no staged UBO data (`ub_follow_up_address == 0`)
    /// and every active coalesced direct dirty span (`pending_dirty_len <= PENDING_DIRTY_SLOTS`)
    /// is strictly disjoint from `(va_page, pa_page)`.
    #[inline]
    #[must_use]
    pub(crate) const fn pending_dirty_disjoint_fast(&self, va_page: u64, pa_page: u64) -> bool {
        if self.ub_follow_up_address != 0 {
            return false;
        }
        let len = self.pending_dirty_len;
        if len == 0 {
            return true;
        }
        if len > PENDING_DIRTY_SLOTS {
            return false;
        }
        let mut i = 0;
        while i < len {
            let s = self.pending_dirty[i];
            if s.gpu_page == u64::MAX || s.gpu_page == va_page || (s.pa_start & !0xFFF) == pa_page {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Returns whether staged inline UBO writes could overlap `(va_page, pa_page)`.
    ///
    /// Includes VA-aliased mappings to the same physical page; multi-page
    /// staged batches conservatively return `true`.
    #[inline]
    #[must_use]
    pub const fn pending_may_overlap_page(&self, va_page: u64, pa_page: u64) -> bool {
        if self.ub_follow_up_address == 0 {
            return false;
        }
        let start_gpu_va = self.ub_follow_up_address - self.ub_byte_count;
        let same_page = (start_gpu_va ^ self.ub_follow_up_address.saturating_sub(1)) < 0x1000;
        if !same_page {
            return true;
        }
        if (start_gpu_va & !0xFFF) == va_page {
            return true;
        }
        self.ub_begin_cpu_address != PTE_UNMAPPED && (self.ub_begin_cpu_address & !0xFFF) == pa_page
    }

    /// Returns whether staged inline UBO writes could overlap any 4 KiB page
    /// inside `[va_start, va_end)` or its physical backing `[pa_start, pa_end)`.
    ///
    /// Includes VA-aliased mappings to the same physical range; multi-page
    /// staged batches conservatively return `true`.
    #[inline]
    #[must_use]
    pub const fn pending_may_overlap_range(
        &self,
        va_start: u64,
        va_end: u64,
        pa_start: u64,
        pa_end: u64,
    ) -> bool {
        if self.ub_follow_up_address == 0 {
            return false;
        }
        let start_gpu_va = self.ub_follow_up_address - self.ub_byte_count;
        let same_page = (start_gpu_va ^ self.ub_follow_up_address.saturating_sub(1)) < 0x1000;
        if !same_page {
            return true;
        }
        let staged_va_page = start_gpu_va & !0xFFF;
        if staged_va_page >= va_start && staged_va_page < va_end {
            return true;
        }
        if self.ub_begin_cpu_address != PTE_UNMAPPED {
            let staged_pa_page = self.ub_begin_cpu_address & !0xFFF;
            if staged_pa_page >= pa_start && staged_pa_page < pa_end {
                return true;
            }
        }
        false
    }

    /// Flushes a single coalesced direct inline-dirty `span` in one
    /// `guest_writes.record` + `force_dirty_ubo_inline` call, bypassing
    /// `BufferCache` lookup when a live `hot_pages` buffer encloses it.
    #[inline(never)]
    fn flush_one_pending_dirty_span(
        &mut self,
        span: PendingDirtySpan,
        buffer_cache: &mut BufferCache,
    ) {
        self.active_page_flush_gen = self.active_page_flush_gen.wrapping_add(1);
        let start = span.pa_start;
        let end = span.pa_end;
        let len = end.saturating_sub(start);
        if len == 0 {
            return;
        }
        self.guest_writes.record(start, len);
        let diag = ubo_diag::enabled();
        let sample = diag && ubo_diag::begin_dirty_flush();
        let t_dirty = sample.then(std::time::Instant::now);
        let cur_gen = buffer_cache.removal_generation();
        let mut flushed_direct = false;
        for hp in &self.hot_pages {
            if hp.buf_gen != cur_gen || start < hp.buf_start || end > hp.buf_end {
                continue;
            }
            if let Some(ref buf) = hp.enclosing_buf {
                buf.force_dirty_ubo_inline(start, len);
                flushed_direct = true;
                break;
            }
        }
        if !flushed_direct {
            self.clear_stale_hot_bufs(cur_gen);
            if !buffer_cache.force_dirty_ubo_inline(start, len) {
                // Shaders that read guest RAM by address need a buffer as well:
                // only updates of that are ordered with the draws around them.
                buffer_cache.create_buffer(start, len, BufferStage::Internal);
                buffer_cache.force_dirty_ubo_inline(start, len);
            }
        }
        if let Some(t) = t_dirty {
            ubo_diag::record_dirty_ns_sampled(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    /// Flushes only the coalesced direct inline-dirty slots whose GPU VA page
    /// overlaps `[address, address + size)` (or is VA-aliased), leaving
    /// unrelated shader-stage UBO pages coalesced across binds.
    #[inline]
    fn flush_pending_inline_dirty_overlapping(
        &mut self,
        address: u64,
        size: u64,
        buffer_cache: &mut BufferCache,
    ) {
        let addr_page = address & !0xFFF;
        let addr_end = address.saturating_add(size);
        let mut i = 0;
        while i < self.pending_dirty_len {
            let p = self.pending_dirty[i].gpu_page;
            if p == u64::MAX || (addr_page <= p && addr_end > p) {
                let span = self.pending_dirty[i];
                self.pending_dirty_len -= 1;
                self.pending_dirty[i] = self.pending_dirty[self.pending_dirty_len];
                self.flush_one_pending_dirty_span(span, buffer_cache);
            } else {
                i += 1;
            }
        }
    }

    /// Flushes all active coalesced direct inline-dirty spans in
    /// `pending_dirty[..pending_dirty_len]`.
    #[inline(never)]
    fn flush_pending_inline_dirty(&mut self, buffer_cache: &mut BufferCache) {
        let count = self.pending_dirty_len;
        if count == 0 {
            return;
        }
        let spans = self.pending_dirty;
        self.pending_dirty_len = 0;
        for &span in &spans[..count] {
            self.flush_one_pending_dirty_span(span, buffer_cache);
        }
    }

    /// Records a changed L0-hot direct inline UBO write `[pa, end)` into the
    /// 4-slot per-page `pending_dirty` table, coalescing alternating per-stage
    /// pages into one dirty flush per page per draw.
    #[inline]
    fn record_direct_dirty_l0_hot(
        &mut self,
        pa: u64,
        end: u64,
        va_page: u64,
        buf_start: u64,
        buf_end: u64,
        buf_removal_gen: &mut u64,
        buffer_cache: &mut BufferCache,
    ) {
        let cur_buf_gen = *buf_removal_gen;
        let count = self.pending_dirty_len;
        for i in 0..count {
            let slot = &mut self.pending_dirty[i];
            if (slot.pa_start ^ pa) < 0x1000 {
                if slot.bound_gen == cur_buf_gen && pa >= slot.bound_start && end <= slot.bound_end
                {
                    if pa < slot.pa_start {
                        slot.pa_start = pa;
                    }
                    if end > slot.pa_end {
                        slot.pa_end = end;
                    }
                    if slot.gpu_page != va_page {
                        slot.gpu_page = u64::MAX;
                    }
                    if i != 0 {
                        self.pending_dirty[..=i].rotate_right(1);
                    }
                    return;
                }
                let old = *slot;
                self.flush_one_pending_dirty_span(old, buffer_cache);
                let post_gen = buffer_cache.removal_generation();
                *buf_removal_gen = post_gen;
                self.pending_dirty[i] = PendingDirtySpan {
                    pa_start: pa,
                    pa_end: end,
                    gpu_page: va_page,
                    bound_start: if post_gen == cur_buf_gen {
                        buf_start
                    } else {
                        0
                    },
                    bound_end: if post_gen == cur_buf_gen { buf_end } else { 0 },
                    bound_gen: post_gen,
                };
                if i != 0 {
                    self.pending_dirty[..=i].rotate_right(1);
                }
                return;
            }
        }
        if count < PENDING_DIRTY_SLOTS {
            if count != 0 {
                self.pending_dirty[..=count].rotate_right(1);
            }
            self.pending_dirty[0] = PendingDirtySpan {
                pa_start: pa,
                pa_end: end,
                gpu_page: va_page,
                bound_start: buf_start,
                bound_end: buf_end,
                bound_gen: cur_buf_gen,
            };
            self.pending_dirty_len = count + 1;
        } else {
            let evicted = self.pending_dirty[PENDING_DIRTY_SLOTS - 1];
            self.flush_one_pending_dirty_span(evicted, buffer_cache);
            let post_gen = buffer_cache.removal_generation();
            *buf_removal_gen = post_gen;
            self.pending_dirty.rotate_right(1);
            self.pending_dirty[0] = PendingDirtySpan {
                pa_start: pa,
                pa_end: end,
                gpu_page: va_page,
                bound_start: if post_gen == cur_buf_gen {
                    buf_start
                } else {
                    0
                },
                bound_end: if post_gen == cur_buf_gen { buf_end } else { 0 },
                bound_gen: post_gen,
            };
        }
    }

    /// Coalesces a changed direct inline UBO write `[pa, pa + byte_len)` into
    /// the 4-slot per-page `pending_dirty` table when writes stay on a tracked
    /// 4 KiB page and within the same single enclosing `Buffer` (with zero
    /// modified ranges in any gap when `page_no_mod` is true, or strictly
    /// adjoining otherwise).
    #[inline]
    fn record_direct_dirty(
        &mut self,
        pa: u64,
        byte_len: u64,
        va_page: u64,
        page_no_mod: bool,
        buffer_cache: &mut BufferCache,
    ) {
        let end = pa + byte_len;
        let count = self.pending_dirty_len;
        if count == 0 {
            self.pending_dirty[0] = PendingDirtySpan {
                pa_start: pa,
                pa_end: end,
                gpu_page: va_page,
                bound_start: 0,
                bound_end: 0,
                bound_gen: u64::MAX,
            };
            self.pending_dirty_len = 1;
            return;
        }
        let slot0 = &mut self.pending_dirty[0];
        if (slot0.pa_start ^ pa) < 0x1000
            && (page_no_mod || pa == slot0.pa_end || end == slot0.pa_start)
            && slot0.bound_end != 0
            && slot0.bound_gen == buffer_cache.removal_generation()
            && pa >= slot0.bound_start
            && end <= slot0.bound_end
        {
            if pa < slot0.pa_start {
                slot0.pa_start = pa;
            }
            if end > slot0.pa_end {
                slot0.pa_end = end;
            }
            if slot0.gpu_page != va_page {
                slot0.gpu_page = u64::MAX;
            }
            return;
        }
        self.record_direct_dirty_slow(pa, end, va_page, page_no_mod, buffer_cache);
    }

    #[inline(never)]
    fn record_direct_dirty_slow(
        &mut self,
        pa: u64,
        end: u64,
        va_page: u64,
        page_no_mod: bool,
        buffer_cache: &mut BufferCache,
    ) {
        let count = self.pending_dirty_len;
        let cur_gen = buffer_cache.removal_generation();
        for i in 0..count {
            let slot = &mut self.pending_dirty[i];
            if (slot.pa_start ^ pa) < 0x1000 {
                if page_no_mod || pa == slot.pa_end || end == slot.pa_start {
                    if slot.bound_end == 0 || slot.bound_gen != cur_gen {
                        let pend_len = slot.pa_end - slot.pa_start;
                        if let Some((bs, be)) = buffer_cache
                            .lookup_physical_buffer_bounds(slot.pa_start, pend_len)
                            .filter(|&(bs, be)| bs <= slot.pa_start && slot.pa_end <= be)
                        {
                            slot.bound_start = bs;
                            slot.bound_end = be;
                            slot.bound_gen = cur_gen;
                        }
                    }
                    if slot.bound_end != 0
                        && slot.bound_gen == cur_gen
                        && pa >= slot.bound_start
                        && end <= slot.bound_end
                    {
                        if pa < slot.pa_start {
                            slot.pa_start = pa;
                        }
                        if end > slot.pa_end {
                            slot.pa_end = end;
                        }
                        if slot.gpu_page != va_page {
                            slot.gpu_page = u64::MAX;
                        }
                        if i != 0 {
                            self.pending_dirty[..=i].rotate_right(1);
                        }
                        return;
                    }
                }
                let old = *slot;
                self.flush_one_pending_dirty_span(old, buffer_cache);
                self.pending_dirty[i] = PendingDirtySpan {
                    pa_start: pa,
                    pa_end: end,
                    gpu_page: va_page,
                    bound_start: 0,
                    bound_end: 0,
                    bound_gen: u64::MAX,
                };
                if i != 0 {
                    self.pending_dirty[..=i].rotate_right(1);
                }
                return;
            }
        }
        if count < PENDING_DIRTY_SLOTS {
            self.pending_dirty[..=count].rotate_right(1);
            self.pending_dirty[0] = PendingDirtySpan {
                pa_start: pa,
                pa_end: end,
                gpu_page: va_page,
                bound_start: 0,
                bound_end: 0,
                bound_gen: u64::MAX,
            };
            self.pending_dirty_len = count + 1;
        } else {
            let evicted = self.pending_dirty[PENDING_DIRTY_SLOTS - 1];
            self.flush_one_pending_dirty_span(evicted, buffer_cache);
            self.pending_dirty.rotate_right(1);
            self.pending_dirty[0] = PendingDirtySpan {
                pa_start: pa,
                pa_end: end,
                gpu_page: va_page,
                bound_start: 0,
                bound_end: 0,
                bound_gen: u64::MAX,
            };
        }
    }

    /// Flushes any queued UBO updates and coalesced direct dirty spans.
    #[inline]
    pub fn flush_ubo_dirty(
        &mut self,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        if self.pending_dirty_len != 0 {
            self.flush_pending_inline_dirty(buffer_cache);
        }
        if self.ub_follow_up_address != 0 {
            self.active_page_flush_gen = self.active_page_flush_gen.wrapping_add(1);
            self.flush_ubo_dirty_inner_with_tex(memory_manager, buffer_cache, None);
        }
    }

    /// Flushes any queued UBO updates and coalesced direct dirty spans.
    ///
    /// Uses `tex_check` (`(tex_gen, has_tex_overlap)`) to enable the zero-copy
    /// linear DRAM backing-view fast path when the target page has no cached
    /// textures.
    #[inline]
    pub(crate) fn flush_ubo_dirty_with_tex(
        &mut self,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
        tex_check: Option<(u64, &mut dyn FnMut(u64) -> bool)>,
    ) {
        if self.pending_dirty_len != 0 {
            self.flush_pending_inline_dirty(buffer_cache);
        }
        if self.ub_follow_up_address != 0 {
            self.active_page_flush_gen = self.active_page_flush_gen.wrapping_add(1);
            self.flush_ubo_dirty_inner_with_tex(memory_manager, buffer_cache, tex_check);
        }
    }

    /// AVX2 implementation of [`Self::compare_and_store_words_le`] for
    /// `data.len() >= 8` (32+ bytes), comparing 8 `i32` words per iteration and
    /// skipping stores on full-chunk matches.
    ///
    /// # Safety
    /// The CPU must support AVX2, and `dst.len() >= data.len()`.
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_ptr_alignment)]
    unsafe fn compare_and_store_words_le_avx2(
        dst: &[std::sync::atomic::AtomicU32],
        data: &[i32],
    ) -> bool {
        use std::arch::x86_64::{
            __m256i, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
            _mm256_storeu_si256,
        };

        let len = data.len().min(dst.len());
        let mut idx = 0usize;
        let mut changed = false;

        while idx + 8 <= len {
            // SAFETY: Caller verified AVX2 and `dst.len() >= len`; `idx + 8 <= len`
            // keeps both 32-byte unaligned pointer ops strictly in bounds.
            unsafe {
                let dst_ptr = dst.as_ptr().add(idx).cast::<__m256i>().cast_mut();
                let src_ptr = data.as_ptr().add(idx).cast::<__m256i>();
                let cur_v = _mm256_loadu_si256(dst_ptr);
                let want_v = _mm256_loadu_si256(src_ptr);
                let cmp = _mm256_cmpeq_epi32(cur_v, want_v);
                if _mm256_movemask_epi8(cmp) != -1 {
                    _mm256_storeu_si256(dst_ptr, want_v);
                    changed = true;
                }
            }
            idx += 8;
        }

        let rem = &data[idx..len];
        let rem_dst = &dst[idx..len];
        if !rem.is_empty() {
            let (rest_dst, rest) = if (rem_dst.as_ptr() as usize).trailing_zeros() >= 3 {
                (rem_dst, rem)
            } else {
                let slot = &rem_dst[0];
                let want = rem[0] as u32;
                if slot.load(std::sync::atomic::Ordering::Relaxed) != want {
                    slot.store(want, std::sync::atomic::Ordering::Relaxed);
                    changed = true;
                }
                (&rem_dst[1..], &rem[1..])
            };
            let pairs = rest.len() / 2;
            if pairs != 0 {
                let (pair_src, tail_src) = rest.split_at(pairs * 2);
                // SAFETY: `rest_dst.as_ptr()` is 8-byte aligned and `pairs * 2`
                // `AtomicU32` elements (`pairs * 8` bytes) lie inside `rest_dst`.
                let dst64 = unsafe {
                    std::slice::from_raw_parts(
                        rest_dst.as_ptr().cast::<std::sync::atomic::AtomicU64>(),
                        pairs,
                    )
                };
                for (slot, chunk) in dst64.iter().zip(pair_src.chunks_exact(2)) {
                    let want = u64::from(chunk[0] as u32) | (u64::from(chunk[1] as u32) << 32);
                    if slot.load(std::sync::atomic::Ordering::Relaxed) != want {
                        slot.store(want, std::sync::atomic::Ordering::Relaxed);
                        changed = true;
                    }
                }
                if let Some(&last) = tail_src.first() {
                    let slot = &rest_dst[pairs * 2];
                    let want = last as u32;
                    if slot.load(std::sync::atomic::Ordering::Relaxed) != want {
                        slot.store(want, std::sync::atomic::Ordering::Relaxed);
                        changed = true;
                    }
                }
            } else if let Some(&last) = rest.first() {
                let slot = &rest_dst[0];
                let want = last as u32;
                if slot.load(std::sync::atomic::Ordering::Relaxed) != want {
                    slot.store(want, std::sync::atomic::Ordering::Relaxed);
                    changed = true;
                }
            }
        }
        changed
    }

    /// Compares `data` against 4-byte-aligned linear-DRAM backing memory in
    /// `dst` using AVX2 for `len >= 8` (32+ bytes) on x86-64 or relaxed
    /// atomics (64-bit aligned pairs on little-endian when `data.len() >= 2`),
    /// skipping stores on match and returning whether any word changed.
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
    fn compare_and_store_words_le(dst: &[std::sync::atomic::AtomicU32], data: &[i32]) -> bool {
        debug_assert_eq!(dst.len(), data.len());
        let len = data.len().min(dst.len());
        if len == 0 {
            return false;
        }
        if len == 1 {
            let slot = &dst[0];
            let want = (data[0] as u32).to_le();
            if slot.load(std::sync::atomic::Ordering::Relaxed) == want {
                return false;
            }
            slot.store(want, std::sync::atomic::Ordering::Relaxed);
            return true;
        }
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        if len >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support and `dst.len() >= len`.
            return unsafe { Self::compare_and_store_words_le_avx2(&dst[..len], &data[..len]) };
        }
        #[cfg(target_endian = "little")]
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            match len {
                2 => {
                    if (dst.as_ptr() as usize).trailing_zeros() >= 3 {
                        // SAFETY: `dst` is 8-byte aligned and holds 2 `AtomicU32`s (8 bytes).
                        let slot = unsafe { &*dst.as_ptr().cast::<AtomicU64>() };
                        let want = u64::from(data[0] as u32) | (u64::from(data[1] as u32) << 32);
                        if slot.load(Ordering::Relaxed) == want {
                            return false;
                        }
                        slot.store(want, Ordering::Relaxed);
                        return true;
                    }
                    let w0 = data[0] as u32;
                    let w1 = data[1] as u32;
                    let c0 = dst[0].load(Ordering::Relaxed);
                    let c1 = dst[1].load(Ordering::Relaxed);
                    if ((c0 ^ w0) | (c1 ^ w1)) == 0 {
                        return false;
                    }
                    if c0 != w0 {
                        dst[0].store(w0, Ordering::Relaxed);
                    }
                    if c1 != w1 {
                        dst[1].store(w1, Ordering::Relaxed);
                    }
                    return true;
                }
                3 => {
                    if (dst.as_ptr() as usize).trailing_zeros() >= 3 {
                        // SAFETY: `dst` is 8-byte aligned and holds 3 `AtomicU32`s (12 bytes).
                        let d01 = unsafe { &*dst.as_ptr().cast::<AtomicU64>() };
                        let w01 = u64::from(data[0] as u32) | (u64::from(data[1] as u32) << 32);
                        let w2 = data[2] as u32;
                        let c01 = d01.load(Ordering::Relaxed);
                        let c2 = dst[2].load(Ordering::Relaxed);
                        if ((c01 ^ w01) | u64::from(c2 ^ w2)) == 0 {
                            return false;
                        }
                        if c01 != w01 {
                            d01.store(w01, Ordering::Relaxed);
                        }
                        if c2 != w2 {
                            dst[2].store(w2, Ordering::Relaxed);
                        }
                        return true;
                    }
                    // SAFETY: `dst` is 4-byte aligned and not 8-byte aligned, so `dst[1..3]`
                    // starts on an 8-byte boundary and spans 8 bytes within `dst`.
                    let d12 = unsafe { &*dst.as_ptr().add(1).cast::<AtomicU64>() };
                    let w0 = data[0] as u32;
                    let w12 = u64::from(data[1] as u32) | (u64::from(data[2] as u32) << 32);
                    let c0 = dst[0].load(Ordering::Relaxed);
                    let c12 = d12.load(Ordering::Relaxed);
                    if (u64::from(c0 ^ w0) | (c12 ^ w12)) == 0 {
                        return false;
                    }
                    if c0 != w0 {
                        dst[0].store(w0, Ordering::Relaxed);
                    }
                    if c12 != w12 {
                        d12.store(w12, Ordering::Relaxed);
                    }
                    return true;
                }
                4 => {
                    if (dst.as_ptr() as usize).trailing_zeros() >= 3 {
                        // SAFETY: `dst` is 8-byte aligned and holds 4 `AtomicU32`s (16 bytes).
                        let (d0, d1) = unsafe {
                            let p = dst.as_ptr().cast::<AtomicU64>();
                            (&*p, &*p.add(1))
                        };
                        let w0 = u64::from(data[0] as u32) | (u64::from(data[1] as u32) << 32);
                        let w1 = u64::from(data[2] as u32) | (u64::from(data[3] as u32) << 32);
                        let c0 = d0.load(Ordering::Relaxed);
                        let c1 = d1.load(Ordering::Relaxed);
                        if ((c0 ^ w0) | (c1 ^ w1)) == 0 {
                            return false;
                        }
                        if c0 != w0 {
                            d0.store(w0, Ordering::Relaxed);
                        }
                        if c1 != w1 {
                            d1.store(w1, Ordering::Relaxed);
                        }
                        return true;
                    }
                    // SAFETY: `dst` is 4-byte aligned and not 8-byte aligned, so `dst[1..3]`
                    // starts on an 8-byte boundary and spans 8 bytes within `dst`.
                    let d12 = unsafe { &*dst.as_ptr().add(1).cast::<AtomicU64>() };
                    let w0 = data[0] as u32;
                    let w12 = u64::from(data[1] as u32) | (u64::from(data[2] as u32) << 32);
                    let w3 = data[3] as u32;
                    let c0 = dst[0].load(Ordering::Relaxed);
                    let c12 = d12.load(Ordering::Relaxed);
                    let c3 = dst[3].load(Ordering::Relaxed);
                    if (u64::from((c0 ^ w0) | (c3 ^ w3)) | (c12 ^ w12)) == 0 {
                        return false;
                    }
                    if c0 != w0 {
                        dst[0].store(w0, Ordering::Relaxed);
                    }
                    if c12 != w12 {
                        d12.store(w12, Ordering::Relaxed);
                    }
                    if c3 != w3 {
                        dst[3].store(w3, Ordering::Relaxed);
                    }
                    return true;
                }
                _ => {}
            }
            let mut changed = false;
            let (rest_dst, rest) = if (dst.as_ptr() as usize).trailing_zeros() >= 3 {
                (&dst[..len], &data[..len])
            } else {
                let slot = &dst[0];
                let want = data[0] as u32;
                if slot.load(Ordering::Relaxed) != want {
                    slot.store(want, Ordering::Relaxed);
                    changed = true;
                }
                (&dst[1..len], &data[1..len])
            };
            let pairs = rest.len() / 2;
            if pairs != 0 {
                let (pair_src, tail_src) = rest.split_at(pairs * 2);
                // SAFETY: `rest_dst.as_ptr()` is 8-byte aligned and `pairs * 2`
                // `AtomicU32` elements (`pairs * 8` bytes) lie inside `rest_dst`.
                let dst64 = unsafe {
                    std::slice::from_raw_parts(rest_dst.as_ptr().cast::<AtomicU64>(), pairs)
                };
                for (slot, chunk) in dst64.iter().zip(pair_src.chunks_exact(2)) {
                    let want = u64::from(chunk[0] as u32) | (u64::from(chunk[1] as u32) << 32);
                    if slot.load(Ordering::Relaxed) != want {
                        slot.store(want, Ordering::Relaxed);
                        changed = true;
                    }
                }
                if let Some(&last) = tail_src.first() {
                    let slot = &rest_dst[pairs * 2];
                    let want = last as u32;
                    if slot.load(Ordering::Relaxed) != want {
                        slot.store(want, Ordering::Relaxed);
                        changed = true;
                    }
                }
                return changed;
            }
            if let Some(&last) = rest.first() {
                let slot = &rest_dst[0];
                let want = last as u32;
                if slot.load(Ordering::Relaxed) != want {
                    slot.store(want, Ordering::Relaxed);
                    changed = true;
                }
            }
            changed
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut any = false;
            for (slot, &w) in dst[..len].iter().zip(&data[..len]) {
                let want = (w as u32).to_le();
                if slot.load(std::sync::atomic::Ordering::Relaxed) != want {
                    slot.store(want, std::sync::atomic::Ordering::Relaxed);
                    any = true;
                }
            }
            any
        }
    }

    /// Resolves `va_page` from the 16-way MRU `hot_pages` cache and verifies
    /// live `!buf.is_modified(pa_page, 0x1000)` once for the page.
    #[inline]
    fn resolve_hot_page(
        &mut self,
        va_page: u64,
        remap_gen: u64,
        tex_gen: u64,
        cur_buf_gen: u64,
    ) -> Option<ActiveHotUboPage> {
        let slot_idx = if self.hot_pages[0].va_page == va_page
            && self.hot_pages[0].remap_gen == remap_gen
            && self.hot_pages[0].no_tex_gen == tex_gen
            && self.hot_pages[0].buf_gen == cur_buf_gen
            && self.hot_pages[0].host_page_ptr != 0
        {
            0
        } else {
            let mut found = HOT_UBO_PAGES;
            for i in 1..HOT_UBO_PAGES {
                let hp = &self.hot_pages[i];
                if hp.va_page == va_page
                    && hp.remap_gen == remap_gen
                    && hp.no_tex_gen == tex_gen
                    && hp.buf_gen == cur_buf_gen
                    && hp.host_page_ptr != 0
                {
                    found = i;
                    break;
                }
            }
            if found == HOT_UBO_PAGES {
                return None;
            }
            self.hot_pages[..=found].rotate_right(1);
            0
        };
        let hp = &self.hot_pages[slot_idx];
        let buf = hp.enclosing_buf.as_ref()?;
        if buf.is_modified(hp.pa_page, 0x1000) {
            return None;
        }
        Some(ActiveHotUboPage {
            va_page,
            pa_page: hp.pa_page,
            host_page_ptr: hp.host_page_ptr,
            buf_start: hp.buf_start,
            buf_end: hp.buf_end,
            buf_gen: cur_buf_gen,
            pending_slot: usize::MAX,
        })
    }

    /// Resolves `va_page` from `hot_pages` for callers that hoist `active`
    /// validation and defer `pending_dirty` widening across a same-page run.
    #[inline]
    pub(crate) fn resolve_active_hot_page(
        &mut self,
        va_page: u64,
        remap_gen: u64,
        tex_gen: u64,
        cur_buf_gen: u64,
    ) -> Option<ActiveHotUboPage> {
        self.resolve_hot_page(va_page, remap_gen, tex_gen, cur_buf_gen)
    }

    /// Returns `true` when `active`'s enclosing hot UBO buffer is still live
    /// and unmodified on the GPU, letting non-UBO split draws preserve
    /// `active_ubo_page` safely across draws.
    #[inline]
    #[must_use]
    pub(crate) fn is_active_hot_page_unmodified(&self, active: &ActiveHotUboPage) -> bool {
        if active.va_page == u64::MAX {
            return true;
        }
        if self.hot_pages[0].va_page == active.va_page
            && self.hot_pages[0].buf_gen == active.buf_gen
        {
            return self.hot_pages[0]
                .enclosing_buf
                .as_ref()
                .is_some_and(|b| !b.is_modified(active.pa_page, 0x1000));
        }
        for hp in &self.hot_pages[1..] {
            if hp.va_page == active.va_page && hp.buf_gen == active.buf_gen {
                return hp
                    .enclosing_buf
                    .as_ref()
                    .is_some_and(|b| !b.is_modified(active.pa_page, 0x1000));
            }
        }
        false
    }

    /// Writes a single 4-byte-aligned word into a pre-validated [`ActiveHotUboPage`]
    /// at byte offset `off` (`<= 0xFFC`), returning `true` if the word changed.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn write_immd_word_active(
        &mut self,
        active: &ActiveHotUboPage,
        off: usize,
        val: i32,
        diag: bool,
    ) -> bool {
        debug_assert!((off & 3) == 0 && off <= 0xFFC);
        // SAFETY: `active.host_page_ptr` was validated 4-byte aligned with a
        // full 4 KiB page inside the linear DRAM backing view, and
        // `(off & 3) == 0 && off <= 0xFFC`.
        let slot =
            unsafe { &*((active.host_page_ptr + off) as *const std::sync::atomic::AtomicU32) };
        let want = (val as u32).to_le();
        if diag {
            let sample = self.diag_local.next_is_sample();
            let t_write = sample.then(std::time::Instant::now);
            let changed = if slot.load(std::sync::atomic::Ordering::Relaxed) == want {
                false
            } else {
                slot.store(want, std::sync::atomic::Ordering::Relaxed);
                true
            };
            if let Some(t) = t_write {
                ubo_diag::record_write_ns_sampled(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
            self.diag_local.record_l0_hot(1, changed);
            changed
        } else if slot.load(std::sync::atomic::Ordering::Relaxed) == want {
            false
        } else {
            slot.store(want, std::sync::atomic::Ordering::Relaxed);
            true
        }
    }

    /// Writes `data` (`1..=64` words) into a pre-validated [`ActiveHotUboPage`]
    /// at 4-byte-aligned byte offset `off` (`off + data.len() * 4 <= 0x1000`),
    /// returning `true` if any word changed.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn write_bulk_active(
        &mut self,
        active: &ActiveHotUboPage,
        off: usize,
        data: &[i32],
        diag: bool,
    ) -> bool {
        let len = data.len();
        debug_assert!((off & 3) == 0 && off + len * 4 <= 0x1000);
        let sample = diag && self.diag_local.next_is_sample();
        let t_write = sample.then(std::time::Instant::now);
        let word_off = off >> 2;
        // SAFETY: `active.host_page_ptr` was validated 4-byte aligned with a
        // full 4 KiB page inside the linear DRAM backing view, and
        // `word_off + len <= 0x400`.
        let page = unsafe {
            std::slice::from_raw_parts(
                active.host_page_ptr as *const std::sync::atomic::AtomicU32,
                0x400,
            )
        };
        let changed = Self::compare_and_store_words_le(&page[word_off..word_off + len], data);
        if let Some(t) = t_write {
            ubo_diag::record_write_ns_sampled(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        if diag {
            self.diag_local.record_l0_hot(len as u64, changed);
        }
        changed
    }

    /// Merges a run-deferred dirty physical span `[pa_start, pa_end)` belonging
    /// to `active` into `self.pending_dirty` once at page-switch or run-exit.
    #[inline]
    pub(crate) fn record_active_dirty_span(
        &mut self,
        pa_start: u64,
        pa_end: u64,
        buf_removal_gen: &mut u64,
        buffer_cache: &mut BufferCache,
        active: &mut ActiveHotUboPage,
    ) {
        let cur_buf_gen = *buf_removal_gen;
        let slot_idx = active.pending_slot;
        if slot_idx < self.pending_dirty_len {
            let slot = &mut self.pending_dirty[slot_idx];
            if (slot.pa_start ^ pa_start) < 0x1000
                && slot.bound_gen == cur_buf_gen
                && pa_start >= slot.bound_start
                && pa_end <= slot.bound_end
            {
                if pa_start < slot.pa_start {
                    slot.pa_start = pa_start;
                }
                if pa_end > slot.pa_end {
                    slot.pa_end = pa_end;
                }
                if slot.gpu_page != active.va_page {
                    slot.gpu_page = u64::MAX;
                }
                return;
            }
        }
        self.record_direct_dirty_l0_hot(
            pa_start,
            pa_end,
            active.va_page,
            active.buf_start,
            active.buf_end,
            buf_removal_gen,
            buffer_cache,
        );
        active.pending_slot = if *buf_removal_gen == cur_buf_gen {
            0
        } else {
            usize::MAX
        };
    }

    /// Zero-closure L0 hot fast path with a run-local [`ActiveHotUboPage`].
    ///
    /// Consecutive UBO update packets on the same 4 KiB page bypass `hot_pages`
    /// search, `Arc` deref, `buf.is_modified(Acquire)`, and `pending_dirty`
    /// linear search/rotation completely.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn try_update_bulk_l0_hot_with_active(
        &mut self,
        address: u64,
        data: &[i32],
        remap_gen: u64,
        buf_removal_gen: &mut u64,
        tex_gen: u64,
        buffer_cache: &mut BufferCache,
        active: &mut ActiveHotUboPage,
    ) -> Option<i32> {
        let len = data.len();
        if len == 0 || len > 64 || self.ub_follow_up_address != 0 || (address & 3) != 0 {
            return None;
        }
        let size = (len as u64) * 4;
        if (address ^ address.wrapping_add(size - 1)) >= 0x1000 {
            return None;
        }
        let va_page = address & !0xFFF;
        let cur_buf_gen = *buf_removal_gen;
        let (pa_page, host_page_ptr, buf_start, buf_end) =
            if active.va_page == va_page && active.buf_gen == cur_buf_gen {
                (
                    active.pa_page,
                    active.host_page_ptr,
                    active.buf_start,
                    active.buf_end,
                )
            } else {
                let hp = self.resolve_hot_page(va_page, remap_gen, tex_gen, cur_buf_gen)?;
                *active = hp;
                (hp.pa_page, hp.host_page_ptr, hp.buf_start, hp.buf_end)
            };
        let diag = ubo_diag::enabled();
        let sample = diag && self.diag_local.next_is_sample();
        let t_write = sample.then(std::time::Instant::now);
        let off = (address & 0xFFF) as usize;
        let word_off = off >> 2;
        // SAFETY: `host_page_ptr` was validated 4-byte aligned with a full
        // 4 KiB page inside the linear DRAM backing view, `off` is 4-byte
        // aligned, and `word_off + len <= 0x400`.
        let page = unsafe {
            std::slice::from_raw_parts(host_page_ptr as *const std::sync::atomic::AtomicU32, 0x400)
        };
        let changed = Self::compare_and_store_words_le(&page[word_off..word_off + len], data);
        if let Some(t) = t_write {
            ubo_diag::record_write_ns_sampled(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        if diag {
            self.diag_local.record_l0_hot(len as u64, changed);
        }
        if changed {
            let pa = pa_page | (off as u64);
            let end = pa + size;
            let slot_idx = active.pending_slot;
            if slot_idx < self.pending_dirty_len {
                let slot = &mut self.pending_dirty[slot_idx];
                if (slot.pa_start ^ pa) < 0x1000
                    && slot.bound_gen == cur_buf_gen
                    && pa >= slot.bound_start
                    && end <= slot.bound_end
                {
                    if pa < slot.pa_start {
                        slot.pa_start = pa;
                    }
                    if end > slot.pa_end {
                        slot.pa_end = end;
                    }
                    if slot.gpu_page != va_page {
                        slot.gpu_page = u64::MAX;
                    }
                    return Some((len as i32) * 4);
                }
            }
            self.record_direct_dirty_l0_hot(
                pa,
                end,
                va_page,
                buf_start,
                buf_end,
                buf_removal_gen,
                buffer_cache,
            );
            active.pending_slot = if *buf_removal_gen == cur_buf_gen {
                0
            } else {
                usize::MAX
            };
        }
        Some((len as i32) * 4)
    }

    /// Ultra-tight 1-word `ImmdDataMethod` specialization of
    /// [`Self::try_update_bulk_l0_hot_with_active`]: caller hoists
    /// `!self.has_staged_data()` and `diag = ubo_diag::enabled()` outside the
    /// run loop; a single 4-byte-aligned word cannot cross a 4 KiB page boundary
    /// and exits immediately on `AtomicU32::load(Relaxed) == want`.
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    #[allow(dead_code)]
    pub(crate) fn try_update_immd_word_l0_hot_with_active(
        &mut self,
        address: u64,
        val: i32,
        remap_gen: u64,
        buf_removal_gen: &mut u64,
        tex_gen: u64,
        buffer_cache: &mut BufferCache,
        active: &mut ActiveHotUboPage,
        diag: bool,
    ) -> bool {
        debug_assert_eq!(self.ub_follow_up_address, 0);
        if (address & 3) != 0 {
            return false;
        }
        let va_page = address & !0xFFF;
        let cur_buf_gen = *buf_removal_gen;
        let (pa_page, host_page_ptr, buf_start, buf_end) = if active.va_page == va_page
            && active.buf_gen == cur_buf_gen
        {
            (
                active.pa_page,
                active.host_page_ptr,
                active.buf_start,
                active.buf_end,
            )
        } else {
            let Some(hp) = self.resolve_hot_page(va_page, remap_gen, tex_gen, cur_buf_gen) else {
                return false;
            };
            *active = hp;
            (hp.pa_page, hp.host_page_ptr, hp.buf_start, hp.buf_end)
        };
        let off = (address & 0xFFF) as usize;
        // SAFETY: `host_page_ptr` was validated 4-byte aligned with a full
        // 4 KiB page inside the linear DRAM backing view, and `(off & 3) == 0`
        // with `off <= 0xFFC`.
        let slot = unsafe { &*((host_page_ptr + off) as *const std::sync::atomic::AtomicU32) };
        let want = (val as u32).to_le();
        if diag {
            let sample = self.diag_local.next_is_sample();
            let t_write = sample.then(std::time::Instant::now);
            let changed = if slot.load(std::sync::atomic::Ordering::Relaxed) == want {
                false
            } else {
                slot.store(want, std::sync::atomic::Ordering::Relaxed);
                true
            };
            if let Some(t) = t_write {
                ubo_diag::record_write_ns_sampled(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
            self.diag_local.record_l0_hot(1, changed);
            if !changed {
                return true;
            }
        } else {
            if slot.load(std::sync::atomic::Ordering::Relaxed) == want {
                return true;
            }
            slot.store(want, std::sync::atomic::Ordering::Relaxed);
        }
        let pa = pa_page | (off as u64);
        let end = pa + 4;
        let slot_idx = active.pending_slot;
        if slot_idx < self.pending_dirty_len {
            let slot = &mut self.pending_dirty[slot_idx];
            if (slot.pa_start ^ pa) < 0x1000
                && slot.bound_gen == cur_buf_gen
                && pa >= slot.bound_start
                && end <= slot.bound_end
            {
                if pa < slot.pa_start {
                    slot.pa_start = pa;
                }
                if end > slot.pa_end {
                    slot.pa_end = end;
                }
                if slot.gpu_page != va_page {
                    slot.gpu_page = u64::MAX;
                }
                return true;
            }
        }
        self.record_direct_dirty_l0_hot(
            pa,
            end,
            va_page,
            buf_start,
            buf_end,
            buf_removal_gen,
            buffer_cache,
        );
        active.pending_slot = if *buf_removal_gen == cur_buf_gen {
            0
        } else {
            usize::MAX
        };
        true
    }

    /// Zero-closure 16-way L0 hot fast path for single-page non-replay inline
    /// UBO writes with hoisted `(remap_gen, buf_removal_gen, tex_gen)`.
    ///
    /// Validates GPU modification live via `enclosing_buf.is_modified(pa_page, 0x1000)`
    /// (single `AtomicBool::load(Acquire)`), surviving across arbitrary draws
    /// and alternating per-stage UBO pages with zero per-draw invalidation.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn try_update_bulk_l0_hot_hoisted(
        &mut self,
        address: u64,
        data: &[i32],
        remap_gen: u64,
        buf_removal_gen: &mut u64,
        tex_gen: u64,
        buffer_cache: &mut BufferCache,
    ) -> Option<i32> {
        let mut active = ActiveHotUboPage::EMPTY;
        self.try_update_bulk_l0_hot_with_active(
            address,
            data,
            remap_gen,
            buf_removal_gen,
            tex_gen,
            buffer_cache,
            &mut active,
        )
    }

    /// Convenience wrapper over [`Self::try_update_bulk_l0_hot_hoisted`] for
    /// single-packet call sites without pre-hoisted generations.
    #[inline]
    pub(crate) fn try_update_bulk_l0_hot(
        &mut self,
        address: u64,
        data: &[i32],
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
        tex_gen: u64,
    ) -> Option<i32> {
        let remap_gen = memory_manager.remap_generation();
        let mut buf_removal_gen = buffer_cache.removal_generation();
        self.try_update_bulk_l0_hot_hoisted(
            address,
            data,
            remap_gen,
            &mut buf_removal_gen,
            tex_gen,
            buffer_cache,
        )
    }

    /// Direct atomic compare-and-store against the unprotected linear DRAM
    /// backing view for a single-page, 4-byte-aligned inline UBO write when:
    /// - `no_tex_overlap` is verified for `pa_page` at the current `TextureCache`
    ///   generation (no read-tracked texture can live on this page), and
    /// - either `page_no_mod` is already proven for the whole 4 KiB page or
    ///   `!buffer_cache.is_range_modified(pa, byte_len)`.
    ///
    /// Returns `Some(changed)` on success (leaving the caller to coalesce
    /// `guest_writes` + `force_dirty_ubo_inline` when `changed == true`), or
    /// `None` if fallback is required.
    #[inline]
    fn try_write_words_backing_direct(
        backing_mm_id: &mut u64,
        backing_host: &mut Option<(usize, usize)>,
        pa: u64,
        words: &[i32],
        no_tex_overlap: bool,
        cached_host_page_ptr: usize,
        page_no_mod: bool,
        memory_manager: &MemoryManager,
        buffer_cache: &BufferCache,
        diag: bool,
        sample: bool,
    ) -> Option<bool> {
        if !no_tex_overlap || (pa & 3) != 0 {
            return None;
        }
        let byte_len = words.len() * 4;
        let byte_len_u64 = byte_len as u64;
        let t_write = sample.then(std::time::Instant::now);
        // If any buffer has GPU-modified bytes in `[pa, pa + byte_len)`, fall
        // back so `OverwriteScope` + `write_with_redundancy_check` runs the
        // buffer-overwrite handshake and forces the range dirty even when guest
        // RAM already matches `words`.
        if !page_no_mod && buffer_cache.is_range_modified(pa, byte_len_u64) {
            return None;
        }
        let dst = if cached_host_page_ptr == 0 {
            let mm_id = memory_manager.id();
            if *backing_mm_id != mm_id {
                *backing_mm_id = mm_id;
                *backing_host = memory_manager.physical().backing_host_info();
            }
            let (base, backing_size) = (*backing_host)?;
            if base == 0 || (base & 3) != 0 {
                return None;
            }
            let backing_pa = memory_manager.physical().translate_to_backing_pa(pa)?;
            let offset = usize::try_from(backing_pa).ok()?;
            if (offset & 3) != 0 || offset.checked_add(byte_len)? > backing_size {
                return None;
            }
            let word_off = offset >> 2;
            // SAFETY: `base` is 4-byte aligned and covers `backing_size` bytes
            // inside the mapped unprotected linear DRAM backing view alive for
            // the lifetime of `memory_manager`. Concurrent guest CPU accesses
            // use relaxed atomics on the same DRAM backing.
            let backing = unsafe {
                std::slice::from_raw_parts(
                    base as *const std::sync::atomic::AtomicU32,
                    backing_size >> 2,
                )
            };
            &backing[word_off..word_off + words.len()]
        } else {
            let word_off = ((pa & 0xFFF) as usize) >> 2;
            // SAFETY: `cached_host_page_ptr` was validated 4-byte aligned with a
            // full 4 KiB page inside the mapped unprotected linear DRAM backing
            // view alive for the lifetime of `memory_manager`. Concurrent guest
            // CPU accesses use relaxed atomics on the same DRAM backing.
            let page = unsafe {
                std::slice::from_raw_parts(
                    cached_host_page_ptr as *const std::sync::atomic::AtomicU32,
                    0x400,
                )
            };
            &page[word_off..word_off + words.len()]
        };
        let changed = Self::compare_and_store_words_le(dst, words);
        if let Some(t) = t_write {
            ubo_diag::record_write_ns_sampled(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        if diag {
            ubo_diag::record_outcome(changed);
            ubo_diag::record_path(true);
        }
        Some(changed)
    }

    /// Fallback single-page write using `PhysicalMemoryOps::write_with_redundancy_check`
    /// when direct linear DRAM backing access cannot be proven safe (texture
    /// overlap, GPU-modified buffer, unaligned offset, or mock memory backend).
    fn write_same_page_fallback(
        guest_writes: &GuestWriteJournal,
        pa: u64,
        words: &[i32],
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
        diag: bool,
        sample: bool,
    ) {
        let byte_len = words.len() * 4;
        let byte_len_u64 = byte_len as u64;
        // SAFETY: `words` are initialized `i32`s; byte view matches guest layout.
        let data = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), byte_len) };
        let t_write = sample.then(std::time::Instant::now);
        // Sample `is_range_modified` ahead of `write_with_redundancy_check`:
        // `OverwriteScope` inside `write_with_redundancy_check` may clear a
        // buffer's modified range via `host_access_needs_flush` while guest RAM
        // already matches `data`.
        let was_modified = buffer_cache.is_range_modified(pa, byte_len_u64);
        let changed = memory_manager
            .physical()
            .write_with_redundancy_check(pa, data)
            || was_modified;
        if changed {
            guest_writes.record(pa, byte_len_u64);
        }
        if let Some(t) = t_write {
            ubo_diag::record_write_ns_sampled(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        if diag {
            ubo_diag::record_outcome(changed);
            ubo_diag::record_path(false);
        }
        if changed {
            let t_dirty =
                (sample || (diag && ubo_diag::begin_dirty_flush())).then(std::time::Instant::now);
            if !buffer_cache.force_dirty_ubo_inline(pa, byte_len_u64) {
                // Shaders that read guest RAM by address need a buffer as well:
                // only updates of that are ordered with the draws around them.
                buffer_cache.create_buffer(pa, byte_len_u64, BufferStage::Internal);
                buffer_cache.force_dirty_ubo_inline(pa, byte_len_u64);
            }
            if let Some(t) = t_dirty {
                ubo_diag::record_dirty_ns_sampled(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        }
    }

    /// Out-of-line slow path for [`flush_ubo_dirty`](Self::flush_ubo_dirty)
    /// when buffered inline UBO words exist.
    #[inline(never)]
    fn flush_ubo_dirty_inner(
        &mut self,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.flush_ubo_dirty_inner_with_tex(memory_manager, buffer_cache, None);
    }

    /// Core implementation of [`flush_ubo_dirty_inner`](Self::flush_ubo_dirty_inner),
    /// taking an optional `(tex_gen, has_tex_overlap)` check for the linear
    /// DRAM backing fast path.
    #[inline(never)]
    fn flush_ubo_dirty_inner_with_tex(
        &mut self,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
        tex_check: Option<(u64, &mut dyn FnMut(u64) -> bool)>,
    ) {
        if self.pending_dirty_len != 0 {
            self.flush_pending_inline_dirty(buffer_cache);
        }
        let start_gpu_va = self.ub_follow_up_address - self.ub_byte_count;
        let words = &self.ub_data[..self.ub_index];

        let same_page = (start_gpu_va ^ self.ub_follow_up_address.saturating_sub(1)) < 0x1000;
        let diag = ubo_diag::enabled();
        let sample = diag && ubo_diag::begin_flush(self.ub_byte_count >> 2, same_page, false);
        if same_page {
            let pa = self.ub_begin_cpu_address;
            if pa != PTE_UNMAPPED {
                let no_tex_overlap = if let Some((tex_gen, has_tex_overlap)) = tex_check {
                    if self.ub_begin_no_tex_gen == tex_gen {
                        true
                    } else if has_tex_overlap(pa & !0xFFF) {
                        false
                    } else {
                        self.ub_begin_no_tex_gen = tex_gen;
                        true
                    }
                } else {
                    false
                };
                if let Some(changed) = Self::try_write_words_backing_direct(
                    &mut self.backing_mm_id,
                    &mut self.backing_host,
                    pa,
                    words,
                    no_tex_overlap,
                    0,
                    false,
                    memory_manager,
                    buffer_cache,
                    diag,
                    sample,
                ) {
                    if changed {
                        let byte_len_u64 = self.ub_byte_count;
                        self.guest_writes.record(pa, byte_len_u64);
                        let t_dirty = (sample || (diag && ubo_diag::begin_dirty_flush()))
                            .then(std::time::Instant::now);
                        if !buffer_cache.force_dirty_ubo_inline(pa, byte_len_u64) {
                            buffer_cache.create_buffer(pa, byte_len_u64, BufferStage::Internal);
                            buffer_cache.force_dirty_ubo_inline(pa, byte_len_u64);
                        }
                        if let Some(t) = t_dirty {
                            ubo_diag::record_dirty_ns_sampled(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                    }
                } else {
                    Self::write_same_page_fallback(
                        &self.guest_writes,
                        pa,
                        words,
                        memory_manager,
                        buffer_cache,
                        diag,
                        sample,
                    );
                }
            }
        } else {
            // SAFETY: `words` are initialized `i32`s.
            let data = unsafe {
                std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), self.ub_byte_count as usize)
            };
            let t_write = sample.then(std::time::Instant::now);
            // Multi-page inline UBO write: translate once and write/record
            // each physical sub-range independently in case adjacent GPU pages
            // are non-contiguous.
            let regions = memory_manager.get_physical_regions(start_gpu_va, self.ub_byte_count);
            let mut offset = 0usize;
            let mut any_changed = false;
            for i in 0..regions.count() {
                let sub = regions.get_sub_range(i);
                let len = sub.size() as usize;
                if sub.address() != PTE_UNMAPPED && len > 0 {
                    let was_modified = buffer_cache.is_range_modified(sub.address(), sub.size());
                    if memory_manager
                        .physical()
                        .write_with_redundancy_check(sub.address(), &data[offset..offset + len])
                        || was_modified
                    {
                        self.guest_writes.record(sub.address(), sub.size());
                        any_changed = true;
                    }
                }
                offset += len;
            }
            if let Some(t) = t_write {
                ubo_diag::record_write_ns_sampled(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
            if diag {
                ubo_diag::record_outcome(any_changed);
                ubo_diag::record_path(false);
            }
            if any_changed {
                let t_dirty = (sample || (diag && ubo_diag::begin_dirty_flush()))
                    .then(std::time::Instant::now);
                buffer_cache.force_dirty_ubo_inline_gpu_va(
                    memory_manager,
                    start_gpu_va,
                    self.ub_byte_count,
                );
                if let Some(t) = t_dirty {
                    ubo_diag::record_dirty_ns_sampled(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
        }

        self.ub_follow_up_address = 0;
        self.ub_begin_no_tex_gen = u64::MAX;
        self.ub_index = 0;
    }

    /// Updates the uniform buffer data with a single inline data word at an
    /// already-computed GPU virtual `address`.
    #[inline]
    pub fn update_at(
        &mut self,
        address: u64,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) -> i32 {
        self.update_at_with_tex(address, argument, memory_manager, buffer_cache, None)
    }

    /// Like [`Self::update_at`], passing an optional `(tex_gen, has_tex_overlap)`
    /// probe so flushes can take the linear DRAM backing-view fast path.
    #[inline]
    pub(crate) fn update_at_with_tex(
        &mut self,
        address: u64,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
        mut tex_check: Option<(u64, &mut dyn FnMut(u64) -> bool)>,
    ) -> i32 {
        if self.ub_follow_up_address != address || self.ub_index == self.ub_data.len() {
            if self.pending_dirty_len != 0 {
                self.flush_pending_inline_dirty(buffer_cache);
            }
            if self.ub_follow_up_address != 0 {
                if let Some((g, ref mut f)) = tex_check {
                    let mut fwd = |pa: u64| f(pa);
                    self.flush_ubo_dirty_inner_with_tex(
                        memory_manager,
                        buffer_cache,
                        Some((g, &mut fwd)),
                    );
                } else {
                    self.flush_ubo_dirty_inner_with_tex(memory_manager, buffer_cache, None);
                }
            }

            self.ub_byte_count = 0;
            let tex_gen = tex_check.as_ref().map_or(u64::MAX, |t| t.0);
            let (pa, no_tex, _, _) =
                self.translate_cached_with_tex(memory_manager, address, tex_check);
            self.ub_begin_cpu_address = pa;
            self.ub_begin_no_tex_gen = if no_tex { tex_gen } else { u64::MAX };
        }

        self.ub_data[self.ub_index] = argument;
        self.ub_index += 1;

        self.ub_follow_up_address = address + 4;
        self.ub_byte_count += 4;

        4
    }

    /// Direct fast path for a non-replay inline UBO bulk packet (`OneInc`,
    /// `Inc`, `NonInc`): when `data` fits in a single 4 KiB page (`<= 64`
    /// words) and does not continue an already-buffered contiguous batch,
    /// writes directly through the linear DRAM backing view without copying
    /// into `self.ub_data` and coalesces `force_dirty_ubo_inline` across
    /// same-page writes.
    #[inline]
    pub(crate) fn update_bulk_direct(
        &mut self,
        address: u64,
        data: &[i32],
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
        mut tex_check: Option<(u64, &mut dyn FnMut(u64) -> bool)>,
    ) -> i32 {
        let len = data.len();
        if len == 0 {
            return 0;
        }
        let size = (len as u64) * 4;
        if len <= 64
            && self.ub_follow_up_address != address
            && (address ^ address.wrapping_add(size - 1)) < 0x1000
        {
            if self.ub_follow_up_address != 0 {
                if let Some((g, ref mut f)) = tex_check {
                    let mut fwd = |pa: u64| f(pa);
                    self.flush_ubo_dirty_inner_with_tex(
                        memory_manager,
                        buffer_cache,
                        Some((g, &mut fwd)),
                    );
                } else {
                    self.flush_ubo_dirty_inner_with_tex(memory_manager, buffer_cache, None);
                }
            }
            let tex_gen = tex_check.as_ref().map_or(u64::MAX, |t| t.0);
            let (pa, no_tex_overlap, host_page_ptr, remap_gen) =
                self.translate_cached_with_tex(memory_manager, address, tex_check);
            if pa != PTE_UNMAPPED {
                let va_page = address & !0xFFF;
                let pa_page = pa & !0xFFF;
                let cur_removal_gen = buffer_cache.removal_generation();
                self.clear_stale_hot_bufs(cur_removal_gen);
                let mut page_no_mod = false;
                if no_tex_overlap && host_page_ptr != 0 {
                    if let Some(buf) = buffer_cache
                        .find_buffer_arc(pa_page, 0x1000)
                        .filter(|b| b.fully_contains(pa_page, 0x1000))
                    {
                        let unmodified = !buf.is_modified(pa_page, 0x1000);
                        self.promote_hot_page(
                            va_page,
                            pa_page,
                            remap_gen,
                            tex_gen,
                            host_page_ptr,
                            cur_removal_gen,
                            buf,
                        );
                        page_no_mod = unmodified;
                    } else if !buffer_cache.is_range_modified(pa_page, 0x1000) {
                        page_no_mod = true;
                    }
                }
                let diag = ubo_diag::enabled();
                let sample = diag && ubo_diag::begin_flush(len as u64, true, true);
                if let Some(changed) = Self::try_write_words_backing_direct(
                    &mut self.backing_mm_id,
                    &mut self.backing_host,
                    pa,
                    data,
                    no_tex_overlap,
                    host_page_ptr,
                    page_no_mod,
                    memory_manager,
                    buffer_cache,
                    diag,
                    sample,
                ) {
                    if changed {
                        self.record_direct_dirty(pa, size, va_page, page_no_mod, buffer_cache);
                    }
                } else {
                    if self.pending_dirty_len != 0 {
                        self.flush_pending_inline_dirty(buffer_cache);
                    }
                    Self::write_same_page_fallback(
                        &self.guest_writes,
                        pa,
                        data,
                        memory_manager,
                        buffer_cache,
                        diag,
                        sample,
                    );
                }
            }
            return (len as i32) * 4;
        }
        self.update_bulk_at(address, data, memory_manager, buffer_cache)
    }

    /// Updates the uniform buffer data with a single inline data word.
    ///
    /// Returns the number of bytes written (always 4), which the caller
    /// must add to `UniformBufferState.offset` in the device state.
    pub fn update(
        &mut self,
        argument: i32,
        uniform_buffer: &UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) -> i32 {
        let address = uniform_buffer.address.pack() + u64::from(uniform_buffer.offset as u32);
        self.update_at(address, argument, memory_manager, buffer_cache)
    }

    /// Updates the uniform buffer data with multiple inline data words at an
    /// already-computed GPU virtual `address`.
    #[inline]
    pub fn update_bulk_at(
        &mut self,
        mut address: u64,
        data: &[i32],
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) -> i32 {
        let len = data.len();
        if len == 0 {
            return 0;
        }
        if self.pending_dirty_len != 0 {
            self.flush_pending_inline_dirty(buffer_cache);
        }
        if len <= UNIFORM_DATA_CACHE_SIZE {
            let size = (len as u64) * 4;
            if self.ub_follow_up_address != address || self.ub_index + len > UNIFORM_DATA_CACHE_SIZE
            {
                self.flush_ubo_dirty(memory_manager, buffer_cache);

                self.ub_byte_count = 0;
                self.ub_begin_cpu_address = self.translate_cached(memory_manager, address);
                self.ub_begin_no_tex_gen = u64::MAX;
            }

            self.ub_data[self.ub_index..self.ub_index + len].copy_from_slice(data);
            self.ub_index += len;

            self.ub_follow_up_address = address + size;
            self.ub_byte_count += size;
            return (len as i32) * 4;
        }

        let mut remaining = data;

        while !remaining.is_empty() {
            let chunk_len = remaining.len().min(self.ub_data.len());
            let chunk = &remaining[..chunk_len];
            let size = (chunk_len as u64) * 4;

            if self.ub_follow_up_address != address
                || self.ub_index + chunk_len > self.ub_data.len()
            {
                self.flush_ubo_dirty(memory_manager, buffer_cache);

                self.ub_byte_count = 0;
                self.ub_begin_cpu_address = self.translate_cached(memory_manager, address);
                self.ub_begin_no_tex_gen = u64::MAX;
            }

            self.ub_data[self.ub_index..self.ub_index + chunk_len].copy_from_slice(chunk);
            self.ub_index += chunk_len;

            self.ub_follow_up_address = address + size;
            self.ub_byte_count += size;

            address += size;
            remaining = &remaining[chunk_len..];
        }

        (len as i32) * 4
    }

    /// Updates the uniform buffer data with multiple inline data words.
    ///
    /// Returns the number of bytes written (`data.len() * 4`), which the
    /// caller must add to `UniformBufferState.offset` in the device state.
    pub fn update_bulk(
        &mut self,
        data: &[i32],
        uniform_buffer: &UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) -> i32 {
        let address = uniform_buffer.address.pack() + u64::from(uniform_buffer.offset as u32);
        self.update_bulk_at(address, data, memory_manager, buffer_cache)
    }
}

impl Default for ConstantBufferUpdater {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ConstantBufferUpdater {
    fn drop(&mut self) {
        self.diag_local.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_has_no_pending_data() {
        let cb = ConstantBufferUpdater::new();
        assert_eq!(cb.ub_follow_up_address, 0);
        assert_eq!(cb.ub_index, 0);
        assert_eq!(cb.ub_byte_count, 0);
    }

    #[test]
    fn cache_size_is_512() {
        let cb = ConstantBufferUpdater::new();
        assert_eq!(cb.ub_data.len(), 512);
    }

    #[test]
    fn default_impl_works() {
        let cb = ConstantBufferUpdater::default();
        assert_eq!(cb.ub_follow_up_address, 0);
    }

    #[test]
    fn same_page_ubo_flush_marks_cached_buffer_dirty_via_cpu_addr() {
        use std::sync::Arc;

        use crate::engine::types::GpuVa;
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        const PA: u64 = 0x4000;
        const VA: u64 = 0x8000_0000;

        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(PA, VA, 0x1000, PteKind::Pitch);
        let mut cache = BufferCache::new(Arc::clone(&renderer), Arc::clone(&phys), ctx);
        let mut updater = ConstantBufferUpdater::new();
        let state = UniformBufferState {
            size: 0x1000,
            address: GpuVa {
                high: (VA >> 32) as u32,
                low: VA as u32,
            },
            offset: 0x20,
        };
        assert_eq!(state.address.pack(), VA);

        // The first one creates the buffer.
        updater.update_bulk(&[1, 2], &state, &mm, &mut cache);
        updater.flush_ubo_dirty(&mm, &mut cache);
        assert_eq!(cache.buffer_count(), 1);
        let created = cache.find_buffer_arc(PA, 0x1000).expect("buffer exists");
        assert!(created.has_gpu_divergence());
        let host_words = |cache: &BufferCache| {
            let range = cache.get_buffer_range(PA + 0x20, 8, BufferStage::Vertex, false);
            renderer.get_buffer_data(range.handle, range.offset, 8)
        };
        assert_eq!(host_words(&cache), [1, 0, 0, 0, 2, 0, 0, 0]);

        // Once by looking up the buffer, once from the cache of those.
        for value in [3u8, 4] {
            let buffer = cache.find_buffer_arc(PA, 0x1000).expect("buffer exists");
            assert!(!buffer.has_pending_cpu_sync());
            updater.update(i32::from(value), &state, &mm, &mut cache);
            assert!(updater.has_pending_dirty());
            updater.flush_ubo_dirty(&mm, &mut cache);
            assert!(!updater.has_pending_dirty());
            assert!(buffer.has_pending_cpu_sync());
            assert_eq!(host_words(&cache), [value, 0, 0, 0, 2, 0, 0, 0]);
        }
        assert_eq!(cache.buffer_count(), 1);
    }

    #[test]
    fn updates_of_pure_uniform_buffers_are_uploaded_inline() {
        use std::sync::Arc;
        use std::sync::atomic::Ordering;

        use crate::engine::types::GpuVa;
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::buffer::{BOUND_KIND_SSBO, BOUND_KIND_UBO, Buffer, BufferRendererOps};
        use crate::memory::physical_memory::PhysicalMemory;

        const PA: u64 = 0x4000;
        const VA: u64 = 0x8000_0000;

        // Number of uploads made of each update, and how many of those were inline.
        let uploads = |prepare: &dyn Fn(&Buffer)| {
            let renderer = Arc::new(MockRendererOps::new());
            let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x10000))));
            let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
            mm.map(PA, VA, 0x2000, PteKind::Pitch);
            let mut cache = BufferCache::new(
                renderer.clone(),
                Arc::clone(&phys),
                Arc::new(MockContextOps::new()),
            );
            cache.create_buffer(PA, 0x2000, BufferStage::Internal);
            let buffer = cache.find_buffer_arc(PA, 0x2000).expect("buffer exists");
            buffer.synchronize_memory(PA, 0x2000);
            buffer.mark_bound_kind(BOUND_KIND_UBO);
            prepare(&buffer);

            let mut updater = ConstantBufferUpdater::new();
            // Within a page, and across two of them.
            [0x20, 0xFFC].map(|offset| {
                let state = UniformBufferState {
                    size: 0x2000,
                    address: GpuVa {
                        high: (VA >> 32) as u32,
                        low: VA as u32,
                    },
                    offset,
                };
                let counts = || {
                    (
                        renderer.set_data_calls.load(Ordering::Relaxed),
                        renderer.ubo_inline_calls.load(Ordering::Relaxed),
                    )
                };
                let before = counts();
                updater.update_bulk(&[5, 6], &state, &mm, &mut cache);
                updater.flush_ubo_dirty(&mm, &mut cache);
                assert!(buffer.has_gpu_divergence());
                buffer.sync_inline_dirty_only(PA, 0x2000);
                assert_eq!(
                    renderer.get_buffer_data(buffer.handle(), offset, 8),
                    [5, 0, 0, 0, 6, 0, 0, 0]
                );
                let after = counts();
                (after.0 - before.0, after.1 - before.1)
            })
        };
        assert_eq!(uploads(&|_| {}), [(1, 1); 2]);

        assert_eq!(
            uploads(&|buffer| buffer.mark_bound_kind(BOUND_KIND_SSBO)),
            [(1, 0); 2]
        );
        assert_eq!(
            uploads(&|buffer| buffer.force_dirty(PA + 0x20, 4)),
            [(1, 0); 2]
        );
        assert_eq!(
            uploads(&|buffer| buffer.signal_modified(PA + 0x100, 0x10, BufferStage::Compute)),
            [(1, 0); 2]
        );
    }

    struct LinearCpuMemory {
        words: Box<[std::sync::atomic::AtomicU64]>,
        inner: crate::memory::buffer::tests_support::MockCpuMemory,
    }

    impl LinearCpuMemory {
        fn new(size: usize) -> Self {
            assert_eq!(size % 8, 0);
            let words: Vec<std::sync::atomic::AtomicU64> = (0..size / 8)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect();
            Self {
                words: words.into_boxed_slice(),
                inner: crate::memory::buffer::tests_support::MockCpuMemory::new(0),
            }
        }

        fn read_byte(&self, off: usize) -> u8 {
            let w = self.words[off / 8].load(std::sync::atomic::Ordering::Relaxed);
            w.to_ne_bytes()[off % 8]
        }

        fn write_byte(&self, off: usize, val: u8) -> bool {
            let slot = &self.words[off / 8];
            let mut bytes = slot
                .load(std::sync::atomic::Ordering::Relaxed)
                .to_ne_bytes();
            if bytes[off % 8] == val {
                return false;
            }
            bytes[off % 8] = val;
            slot.store(
                u64::from_ne_bytes(bytes),
                std::sync::atomic::Ordering::Relaxed,
            );
            true
        }
    }

    impl crate::memory::physical_memory::CpuMemoryBackend for LinearCpuMemory {
        fn read(&self, va: u64, data: &mut [u8]) {
            let start = va as usize;
            for (i, b) in data.iter_mut().enumerate() {
                *b = self.read_byte(start + i);
            }
        }

        fn write(&self, va: u64, data: &[u8]) {
            let start = va as usize;
            for (i, &b) in data.iter().enumerate() {
                let _ = self.write_byte(start + i, b);
            }
        }

        fn write_untracked(&self, va: u64, data: &[u8]) {
            self.write(va, data);
        }

        fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let mut out = vec![0u8; size];
            self.read(va, &mut out);
            out
        }

        fn get_host_regions(
            &self,
            _va: u64,
            _size: u64,
        ) -> Vec<ryujinx_memory::range::HostMemoryRange> {
            Vec::new()
        }

        fn is_mapped(&self, _va: u64) -> bool {
            true
        }

        fn signal_memory_tracking(
            &self,
            va: u64,
            size: u64,
            write: bool,
            precise: bool,
            exempt_id: Option<i32>,
        ) {
            self.inner
                .signal_memory_tracking(va, size, write, precise, exempt_id);
        }

        fn get_writable_region(
            &self,
            va: u64,
            size: usize,
            _tracked: bool,
        ) -> ryujinx_memory::writable_region::WritableRegion {
            ryujinx_memory::writable_region::WritableRegion::unmanaged(
                self.get_span(va, size, false),
            )
        }

        fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
            let start = va as usize;
            let mut changed = false;
            for (i, &b) in data.iter().enumerate() {
                changed |= self.write_byte(start + i, b);
            }
            changed
        }

        fn begin_tracking(
            &self,
            address: u64,
            size: u64,
            id: i32,
            flags: ryujinx_memory::tracking::RegionFlags,
        ) -> ryujinx_memory::tracking::RegionHandle {
            self.inner.begin_tracking(address, size, id, flags)
        }

        fn begin_granular_tracking(
            &self,
            address: u64,
            size: u64,
            handles: Option<Vec<ryujinx_memory::tracking::RegionHandle>>,
            granularity: u64,
            id: i32,
            flags: ryujinx_memory::tracking::RegionFlags,
        ) -> ryujinx_memory::tracking::MultiRegionHandle {
            self.inner
                .begin_granular_tracking(address, size, handles, granularity, id, flags)
        }

        fn begin_smart_granular_tracking(
            &self,
            address: u64,
            size: u64,
            granularity: u64,
            id: i32,
        ) -> ryujinx_memory::tracking::SmartMultiRegionHandle {
            self.inner
                .begin_smart_granular_tracking(address, size, granularity, id)
        }

        fn backing_host_info(&self) -> Option<(usize, usize)> {
            Some((self.words.as_ptr() as usize, self.words.len() * 8))
        }

        fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
            ((va as usize) < self.words.len() * 8).then_some(va)
        }
    }

    #[test]
    fn four_slot_pending_dirty_coalesces_alternating_pages_and_flushes_once_per_page() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};
        use crate::memory::buffer::{BOUND_KIND_UBO, BufferRendererOps};
        use crate::memory::physical_memory::PhysicalMemory;

        let renderer = Arc::new(MockRendererOps::new());
        let renderer_ops: Arc<dyn BufferRendererOps> = renderer.clone();
        let phys = Arc::new(PhysicalMemory::new(Box::new(LinearCpuMemory::new(
            0x2_0000,
        ))));
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        let mut cache = BufferCache::new(
            renderer_ops,
            Arc::clone(&phys),
            Arc::new(MockContextOps::new()),
        );

        // `PENDING_DIRTY_SLOTS + 1` distinct non-adjacent 4 KiB physical pages mapped into GPU VA.
        let pages: [(u64, u64); PENDING_DIRTY_SLOTS + 1] = std::array::from_fn(|i| {
            let k = i as u64;
            (0x1000 + k * 0x2000, 0x8000_0000 + k * 0x2000)
        });
        let mut bufs = Vec::with_capacity(PENDING_DIRTY_SLOTS + 1);
        for &(pa, va) in &pages {
            mm.map(pa, va, 0x1000, PteKind::Pitch);
            cache.create_buffer(pa, 0x1000, BufferStage::Internal);
            let buf = cache.find_buffer_arc(pa, 0x1000).expect("page buffer");
            buf.synchronize_memory(pa, 0x1000);
            buf.mark_bound_kind(BOUND_KIND_UBO);
            bufs.push(buf);
        }

        let mut updater = ConstantBufferUpdater::new();
        let tex_gen = 7u64;
        // Warm all pages into `hot_pages`, then sync cleanly.
        for (i, &(_, va)) in pages.iter().enumerate() {
            let mut no_tex = |_p: u64| false;
            updater.update_bulk_direct(
                va,
                &[(i as i32) + 1],
                &mm,
                &mut cache,
                Some((tex_gen, &mut no_tex)),
            );
        }
        updater.flush_ubo_dirty(&mm, &mut cache);
        for (buf, &(pa, _)) in bufs.iter().zip(&pages) {
            buf.synchronize_memory(pa, 0x1000);
            assert!(!buf.has_pending_cpu_sync());
        }

        // Alternate L0-hot writes across `PENDING_DIRTY_SLOTS` distinct pages twice each:
        // all writes must coalesce inside `pending_dirty` with ZERO flushes.
        let remap_gen = mm.remap_generation();
        let mut buf_gen = cache.removal_generation();
        let mut active = ActiveHotUboPage::EMPTY;
        for round in 0..2u64 {
            let off = round * 0x20;
            for (i, &(_, va)) in pages[..PENDING_DIRTY_SLOTS].iter().enumerate() {
                let w = ((round as i32) + 1) * 100 + (i as i32);
                assert_eq!(
                    updater.try_update_bulk_l0_hot_with_active(
                        va + off,
                        &[w, w + 1],
                        remap_gen,
                        &mut buf_gen,
                        tex_gen,
                        &mut cache,
                        &mut active,
                    ),
                    Some(8)
                );
            }
        }
        assert_eq!(updater.pending_dirty_len, PENDING_DIRTY_SLOTS);
        for buf in &bufs[..PENDING_DIRTY_SLOTS] {
            assert!(
                !buf.has_pending_cpu_sync(),
                "alternating multi-page writes must stay coalesced without premature dirty flush"
            );
        }

        // Writing one additional distinct page evicts and flushes only the oldest slot.
        assert_eq!(
            updater.try_update_bulk_l0_hot_with_active(
                pages[PENDING_DIRTY_SLOTS].1,
                &[500, 501],
                remap_gen,
                &mut buf_gen,
                tex_gen,
                &mut cache,
                &mut active,
            ),
            Some(8)
        );
        assert_eq!(updater.pending_dirty_len, PENDING_DIRTY_SLOTS);
        let flushed_now = bufs.iter().filter(|b| b.has_pending_cpu_sync()).count();
        assert_eq!(flushed_now, 1);

        // Final flush marks every remaining coalesced page dirty with full span.
        updater.flush_ubo_dirty(&mm, &mut cache);
        assert!(!updater.has_pending_dirty());
        assert_eq!(updater.pending_dirty_len, 0);
        for (i, (buf, &(pa, _))) in bufs.iter().zip(&pages).enumerate() {
            assert!(buf.has_pending_cpu_sync(), "page {i} must be marked dirty");
            buf.synchronize_memory(pa, 0x1000);
            if i < PENDING_DIRTY_SLOTS {
                let w0 = 100 + (i as i32);
                let w1 = 200 + (i as i32);
                assert_eq!(
                    renderer.get_buffer_data(buf.handle(), 0, 8),
                    [w0.to_le_bytes(), (w0 + 1).to_le_bytes()].concat()
                );
                assert_eq!(
                    renderer.get_buffer_data(buf.handle(), 0x20, 8),
                    [w1.to_le_bytes(), (w1 + 1).to_le_bytes()].concat()
                );
            } else {
                assert_eq!(
                    renderer.get_buffer_data(buf.handle(), 0, 8),
                    [500_i32.to_le_bytes(), 501_i32.to_le_bytes()].concat()
                );
            }
        }
    }

    #[test]
    fn l0_hot_64bit_compare_first_skips_unchanged_aligned_and_unaligned_writes() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};
        use crate::memory::buffer::{BOUND_KIND_UBO, BufferRendererOps};
        use crate::memory::physical_memory::PhysicalMemory;

        const PA: u64 = 0x2000;
        const VA: u64 = 0x8000_0000;

        let renderer = Arc::new(MockRendererOps::new());
        let renderer_ops: Arc<dyn BufferRendererOps> = renderer.clone();
        let phys = Arc::new(PhysicalMemory::new(Box::new(LinearCpuMemory::new(0x8000))));
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(PA, VA, 0x1000, PteKind::Pitch);
        let mut cache = BufferCache::new(
            renderer_ops,
            Arc::clone(&phys),
            Arc::new(MockContextOps::new()),
        );
        cache.create_buffer(PA, 0x1000, BufferStage::Internal);
        let buf = cache.find_buffer_arc(PA, 0x1000).expect("buffer");
        buf.synchronize_memory(PA, 0x1000);
        buf.mark_bound_kind(BOUND_KIND_UBO);

        let mut updater = ConstantBufferUpdater::new();
        let tex_gen = 11u64;
        let initial = [10_i32, 20, 30, 40, 50];
        {
            let mut no_tex = |_p: u64| false;
            updater.update_bulk_direct(VA, &initial, &mm, &mut cache, Some((tex_gen, &mut no_tex)));
        }
        updater.flush_ubo_dirty(&mm, &mut cache);
        buf.synchronize_memory(PA, 0x1000);
        assert!(!updater.has_pending_dirty());
        assert!(!buf.has_pending_cpu_sync());

        // Re-writing identical data at every alignment/length parity must skip
        // all stores and leave `has_pending_dirty()` false.
        let remap_gen = mm.remap_generation();
        let mut buf_gen = cache.removal_generation();
        let mut active = ActiveHotUboPage::EMPTY;
        for (off, words) in [
            (0x00_u64, &[10_i32, 20, 30, 40][..]),
            (0x00_u64, &[10_i32, 20, 30, 40, 50][..]),
            (0x04_u64, &[20_i32, 30][..]),
            (0x04_u64, &[20_i32, 30, 40][..]),
            (0x08_u64, &[30_i32][..]),
        ] {
            assert_eq!(
                updater.try_update_bulk_l0_hot_with_active(
                    VA + off,
                    words,
                    remap_gen,
                    &mut buf_gen,
                    tex_gen,
                    &mut cache,
                    &mut active,
                ),
                Some((words.len() as i32) * 4)
            );
            assert!(
                !updater.has_pending_dirty(),
                "unchanged write at off={off:#x} len={} must not dirty",
                words.len()
            );
        }

        // Changing only the high word of a 64-bit aligned pair must store and dirty.
        assert_eq!(
            updater.try_update_bulk_l0_hot_with_active(
                VA,
                &[10, 99, 30, 40],
                remap_gen,
                &mut buf_gen,
                tex_gen,
                &mut cache,
                &mut active,
            ),
            Some(16)
        );
        assert!(updater.has_pending_dirty());
        updater.flush_ubo_dirty(&mm, &mut cache);
        buf.synchronize_memory(PA, 0x1000);
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0, 20),
            [
                10_i32.to_le_bytes(),
                99_i32.to_le_bytes(),
                30_i32.to_le_bytes(),
                40_i32.to_le_bytes(),
                50_i32.to_le_bytes(),
            ]
            .concat()
        );

        // Changing an unaligned leading word + trailing odd word must store and dirty.
        assert_eq!(
            updater.try_update_bulk_l0_hot_with_active(
                VA + 4,
                &[77, 30, 40, 88],
                remap_gen,
                &mut buf_gen,
                tex_gen,
                &mut cache,
                &mut active,
            ),
            Some(16)
        );
        assert!(updater.has_pending_dirty());
        updater.flush_ubo_dirty(&mm, &mut cache);
        buf.synchronize_memory(PA, 0x1000);
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0, 20),
            [
                10_i32.to_le_bytes(),
                77_i32.to_le_bytes(),
                30_i32.to_le_bytes(),
                40_i32.to_le_bytes(),
                88_i32.to_le_bytes(),
            ]
            .concat()
        );
    }

    #[test]
    fn pending_dirty_disjoint_fast_checks_all_eight_slots_and_lazy_bind_defers_flush() {
        use crate::engine::types::GpuVa;
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};
        use crate::memory::buffer::{BOUND_KIND_UBO, BufferRendererOps};
        use crate::memory::physical_memory::PhysicalMemory;

        let renderer = Arc::new(MockRendererOps::new());
        let renderer_ops: Arc<dyn BufferRendererOps> = renderer;
        let phys = Arc::new(PhysicalMemory::new(Box::new(LinearCpuMemory::new(
            0x2_0000,
        ))));
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        let mut cache = BufferCache::new(
            renderer_ops,
            Arc::clone(&phys),
            Arc::new(MockContextOps::new()),
        );

        let pages: [(u64, u64); PENDING_DIRTY_SLOTS] = std::array::from_fn(|i| {
            let k = i as u64;
            (0x1000 + k * 0x2000, 0x8000_0000 + k * 0x2000)
        });
        let mut bufs = Vec::with_capacity(PENDING_DIRTY_SLOTS);
        for &(pa, va) in &pages {
            mm.map(pa, va, 0x1000, PteKind::Pitch);
            cache.create_buffer(pa, 0x1000, BufferStage::Internal);
            let buf = cache.find_buffer_arc(pa, 0x1000).expect("page buffer");
            buf.synchronize_memory(pa, 0x1000);
            buf.mark_bound_kind(BOUND_KIND_UBO);
            bufs.push(buf);
        }

        let mut updater = ConstantBufferUpdater::new();
        let tex_gen = 5u64;
        for (i, &(_, va)) in pages.iter().enumerate() {
            let mut no_tex = |_p: u64| false;
            updater.update_bulk_direct(
                va,
                &[(i as i32) + 1],
                &mm,
                &mut cache,
                Some((tex_gen, &mut no_tex)),
            );
        }
        updater.flush_ubo_dirty(&mm, &mut cache);
        for (buf, &(pa, _)) in bufs.iter().zip(&pages) {
            buf.synchronize_memory(pa, 0x1000);
        }

        // Fill all `PENDING_DIRTY_SLOTS` (8) pending dirty spans.
        let remap_gen = mm.remap_generation();
        let mut buf_gen = cache.removal_generation();
        let mut active = ActiveHotUboPage::EMPTY;
        for (i, &(_, va)) in pages.iter().enumerate() {
            assert_eq!(
                updater.try_update_bulk_l0_hot_with_active(
                    va,
                    &[500 + (i as i32)],
                    remap_gen,
                    &mut buf_gen,
                    tex_gen,
                    &mut cache,
                    &mut active,
                ),
                Some(4)
            );
        }
        assert_eq!(updater.pending_dirty_len(), PENDING_DIRTY_SLOTS);

        // Disjoint page returns true across all 8 slots.
        assert!(updater.pending_dirty_disjoint_fast(0x9000_0000, 0x1_8000));
        // Matching VA or aliased PA in ANY of the 8 slots (including oldest slot 7) returns false.
        for &(pa, va) in &pages {
            assert!(!updater.pending_dirty_disjoint_fast(va, 0x1_8000));
            assert!(!updater.pending_dirty_disjoint_fast(0x9000_0000, pa));
        }

        // With `lazy_gp_ubos` enabled, binding overlapping page 0 MUST NOT prematurely
        // flush `pending_dirty` spans mid-draw-setup.
        let mut lazy_bm = BufferManager::new();
        lazy_bm.enable_lazy_gp_ubos();
        let ub0 = UniformBufferState {
            size: 0x1000,
            address: GpuVa {
                high: (pages[0].1 >> 32) as u32,
                low: pages[0].1 as u32,
            },
            offset: 0,
        };
        updater.bind_stage(0, 1, ub0, &mm, &mut lazy_bm, &mut cache);
        updater.bind_stage_enabled_direct(0, 1, pages[0].1, 0x1000, &mm, &mut lazy_bm, &mut cache);
        assert_eq!(
            updater.pending_dirty_len(),
            PENDING_DIRTY_SLOTS,
            "lazy_gp_ubos bind must defer inline dirty flush to draw/dispatch boundary"
        );
        assert!(!bufs[0].has_pending_cpu_sync());

        // Without `lazy_gp_ubos`, binding overlapping page 0 MUST still flush immediately.
        let mut eager_bm = BufferManager::new();
        updater.bind_stage(0, 1, ub0, &mm, &mut eager_bm, &mut cache);
        assert_eq!(updater.pending_dirty_len(), PENDING_DIRTY_SLOTS - 1);
        assert!(bufs[0].has_pending_cpu_sync());
    }
}
